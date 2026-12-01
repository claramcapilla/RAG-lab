
"""Generación y caché de embeddings densos para el RAG clínico.

Funcionalidades:
- Modelos de Sentence Transformers / Hugging Face.
- Ejecución en CPU, una GPU o varias GPU.
- Procesamiento por lotes con un pool reutilizable.
- Caché persistente SQLite, compartida entre colecciones.
- Reutilización de vectores cuando el texto no cambia.
- Soporte para prefijos documentales, como Multilingual-E5.
- Estadísticas de caché y tiempo de generación.

La distribución de chunks entre colecciones corresponde a indexer.py.
La inserción de vectores en Qdrant corresponde a qdrant_store.py.
"""

from __future__ import annotations

# ============================================================
# IMPORTS
# ============================================================

import hashlib
import json
import os
import re
import sqlite3
import time

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from sentence_transformers import SentenceTransformer


# ============================================================
# FUNCIONES AUXILIARES
# ============================================================

def _positive_int(value: Any, name: str) -> int:
    """Comprueba que un parámetro sea un entero positivo."""

    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 1
    ):
        raise ValueError(f"{name} debe ser un entero positivo")

    return value


def _text_hash(text: str) -> str:
    """Calcula la huella SHA-256 del texto enviado al modelo."""

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def _config_hash(value: dict[str, Any]) -> str:
    """Genera una huella reproducible de la configuración."""

    serialized = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )

    return _text_hash(serialized)


def _sanitize_model_name(model_name: str) -> str:
    """Convierte el nombre del modelo en un nombre de archivo seguro."""

    return re.sub(
        r"[^a-zA-Z0-9]+",
        "_",
        model_name,
    ).strip("_")


# ============================================================
# VALIDACIÓN DE GPU
# ============================================================

def validate_gpu_availability(gpu_ids: list[int]) -> None:
    """Comprueba que las GPU solicitadas sean válidas y estén disponibles."""

    if not isinstance(gpu_ids, list):
        raise ValueError("gpu_ids debe ser una lista")

    if any(
        not isinstance(gpu_id, int)
        or isinstance(gpu_id, bool)
        or gpu_id < 0
        for gpu_id in gpu_ids
    ):
        raise ValueError(
            "gpu_ids debe contener enteros no negativos"
        )

    if len(gpu_ids) != len(set(gpu_ids)):
        raise ValueError(
            "No se pueden repetir identificadores GPU"
        )

    if not gpu_ids:
        return

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Se han solicitado GPU, pero CUDA no está disponible"
        )

    available = torch.cuda.device_count()

    invalid = [
        gpu_id
        for gpu_id in gpu_ids
        if gpu_id >= available
    ]

    if invalid:
        raise ValueError(
            f"GPU fuera de rango: {invalid}. "
            f"Dispositivos CUDA disponibles: {available}"
        )


# ============================================================
# CLASE PRINCIPAL
# ============================================================

class Embedder:
    """Gestiona el modelo, el multiprocesamiento y la caché.

    Uso:
        with Embedder(config, cache_dir) as embedder:
            vectors, stats = embedder.embed_batch(texts)

    Un único Embedder debe reutilizarse durante toda la indexación.
    """

    def __init__(
        self,
        config: dict[str, Any],
        cache_dir: Path,
        use_cache: bool | None = None,
        gpu_ids_override: list[int] | None = None,
    ) -> None:

        # ----------------------------------------------------
        # CONFIGURACIÓN DEL MODELO
        # ----------------------------------------------------

        embeddings_config = config["embeddings"]
        execution_config = config["execution"]

        self.model_name = embeddings_config["model_name"]

        if (
            not isinstance(self.model_name, str)
            or not self.model_name.strip()
        ):
            raise ValueError(
                "embeddings.model_name debe ser una cadena válida"
            )

        self.model_name = self.model_name.strip()

        self.revision = embeddings_config.get("revision")

        if self.revision is not None and (
            not isinstance(self.revision, str)
            or not self.revision.strip()
        ):
            raise ValueError(
                "embeddings.revision debe ser una cadena válida"
            )

        self.normalize_embeddings = embeddings_config.get(
            "normalize_embeddings",
            True,
        )

        if not isinstance(self.normalize_embeddings, bool):
            raise ValueError(
                "normalize_embeddings debe ser booleano"
            )

        # El código remoto debe autorizarse expresamente.
        self.trust_remote_code = embeddings_config.get(
            "trust_remote_code",
            False,
        )

        if not isinstance(self.trust_remote_code, bool):
            raise ValueError(
                "trust_remote_code debe ser booleano"
            )

        self.model_kwargs = embeddings_config.get(
            "model_kwargs",
            {},
        )

        if not isinstance(self.model_kwargs, dict):
            raise ValueError(
                "embeddings.model_kwargs debe ser un objeto"
            )

        # ----------------------------------------------------
        # PREFIJO DOCUMENTAL
        # ----------------------------------------------------

        # Multilingual-E5 requiere "passage: " para documentos.
        # Los modelos Qwen3 y BGE-M3 no reciben ese prefijo.
        prefix = embeddings_config.get("document_prefix")

        if prefix is None:
            prefix = (
                "passage: "
                if self.model_name.lower().startswith(
                    "intfloat/multilingual-e5"
                )
                else ""
            )

        if not isinstance(prefix, str):
            raise ValueError(
                "embeddings.document_prefix debe ser una cadena"
            )

        self.document_prefix = prefix

        # ----------------------------------------------------
        # CONFIGURACIÓN DE EJECUCIÓN
        # ----------------------------------------------------

        self.gpu_ids = (
            gpu_ids_override
            if gpu_ids_override is not None
            else execution_config.get("gpu_ids", [])
        )

        validate_gpu_availability(self.gpu_ids)

        self.num_workers = _positive_int(
            execution_config.get("num_workers", 1),
            "execution.num_workers",
        )

        self.cpu_threads = _positive_int(
            execution_config.get("cpu_threads", 1),
            "execution.cpu_threads",
        )

        self.embedding_batch_size = _positive_int(
            execution_config.get("embedding_batch_size", 16),
            "execution.embedding_batch_size",
        )

        self.cache_batch_size = _positive_int(
            execution_config.get("cache_batch_size", 512),
            "execution.cache_batch_size",
        )

        configured_cache = execution_config.get("use_cache", True)

        if not isinstance(configured_cache, bool):
            raise ValueError(
                "execution.use_cache debe ser booleano"
            )

        self.use_cache = (
            configured_cache if use_cache is None else use_cache
        )

        # CPU multiproceso o múltiples GPU.
        self.parallel = (
            len(self.gpu_ids) > 1
            or (not self.gpu_ids and self.num_workers > 1)
        )

        if self.parallel:
            self.target_devices = (
                [f"cuda:{gpu_id}" for gpu_id in self.gpu_ids]
                if self.gpu_ids
                else ["cpu"] * self.num_workers
            )
            self.device = "cpu"
        else:
            self.target_devices = []
            self.device = (
                f"cuda:{self.gpu_ids[0]}"
                if self.gpu_ids
                else "cpu"
            )

        # ----------------------------------------------------
        # CACHÉ COMPARTIDA
        # ----------------------------------------------------

        # No se incluyen collection_mode ni collection_name:
        # un mismo texto utiliza el mismo embedding
        # independientemente de su colección de destino.
        cache_identity = {
            "model_name": self.model_name,
            "revision": self.revision,
            "normalize_embeddings": self.normalize_embeddings,
            "document_prefix": self.document_prefix,
            "trust_remote_code": self.trust_remote_code,
            "model_kwargs": self.model_kwargs,
            "cache_schema_version": 1,
        }

        signature = _config_hash(cache_identity)[:16]

        self.cache_dir = Path(cache_dir)

        self.cache_path = (
            self.cache_dir
            / f"{_sanitize_model_name(self.model_name)}_{signature}.sqlite3"
        )

        # ----------------------------------------------------
        # RECURSOS QUE SE ABREN AL INICIAR
        # ----------------------------------------------------

        self.model: SentenceTransformer | None = None
        self.pool: Any = None
        self.connection: sqlite3.Connection | None = None
        self.vector_size: int | None = None

        self._previous_thread_env: dict[str, str | None] = {}

    # ========================================================
    # INICIALIZACIÓN Y CIERRE
    # ========================================================

    def __enter__(self) -> "Embedder":
        """Carga el modelo y abre los recursos necesarios."""

        try:
            # Limitar los hilos utilizados por los procesos.
            self._previous_thread_env = {
                name: os.environ.get(name)
                for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
            }

            for name in self._previous_thread_env:
                os.environ[name] = str(self.cpu_threads)

            torch.set_num_threads(self.cpu_threads)

            model_options = {
                "device": self.device,
                "trust_remote_code": self.trust_remote_code,
            }

            if self.revision is not None:
                model_options["revision"] = self.revision

            if self.model_kwargs:
                model_options["model_kwargs"] = self.model_kwargs

            print(f"Cargando modelo de embeddings: {self.model_name}")

            self.model = SentenceTransformer(
                self.model_name,
                **model_options,
            )

            dimension = self.model.get_sentence_embedding_dimension()

            if dimension is None:
                raise ValueError(
                    "No se pudo determinar la dimensión del embedding"
                )

            self.vector_size = int(dimension)

            # Mantener abierto un único pool durante la ejecución.
            if self.parallel:
                print(
                    f"Iniciando workers en: {self.target_devices}"
                )

                self.pool = self.model.start_multi_process_pool(
                    target_devices=self.target_devices
                )

            # SQLite evita cargar todos los embeddings en RAM.
            if self.use_cache:
                self.cache_dir.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                self.connection = sqlite3.connect(
                    self.cache_path,
                    timeout=60,
                )

                self.connection.execute(
                    "PRAGMA journal_mode=WAL"
                )

                self.connection.execute("""
                    CREATE TABLE IF NOT EXISTS embeddings (
                        text_hash TEXT PRIMARY KEY,
                        vector BLOB NOT NULL
                    )
                """)

                self.connection.commit()

            print(f"Dimensión vectorial: {self.vector_size}")
            print(f"Dispositivo(s): {self.target_devices or [self.device]}")
            print(f"Caché: {self.cache_path if self.use_cache else 'desactivada'}")

            return self

        except Exception:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Cierra la caché y libera el pool de procesamiento."""

        try:
            if self.connection is not None:
                self.connection.close()
                self.connection = None

            if self.pool is not None and self.model is not None:
                self.model.stop_multi_process_pool(self.pool)
                self.pool = None

        finally:
            self.model = None

            for name, old_value in self._previous_thread_env.items():
                if old_value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = old_value

    # ========================================================
    # PREPARACIÓN DEL TEXTO
    # ========================================================

    def prepare_document_text(self, text: str) -> str:
        """Aplica el prefijo documental requerido por el modelo."""

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                "No se pueden generar embeddings de texto vacío"
            )

        return self.document_prefix + text

    # ========================================================
    # GENERACIÓN DE EMBEDDINGS
    # ========================================================

    def _encode(self, texts: list[str]) -> np.ndarray:
        """Genera embeddings usando el modelo y el pool activo."""

        if self.model is None:
            raise RuntimeError(
                "El modelo no está inicializado. Usa 'with Embedder(...)'."
            )

        if not texts:
            return np.empty(
                (0, self.vector_size or 0),
                dtype=np.float32,
            )

        kwargs = {
            "batch_size": self.embedding_batch_size,
            "normalize_embeddings": self.normalize_embeddings,
            "convert_to_numpy": True,
            "show_progress_bar": False,
        }

        if self.pool is not None:
            kwargs["pool"] = self.pool

        vectors = self.model.encode(
            texts,
            **kwargs,
        )

        vectors = np.asarray(
            vectors,
            dtype=np.float32,
        )

        if vectors.ndim != 2 or len(vectors) != len(texts):
            raise RuntimeError(
                "El modelo devolvió una cantidad o forma "
                "de embeddings incorrecta"
            )

        if vectors.shape[1] != self.vector_size:
            raise RuntimeError(
                "La dimensión generada no coincide con la esperada"
            )

        if not np.isfinite(vectors).all():
            raise ValueError(
                "Se detectaron valores NaN o infinitos en los embeddings"
            )

        return vectors

    # ========================================================
    # CONSULTA Y GUARDADO DE CACHÉ
    # ========================================================

    def _get_cached_vector(self, text_hash: str) -> np.ndarray | None:
        """Recupera un vector de SQLite sin cargar toda la caché."""

        if self.connection is None:
            return None

        row = self.connection.execute(
            "SELECT vector FROM embeddings WHERE text_hash = ?",
            (text_hash,),
        ).fetchone()

        if row is None:
            return None

        vector = np.frombuffer(
            row[0],
            dtype=np.float32,
        )

        if vector.size != self.vector_size:
            raise ValueError(
                f"Embedding de caché con dimensión incorrecta: {text_hash}"
            )

        return vector.copy()

    def _save_cached_vectors(
        self,
        entries: list[tuple[str, np.ndarray]],
    ) -> None:
        """Guarda embeddings float32 en SQLite."""

        if self.connection is None or not entries:
            return

        records = [
            (
                text_hash,
                np.asarray(vector, dtype=np.float32).tobytes(),
            )
            for text_hash, vector in entries
        ]

        with self.connection:
            self.connection.executemany(
                """
                INSERT OR REPLACE INTO embeddings
                    (text_hash, vector)
                VALUES (?, ?)
                """,
                records,
            )

    # ========================================================
    # PROCESAMIENTO DE LOTES CON CACHÉ
    # ========================================================

    def embed_batch(
        self,
        texts: Sequence[str],
    ) -> tuple[list[list[float]], dict[str, Any]]:
        """Genera o recupera los embeddings de un lote.

        Devuelve los vectores en el mismo orden que los textos.

        El tamaño del lote está limitado para controlar la RAM.
        """

        if self.model is None:
            raise RuntimeError(
                "Debes inicializar Embedder mediante 'with'."
            )

        if not texts:
            return [], {
                "cache_hits": 0,
                "cache_misses": 0,
                "deduplicated_in_batch": 0,
                "embedding_seconds": 0.0,
            }

        if len(texts) > self.cache_batch_size:
            raise ValueError(
                f"El lote contiene {len(texts)} textos, pero "
                f"cache_batch_size={self.cache_batch_size}. "
                "Divide los registros en lotes más pequeños."
            )

        prepared_texts = [
            self.prepare_document_text(text)
            for text in texts
        ]

        text_hashes = [
            _text_hash(text)
            for text in prepared_texts
        ]

        # Evitar repetir textos idénticos dentro del mismo lote.
        unique_texts = dict(zip(text_hashes, prepared_texts))

        vectors_by_hash: dict[str, np.ndarray] = {}
        pending_hashes = []
        pending_texts = []

        cache_hits = 0

        for text_hash, text in unique_texts.items():

            cached = self._get_cached_vector(text_hash)

            if cached is not None:
                vectors_by_hash[text_hash] = cached
                cache_hits += 1
            else:
                pending_hashes.append(text_hash)
                pending_texts.append(text)

        # Generar solo los embeddings que faltan.
        start = time.perf_counter()

        if pending_texts:

            new_vectors = self._encode(pending_texts)

            new_cache_entries = []

            for text_hash, vector in zip(
                pending_hashes,
                new_vectors,
            ):
                vectors_by_hash[text_hash] = vector

                new_cache_entries.append(
                    (text_hash, vector)
                )

            self._save_cached_vectors(new_cache_entries)

        embedding_seconds = time.perf_counter() - start

        # Recuperar el orden original, incluyendo repeticiones.
        vectors = [
            vectors_by_hash[text_hash].tolist()
            for text_hash in text_hashes
        ]

        stats = {
            "cache_hits": cache_hits,
            "cache_misses": len(pending_texts),
            "deduplicated_in_batch": (
                len(texts) - len(unique_texts)
            ),
            "embedding_seconds": round(
                embedding_seconds,
                6,
            ),
        }

        return vectors, stats
