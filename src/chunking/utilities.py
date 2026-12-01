from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from transformers import AutoTokenizer


# ============================================================
# DATACLASSES
# ============================================================

@dataclass
class SplitNode:
    name: str
    fields: list[str] = field(default_factory=list)
    children: list["SplitNode"] = field(default_factory=list)
    split_dict_entries: bool = False

# ============================================================
# DETECCIÓN DOCUMENTAL
# ============================================================

def detect_document_type(data: dict) -> str:
    """Detecta el tipo documental según la estructura del JSON.

    No depende del campo document_type.

    - ficha_tecnica: medicine_name en la raíz
    - guideline: metadata.title
    - paper: title en la raíz
    """

    if not isinstance(data, dict):
        raise TypeError("El documento JSON debe ser un diccionario")

    candidates = []

    # Ficha técnica
    medicine_name = data.get("medicine_name")
    if isinstance(medicine_name, str) and medicine_name.strip():
        candidates.append("ficha_tecnica")

    # Guideline
    metadata = data.get("metadata")
    if isinstance(metadata, dict):
        title = metadata.get("title")
        if isinstance(title, str) and title.strip():
            candidates.append("guideline")

    # Paper
    title = data.get("title")
    if isinstance(title, str) and title.strip():
        candidates.append("paper")

    if len(candidates) == 1:
        return candidates[0]

    if not candidates:
        raise ValueError(
            "No se pudo identificar el tipo documental "
            "a partir de la estructura del JSON"
        )

    raise ValueError(
        "Estructura documental ambigua. "
        f"Se detectaron varios tipos: {candidates}"
    )

# ============================================================
# CONFIGURACIÓN
# ============================================================

def load_config(config_path: Path) -> dict[str, Any]:
    """Carga y valida una configuración JSON."""

    config_path = Path(config_path)

    if not config_path.is_file():
        raise FileNotFoundError(
            f"No se encontró el archivo de configuración: {config_path}"
        )

    try:
        with config_path.open(encoding="utf-8") as file:
            config = json.load(file)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"JSON de configuración inválido en {config_path}: "
            f"línea {error.lineno}, columna {error.colno}: {error.msg}"
        ) from error

    if not isinstance(config, dict):
        raise ValueError(
            "La configuración debe ser un objeto JSON."
        )

    return config


def resolve_chunk_fold_output_dir(
    base_output_dir: Path,
    chunk_fold: str,
) -> Path:
    """Construye una ruta de salida para un experimento."""

    if not isinstance(chunk_fold, str) or not chunk_fold.strip():
        raise ValueError(
            "'chunk_fold' debe ser una cadena no vacía."
        )

    fold_path = Path(chunk_fold)

    if (
        fold_path.is_absolute()
        or fold_path.drive
        or len(fold_path.parts) != 1
        or fold_path.name in {".", ".."}
    ):
        raise ValueError(
            "'chunk_fold' debe ser el nombre de una única subcarpeta."
        )

    return Path(base_output_dir) / fold_path


# ============================================================
# CACHÉ DE CHUNKING
# ============================================================

def cache_fingerprint(value: Any) -> str:
    """Genera una huella SHA-256 reproducible de datos compatibles con JSON."""

    serialized = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def load_cached_artifacts(
    chunks_path: Path,
    metrics_path: Path,
    fingerprint: str,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Recupera resultados anteriores si la caché es válida.

    Comprueba:
    - Existencia y legibilidad de los archivos.
    - Coincidencia de fingerprints.
    - Integridad del número de chunks.
    - Coherencia de documentos, tokens y estrategia.
    - Finalización correcta del procesamiento.

    Devuelve None si hay que volver a procesar el documento.
    """

    if not chunks_path.is_file() or not metrics_path.is_file():
        return None

    # Cargar resultados anteriores.
    try:
        with chunks_path.open(encoding="utf-8") as file:
            chunks_result = json.load(file)

        with metrics_path.open(encoding="utf-8") as file:
            metrics_result = json.load(file)

    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        print(
            f"[AVISO] Caché ilegible; se reprocesará "
            f"{chunks_path.name}: {error}"
        )
        return None

    # Comprobar estructura.
    if not isinstance(chunks_result, dict) or not isinstance(
        metrics_result, dict
    ):
        return None

    # Compatibilidad con el nombre utilizado en las métricas originales.
    metrics_tokens = metrics_result.get(
        "tokens_original",
        metrics_result.get("original_token_count"),
    )

    chunks = chunks_result.get("chunks")
    original_tokens = chunks_result.get("original_token_count")

    # Validar integridad.
    if (
        chunks_result.get("_cache_fingerprint") != fingerprint
        or metrics_result.get("_cache_fingerprint") != fingerprint
        or not isinstance(chunks, list)
        or chunks_result.get("number_of_chunks") != len(chunks)
        or not isinstance(original_tokens, int)
        or isinstance(original_tokens, bool)
        or original_tokens < 0
        or not isinstance(metrics_tokens, int)
        or isinstance(metrics_tokens, bool)
        or metrics_tokens != original_tokens
        or chunks_result.get("doc_id") != metrics_result.get("doc_id")
        or metrics_result.get("status") != "completed"
    ):
        return None

    # Los fingerprints son internos y no se necesitan
    # en los resultados recuperados para su reutilización.
    chunks_result.pop("_cache_fingerprint", None)
    metrics_result.pop("_cache_fingerprint", None)

    return chunks_result, metrics_result


# ============================================================
# GUARDADO DE RESULTADOS
# ============================================================

def save_json(data: Any, output_path: Path) -> None:
    """Guarda datos en JSON, creando el directorio si es necesario."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=2,
            )

    except (TypeError, OSError) as error:
        raise RuntimeError(
            f"No se pudo guardar el archivo JSON: {output_path}"
        ) from error


# ============================================================
# TOKENIZACIÓN
# ============================================================

def create_tokenizer(model_name: str):
    """Carga el tokenizador de Hugging Face."""

    return AutoTokenizer.from_pretrained(model_name)


def create_token_counter(
    tokenizer: Any,
    add_special_tokens: bool = True,
) -> Callable[[str], int]:
    """Crea una función para contar tokens con el tokenizador indicado."""

    def count_tokens(text: str) -> int:

        if not text or not text.strip():
            return 0

        return len(
            tokenizer.encode(
                text,
                add_special_tokens=add_special_tokens,
                truncation=False,
            )
        )

    return count_tokens


# ============================================================
# ESTADÍSTICAS DEL CHUNKING
# ============================================================

def calculate_stats(
    chunks: list[Any],
    original_token_count: int,
    execution_time_seconds: float,
    ram_before_mb: float,
    ram_after_mb: float,
    token_counter: Callable[[str], int],
) -> dict[str, Any]:
    """Calcula estadísticas de tamaño, tokens, tiempo y memoria."""

    valid_chunks = [
        chunk for chunk in chunks
        if chunk.text and chunk.text.strip()
    ]

    lengths = [
        token_counter(chunk.text.strip())
        for chunk in valid_chunks
    ]

    empty_chunks = len(chunks) - len(valid_chunks)
    total_tokens = sum(lengths)

    stats = {
        "number_of_chunks": len(valid_chunks),
        "empty_chunks": empty_chunks,
        "tokens_min": min(lengths, default=0),
        "tokens_p25": round(float(np.percentile(lengths, 25)), 2)
        if lengths else 0,
        "tokens_median": round(float(np.median(lengths)), 2)
        if lengths else 0,
        "tokens_mean": round(float(np.mean(lengths)), 2)
        if lengths else 0,
        "tokens_p75": round(float(np.percentile(lengths, 75)), 2)
        if lengths else 0,
        "tokens_max": max(lengths, default=0),
        "tokens_std": round(float(np.std(lengths)), 2)
        if lengths else 0,
        "tokens_total": total_tokens,
        "tokens_original": original_token_count,
        "tokens_ratio": round(
            total_tokens / original_token_count, 3
        ) if original_token_count > 0 else 0,
        "execution_time_seconds": round(execution_time_seconds, 6),
        "ram_before_mb": round(ram_before_mb, 2),
        "ram_after_mb": round(ram_after_mb, 2),
        "ram_increase_mb": round(ram_after_mb - ram_before_mb, 2),
    }

    return stats
