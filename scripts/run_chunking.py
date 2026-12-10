
"""Ejecuta JSON Chunking jerárquico para documentos clínicos.

Funcionalidades:
- Lectura recursiva de documentos JSON.
- Detección automática del tipo documental.
- Extracción de nombres y clasificación clínica.
- Identificadores documentales persistentes.
- Selección del document plan correspondiente.
- Procesamiento paralelo configurable.
- Caché basada en fingerprints SHA-256.
- Cálculo de métricas de tokens, tiempo y memoria.
- Guardado de chunks, métricas y summary.csv.

Uso:
    python scripts/run_chunking.py
    python scripts/run_chunking.py --workers 4
    python scripts/run_chunking.py --no-cache
    python scripts/run_chunking.py --config configs/chunker_config.json
"""

from __future__ import annotations

# ============================================================
# IMPORTS
# ============================================================

import argparse
import json
import os
import threading
import time

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import psutil

from chunking.json_chunking import HierarchicalJSONChunker
from chunking.norm_chunking import process_norms_file

from chunking.document_plans.ficha_tecnica import DOCUMENT_PLAN_FC
from chunking.document_plans.guideline import DOCUMENT_PLAN_GL
from chunking.document_plans.paper import DOCUMENT_PLAN_PAPER

from chunking.metadata import (
    assign_document_ids,
    document_key,
    extract_document_name,
    extract_taxonomy,
    normalize_name,
)

from chunking.utilities import (
    cache_fingerprint,
    calculate_stats,
    create_token_counter,
    create_tokenizer,
    detect_document_type,
    load_cached_artifacts,
    load_config,
    save_json,
)


# ============================================================
# CONSTANTES
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "chunker_config.json"

STRATEGY_NAME = "JSONChunking"
CHUNKER_NAME = "HierarchicalJSONChunker"
ABBREVIATION = "JC"

_WORKER_CONTEXT = threading.local()


# ============================================================
# DOCUMENT PLANS Y REGLAS DE DIVISIÓN
# ============================================================

DOCUMENT_CONFIGS = {
    "paper": {
        "plan": DOCUMENT_PLAN_PAPER,
        "context_fields": [],
        "indivisible_list_paths": ["authors", "keywords"],
    },
    "guideline": {
        "plan": DOCUMENT_PLAN_GL,
        "context_fields": [],
        "indivisible_list_paths": [
            "toc",
            "references",
            "abbreviations",
            "metadata.authors",
        ],
    },
    "ficha_tecnica": {
        "plan": DOCUMENT_PLAN_FC,
        "context_fields": ["medicine_name"],
        "indivisible_list_paths": [
            "national_codes",
            "national_codes_queried",
            "atc"
        ],
    },
}


def get_document_config(document_type: str) -> dict[str, Any]:
    """Obtiene el plan y las reglas del tipo documental."""

    try:
        return DOCUMENT_CONFIGS[document_type]
    except KeyError as error:
        raise ValueError(
            f"Tipo documental no soportado: {document_type}"
        ) from error


# ============================================================
# CONFIGURACIÓN
# ============================================================

@dataclass(frozen=True)
class Settings:
    root: Path
    input_dir: Path
    output_dir: Path
    registry_path: Path

    model_name: str
    add_special_tokens: bool
    target_tokens: int
    max_tokens: int

    workers: int
    default_specialty: str | None


def resolve_path(root: Path, value: str | Path) -> Path:
    """Resuelve rutas relativas respecto a la raíz del proyecto."""

    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("La ruta no puede estar vacía")

    path = Path(value).expanduser()

    return (
        path if path.is_absolute() else root / path
    ).resolve()


def load_settings(
    config_path: Path | None = None,
    tokenizer_config_path: Path | None = None,
    input_override: Path | None = None,
    output_override: Path | None = None,
    registry_override: Path | None = None,
    workers_override: int | None = None,
) -> Settings:
    """Carga y valida la configuración de ejecución."""

    root = PROJECT_ROOT

    config_file = resolve_path(
        root,
        config_path if config_path is not None else DEFAULT_CONFIG,
    )

    config = load_config(config_file)

    # --------------------------------------------------------
    # RUTAS
    # --------------------------------------------------------

    paths = config.get("paths")

    if not isinstance(paths, dict):
        raise ValueError(
            "La configuración debe contener un objeto 'paths'"
        )

    input_value = (
        input_override
        if input_override is not None
        else paths.get("input_dir")
    )

    output_value = (
        output_override
        if output_override is not None
        else paths.get("output_dir")
    )

    input_dir = resolve_path(root, input_value)
    output_dir = resolve_path(root, output_value)

    registry_value = (
        registry_override
        if registry_override is not None
        else config.get(
            "document_ids_path",
            "data/document_ids.json",
        )
    )

    registry_path = resolve_path(root, registry_value)

    # --------------------------------------------------------
    # TOKENIZADOR
    # --------------------------------------------------------

    tokenizer_config = config.get("tokenizer")

    if tokenizer_config_path is not None:
        tokenizer_file = resolve_path(root, tokenizer_config_path)

        tokenizer_config = load_config(
            tokenizer_file
        ).get("tokenizer")

    elif tokenizer_config is None:
        tokenizer_file = root / "configs" / "tokenizer_config.json"

        tokenizer_config = load_config(
            tokenizer_file
        ).get("tokenizer")

    if not isinstance(tokenizer_config, dict):
        raise ValueError(
            "Falta la configuración del tokenizador"
        )

    model_name = tokenizer_config.get("model_name")

    add_special_tokens = tokenizer_config.get(
        "add_special_tokens",
        True,
    )

    target_tokens = tokenizer_config.get("target_tokens")
    max_tokens = tokenizer_config.get("max_tokens")

    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError(
            "tokenizer.model_name debe ser una cadena válida"
        )

    if not isinstance(add_special_tokens, bool):
        raise ValueError(
            "tokenizer.add_special_tokens debe ser booleano"
        )

    for name, value in (
        ("target_tokens", target_tokens),
        ("max_tokens", max_tokens),
    ):
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value <= 0
        ):
            raise ValueError(
                f"tokenizer.{name} debe ser un entero positivo"
            )

    if target_tokens > max_tokens:
        raise ValueError(
            "target_tokens no puede superar max_tokens"
        )

    # --------------------------------------------------------
    # EJECUCIÓN
    # --------------------------------------------------------

    execution = config.get("execution", {})

    if not isinstance(execution, dict):
        raise ValueError(
            "'execution' debe ser un objeto JSON"
        )

    workers = (
        workers_override
        if workers_override is not None
        else execution.get("workers", 1)
    )

    if (
        not isinstance(workers, int)
        or isinstance(workers, bool)
        or workers < 1
    ):
        raise ValueError(
            "workers debe ser un entero positivo"
        )

    # --------------------------------------------------------
    # ESPECIALIDAD POR DEFECTO
    # --------------------------------------------------------

    taxonomy = config.get("taxonomy", {})

    if not isinstance(taxonomy, dict):
        raise ValueError(
            "'taxonomy' debe ser un objeto JSON"
        )

    default_specialty = taxonomy.get("default_specialty")

    if default_specialty is not None:
        if (
            not isinstance(default_specialty, str)
            or not default_specialty.strip()
        ):
            raise ValueError(
                "taxonomy.default_specialty debe ser una cadena válida"
            )

        default_specialty = normalize_name(default_specialty)

        if not default_specialty:
            raise ValueError(
                "default_specialty no contiene un nombre válido"
            )

    return Settings(
        root=root,
        input_dir=input_dir,
        output_dir=output_dir,
        registry_path=registry_path,
        model_name=model_name.strip(),
        add_special_tokens=add_special_tokens,
        target_tokens=target_tokens,
        max_tokens=max_tokens,
        workers=workers,
        default_specialty=default_specialty,
    )


# ============================================================
# CARGA DE DOCUMENTOS
# ============================================================


def load_documents(settings: Settings) -> list[dict[str, Any]]:
    """Carga documentos, fusiona duplicados y asigna IDs persistentes.

    Si un documento aparece en varias subespecialidades,
    se procesa una sola vez y se unifican sus etiquetas.
    """

    if not settings.input_dir.is_dir():
        raise FileNotFoundError(
            f"No existe el directorio de entrada: {settings.input_dir}"
        )

    files = sorted(
        path
        for path in settings.input_dir.rglob("*")
        if (
            path.is_file()
            and path.suffix.lower() == ".json"
            and path.name.lower() != "normas.json"
        )
    )

    if not files:
        raise FileNotFoundError(
            f"No se encontraron documentos JSON en {settings.input_dir}"
        )

    # Documentos únicos, identificados por contenido.
    unique_documents = {}

    for path in files:

        with path.open(encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, dict):
            raise TypeError(
                f"El documento debe ser un objeto JSON: {path}"
            )

        relative_path = path.relative_to(settings.input_dir)

        # ----------------------------------------------------
        # METADATOS
        # ----------------------------------------------------

        try:
            document_type = detect_document_type(data)

        except ValueError as exc:
            print("\nERROR DETECTANDO TIPO DOCUMENTAL")
            print(f"Archivo: {relative_path}")
            print(f"Tipo de data: {type(data).__name__}")

            if isinstance(data, dict):
                print(f"Claves principales: {list(data.keys())}")
                print(f"Valor de title: {repr(data.get('title'))}")
                print(f"Tipo de title: {type(data.get('title')).__name__}")
            raise

        try:
            document_name = extract_document_name(
                data,
                document_type,
            )
        except ValueError as exc:
            if "No se encontró un nombre válido" not in str(exc):
                raise

            # Fallback: utilizar el nombre del archivo JSON
            document_name = Path(relative_path).stem

            print(
                f"[AVISO] Documento sin nombre en el JSON. "
                f"Se utilizará el nombre del archivo: {document_name}"
            )

        specialty, subspecialty = extract_taxonomy(
            data,
            relative_path,
            settings.default_specialty,
        )

        # ----------------------------------------------------
        # CONTENIDO CLÍNICO
        # ----------------------------------------------------

        # Excluir campos de clasificación para comparar
        # el contenido real de los documentos.
        chunk_data = {
            key: value
            for key, value in data.items()
            if key not in {
                "specialty",
                "subspecialty",
                "subspecialties",
                "document_type",
            }
        }

        # La huella no depende de la carpeta ni de
        # las subespecialidades declaradas.
        content_hash = cache_fingerprint({
            "document_type": document_type,
            "content": chunk_data,
        })

        # No fusionar documentos de especialidades distintas.
        duplicate_key = (specialty, content_hash)

        # ----------------------------------------------------
        # DOCUMENTO DUPLICADO
        # ----------------------------------------------------

        if duplicate_key in unique_documents:

            existing = unique_documents[duplicate_key]

            # Unificar todas las subespecialidades sin repetir.
            existing["subspecialty"] = list(
                dict.fromkeys([
                    *existing["subspecialty"],
                    *subspecialty,
                ])
            )

            print(f"Duplicado fusionado: {relative_path}")

            continue

        # ----------------------------------------------------
        # DOCUMENTO NUEVO
        # ----------------------------------------------------

        registry_filename = (
            Path(*relative_path.parts[1:]).as_posix()
            if len(relative_path.parts) >= 2
            else relative_path.name
        )


        unique_documents[duplicate_key] = {
            "document_key": document_key(
                specialty,
                registry_filename,
            ),
            "registry_filename": registry_filename,
            "document_name": document_name,
            "document_type": document_type,
            "specialty": specialty,
            "subspecialty": list(subspecialty),

            # Ruta del documento respecto a input_dir.
            # Determina dónde se guardarán los resultados.
            "source_relative_path": relative_path.as_posix(),

            "path": path,
            "data": chunk_data,
            "full_text": json.dumps(
                chunk_data,
                ensure_ascii=False,
            ),
        }


    # --------------------------------------------------------
    # DOCUMENTOS DEFINITIVOS
    # --------------------------------------------------------

    documents = list(unique_documents.values())

    # --------------------------------------------------------
    # ASIGNAR IDs PERSISTENTES
    # --------------------------------------------------------

    registry_input = [
        (doc["specialty"], doc["registry_filename"])
        for doc in documents
    ]

    assigned = assign_document_ids(
        registry_input,
        settings.registry_path,
    )

    for doc in documents:
        key = doc.pop("document_key")
        doc["doc_id"] = assigned[key]

    ids = [doc["doc_id"] for doc in documents]

    if len(ids) != len(set(ids)):
        raise ValueError(
            "Se detectaron identificadores documentales duplicados"
        )

    print(
        f"Archivos JSON encontrados: {len(files)}"
    )
    print(
        f"Documentos únicos: {len(documents)}"
    )
    print(
        f"Duplicados fusionados: {len(files) - len(documents)}"
    )

    return documents


# ============================================================
# INICIALIZACIÓN DE WORKERS
# ============================================================

def initialize_worker(
    model_name: str,
    add_special_tokens: bool,
) -> None:
    """Inicializa un contador de tokens por worker."""

    tokenizer = create_tokenizer(model_name)

    _WORKER_CONTEXT.token_counter = create_token_counter(
        tokenizer,
        add_special_tokens=add_special_tokens,
    )


# ============================================================
# PROCESAMIENTO DE UN DOCUMENTO
# ============================================================

def process_document(
    doc: dict[str, Any],
    settings: Settings,
    measure_ram: bool = True,
) -> dict[str, Any]:
    """Ejecuta JSON Chunking y calcula sus estadísticas."""

    token_counter = _WORKER_CONTEXT.token_counter

    document_config = get_document_config(
        doc["document_type"]
    )

    original_token_count = token_counter(
        doc["full_text"]
    )

    chunker = HierarchicalJSONChunker(
        target_tokens=settings.target_tokens,
        max_tokens=settings.max_tokens,
        token_counter=token_counter,
        document_plan=document_config["plan"],
        root_field=None,
        indivisible_list_paths=set(
            document_config["indivisible_list_paths"]
        ),
        context_fields=list(
            document_config["context_fields"]
        ),
    )

    # Medición de RAM solo en ejecución individual.
    process = (
        psutil.Process(os.getpid())
        if measure_ram
        else None
    )

    ram_before = (
        process.memory_info().rss / (1024 ** 2)
        if process
        else None
    )

    start = time.perf_counter()

    chunks = chunker.chunk_document(
        doc["data"]
    )

    elapsed = time.perf_counter() - start

    ram_after = (
        process.memory_info().rss / (1024 ** 2)
        if process
        else None
    )

    stats = calculate_stats(
        chunks=chunks,
        original_token_count=original_token_count,
        execution_time_seconds=elapsed,
        ram_before_mb=ram_before if ram_before is not None else 0.0,
        ram_after_mb=ram_after if ram_after is not None else 0.0,
        token_counter=token_counter,
    )

    if ram_before is None or ram_after is None:
        stats.update({
            "ram_before_mb": None,
            "ram_after_mb": None,
            "ram_increase_mb": None,
        })

    return {
        "chunks": chunks,
        "original_token_count": original_token_count,
        "stats": stats,
    }


# ============================================================
# SERIALIZACIÓN DE CHUNKS
# ============================================================

def serialize_chunks(
    chunks: list[Any],
) -> list[dict[str, Any]]:
    """Serializa únicamente los campos necesarios de cada chunk."""

    output = []

    for chunk in chunks:
        output.append({
            "text": chunk.text,
            "group_name": chunk.group_name,
            "fields": list(chunk.metadata.get("fields", [])),
            "token_count": chunk.token_count,
        })

    return output

# ============================================================
# FINGERPRINT DE CACHÉ
# ============================================================

def document_fingerprint(
    doc: dict[str, Any],
    settings: Settings,
) -> str:
    """Calcula una huella del documento y configuración de chunking."""

    document_config = get_document_config(
        doc["document_type"]
    )

    return cache_fingerprint({
        "chunker": CHUNKER_NAME,
        "doc_id": doc["doc_id"],
        "document_name": doc["document_name"],
        "document_type": doc["document_type"],
        "specialty": doc["specialty"],
        "subspecialty": doc["subspecialty"],
        "content": doc["full_text"],
        "document_plan": asdict(
            document_config["plan"]
        ),
        "context_fields": document_config["context_fields"],
        "indivisible_list_paths": document_config[
            "indivisible_list_paths"
        ],
        "tokenizer_model": settings.model_name,
        "add_special_tokens": settings.add_special_tokens,
        "target_tokens": settings.target_tokens,
        "max_tokens": settings.max_tokens,
    })

# ============================================================
# GUARDADO DE RESULTADOS
# ============================================================


def get_document_output_paths(
    doc: dict[str, Any],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Determina las rutas de chunks y métricas de un documento.

    Conserva la organización por especialidad y subespecialidad
    del directorio de entrada.
    """

    relative_path = Path(doc["source_relative_path"])

    # Evitar rutas absolutas o que salgan del directorio.
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError(
            f"Ruta relativa inválida: {relative_path}"
        )

    # Estructura: especialidad / subespecialidad / archivo.json
    if len(relative_path.parts) < 3:
        raise ValueError(
            "El documento debe estar organizado como "
            "<specialty>/<subspecialty>/<filename>.json: "
            f"{relative_path}"
        )

    # Mantener las carpetas originales de entrada.
    document_dir = output_dir / relative_path.parent

    doc_id = doc["doc_id"]

    # Ruta del JSON que contiene los chunks.
    chunks_path = (
        document_dir
        / "chunk_results"
        / f"{doc_id}.json"
    )

    metrics_path = (
        document_dir
        / "metrics"
        / f"{doc_id}_metrics.json"
    )

    return chunks_path, metrics_path

def save_document_result(
    doc: dict[str, Any],
    processed: dict[str, Any],
    settings: Settings,
    fingerprint: str,
) -> dict[str, Any]:
    """Guarda chunks y métricas de un documento."""

    chunks = processed["chunks"]

    # --------------------------------------------------------
    # INFORMACIÓN DOCUMENTAL
    # --------------------------------------------------------

    document_metadata = {
        "doc_id": doc["doc_id"],
        "document_name": doc["document_name"],
        "document_type": doc["document_type"],
        "specialty": doc["specialty"],
        "subspecialty": list(doc["subspecialty"]),
    }

    # --------------------------------------------------------
    # RESULTADOS DE CHUNKING
    # --------------------------------------------------------

    result = {
        **document_metadata,
        "original_token_count": processed["original_token_count"],
        "number_of_chunks": len(chunks),
        "chunks": serialize_chunks(chunks),
        "_cache_fingerprint": fingerprint,
    }

    chunks_path, metrics_path = get_document_output_paths(
        doc=doc,
        output_dir=settings.output_dir,
    )

    save_json(result, chunks_path)

    # --------------------------------------------------------
    # MÉTRICAS
    # --------------------------------------------------------

    metrics = {
        **document_metadata,
        "status": "completed",
        **processed["stats"],
        "_cache_fingerprint": fingerprint,
    }

    save_json(metrics, metrics_path)

    relative_path = doc["path"].relative_to(
        settings.input_dir
    )

    print(f"Procesado: {relative_path}")

    return metrics

# ============================================================
# RESUMEN CSV
# ============================================================

def save_summary(
    summary_file: Path,
    existing: pd.DataFrame,
    summary_rows: list[dict[str, Any]],
) -> None:
    """Actualiza el resumen conservando documentos no procesados."""

    new_rows = pd.DataFrame(summary_rows)

    frames = [
        frame
        for frame in (existing, new_rows)
        if not frame.empty
    ]

    if not frames:
        return

    summary = pd.concat(
        frames,
        ignore_index=True,
    )

    # No incluir campos internos ni campos obsoletos.
    summary = summary.drop(
        columns=[
            "_cache_fingerprint",
            "strategy",
            "type",
            "abbreviation",
            "format",
            "tokenizer_model",
            "source_path",
            "subspecialties",
            "input_file",
        ],
        errors="ignore",
    )

    summary_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary.to_csv(
        summary_file,
        index=False,
        encoding="utf-8-sig",
    )

# ============================================================
# CHUNKING DE NORMAS
# ============================================================

def process_norms(
    settings: Settings,
    use_cache: bool = True,
) -> None:
    """Procesa normas.json de todas las subespecialidades."""

    norm_files = sorted(
        path
        for path in settings.input_dir.glob("*/*/normas.json")
        if path.is_file()
    )

    if not norm_files:
        print("No se encontraron archivos normas.json.")
        return

    print("\n" + "=" * 60)
    print("CHUNKING DE NORMAS")
    print("=" * 60)
    print(f"Archivos encontrados: {len(norm_files)}")

    # Preparar documentos pendientes.
    pending = []

    for input_file in norm_files:
        relative_path = input_file.relative_to(
            settings.input_dir
        )

        specialty_name = normalize_name(
            relative_path.parts[0]
        )
        subspecialty_name = normalize_name(
            relative_path.parts[1]
        )

        doc_id = (
            f"{specialty_name}_"
            f"{subspecialty_name}_normas"
        )

        output_file = (
            settings.output_dir
            / relative_path.parent
            / "chunk_results"
            / f"{doc_id}.json"
        )

        # Reutilizar resultados existentes si no han
        # cambiado los archivos de entrada.
        if (
            use_cache
            and output_file.is_file()
            and output_file.stat().st_mtime_ns
            >= input_file.stat().st_mtime_ns
        ):
            print(f"Normas ya procesadas: {relative_path}")
            continue

        pending.append(input_file)

    if not pending:
        print("Todas las normas ya están procesadas.")
        return

    # Cargar tokenizer una sola vez.
    tokenizer = create_tokenizer(
        settings.model_name
    )

    total_chunks = 0

    for index, input_file in enumerate(pending, start=1):

        result = process_norms_file(
            input_file=input_file,
            input_root=settings.input_dir,
            output_root=settings.output_dir,
            tokenizer=tokenizer,
            max_tokens=settings.max_tokens,
            overwrite=True,
            dry_run=False,
        )

        total_chunks += result["number_of_chunks"]

        print(
            f"[{index}/{len(pending)}] "
            f"{result['input_file']} "
            f"→ {result['number_of_chunks']} chunks"
        )

    print("\nChunking de normas finalizado.")
    print(f"Archivos procesados: {len(pending)}")
    print(f"Chunks generados: {total_chunks}")

# ============================================================
# EJECUCIÓN PRINCIPAL
# ============================================================

def main(
    config_path: Path | None = None,
    tokenizer_config_path: Path | None = None,
    input_dir: Path | None = None,
    output_dir: Path | None = None,
    registry_path: Path | None = None,
    workers_override: int | None = None,
    use_cache: bool = True,
) -> None:
    """Ejecuta JSON Chunking sobre todos los documentos."""

    settings = load_settings(
        config_path=config_path,
        tokenizer_config_path=tokenizer_config_path,
        input_override=input_dir,
        output_override=output_dir,
        registry_override=registry_path,
        workers_override=workers_override,
    )

    documents = load_documents(settings)

    print(
        f"JSON Chunking | {len(documents)} documentos"
    )
    print(f"Entrada: {settings.input_dir}")
    print(f"Salida: {settings.output_dir}")
    print(f"Registro IDs: {settings.registry_path}")

    summary_file = settings.output_dir / "summary.csv"

    # --------------------------------------------------------
    # RESUMEN EXISTENTE
    # --------------------------------------------------------

    if summary_file.is_file():
        existing = pd.read_csv(
            summary_file,
            dtype={"doc_id": str},
        )

        if "doc_id" not in existing.columns:
            raise ValueError(
                f"El resumen no contiene 'doc_id': {summary_file}"
            )
    else:
        existing = pd.DataFrame()

    active_ids = {
        doc["doc_id"]
        for doc in documents
    }

    if not existing.empty:
        existing = existing[
            ~existing["doc_id"].astype(str).isin(active_ids)
        ]

    # --------------------------------------------------------
    # COMPROBACIÓN DE CACHÉ
    # --------------------------------------------------------

    pending = []
    summary_rows = []
    fingerprints = {}

    for doc in documents:

        fingerprint = document_fingerprint(
            doc,
            settings,
        )

        fingerprints[doc["doc_id"]] = fingerprint

        # Obtener las rutas correspondientes a la especialidad
        # y subespecialidad del documento.
        chunks_path, metrics_path = get_document_output_paths(
            doc=doc,
            output_dir=settings.output_dir,
        )

        cached = (
            load_cached_artifacts(
                chunks_path,
                metrics_path,
                fingerprint,
            )
            if use_cache
            else None
        )

        if cached is not None:

            chunks_result, metrics_result = cached

            # Comprobar que la caché tiene el esquema
            # de metadatos y la clasificación actual.
            valid_metadata = all(
                chunks_result.get(key) == doc[key]
                and metrics_result.get(key) == doc[key]
                for key in (
                    "doc_id",
                    "document_name",
                    "document_type",
                    "specialty",
                    "subspecialty",
                )
            )

            if valid_metadata:
                summary_rows.append(metrics_result)

                relative_path = doc["path"].relative_to(
                    settings.input_dir
                )

                print(
                    f"Caché reutilizada: {relative_path}"
                )

                continue

        pending.append(doc)

    # --------------------------------------------------------
    # EJECUTAR DOCUMENTOS PENDIENTES
    # --------------------------------------------------------

    if pending:

        cpu_count = (
            getattr(os, "process_cpu_count", os.cpu_count)()
            or 1
        )

        workers = min(
            settings.workers,
            cpu_count,
            len(pending),
        )

        print(
            f"Workers: {workers} | "
            f"Pendientes: {len(pending)}"
        )

        if workers == 1:

            initialize_worker(
                settings.model_name,
                settings.add_special_tokens,
            )

            for doc in pending:

                processed = process_document(
                    doc,
                    settings,
                    measure_ram=True,
                )

                metrics = save_document_result(
                    doc,
                    processed,
                    settings,
                    fingerprints[doc["doc_id"]],
                )

                summary_rows.append(metrics)

        else:

            with ThreadPoolExecutor(
                max_workers=workers,
                initializer=initialize_worker,
                initargs=(
                    settings.model_name,
                    settings.add_special_tokens,
                ),
                thread_name_prefix="json-chunker",
            ) as executor:

                results = executor.map(
                    lambda doc: process_document(
                        doc,
                        settings,
                        measure_ram=False,
                    ),
                    pending,
                )

                for doc, processed in zip(pending, results):

                    metrics = save_document_result(
                        doc,
                        processed,
                        settings,
                        fingerprints[doc["doc_id"]],
                    )

                    summary_rows.append(metrics)

    # --------------------------------------------------------
    # GUARDAR RESUMEN DEL CHUNKING JERÁRQUICO
    # --------------------------------------------------------

    save_summary(
        summary_file,
        existing,
        summary_rows,
    )

    # --------------------------------------------------------
    # CHUNKING DE NORMAS
    # --------------------------------------------------------

    process_norms(
        settings=settings,
        use_cache=use_cache,
    )

    print(
        f"\nChunking finalizado. Resumen: {summary_file}"
    )

# ============================================================
# INTERFAZ DE LÍNEA DE COMANDOS
# ============================================================

def cli() -> None:
    """Procesa los argumentos de ejecución."""

    parser = argparse.ArgumentParser(
        description="JSON Chunking jerárquico para documentos clínicos."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Ruta a la configuración del chunking.",
    )

    parser.add_argument(
        "--tokenizer-config",
        type=Path,
        default=None,
        help="Configuración independiente del tokenizador.",
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Directorio de documentos JSON.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directorio donde se guardarán los resultados.",
    )

    parser.add_argument(
        "--registry",
        type=Path,
        default=None,
        help="Ruta del registro de IDs persistentes.",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Número de workers.",
    )

    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Reprocesa todos los documentos.",
    )

    args = parser.parse_args()

    main(
        config_path=args.config,
        tokenizer_config_path=args.tokenizer_config,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        registry_path=args.registry,
        workers_override=args.workers,
        use_cache=not args.no_cache,
    )


if __name__ == "__main__":
    cli()
