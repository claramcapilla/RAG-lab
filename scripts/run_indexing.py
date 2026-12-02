
"""Runner de indexación de documentos clínicos en Qdrant.

Lee los JSON generados por run_chunking.py, prepara los registros,
genera embeddings densos y los inserta en Qdrant.

Modos de organización de colecciones:
    global       Una colección para todos los documentos.
    specialty    Una colección por especialidad.
    subspecialty Una colección por especialidad y subespecialidad.

Características:
- Embeddings en CPU, una GPU o varias GPU.
- Caché SQLite compartida entre modalidades y colecciones.
- Procesamiento progresivo por lotes.
- Identificadores deterministas de puntos.
- Creación y validación de colecciones e índices de payload.
- Recreación opcional de colecciones existentes.
- Comprobación previa sin indexar (--dry-run).
- Registro de métricas y tiempos de ejecución.

No implementa BM25, RRF ni WRRF: esas funcionalidades
se prepararán en las etapas de indexación dispersa y retrieval.
"""

from __future__ import annotations

# ============================================================
# IMPORTS
# ============================================================

import argparse
import json
import sys
import time

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


# ============================================================
# RUTAS DEL PROYECTO
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

# Permite ejecutar:
#   python scripts/run_indexing.py
# desde la raíz del proyecto, sin instalar el paquete.
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# ============================================================
# IMPORTS DEL PROYECTO
# ============================================================

from indexing.embedder import Embedder

from indexing.indexer import (
    COLLECTION_MODES,
    iter_index_records,
)

from indexing.qdrant_store import (
    connect_to_qdrant,
    ensure_collection,
    upsert_records_batch,
)


# ============================================================
# CONFIGURACIÓN PREDETERMINADA
# ============================================================

DEFAULT_INDEXING_CONFIG = (
    PROJECT_ROOT / "configs" / "indexing_config.json"
)

DEFAULT_QDRANT_CONFIG = (
    PROJECT_ROOT / "configs" / "qdrant_config.json"
)


# ============================================================
# FUNCIONES AUXILIARES
# ============================================================

def resolve_project_path(value: str | Path) -> Path:
    """Resuelve rutas relativas respecto a la raíz del proyecto."""

    path = Path(value).expanduser()

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    return path.resolve()


def load_json_config(path: Path) -> dict[str, Any]:
    """Carga un archivo de configuración JSON."""

    if not path.is_file():
        raise FileNotFoundError(
            f"No existe el archivo de configuración: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    if not isinstance(config, dict):
        raise ValueError(
            f"La configuración debe ser un objeto JSON: {path}"
        )

    return config


def positive_int(value: Any, name: str) -> int:
    """Comprueba que un parámetro sea un entero positivo."""

    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 1
    ):
        raise ValueError(
            f"{name} debe ser un entero positivo."
        )

    return value


def parse_gpu_ids(value: str) -> list[int]:
    """Convierte '0,1,2' en [0, 1, 2].

    Una cadena vacía permite seleccionar CPU:
        --gpu-ids ""
    """

    if not value.strip():
        return []

    try:
        gpu_ids = [
            int(part.strip())
            for part in value.split(",")
        ]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Utiliza identificadores GPU separados por comas: 0,1,2"
        ) from exc

    if any(gpu_id < 0 for gpu_id in gpu_ids):
        raise argparse.ArgumentTypeError(
            "Los identificadores GPU no pueden ser negativos."
        )

    if len(gpu_ids) != len(set(gpu_ids)):
        raise argparse.ArgumentTypeError(
            "No se pueden repetir identificadores GPU."
        )

    return gpu_ids


def iter_batches(
    records: Iterator[dict[str, Any]],
    batch_size: int,
) -> Iterator[list[dict[str, Any]]]:
    """Agrupa un generador de registros en lotes.

    Solo mantiene en memoria los registros del lote actual.
    """

    positive_int(batch_size, "batch_size")

    batch: list[dict[str, Any]] = []

    for record in records:
        batch.append(record)

        if len(batch) >= batch_size:
            yield batch
            batch = []

    if batch:
        yield batch


def append_run_log(
    log_file: Path,
    record: dict[str, Any],
) -> None:
    """Añade las estadísticas de una ejecución a un JSONL."""

    log_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with log_file.open("a", encoding="utf-8") as file:
        file.write(
            json.dumps(
                record,
                ensure_ascii=False,
            )
            + "\n"
        )


def save_indexing_summary(
    output_file: Path,
    record: dict[str, Any],
) -> None:
    """Guarda el resumen de una ejecución de indexing."""

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if output_file.exists():
        raise FileExistsError(
            f"El archivo ya existe: {output_file}. "
            "No se sobrescribirá automáticamente."
        )

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(
            record,
            file,
            ensure_ascii=False,
            indent=2,
        )


# ============================================================
# COMPROBACIÓN PREVIA DE DOCUMENTOS
# ============================================================

def inspect_indexing_data(
    chunks_dir: Path,
    mode: str,
    prefix: str,
) -> dict[str, Any]:
    """Valida los documentos antes de modificar Qdrant.

    Recorre los registros del indexer sin generar embeddings.

    Obtiene:
        - Número de documentos.
        - Número de chunks únicos.
        - Colecciones necesarias.
        - Número de puntos destinados a cada colección.

    Esto permite detectar errores en los JSON antes de
    iniciar una indexación y, especialmente, antes de
    recrear colecciones existentes.
    """

    doc_ids: set[str] = set()
    points_by_collection: Counter[str] = Counter()

    total_chunks = 0

    records = iter_index_records(
        chunks_dir=chunks_dir,
        mode=mode,
        prefix=prefix,
    )

    for record in records:

        doc_ids.add(
            record["payload"]["doc_id"]
        )

        total_chunks += 1

        # Una misma entrada puede tener varios destinos
        # si utilizamos el modo subspecialty.
        for collection_name in record["collections"]:
            points_by_collection[collection_name] += 1

    if total_chunks == 0:
        raise ValueError(
            "No se encontraron chunks válidos para indexar."
        )

    return {
        "total_documents": len(doc_ids),
        "total_chunks": total_chunks,
        "total_collections": len(points_by_collection),
        "total_point_assignments": sum(
            points_by_collection.values()
        ),
        "points_by_collection": dict(
            sorted(points_by_collection.items())
        ),
    }


def print_preflight(
    stats: dict[str, Any],
    mode: str,
) -> None:
    """Muestra el resultado de la comprobación previa."""

    print("\n" + "=" * 70)
    print("COMPROBACIÓN PREVIA DE INDEXACIÓN")
    print("=" * 70)

    print(f"Modalidad:           {mode}")
    print(f"Documentos únicos:   {stats['total_documents']}")
    print(f"Chunks únicos:       {stats['total_chunks']}")
    print(f"Colecciones:         {stats['total_collections']}")

    print(
        "Puntos a insertar:  "
        f"{stats['total_point_assignments']}"
    )

    print("\nDistribución por colección:")

    for name, count in stats["points_by_collection"].items():
        print(f"  {name}: {count}")

    print("=" * 70)


# ============================================================
# APLICACIÓN DE OVERRIDES
# ============================================================

def apply_execution_overrides(
    config: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    """Sobrescribe la configuración con argumentos de terminal.

    Los cambios se aplican en memoria.
    No se modifica indexing_config.json.
    """

    execution = config["execution"]

    if args.workers is not None:
        execution["num_workers"] = positive_int(
            args.workers,
            "--workers",
        )

    if args.cpu_threads is not None:
        execution["cpu_threads"] = positive_int(
            args.cpu_threads,
            "--cpu-threads",
        )

    if args.embedding_batch_size is not None:
        execution["embedding_batch_size"] = positive_int(
            args.embedding_batch_size,
            "--embedding-batch-size",
        )

    if args.cache_batch_size is not None:
        execution["cache_batch_size"] = positive_int(
            args.cache_batch_size,
            "--cache-batch-size",
        )

    if args.upsert_batch_size is not None:
        execution["upsert_batch_size"] = positive_int(
            args.upsert_batch_size,
            "--upsert-batch-size",
        )

    # --------------------------------------------------------
    # SELECCIÓN DE GPU
    # --------------------------------------------------------

    if args.gpu_ids is not None:

        execution["gpu_ids"] = args.gpu_ids

        if (
            args.num_gpus is not None
            and args.num_gpus != len(args.gpu_ids)
        ):
            raise ValueError(
                "--num-gpus no coincide con la cantidad "
                "de IDs indicada en --gpu-ids."
            )

    elif args.num_gpus is not None:

        if args.num_gpus < 0:
            raise ValueError(
                "--num-gpus no puede ser negativo."
            )

        execution["gpu_ids"] = list(
            range(args.num_gpus)
        )

    # --------------------------------------------------------
    # CACHÉ Y RECREACIÓN DE COLECCIONES
    # --------------------------------------------------------

    if args.no_cache:
        execution["use_cache"] = False

    if args.recreate:
        execution["recreate_collections"] = True


# ============================================================
# INDEXACIÓN PRINCIPAL
# ============================================================

def main(args: argparse.Namespace) -> None:
    """Coordina el pipeline completo de indexación."""

    run_start = time.perf_counter()

    # --------------------------------------------------------
    # 1. CARGAR CONFIGURACIÓN
    # --------------------------------------------------------

    indexing_config_path = resolve_project_path(
        args.config
    )

    config = load_json_config(
        indexing_config_path
    )

    apply_execution_overrides(
        config=config,
        args=args,
    )

    paths_config = config["paths"]
    embeddings_config = config["embeddings"]
    execution_config = config["execution"]

    mode = (
        args.mode
        if args.mode is not None
        else config.get("collection_mode", "specialty")
    )

    if mode not in COLLECTION_MODES:
        raise ValueError(
            f"Modalidad inválida: {mode}. "
            f"Opciones: {sorted(COLLECTION_MODES)}"
        )

    # --------------------------------------------------------
    # 2. RESOLVER RUTAS
    # --------------------------------------------------------

    chunks_dir = resolve_project_path(
        args.chunks_dir
        if args.chunks_dir is not None
        else paths_config["chunks_dir"]
    )

    output_dir = resolve_project_path(
        args.output_dir
        if args.output_dir is not None
        else paths_config["output_dir"]
    )

    qdrant_config_path = resolve_project_path(
        args.qdrant_config
        if args.qdrant_config is not None
        else config.get(
            "qdrant_config",
            DEFAULT_QDRANT_CONFIG,
        )
    )

    qdrant_config = load_json_config(
        qdrant_config_path
    )

    # La caché no depende del modo ni del nombre de colección.
    # Esto permite reutilizar los embeddings entre modalidades.
    cache_dir = (
        output_dir / "embeddings_cache"
    )

    log_file = (
        output_dir / "logs" / "run_log.jsonl"
    )

    output_name = config.get(
        "output_name",
        "indexing01.json",
    )

    output_file = output_dir / output_name

    prefix = config.get("collection_prefix")

    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError(
            "Debes definir 'collection_prefix' en indexing_config.json "
        )

    model_name = embeddings_config["model_name"]

    upsert_batch_size = positive_int(
        execution_config.get("upsert_batch_size", 128),
        "execution.upsert_batch_size",
    )

    cache_batch_size = positive_int(
        execution_config.get("cache_batch_size", 512),
        "execution.cache_batch_size",
    )

    use_cache = execution_config.get(
        "use_cache",
        True,
    )

    recreate = execution_config.get(
        "recreate_collections",
        False,
    )

    if not isinstance(recreate, bool):
        raise ValueError(
            "execution.recreate_collections debe ser booleano."
        )

    if not isinstance(use_cache, bool):
        raise ValueError(
            "execution.use_cache debe ser booleano."
        )

    payload_indexes = qdrant_config.get(
        "payload_indexes",
        {},
    )

    if not isinstance(payload_indexes, dict):
        raise ValueError(
            "qdrant_config.payload_indexes debe ser un objeto JSON."
        )

    print("\n" + "=" * 70)
    print("INICIO DE INDEXACIÓN")
    print("=" * 70)
    print(f"Modelo:        {model_name}")
    print(f"Modalidad:     {mode}")
    print(f"Chunks:        {chunks_dir}")
    print(f"Qdrant:        {qdrant_config.get('url')}")
    print(f"Caché:         {'activada' if use_cache else 'desactivada'}")
    print(f"Recrear:       {'sí' if recreate else 'no'}")

    # --------------------------------------------------------
    # 3. VALIDACIÓN PREVIA
    # --------------------------------------------------------

    preflight_start = time.perf_counter()

    preflight = inspect_indexing_data(
        chunks_dir=chunks_dir,
        mode=mode,
        prefix=prefix,
    )

    preflight_seconds = (
        time.perf_counter() - preflight_start
    )

    print_preflight(
        stats=preflight,
        mode=mode,
    )

    # Permite comprobar la distribución de documentos
    # sin cargar modelos ni modificar Qdrant.
    if args.dry_run:
        print("\nDry-run completado. No se ha modificado Qdrant.")
        return

    # --------------------------------------------------------
    # 4. INICIALIZAR EMBEDDINGS Y QDRANT
    # --------------------------------------------------------

    # Inicializamos los contadores acumulados.
    processed_chunks = 0

    total_cache_hits = 0
    total_cache_misses = 0
    total_deduplicated = 0

    total_embedding_seconds = 0.0
    total_upsert_seconds = 0.0

    total_points_by_collection: Counter[str] = Counter()

    # Las colecciones se preparan una única vez,
    # antes de comenzar a generar embeddings.
    collection_names = sorted(
        preflight["points_by_collection"]
    )

    client = None
    vector_size = None

    try:

        # Un único modelo y pool reutilizado durante toda
        # la ejecución.
        with Embedder(
            config=config,
            cache_dir=cache_dir,
            use_cache=use_cache,
        ) as embedder:

            vector_size = embedder.vector_size

            if vector_size is None:
                raise RuntimeError(
                    "No se pudo determinar la dimensión vectorial."
                )

            client = connect_to_qdrant(
                qdrant_config
            )

            # ------------------------------------------------
            # 5. PREPARAR COLECCIONES
            # ------------------------------------------------

            for collection_name in collection_names:

                # Recreación explícita: elimina los puntos
                # existentes de las colecciones seleccionadas.
                if recreate and client.collection_exists(
                    collection_name
                ):

                    print(
                        f"Recreando colección: {collection_name}"
                    )

                    client.delete_collection(
                        collection_name=collection_name
                    )

                ensure_collection(
                    client=client,
                    collection_name=collection_name,
                    vector_size=vector_size,
                    payload_indexes=payload_indexes,
                )

            # ------------------------------------------------
            # 6. LEER CHUNKS PROGRESIVAMENTE
            # ------------------------------------------------

            records_iterator = iter_index_records(
                chunks_dir=chunks_dir,
                mode=mode,
                prefix=prefix,
            )

            # El tamaño del lote de lectura coincide con el
            # máximo permitido por Embedder.embed_batch().
            batches = iter_batches(
                records=records_iterator,
                batch_size=cache_batch_size,
            )

            print("\n" + "=" * 70)
            print("GENERACIÓN DE EMBEDDINGS E INDEXACIÓN")
            print("=" * 70)

            for batch_number, records in enumerate(
                batches,
                start=1,
            ):

                # --------------------------------------------
                # 6.1 OBTENER LOS TEXTOS
                # --------------------------------------------

                # El texto existe solo en payload["text"],
                # evitando la duplicación del registro intermedio.
                texts = [
                    record["payload"]["text"]
                    for record in records
                ]

                # --------------------------------------------
                # 6.2 RECUPERAR O GENERAR EMBEDDINGS
                # --------------------------------------------

                vectors, embedding_stats = (
                    embedder.embed_batch(texts)
                )

                if len(vectors) != len(records):
                    raise RuntimeError(
                        "No coincide el número de embeddings "
                        "con el número de registros."
                    )

                total_cache_hits += embedding_stats[
                    "cache_hits"
                ]

                total_cache_misses += embedding_stats[
                    "cache_misses"
                ]

                total_deduplicated += embedding_stats[
                    "deduplicated_in_batch"
                ]

                total_embedding_seconds += embedding_stats[
                    "embedding_seconds"
                ]

                # --------------------------------------------
                # 6.3 INDEXAR EN QDRANT
                # --------------------------------------------

                upsert_start = time.perf_counter()

                counts = upsert_records_batch(
                    client=client,
                    records=records,
                    vectors=vectors,
                    batch_size=upsert_batch_size,
                )

                total_upsert_seconds += (
                    time.perf_counter() - upsert_start
                )

                total_points_by_collection.update(
                    counts
                )

                processed_chunks += len(records)

                print(
                    f"Lote {batch_number} | "
                    f"Chunks: {processed_chunks}/"
                    f"{preflight['total_chunks']} | "
                    f"Caché: {embedding_stats['cache_hits']} | "
                    f"Nuevos: {embedding_stats['cache_misses']}"
                )

    finally:
        # Cerrar correctamente la conexión, incluso
        # si se produce un error durante la indexación.
        if client is not None:
            client.close()

    # --------------------------------------------------------
    # 7. COMPROBAR EL RESULTADO
    # --------------------------------------------------------

    if processed_chunks != preflight["total_chunks"]:
        raise RuntimeError(
            "El número de chunks procesados no coincide "
            "con el número esperado."
        )

    for collection_name, expected_count in (
        preflight["points_by_collection"].items()
    ):
        actual_count = total_points_by_collection[
            collection_name
        ]

        if actual_count != expected_count:
            raise RuntimeError(
                f"Cantidad de puntos incorrecta para "
                f"{collection_name}: "
                f"esperados={expected_count}, "
                f"enviados={actual_count}"
            )

    total_seconds = (
        time.perf_counter() - run_start
    )

    # --------------------------------------------------------
    # 8. GUARDAR MÉTRICAS DE EJECUCIÓN
    # --------------------------------------------------------

    run_record = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "status": "completed",

        "collection_mode": mode,

        "model_name": model_name,
        
        "vector_size": vector_size,

        "gpu_ids": execution_config.get(
            "gpu_ids", []
        ),
        "num_workers": execution_config.get(
            "num_workers", 1
        ),

        "use_cache": use_cache,
        "recreate_collections": recreate,

        "total_documents": preflight[
            "total_documents"
        ],

        "total_chunks": processed_chunks,

        "total_collections": preflight[
            "total_collections"
        ],

        "total_point_assignments": sum(
            total_points_by_collection.values()
        ),

        "points_by_collection": dict(
            sorted(total_points_by_collection.items())
        ),

        "cache_hits": total_cache_hits,
        "cache_misses": total_cache_misses,
        "deduplicated_in_batch": total_deduplicated,

        "preflight_seconds": preflight_seconds,
        "embedding_seconds": total_embedding_seconds,
        "upsert_seconds": total_upsert_seconds,

        "total_seconds": total_seconds,
    }

    append_run_log(
        log_file=log_file,
        record=run_record,
    )

    save_indexing_summary(
        output_file=output_file,
        record=run_record,
    )

    # --------------------------------------------------------
    # 9. RESUMEN FINAL
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("INDEXACIÓN FINALIZADA")
    print("=" * 70)

    print(f"Modalidad:           {mode}")
    print(f"Modelo:              {model_name}")
    print(f"Documentos:          {preflight['total_documents']}")
    print(f"Chunks:              {processed_chunks}")
    print(f"Colecciones:         {preflight['total_collections']}")

    print(
        "Puntos enviados:     "
        f"{run_record['total_point_assignments']}"
    )

    print(f"Embeddings caché:    {total_cache_hits}")
    print(f"Embeddings nuevos:   {total_cache_misses}")
    print(f"Duplicados en lote:  {total_deduplicated}")

    print(f"Validación previa:   {preflight_seconds:.2f} s")
    print(f"Embeddings:          {total_embedding_seconds:.2f} s")
    print(f"Upsert Qdrant:       {total_upsert_seconds:.2f} s")
    print(f"Tiempo total:        {total_seconds:.2f} s")

    print(f"\nLog: {log_file}")
    print("=" * 70)


# ============================================================
# ARGUMENTOS DE LÍNEA DE COMANDOS
# ============================================================

def build_parser() -> argparse.ArgumentParser:
    """Define los parámetros disponibles en el runner."""

    parser = argparse.ArgumentParser(
        description=(
            "Genera embeddings de chunks clínicos "
            "y los indexa en Qdrant."
        )
    )

    # --------------------------------------------------------
    # CONFIGURACIONES Y RUTAS
    # --------------------------------------------------------

    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_INDEXING_CONFIG,
        help="Archivo JSON de configuración de indexación.",
    )

    parser.add_argument(
        "--qdrant-config",
        type=Path,
        default=None,
        help="Configuración de Qdrant alternativa.",
    )

    parser.add_argument(
        "--chunks-dir",
        type=Path,
        default=None,
        help="Directorio con los JSON generados por chunking.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directorio de caché y logs de indexación.",
    )

    # --------------------------------------------------------
    # MODALIDAD DE COLECCIÓN
    # --------------------------------------------------------

    parser.add_argument(
        "--mode",
        choices=sorted(COLLECTION_MODES),
        default=None,
        help=(
            "Organización de las colecciones: "
            "global, specialty o subspecialty."
        ),
    )

    # --------------------------------------------------------
    # RECURSOS DE CÓMPUTO
    # --------------------------------------------------------

    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Número de procesos CPU para embeddings.",
    )

    parser.add_argument(
        "--gpu-ids",
        type=parse_gpu_ids,
        default=None,
        help='GPU CUDA separadas por comas: "0,1,2". Vacío para CPU.',
    )

    parser.add_argument(
        "--num-gpus",
        type=int,
        default=None,
        help="Número de GPU consecutivas desde CUDA:0.",
    )

    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=None,
        help="Número de hilos CPU por proceso.",
    )

    # --------------------------------------------------------
    # TAMAÑOS DE LOTE
    # --------------------------------------------------------

    parser.add_argument(
        "--embedding-batch-size",
        type=int,
        default=None,
        help="Tamaño interno de lote del modelo.",
    )

    parser.add_argument(
        "--cache-batch-size",
        type=int,
        default=None,
        help="Chunks máximos procesados por lote.",
    )

    parser.add_argument(
        "--upsert-batch-size",
        "--batch-size",
        dest="upsert_batch_size",
        type=int,
        default=None,
        help="Puntos máximos por petición a Qdrant.",
    )

    # --------------------------------------------------------
    # OPCIONES DE EJECUCIÓN
    # --------------------------------------------------------

    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="No consulta ni escribe la caché de embeddings.",
    )

    parser.add_argument(
        "--recreate",
        action="store_true",
        help=(
            "Elimina y reconstruye las colecciones de destino. "
            "Operación destructiva."
        ),
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Valida y cuenta los registros sin cargar "
            "el modelo ni modificar Qdrant."
        ),
    )

    return parser


# ============================================================
# PUNTO DE ENTRADA
# ============================================================

if __name__ == "__main__":

    parser = build_parser()
    arguments = parser.parse_args()

    main(arguments)
