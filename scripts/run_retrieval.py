
"""Ejecuta retrieval sobre los chunks almacenados en Qdrant.

Admite Dense, BM25, RRF y Weighted RRF.
Lee preguntas JSONL y guarda resultados para evaluación.

Los parámetros se obtienen de:
    configs/retrieval_config.json
    configs/indexing_config.json
    configs/qdrant_config.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from qdrant_client import QdrantClient

# ============================================================
# RUTAS E IMPORTS DEL PROYECTO
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chunking.metadata import normalize_name
from indexing.qdrant_store import connect_to_qdrant

from retrieval.retriever import (
    RETRIEVAL_METHODS,
    format_hits,
    prepare_bm25_index,
    require_bm25_index,
    retrieve_chunks,
    retrieve_multiple_collections,
)


# ============================================================
# CONFIGURACIÓN Y RUTAS
# ============================================================

def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    return path.resolve()


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"No existe: {path}")

    with path.open(encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(f"El archivo debe ser un objeto JSON: {path}")

    return data


def positive_int(value: Any, name: str) -> int:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 1
    ):
        raise ValueError(f"{name} debe ser un entero positivo.")

    return value


def resolve_queries_path(value: str | Path) -> Path:
    path = Path(value).expanduser()

    if path.is_absolute():
        return path.resolve()

    # Permitir rutas desde la raíz del proyecto.
    if path.parts and path.parts[0] == "data":
        return resolve_path(path)

    # Por defecto, buscar en data/ground_truth.
    return resolve_path(
        Path("data") / "ground_truth" / path
    )


# ============================================================
# CARGAR PREGUNTAS
# ============================================================

def load_queries(filepath: Path) -> list[dict[str, Any]]:
    """Carga las preguntas del ground truth.

    Campos obligatorios:
        question_id
        question
        gold_answer

    Campos opcionales:
        specialty
        subspecialty
        document_type

    Estos últimos permiten seleccionar colección y filtros
    individualmente para cada pregunta.
    """

    if not filepath.is_file():
        raise FileNotFoundError(
            f"No existe el archivo de preguntas: {filepath}"
        )

    queries = []
    seen_ids = set()

    with filepath.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"JSON inválido en línea {line_number}"
                ) from exc

            if not isinstance(item, dict):
                raise ValueError(
                    f"Línea {line_number}: se esperaba un objeto JSON."
                )

            for field in ("question_id", "question", "gold_answer"):
                if field not in item:
                    raise ValueError(
                        f"Línea {line_number}: falta '{field}'."
                    )

            if (
                not isinstance(item["question"], str)
                or not item["question"].strip()
            ):
                raise ValueError(
                    f"Línea {line_number}: pregunta vacía."
                )

            question_id = str(item["question_id"])

            if question_id in seen_ids:
                raise ValueError(
                    f"question_id duplicado: {question_id}"
                )

            seen_ids.add(question_id)
            queries.append(item)

    if not queries:
        raise ValueError("El archivo JSONL no contiene preguntas.")

    return queries


# ============================================================
# FILTROS Y SELECCIÓN DE COLECCIONES
# ============================================================


def resolve_query_filters(
    item: dict[str, Any],
    options: dict[str, Any],
) -> dict[str, Any]:
    """Obtiene los filtros correspondientes a cada pregunta.

    La especialidad y subespecialidad se leen del JSONL.

    Los filtros generales de tipo documental y grupo
    se obtienen de retrieval_config.json, salvo que
    la pregunta incluya un valor específico.
    """

    filters = {}

    for field in (
        "specialty",
        "subspecialty",
        "document_type",
        "group_name",
    ):

        if field in {"specialty", "subspecialty"}:
            value = item.get(field)
        else:
            value = item.get(field)
            if value is None:
                value = options.get(field)

        if value is not None:

            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"El filtro '{field}' debe ser una cadena."
                )

            if field in {
                "specialty",
                "subspecialty",
                "document_type",
            }:
                value = normalize_name(value)

                if not value:
                    raise ValueError(
                        f"El filtro '{field}' no es válido."
                    )

        filters[field] = value

    return filters


def apply_search_scope(
    filters: dict[str, Any],
    search_scope: str,
) -> dict[str, Any]:
    """Adapta los filtros al ámbito de búsqueda solicitado.

    global:
        No restringe por especialidad ni subespecialidad.

    specialty:
        Restringe por especialidad, pero no subespecialidad.

    subspecialty:
        Restringe por especialidad y subespecialidad.

    Los filtros document_type y group_name se conservan
    independientemente del ámbito.
    """

    if search_scope not in {
        "global",
        "specialty",
        "subspecialty",
    }:
        raise ValueError(
            f"search_scope no válido: {search_scope}"
        )

    result = dict(filters)

    if search_scope == "global":
        result["specialty"] = None
        result["subspecialty"] = None

    elif search_scope == "specialty":
        result["subspecialty"] = None

    return result

def resolve_search_collections(
    client: QdrantClient,
    collection_mode: str,
    search_scope: str,
    prefix: str,
    specialty: str | None,
    subspecialty: str | None,
    existing_collections: list[str] | None = None,
) -> list[str]:
    """Selecciona colecciones según indexación y ámbito."""

    if search_scope not in {
        "global", "specialty", "subspecialty"
    }:
        raise ValueError(
            f"search_scope no válido: {search_scope}"
        )

    if search_scope in {"specialty", "subspecialty"}:
        if not specialty:
            raise ValueError(
                "La búsqueda requiere una especialidad."
            )

    if search_scope == "subspecialty" and not subspecialty:
        raise ValueError(
            "La búsqueda requiere una subespecialidad."
        )

    base = normalize_name(prefix)

    # Consultar colecciones realmente existentes.
    existing = (
        existing_collections
        if existing_collections is not None
        else sorted(
            collection.name
            for collection in client.get_collections().collections
        )
    )

    mode_prefix = {
        "global": f"{base}_global",
        "specialty": f"{base}_specialty_",
        "subspecialty": f"{base}_subspecialty_",
    }

    if collection_mode not in mode_prefix:
        raise ValueError(
            f"collection_mode no válido: {collection_mode}"
        )

    if collection_mode == "global":
        matches = [
            name for name in existing
            if name == mode_prefix["global"]
        ]

    elif collection_mode == "specialty":
        prefix_mode = mode_prefix["specialty"]

        matches = [
            name for name in existing
            if name.startswith(prefix_mode)
            and (
                search_scope == "global"
                or name == f"{prefix_mode}{specialty}"
            )
        ]

    else:
        prefix_mode = mode_prefix["subspecialty"]

        if search_scope == "global":
            matches = [
                name for name in existing
                if name.startswith(prefix_mode)
            ]

        elif search_scope == "specialty":
            specialty_prefix = (
                f"{prefix_mode}{specialty}_"
            )

            matches = [
                name for name in existing
                if name.startswith(specialty_prefix)
            ]

        else:
            expected = (
                f"{prefix_mode}{specialty}_{subspecialty}"
            )

            matches = [
                name for name in existing
                if name == expected
            ]

    if not matches:
        raise ValueError(
            "No se encontraron colecciones compatibles con "
            f"collection_mode={collection_mode}, "
            f"search_scope={search_scope}, "
            f"specialty={specialty}, "
            f"subspecialty={subspecialty}."
        )

    return matches


# ============================================================
# GENERACIÓN DE EMBEDDINGS DE PREGUNTAS
# ============================================================

def encode_questions(
    questions: list[str],
    embeddings_config: dict[str, Any],
    execution_config: dict[str, Any],
    options: dict[str, Any],
    batch_size: int,
) -> list[list[float]]:
    """Genera embeddings de consultas con el modelo del indexing.

    El modelo se carga una sola vez. Se utilizan lotes y
    se admiten prompts específicos para las preguntas.

    El prefijo documental del indexing NO se aplica a
    las preguntas.
    """

    import torch
    from sentence_transformers import SentenceTransformer

    model_name = embeddings_config["model_name"]

    device_option = options.get("device") or "auto"

    if device_option == "auto":

        gpu_ids = execution_config.get("gpu_ids", [])

        if gpu_ids and torch.cuda.is_available():
            device = f"cuda:{gpu_ids[0]}"
        else:
            device = "cpu"

    else:
        device = device_option

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "Se ha solicitado CUDA, pero no está disponible."
        )

    print(f"Modelo: {model_name}")
    print(f"Dispositivo: {device}")

    # Usar las mismas opciones de carga del indexing.
    model_kwargs = dict(
        embeddings_config.get("model_kwargs") or {}
    )

    dtype = model_kwargs.get("torch_dtype")

    if isinstance(dtype, str) and dtype != "auto":
        if not hasattr(torch, dtype):
            raise ValueError(
                f"torch_dtype no reconocido: {dtype}"
            )
        model_kwargs["torch_dtype"] = getattr(torch, dtype)

    constructor_kwargs = {
        "device": device,
        "trust_remote_code": embeddings_config.get(
            "trust_remote_code", False
        ),
    }

    revision = embeddings_config.get("revision")
    if revision is not None:
        constructor_kwargs["revision"] = revision

    if model_kwargs:
        constructor_kwargs["model_kwargs"] = model_kwargs

    if device == "cpu":
        cpu_threads = execution_config.get("cpu_threads")

        if cpu_threads is not None:
            torch.set_num_threads(
                positive_int(cpu_threads, "cpu_threads")
            )

    model = SentenceTransformer(
        model_name,
        **constructor_kwargs,
    )

    # --------------------------------------------------------
    # PREFIJOS E INSTRUCCIONES DE CONSULTA
    # --------------------------------------------------------

    query_prefix = options.get("query_prefix")
    prompt_name = options.get("query_prompt_name")

    # Compatibilidad automática con E5.
    if query_prefix is None:
        if model_name.lower().startswith("intfloat/multilingual-e5"):
            query_prefix = "query: "
        else:
            query_prefix = ""

    # Qwen3 incluye un prompt de consulta en su configuración.
    if prompt_name is None and model_name.startswith(
        "Qwen/Qwen3-Embedding-"
    ):
        if "query" in getattr(model, "prompts", {}):
            prompt_name = "query"
        else:
            raise ValueError(
                "No se encontró el prompt 'query' de Qwen3. "
                "Comprueba la versión de Sentence Transformers "
                "y la configuración del modelo."
            )

    if prompt_name and query_prefix:
        raise ValueError(
            "No combines query_prefix y query_prompt_name: "
            "podrías añadir dos instrucciones a la pregunta."
        )

    normalized = embeddings_config.get(
        "normalize_embeddings", True
    )

    vectors = []

    for start in range(0, len(questions), batch_size):

        batch = questions[start:start + batch_size]
        batch = [query_prefix + question for question in batch]

        encode_kwargs = {
            "batch_size": batch_size,
            "normalize_embeddings": normalized,
            "convert_to_numpy": True,
            "show_progress_bar": False,
        }

        if prompt_name:
            encode_kwargs["prompt_name"] = prompt_name

        embeddings = model.encode(
            batch,
            **encode_kwargs,
        )

        vectors.extend(
            embeddings.astype("float32").tolist()
        )

        print(
            f"Embeddings de preguntas: "
            f"{len(vectors)}/{len(questions)}"
        )

    if len(vectors) != len(questions):
        raise RuntimeError(
            "Número incorrecto de embeddings de preguntas."
        )

    return vectors

# ============================================================
# CREAR RUTA DEL ARCHIVO DE RESULTADOS
# ============================================================


def build_output_path(
    output_dir: Path,
    output_name: str,
) -> Path:
    """Construye la ruta de salida del experimento."""

    if (
        not isinstance(output_name, str)
        or not output_name.strip()
        or Path(output_name).name != output_name
        or not output_name.endswith(".json")
    ):
        raise ValueError(
            "output_name debe ser un nombre JSON válido, "
            "por ejemplo: retrieval01.json"
        )

    return output_dir / output_name


def save_results(
    filepath: Path,
    results: list[dict[str, Any]],
) -> None:
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with filepath.open("w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=2,
        )


# ============================================================
# ARGUMENTOS CLI
# ============================================================

def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description="Retrieval Dense, BM25, RRF y WRRF en Qdrant."
    )

    parser.add_argument(
        "--config",
        default="configs/retrieval_config.json",
    )
    parser.add_argument("--indexing-config", default=None)
    parser.add_argument("--qdrant-config", default=None)
    parser.add_argument("--queries", default=None)
    parser.add_argument("--output-dir", default=None)

    parser.add_argument(
        "--mode",
        choices=("global", "specialty", "subspecialty"),
        default=None,
    )
    parser.add_argument(
        "--search-scope",
        choices=("global", "specialty", "subspecialty"),
        default=None)
    parser.add_argument(
        "--method",
        choices=sorted(RETRIEVAL_METHODS),
        default=None,
    )
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--prefetch-limit", type=int, default=None)
    parser.add_argument("--rrf-k", type=int, default=None)
    parser.add_argument(
        "--rrf-weights",
        type=float,
        nargs=2,
        metavar=("DENSE", "BM25"),
        default=None,
    )
    parser.add_argument(
        "--device",
        default=None,
        help="auto, cpu, cuda:0, cuda:1...",
    )
    parser.add_argument(
        "--prepare-bm25",
        action="store_true",
        help="Crea o actualiza el índice BM25 de las colecciones.",
    )

    return parser.parse_args()


# ============================================================
# EJECUCIÓN PRINCIPAL
# ============================================================

def main() -> None:

    start_time = time.perf_counter()
    args = parse_args()

    # --------------------------------------------------------
    # 1. CARGAR CONFIGURACIONES
    # --------------------------------------------------------

    retrieval_config = load_json(
        resolve_path(args.config)
    )

    options = dict(
        retrieval_config["retrieval"]
    )

    # --------------------------------------------------------
    # RUTA DE SALIDA DEL EXPERIMENTO
    # --------------------------------------------------------

    output_dir = resolve_path(
        args.output_dir
        or options.get("output_dir", "output/retrieval")
    )

    output_name = options.get(
        "output_name",
        "retrieval01.json",
    )

    output_file = build_output_path(
        output_dir=output_dir,
        output_name=output_name,
    )

    if output_file.exists():
        raise FileExistsError(
            f"Ya existe el resultado del retrieval: {output_file}\n"
            "Utiliza otro output_name para no sobrescribirlo."
        )

    indexing_config_file = (
        args.indexing_config
        or retrieval_config.get(
            "indexing_config",
            "configs/indexing_config.json",
        )
    )

    indexing_config = load_json(
        resolve_path(indexing_config_file)
    )

    qdrant_config_file = (
        args.qdrant_config
        or retrieval_config.get("qdrant_config")
        or indexing_config.get(
            "qdrant_config",
            "configs/qdrant_config.json",
        )
    )

    qdrant_config = load_json(
        resolve_path(qdrant_config_file)
    )

    embeddings_config = indexing_config["embeddings"]
    execution_config = indexing_config["execution"]

    prefix = indexing_config.get("collection_prefix") 

    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError(
            "Debes definir 'collection_prefix' en indexing_config.json."
        )

    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError(
            "Debes definir 'collection_prefix' en indexing_config.json."
        )

    # No permitir filtros que desaparecieron del payload.
    if options.get("strategies") not in (None, []):
        raise ValueError(
            "El nuevo indexing ya no guarda 'strategy'. "
            "Elimina 'strategies' de retrieval_config."
        )

    if options.get("format") is not None:
        raise ValueError(
            "El nuevo indexing ya no guarda 'format'. "
            "Elimina ese filtro de retrieval_config."
        )

    # --------------------------------------------------------
    # 2. APLICAR ARGUMENTOS CLI
    # --------------------------------------------------------

    overrides = {
        "method": args.method,
        "top_k": args.top_k,
        "workers": args.workers,
        "batch_size": args.batch_size,
        "prefetch_limit": args.prefetch_limit,
        "rrf_k": args.rrf_k,
        "rrf_weights": args.rrf_weights,
        "device": args.device,
    }

    for field, value in overrides.items():
        if value is not None:
            options[field] = value

    method = options.get("method", "dense")

    if method not in RETRIEVAL_METHODS:
        raise ValueError(f"Método desconocido: {method}")

    top_k = positive_int(
        options.get("top_k", 5), "top_k"
    )
    workers = positive_int(
        options.get("workers", 4), "workers"
    )
    batch_size = positive_int(
        options.get("batch_size", 16), "batch_size"
    )
    prefetch_limit = positive_int(
        options.get("prefetch_limit", 30), "prefetch_limit"
    )
    rrf_k = positive_int(
        options.get("rrf_k", 2), "rrf_k"
    )

    weights = [
        float(x)
        for x in options.get("rrf_weights", [3.0, 1.0])
    ]

    if len(weights) != 2 or any(x <= 0 for x in weights):
        raise ValueError(
            "rrf_weights debe contener dos números positivos."
        )

    if (
        method in {"rrf", "weighted_rrf"}
        and prefetch_limit < top_k
    ):
        raise ValueError(
            "prefetch_limit debe ser >= top_k."
        )

    score_threshold = options.get("score_threshold")

    if score_threshold is not None:
        score_threshold = float(score_threshold)

        if method != "dense":
            raise ValueError(
                "score_threshold solo puede utilizarse con Dense."
            )

    bm25_field = options.get("bm25_field", "text")

    if not isinstance(bm25_field, str) or not bm25_field:
        raise ValueError(
            "bm25_field debe ser un nombre de campo válido."
        )

    exclude_groups = options.get("exclude_groups") or []

    if (
        not isinstance(exclude_groups, list)
        or not all(isinstance(x, str) for x in exclude_groups)
    ):
        raise ValueError(
            "exclude_groups debe ser una lista de nombres."
        )

    # --------------------------------------------------------
    # 3. MODALIDAD DE INDEXACIÓN Y ÁMBITO DE BÚSQUEDA
    # --------------------------------------------------------

    mode = (
        args.mode
        or options.get("collection_mode")
        or indexing_config.get("collection_mode", "specialty")
    )

    search_scope = (
        args.search_scope
        or options.get("search_scope")
        or "specialty"
    )

    valid_modes = {
        "global",
        "specialty",
        "subspecialty",
    }

    if mode not in valid_modes:
        raise ValueError(
            f"collection_mode no válido: {mode}"
        )

    if search_scope not in valid_modes:
        raise ValueError(
            f"search_scope no válido: {search_scope}"
        )

    # --------------------------------------------------------
    # 4. CARGAR PREGUNTAS
    # --------------------------------------------------------

    queries_file = resolve_queries_path(
        args.queries
        or options["ground_truth_file"]
    )

    queries = load_queries(queries_file)

    # --------------------------------------------------------
    # 5. CONECTAR CON QDRANT
    # --------------------------------------------------------

    client = connect_to_qdrant(qdrant_config)

    try:

        # ----------------------------------------------------
        # 6. PREPARAR CONSULTAS Y SELECCIONAR COLECCIONES
        # ----------------------------------------------------

        existing_collections = sorted(
            collection.name
            for collection in client.get_collections().collections
        )

        jobs = []

        for item in queries:

            # Obtener filtros de la pregunta o configuración.
            filters = resolve_query_filters(
                item=item,
                options=options,
            )

            # Aplicar el ámbito de búsqueda.
            filters = apply_search_scope(
                filters=filters,
                search_scope=search_scope,
            )

            # Localizar todas las colecciones que correspondan.
            collection_names = resolve_search_collections(
                client=client,
                collection_mode=mode,
                search_scope=search_scope,
                prefix=prefix,
                specialty=filters["specialty"],
                subspecialty=filters["subspecialty"],
                existing_collections=existing_collections,
            )

            jobs.append({
                "item": item,
                "filters": filters,
                "collection_names": collection_names,
            })

        # Unir las colecciones de todas las preguntas,
        # evitando nombres duplicados.
        all_collection_names = sorted({
            name
            for job in jobs
            for name in job["collection_names"]
        })

        # ----------------------------------------------------
        # 7. MOSTRAR CONFIGURACIÓN
        # ----------------------------------------------------

        print("=" * 70)
        print("INICIO DEL RETRIEVAL")
        print("=" * 70)

        print(f"Método:          {method}")
        print(f"Modelo:          {embeddings_config['model_name']}")
        print(f"Collection mode: {mode}")
        print(f"Search scope:    {search_scope}")
        print(f"Top-k:           {top_k}")
        print(f"Preguntas:       {len(queries)}")
        print(f"Colecciones:     {len(all_collection_names)}")
        print(f"Workers:         {workers}")

        print("\nColecciones seleccionadas:")

        for name in all_collection_names:
            print(f"  {name}")

        # Comprobar que todas las colecciones existen.
        for collection_name in all_collection_names:

            if not client.collection_exists(collection_name):
                raise ValueError(
                    f"No existe la colección '{collection_name}'."
                )

        # A partir de aquí continúa el bloque:
        # 8. COMPROBAR BM25 CUANDO CORRESPONDA


        # ----------------------------------------------------
        # 5. COMPROBAR BM25 CUANDO CORRESPONDA
        # ----------------------------------------------------

        needs_bm25 = method in {
            "bm25",
            "rrf",
            "weighted_rrf",
        }

        if needs_bm25:

            for collection_name in all_collection_names:

                if args.prepare_bm25 or options.get(
                    "prepare_bm25_index", False
                ):
                    print(f"Preparando BM25: {collection_name}")

                    prepare_bm25_index(
                        client=client,
                        collection_name=collection_name,
                        field_name=bm25_field,
                    )

                require_bm25_index(
                    client=client,
                    collection_name=collection_name,
                    field_name=bm25_field,
                )

        # ----------------------------------------------------
        # 6. GENERAR EMBEDDINGS DE PREGUNTAS
        # ----------------------------------------------------

        if method == "bm25":

            # No cargar Sentence Transformers para BM25.
            query_vectors = [None] * len(queries)

            print("BM25: no se necesitan embeddings de consultas.")

        else:

            query_vectors = encode_questions(
                questions=[
                    item["question"]
                    for item in queries
                ],
                embeddings_config=embeddings_config,
                execution_config=execution_config,
                options=options,
                batch_size=batch_size,
            )

        # ----------------------------------------------------
        # 7. EJECUTAR RETRIEVAL
        # ----------------------------------------------------

        def retrieve_one(index: int) -> dict[str, Any]:
            """Ejecuta una pregunta sobre todas sus colecciones."""

            job = jobs[index]

            item = job["item"]
            filters = job["filters"]
            collection_names = job["collection_names"]

            # -----------------------------------------------
            # RECUPERAR TOP-K GLOBAL
            # -----------------------------------------------

            hits = retrieve_multiple_collections(
                client=client,
                collection_names=collection_names,
                question=item["question"],
                query_vector=query_vectors[index],
                method=method,
                top_k=top_k,
                bm25_field=bm25_field,
                prefetch_limit=prefetch_limit,
                rrf_k=rrf_k,
                rrf_weights=weights,
                specialty=filters["specialty"],
                subspecialty=filters["subspecialty"],
                document_type=filters["document_type"],
                group_name=filters["group_name"],
                exclude_groups=exclude_groups,
                score_threshold=score_threshold,
                max_workers=1,
            )

            # -----------------------------------------------
            # FORMATEAR RESULTADO
            # -----------------------------------------------

            return {
                "question_id": item["question_id"],
                "question": item["question"],
                "gold_answer": item["gold_answer"],

                "method": method,
                "collection_mode": mode,
                "search_scope": search_scope,

                "collections": collection_names,

                "document_type": filters["document_type"],
                "specialty": filters["specialty"],
                "subspecialty": filters["subspecialty"],

                "retrieved_chunks": format_hits(hits),
            }


        worker_count = min(workers, len(jobs))

        all_results = []

        with ThreadPoolExecutor(
            max_workers=worker_count,
            thread_name_prefix="qdrant-retrieval",
        ) as executor:

            for completed, result in enumerate(
                executor.map(retrieve_one, range(len(jobs))),
                start=1,
            ):
                all_results.append(result)

                if completed % 100 == 0 or completed == len(jobs):
                    elapsed = time.perf_counter() - start_time

                    print(
                        f"Recuperadas: {completed}/{len(jobs)} | "
                        f"{elapsed:.1f} s"
                    )

    finally:
        client.close()

    # --------------------------------------------------------
    # 8. GUARDAR RESULTADOS
    # --------------------------------------------------------

    save_results(
        filepath=output_file,
        results=all_results,
    )

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 70)
    print("RETRIEVAL FINALIZADO")
    print("=" * 70)
    print(f"Preguntas: {len(all_results)}")
    print(f"Método:    {method}")
    print(f"Tiempo:    {elapsed:.2f} s")
    print(f"Salida:    {output_file}")
    print("=" * 70)

if __name__ == "__main__":
    main()
