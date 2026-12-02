"""Métodos de recuperación de chunks en Qdrant.

Métodos disponibles:
- dense
- bm25
- rrf
- weighted_rrf

Utiliza los metadatos definidos durante el indexing:
doc_id, chunk_id, document_name, document_type,
specialty, subspecialty, group_name, fields, etc.
"""

from __future__ import annotations

from typing import Any, Sequence

from qdrant_client import QdrantClient, models
from concurrent.futures import ThreadPoolExecutor


RETRIEVAL_METHODS = {
    "dense",
    "bm25",
    "rrf",
    "weighted_rrf",
}


# ============================================================
# FILTROS DE METADATOS
# ============================================================

def build_query_filter(
    specialty: str | None = None,
    subspecialty: str | None = None,
    document_type: str | None = None,
    group_name: str | None = None,
    exclude_groups: Sequence[str] | None = None,
) -> models.Filter | None:
    """Construye los filtros de Qdrant."""

    must = []
    must_not = []

    filters = {
        "specialty": specialty,
        "subspecialty": subspecialty,
        "document_type": document_type,
        "group_name": group_name,
    }

    for field, value in filters.items():
        if value is not None:
            must.append(
                models.FieldCondition(
                    key=field,
                    match=models.MatchValue(value=value),
                )
            )

    for group in dict.fromkeys(exclude_groups or []):
        must_not.append(
            models.FieldCondition(
                key="group_name",
                match=models.MatchValue(value=group),
            )
        )

    if not must and not must_not:
        return None

    return models.Filter(
        must=must,
        must_not=must_not,
    )


# ============================================================
# PREPARACIÓN DE BM25
# ============================================================

def prepare_bm25_index(
    client: QdrantClient,
    collection_name: str,
    field_name: str = "text",
) -> None:
    """Crea o actualiza el índice full-text con scoring BM25.

    No modifica los vectores densos ni los puntos almacenados.
    Qdrant puede reconstruir el índice del campo de texto.
    """

    client.create_payload_index(
        collection_name=collection_name,
        field_name=field_name,
        field_schema=models.TextIndexParams(
            type=models.TextIndexType.TEXT,
            tokenizer=models.TokenizerType.WORD,
            lowercase=True,
            scoring=True,
        ),
        wait=True,
    )

def require_bm25_index(
    client: QdrantClient,
    collection_name: str,
    field_name: str = "text",
) -> None:
    """Comprueba que exista un índice full-text con BM25."""

    info = client.get_collection(collection_name)
    schema = info.payload_schema or {}

    if field_name not in schema:
        raise ValueError(
            f"No existe el índice BM25 del campo '{field_name}' "
            f"en la colección '{collection_name}'. "
            "Ejecuta --prepare-bm25."
        )

    index_info = schema[field_name]

    if index_info.data_type != models.PayloadSchemaType.TEXT:
        raise ValueError(
            f"El índice '{field_name}' no es de tipo TEXT."
        )

    params = index_info.params

    if not isinstance(params, models.TextIndexParams):
        raise ValueError(
            f"No se puede verificar la configuración "
            f"del índice '{field_name}'."
        )

    if not params.scoring:
        raise ValueError(
            f"El índice '{field_name}' no tiene scoring BM25. "
            "Ejecuta --prepare-bm25."
        )


# ============================================================
# BÚSQUEDA DE CHUNKS
# ============================================================

def retrieve_chunks(
    client: QdrantClient,
    collection_name: str,
    question: str,
    query_vector: Sequence[float] | None = None,
    method: str = "dense",
    top_k: int = 5,
    bm25_field: str = "text",
    prefetch_limit: int = 30,
    rrf_k: int = 2,
    rrf_weights: Sequence[float] = (3.0, 1.0),
    specialty: str | None = None,
    subspecialty: str | None = None,
    document_type: str | None = None,
    group_name: str | None = None,
    exclude_groups: Sequence[str] | None = None,
    score_threshold: float | None = None,
) -> list[models.ScoredPoint]:
    """Recupera chunks con Dense, BM25, RRF o Weighted RRF."""

    if method not in RETRIEVAL_METHODS:
        raise ValueError(
            f"Método de retrieval desconocido: {method}"
        )

    if not question.strip():
        raise ValueError("La pregunta no puede estar vacía.")

    if top_k < 1:
        raise ValueError("top_k debe ser positivo.")

    if method in {"rrf", "weighted_rrf"}:
        if prefetch_limit < top_k:
            raise ValueError(
                "prefetch_limit debe ser mayor o igual que top_k."
            )

        if rrf_k < 1:
            raise ValueError("rrf_k debe ser positivo.")

    if method != "dense" and score_threshold is not None:
        raise ValueError(
            "score_threshold solo se utiliza en Dense."
        )

    query_filter = build_query_filter(
        specialty=specialty,
        subspecialty=subspecialty,
        document_type=document_type,
        group_name=group_name,
        exclude_groups=exclude_groups,
    )

    # --------------------------------------------------------
    # DENSE
    # --------------------------------------------------------

    if method == "dense":

        if query_vector is None:
            raise ValueError(
                "Dense necesita el embedding de la pregunta."
            )

        response = client.query_points(
            collection_name=collection_name,
            query=list(query_vector),
            query_filter=query_filter,
            limit=top_k,
            score_threshold=score_threshold,
            with_payload=True,
            with_vectors=False,
        )

        return response.points

    # --------------------------------------------------------
    # BM25
    # --------------------------------------------------------

    if method == "bm25":

        response = client.query_points(
            collection_name=collection_name,
            query=models.TextQuery(text=question),
            using=bm25_field,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )

        return response.points

    # --------------------------------------------------------
    # RRF Y WEIGHTED RRF
    # --------------------------------------------------------

    if query_vector is None:
        raise ValueError(
            "RRF necesita el embedding de la pregunta."
        )

    if method == "rrf":
        weights = [1.0, 1.0]
    else:
        weights = [float(w) for w in rrf_weights]

        if len(weights) != 2 or any(w <= 0 for w in weights):
            raise ValueError(
                "rrf_weights debe contener dos valores positivos."
            )

    # El orden es importante:
    # 1. Dense
    # 2. BM25
    prefetches = [
        models.Prefetch(
            query=list(query_vector),
            filter=query_filter,
            limit=prefetch_limit,
        ),
        models.Prefetch(
            query=models.TextQuery(text=question),
            using=bm25_field,
            filter=query_filter,
            limit=prefetch_limit,
        ),
    ]

    response = client.query_points(
        collection_name=collection_name,
        prefetch=prefetches,
        query=models.RrfQuery(
            rrf=models.Rrf(
                k=rrf_k,
                weights=weights,
            )
        ),
        query_filter=query_filter,
        limit=top_k,
        with_payload=True,
        with_vectors=False,
    )

    return response.points

# ============================================================
# BÚSQUEDA EN MÚLTIPLES COLECCIONES
# ============================================================

def retrieve_multiple_collections(
    client: QdrantClient,
    collection_names: Sequence[str],
    question: str,
    query_vector: Sequence[float] | None = None,
    method: str = "dense",
    top_k: int = 5,
    bm25_field: str = "text",
    prefetch_limit: int = 30,
    rrf_k: int = 2,
    rrf_weights: Sequence[float] = (3.0, 1.0),
    specialty: str | None = None,
    subspecialty: str | None = None,
    document_type: str | None = None,
    group_name: str | None = None,
    exclude_groups: Sequence[str] | None = None,
    score_threshold: float | None = None,
    max_workers: int = 4,
) -> list[models.ScoredPoint]:
    """Recupera y combina los top-k de varias colecciones.

    Procedimiento:
    1. Recuperar top_k por colección.
    2. Unir todos los candidatos.
    3. Eliminar duplicados utilizando chunk_id.
    4. Conservar la aparición con mayor score.
    5. Ordenar por score descendente.
    6. Devolver los top_k globales.

    Importante:
    Los scores Dense son comparables si todas las colecciones
    utilizan el mismo modelo, configuración y distancia.

    Los scores BM25 y RRF pueden depender de cada colección.
    En esos casos, la ordenación aplica el criterio solicitado,
    pero no garantiza una relevancia global calibrada.
    """

    if top_k < 1:
        raise ValueError("top_k debe ser positivo.")

    if max_workers < 1:
        raise ValueError("max_workers debe ser positivo.")

    # Eliminar nombres repetidos, manteniendo el orden.
    collections = list(dict.fromkeys(collection_names))

    if not collections:
        raise ValueError(
            "No se han proporcionado colecciones para consultar."
        )

    # --------------------------------------------------------
    # 1. RECUPERAR TOP-K POR COLECCIÓN
    # --------------------------------------------------------

    def search_collection(
        collection_name: str,
    ) -> list[models.ScoredPoint]:

        return retrieve_chunks(
            client=client,
            collection_name=collection_name,
            question=question,
            query_vector=query_vector,
            method=method,
            top_k=top_k,
            bm25_field=bm25_field,
            prefetch_limit=prefetch_limit,
            rrf_k=rrf_k,
            rrf_weights=rrf_weights,
            specialty=specialty,
            subspecialty=subspecialty,
            document_type=document_type,
            group_name=group_name,
            exclude_groups=exclude_groups,
            score_threshold=score_threshold,
        )

    if len(collections) == 1:
        hits = search_collection(collections[0])

        for hit in hits:
            hit.payload = {
                **(hit.payload or {}),
                "_source_collection": collections[0],
            }

        return hits

    # Ejecutar varias consultas en paralelo.
    worker_count = min(max_workers, len(collections))

    with ThreadPoolExecutor(
        max_workers=worker_count,
        thread_name_prefix="collection-search",
    ) as executor:

        results_by_collection = list(
            executor.map(search_collection, collections)
        )

    # --------------------------------------------------------
    # 2. UNIR LOS RESULTADOS
    # --------------------------------------------------------

    all_hits = []

    for collection_name, collection_hits in zip(
        collections, results_by_collection
    ):
        for hit in collection_hits:

            hit.payload = {
                **(hit.payload or {}),
                "_source_collection": collection_name,
            }

            all_hits.append(hit)

    # --------------------------------------------------------
    # 3. ELIMINAR CHUNKS DUPLICADOS
    # --------------------------------------------------------

    unique_hits: dict[str, models.ScoredPoint] = {}

    for hit in all_hits:

        payload = hit.payload or {}

        # chunk_id identifica el mismo chunk aunque esté
        # almacenado en diferentes colecciones.
        chunk_id = payload.get("chunk_id")

        if not isinstance(chunk_id, str) or not chunk_id:
            raise ValueError(
                "Se ha recuperado un punto sin chunk_id válido."
            )

        existing = unique_hits.get(chunk_id)

        # Si aparece varias veces, conservar el resultado
        # con mayor puntuación.
        if existing is None or hit.score > existing.score:
            unique_hits[chunk_id] = hit

    # --------------------------------------------------------
    # 4. REORDENAR GLOBALMENTE
    # --------------------------------------------------------

    sorted_hits = sorted(
        unique_hits.values(),
        key=lambda hit: (
            -float(hit.score),
            str((hit.payload or {}).get("chunk_id", "")),
        ),
    )

    # --------------------------------------------------------
    # 5. SELECCIONAR TOP-K FINAL
    # --------------------------------------------------------

    return sorted_hits[:top_k]

# ============================================================
# FORMATEAR RESULTADOS
# ============================================================

def format_hits(
    hits: Sequence[models.ScoredPoint],
) -> list[dict[str, Any]]:
    """Convierte resultados Qdrant al formato de evaluación.

    Se mantiene 'document_id' en la salida del benchmark,
    aunque el campo equivalente en el payload sea 'doc_id'.
    """

    retrieved_chunks = []

    for rank, hit in enumerate(hits, start=1):

        payload = hit.payload or {}

        retrieved_chunks.append({
            "rank": rank,
            "score": float(hit.score),
            "source_collection": payload.get("_source_collection"),
            "chunk_id": payload.get("chunk_id"),
            "document_id": payload.get("doc_id"),
            "document_name": payload.get("document_name"),
            "document_type": payload.get("document_type"),
            "specialty": payload.get("specialty"),
            "subspecialty": payload.get("subspecialty"),
            "chunk_index": payload.get("chunk_index"),
            "group_name": payload.get("group_name"),
            "fields": payload.get("fields"),
            "token_count": payload.get("token_count"),
            "text": payload.get("text"),
        })

    return retrieved_chunks