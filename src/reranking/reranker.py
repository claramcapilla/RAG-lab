"""Reranking de chunks recuperados mediante CrossEncoder."""

from __future__ import annotations

import time

from typing import Any

import numpy as np
from sentence_transformers import CrossEncoder


# ============================================================
# CARGAR MODELO
# ============================================================

def load_reranker(
    model_name: str,
    device: str,
    max_length: int,
) -> CrossEncoder:
    """Carga el modelo de reranking."""

    return CrossEncoder(
        model_name,
        device=device,
        max_length=max_length,
    )


# ============================================================
# RERANKING DE CHUNKS
# ============================================================

def rerank_hits(
    question: str,
    hits: list[dict[str, Any]],
    reranker: CrossEncoder,
    batch_size: int,
) -> tuple[list[dict[str, Any]], float]:
    """Reordena todos los chunks según su relevancia."""

    if batch_size <= 0:
        raise ValueError(
            "batch_size debe ser mayor que 0."
        )

    if not hits:
        return [], 0.0

    # --------------------------------------------------------
    # 1. ORDEN ORIGINAL DEL RETRIEVAL
    # --------------------------------------------------------

    ordered_hits = sorted(
        hits,
        key=lambda hit: int(hit["rank"]),
    )

    # Comprobar que todos contienen texto.
    if any(
        not isinstance(hit.get("text"), str)
        or not hit["text"].strip()
        for hit in ordered_hits
    ):
        raise ValueError(
            "Hay chunks sin texto para reranking."
        )

    # --------------------------------------------------------
    # 2. PREPARAR PAREJAS PREGUNTA-CHUNK
    # --------------------------------------------------------

    pairs = [
        (question, hit["text"])
        for hit in ordered_hits
    ]

    # --------------------------------------------------------
    # 3. CALCULAR SCORES DEL CROSSENCODER
    # --------------------------------------------------------

    start = time.perf_counter()

    scores = reranker.predict(
        pairs,
        batch_size=batch_size,
        show_progress_bar=False,
    )

    elapsed = time.perf_counter() - start

    scores = np.asarray(scores)

    if scores.ndim == 2 and scores.shape[1] == 1:
        scores = scores[:, 0]

    if (
        scores.ndim != 1
        or len(scores) != len(ordered_hits)
    ):
        raise ValueError(
            "El reranker debe devolver un score por chunk."
        )

    if not np.all(np.isfinite(scores)):
        raise ValueError(
            "El reranker ha devuelto scores no finitos."
        )

    # --------------------------------------------------------
    # 4. CONSERVAR SCORES Y RANKS ORIGINALES
    # --------------------------------------------------------

    reordered = []

    for hit, score in zip(ordered_hits, scores):

        item = dict(hit)

        item["retrieval_rank"] = int(hit["rank"])
        item["retrieval_score"] = hit.get("score")
        item["rerank_score"] = float(score)

        reordered.append(item)

    # --------------------------------------------------------
    # 5. REORDENAR POR RELEVANCIA
    # --------------------------------------------------------

    reordered.sort(
        key=lambda item: (
            -item["rerank_score"],
            item["retrieval_rank"],
        ),
    )

    # Actualizar ranking y score.
    for rank, item in enumerate(reordered, start=1):

        item["rank"] = rank
        item["score"] = item["rerank_score"]

    return reordered, elapsed


# ============================================================
# RERANKING POR PREGUNTA
# ============================================================

def rerank_question(
    result: dict[str, Any],
    reranker: CrossEncoder,
    batch_size: int,
) -> tuple[dict[str, Any], float]:
    """Aplica reranking conservando la estructura del retrieval."""

    question = result.get("question")

    if not isinstance(question, str) or not question.strip():
        raise ValueError(
            "La pregunta no contiene un texto válido."
        )

    hits = result.get("retrieved_chunks")

    if not isinstance(hits, list):
        raise ValueError(
            "'retrieved_chunks' debe ser una lista."
        )

    reordered, elapsed = rerank_hits(
        question=question,
        hits=hits,
        reranker=reranker,
        batch_size=batch_size,
    )

    # Conservar todos los campos originales.
    return {
        **result,
        "retrieved_chunks": reordered,
    }, elapsed
