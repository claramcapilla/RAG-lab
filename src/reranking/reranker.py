
"""Reranking de chunks recuperados mediante CrossEncoder."""

from __future__ import annotations

import copy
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
    candidate_k: int,
) -> tuple[list[dict[str, Any]], float]:
    """Reordena los candidatos según su relevancia."""

    if not hits:
        return [], 0.0

    # --------------------------------------------------------
    # 1. ORDEN ORIGINAL DEL RETRIEVAL
    # --------------------------------------------------------

    ordered_hits = sorted(
        hits,
        key=lambda hit: int(hit["rank"]),
    )

    # Seleccionar los primeros candidate_k.
    selected_hits = ordered_hits[:candidate_k]

    # Comprobar que todos contienen texto.
    if any(
        not isinstance(hit.get("text"), str)
        or not hit["text"].strip()
        for hit in selected_hits
    ):
        raise ValueError(
            "Hay chunks sin texto para reranking."
        )

    # --------------------------------------------------------
    # 2. PREPARAR PAREJAS PREGUNTA-CHUNK
    # --------------------------------------------------------

    pairs = [
        (question, hit["text"])
        for hit in selected_hits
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
        or len(scores) != len(selected_hits)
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

    for hit, score in zip(selected_hits, scores):

        item = copy.deepcopy(hit)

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

    for rank, item in enumerate(reordered, start=1):
        item["rank"] = rank

    return reordered, elapsed


# ============================================================
# RERANKING POR PREGUNTA
# ============================================================

def rerank_question(
    result: dict[str, Any],
    reranker: CrossEncoder,
    batch_size: int,
    candidate_k: int,
) -> tuple[dict[str, Any], float]:
    """Aplica reranking a una pregunta del retrieval."""

    question = result.get("question")

    if not isinstance(question, str) or not question.strip():
        raise ValueError(
            "La pregunta no contiene un texto válido."
        )

    # Formato actual de RAG-lab.
    if "retrieved_chunks" in result:

        hits = result["retrieved_chunks"]

        if not isinstance(hits, list):
            raise ValueError(
                "'retrieved_chunks' debe ser una lista."
            )

        reordered, elapsed = rerank_hits(
            question=question,
            hits=hits,
            reranker=reranker,
            batch_size=batch_size,
            candidate_k=candidate_k,
        )

        return {
            "retrieved_chunks": reordered
        }, elapsed

    # Compatibilidad con el formato antiguo.
    if "strategies" in result:

        strategies = result["strategies"]

        if not isinstance(strategies, dict):
            raise ValueError(
                "'strategies' debe ser un diccionario."
            )

        reranked_strategies = {}
        total_seconds = 0.0

        for strategy, hits in strategies.items():

            reordered, elapsed = rerank_hits(
                question=question,
                hits=hits,
                reranker=reranker,
                batch_size=batch_size,
                candidate_k=candidate_k,
            )

            reranked_strategies[strategy] = reordered
            total_seconds += elapsed

        return {
            "strategies": reranked_strategies
        }, total_seconds

    raise ValueError(
        "Estructura de resultados de retrieval desconocida."
    )
