
"""Gestión de colecciones y almacenamiento de vectores en Qdrant.

Este módulo se encarga de:

- Establecer la conexión con Qdrant.
- Crear colecciones densas cuando no existen.
- Validar la configuración vectorial de colecciones existentes.
- Crear índices de metadatos para permitir filtros.
- Insertar o actualizar puntos mediante upsert.
- Distribuir los puntos entre sus colecciones de destino.

La preparación de registros corresponde a indexer.py.
La generación de embeddings corresponde a embedder.py.

Las colecciones existentes no se eliminan automáticamente.
"""

from __future__ import annotations

# ============================================================
# IMPORTS
# ============================================================

import math
import os

from collections import defaultdict
from typing import Any, Sequence

from qdrant_client import QdrantClient, models


# ============================================================
# CONEXIÓN CON QDRANT
# ============================================================

def connect_to_qdrant(
    config: dict[str, Any],
) -> QdrantClient:
    """Crea un cliente conectado al servidor Qdrant.

    Permite configurar la URL mediante qdrant_config.json.

    Las variables de entorno QDRANT_URL y QDRANT_API_KEY
    tienen prioridad cuando están definidas.
    """

    url = os.getenv(
        "QDRANT_URL",
        config.get("url", "http://localhost:6333"),
    )

    timeout = int(config.get("timeout", 60))

    api_key = os.getenv("QDRANT_API_KEY")

    client = QdrantClient(
        url=url,
        timeout=timeout,
        api_key=api_key,
    )

    # Comprobar que el servidor responde antes de indexar.
    client.get_collections()

    print(f"Conexión con Qdrant establecida: {url}")

    return client


# ============================================================
# CREACIÓN Y VALIDACIÓN DE COLECCIONES
# ============================================================

def ensure_collection(
    client: QdrantClient,
    collection_name: str,
    vector_size: int,
    payload_indexes: dict[str, str],
) -> None:
    """Crea una colección densa o valida una existente.

    Parameters
    ----------
    client:
        Cliente Qdrant conectado.

    collection_name:
        Nombre generado por indexer.py.

    vector_size:
        Dimensión del modelo de embeddings.

    payload_indexes:
        Diccionario de campos y tipos de índices,
        procedente de qdrant_config.json.

    La función no borra colecciones existentes.
    """

    if not collection_name:
        raise ValueError(
            "El nombre de la colección no puede estar vacío."
        )

    if vector_size < 1:
        raise ValueError(
            "La dimensión vectorial debe ser positiva."
        )

    # --------------------------------------------------------
    # CREAR COLECCIÓN SI NO EXISTE
    # --------------------------------------------------------

    if not client.collection_exists(collection_name):

        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )

        print(f"Colección creada: {collection_name}")

    # --------------------------------------------------------
    # VALIDAR CONFIGURACIÓN VECTORIAL
    # --------------------------------------------------------

    info = client.get_collection(collection_name)

    vectors_config = info.config.params.vectors

    # Este pipeline utiliza una única representación
    # vectorial densa por colección.
    if not isinstance(
        vectors_config,
        models.VectorParams,
    ):
        raise ValueError(
            f"La colección '{collection_name}' no utiliza "
            "el formato de vector denso esperado."
        )

    if vectors_config.size != vector_size:
        raise ValueError(
            f"Dimensión incompatible en '{collection_name}'. "
            f"Esperada: {vector_size}. "
            f"Existente: {vectors_config.size}."
        )

    if vectors_config.distance != models.Distance.COSINE:
        raise ValueError(
            f"La colección '{collection_name}' no utiliza "
            "distancia COSINE."
        )

    # --------------------------------------------------------
    # CREAR ÍNDICES DE METADATOS
    # --------------------------------------------------------

    # Qdrant permite filtrar los payloads por campos.
    # Los índices aceleran estas búsquedas filtradas.
    existing_indexes = set(
        info.payload_schema or {}
    )

    supported_index_types = {
        "keyword": models.PayloadSchemaType.KEYWORD,
        "integer": models.PayloadSchemaType.INTEGER,
        "float": models.PayloadSchemaType.FLOAT,
        "bool": models.PayloadSchemaType.BOOL,
        "text": models.PayloadSchemaType.TEXT,
    }

    for field_name, index_type in payload_indexes.items():

        if not isinstance(index_type, str):
            raise ValueError(
                f"Tipo de índice inválido para '{field_name}'."
            )

        index_type = index_type.lower()

        if index_type not in supported_index_types:
            raise ValueError(
                f"Tipo de índice no soportado: {index_type}"
            )

        if field_name in existing_indexes:
            continue

        client.create_payload_index(
            collection_name=collection_name,
            field_name=field_name,
            field_schema=supported_index_types[index_type],
            wait=True,
        )

        print(
            f"Índice creado: {collection_name} / "
            f"{field_name} ({index_type})"
        )


# ============================================================
# INSERCIÓN DE PUNTOS POR LOTES
# ============================================================

def upsert_records_batch(
    client: QdrantClient,
    records: Sequence[dict[str, Any]],
    vectors: Sequence[Sequence[float]],
    batch_size: int = 128,
) -> dict[str, int]:
    """Inserta un lote de registros en sus colecciones.

    Parameters
    ----------
    records:
        Registros generados por iter_index_records().

        Cada registro contiene:
            point_id
            collections
            payload

    vectors:
        Embeddings generados por Embedder.embed_batch().

        Deben estar en el mismo orden que records.

    batch_size:
        Número máximo de puntos enviados por petición.

    Returns
    -------
    dict[str, int]:
        Número de puntos enviados a cada colección.

    Un mismo vector puede insertarse en varias colecciones
    sin recalcular el embedding.

    El texto original está únicamente en payload["text"].
    """

    if len(records) != len(vectors):
        raise ValueError(
            "El número de registros no coincide "
            "con el número de embeddings."
        )

    if (
        not isinstance(batch_size, int)
        or isinstance(batch_size, bool)
        or batch_size < 1
    ):
        raise ValueError(
            "batch_size debe ser un entero positivo."
        )

    # --------------------------------------------------------
    # AGRUPAR PUNTOS POR COLECCIÓN
    # --------------------------------------------------------

    points_by_collection: dict[
        str, list[models.PointStruct]
    ] = defaultdict(list)

    for record, vector in zip(records, vectors):

        point_id = record["point_id"]
        collections = record["collections"]
        payload = record["payload"]

        if not isinstance(collections, list) or not collections:
            raise ValueError(
                f"El punto {point_id} no tiene colecciones."
            )

        if not isinstance(payload, dict):
            raise ValueError(
                f"Payload inválido para el punto {point_id}."
            )

        if not isinstance(payload.get("text"), str):
            raise ValueError(
                f"El punto {point_id} no contiene texto."
            )

        # Convertir el vector a una lista numérica estándar.
        vector_values = [
            float(value)
            for value in vector
        ]

        if not vector_values or not all(
            math.isfinite(value)
            for value in vector_values
        ):
            raise ValueError(
                f"Embedding inválido para el punto {point_id}."
            )

        # Un punto contiene:
        # - ID determinista.
        # - Vector denso.
        # - Payload con metadatos y texto.
        point = models.PointStruct(
            id=point_id,
            vector=vector_values,
            payload=payload,
        )

        # Si el registro tiene varios destinos, reutilizamos
        # el mismo vector en las distintas colecciones.
        #
        # dict.fromkeys evita repetir una colección
        # dentro de un mismo registro.
        for collection_name in dict.fromkeys(collections):

            points_by_collection[
                collection_name
            ].append(point)

    # --------------------------------------------------------
    # INSERTAR EN QDRANT
    # --------------------------------------------------------

    counts: dict[str, int] = {}

    for collection_name, points in points_by_collection.items():

        total = len(points)

        for start in range(0, total, batch_size):

            batch = points[
                start:start + batch_size
            ]

            # Upsert inserta un punto nuevo o actualiza
            # uno existente con el mismo identificador.
            client.upsert(
                collection_name=collection_name,
                points=batch,
                wait=True,
            )

        counts[collection_name] = total

    return counts

