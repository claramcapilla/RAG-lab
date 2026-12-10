
"""Preparación de chunks y selección de colecciones para Qdrant.

Este módulo se encarga de:

- Leer los JSON generados por run_chunking.py.
- Validar los metadatos de documentos y chunks.
- Generar identificadores deterministas para cada chunk.
- Preparar los payloads que se almacenarán en Qdrant.
- Seleccionar las colecciones según la modalidad configurada:
    * global
    * specialty
    * subspecialty
- Recorrer progresivamente los documentos sin cargarlos todos en RAM.

La generación de embeddings corresponde a embedder.py.
La gestión de las colecciones y el upsert corresponden a qdrant_store.py.
"""

from __future__ import annotations

# ============================================================
# IMPORTS
# ============================================================

import hashlib
import json
import re
import uuid

from pathlib import Path
from typing import Any, Iterator

from chunking.metadata import normalize_name


# ============================================================
# CONSTANTES
# ============================================================

COLLECTION_MODES = {
    "global",
    "specialty",
    "subspecialty",
}

# Límite máximo de longitud utilizado para los nombres de colección.
MAX_COLLECTION_NAME_LENGTH = 255

# ============================================================
# METADATOS ESPECÍFICOS DE NORMAS
# ============================================================

NORM_METADATA_FIELDS = (
    "norm_id",
    "source_file",
    "source_doi",
    "source_url",
    "source_citation",
    "source_type",
    "source_date",
    "importance",
    "priority",
    "evidence_level",
    "recommendation_grade",
    "condition",
    "scenario",
    "norm_type",
    "subcondition",
    "tags",
    "complementary_citations",
)

# ============================================================
# FUNCIONES AUXILIARES
# ============================================================

def _require_string(value: Any, field_name: str) -> str:
    """Valida que un campo contenga una cadena no vacía."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"'{field_name}' debe ser una cadena no vacía."
        )

    return value.strip()


def _collection_component(value: str) -> str:
    """Normaliza un componente de un nombre de colección.

    Reutiliza normalize_name() del módulo de chunking para
    mantener la misma nomenclatura en todo el proyecto.

    Elimina caracteres que puedan resultar problemáticos
    en los identificadores de colecciones de Qdrant.
    """

    normalized = normalize_name(
        _require_string(value, "collection component")
    )

    normalized = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        normalized,
    )

    normalized = normalized.strip("_-").lower()

    if not normalized:
        raise ValueError(
            f"No se puede generar un nombre de colección válido: {value}"
        )

    return normalized


def _build_collection_name(*parts: str) -> str:
    """Construye un nombre de colección estable y válido.

    Si el nombre resultante es demasiado largo, lo acorta
    y añade un hash para reducir el riesgo de colisiones.
    """

    name = "_".join(
        _collection_component(part)
        for part in parts
    )

    if len(name) <= MAX_COLLECTION_NAME_LENGTH:
        return name

    suffix = hashlib.sha256(
        name.encode("utf-8")
    ).hexdigest()[:16]

    prefix_length = (
        MAX_COLLECTION_NAME_LENGTH - len(suffix) - 1
    )

    return (
        name[:prefix_length].rstrip("_-")
        + "_"
        + suffix
    )


# ============================================================
# VALIDACIÓN DE DOCUMENTOS
# ============================================================

def validate_document(
    document: dict[str, Any],
    source_file: Path,
) -> None:
    """Comprueba el esquema esperado de run_chunking.py.

    No modifica los datos originales. Falla explícitamente
    cuando falta información necesaria para indexar.
    """

    if not isinstance(document, dict):
        raise ValueError(
            f"El archivo debe contener un objeto JSON: {source_file}"
        )

    required_strings = (
        "doc_id",
        "document_name",
        "document_type",
        "specialty",
    )

    for field in required_strings:
        _require_string(
            document.get(field),
            f"{field} ({source_file})",
        )

    # Subspecialty siempre debe ser una lista, incluso cuando
    # el documento no tenga una subespecialidad asignada.
    subspecialty = document.get("subspecialty")

    if not isinstance(subspecialty, list):
        raise ValueError(
            f"'subspecialty' debe ser una lista: {source_file}"
        )

    for value in subspecialty:
        _require_string(
            value,
            f"subspecialty ({source_file})",
        )

    chunks = document.get("chunks")

    if not isinstance(chunks, list):
        raise ValueError(
            f"'chunks' debe ser una lista: {source_file}"
        )

    # Comprobar la consistencia con el contador guardado
    # durante el chunking, cuando esté disponible.
    declared_count = document.get("number_of_chunks")

    if declared_count is not None:

        if (
            not isinstance(declared_count, int)
            or isinstance(declared_count, bool)
            or declared_count != len(chunks)
        ):
            raise ValueError(
                f"El número de chunks no coincide en {source_file}. "
                f"Declarados: {declared_count}. "
                f"Encontrados: {len(chunks)}."
            )


# ============================================================
# SELECCIÓN DE COLECCIONES
# ============================================================


def get_collection_names(
    document: dict[str, Any],
    mode: str,
    prefix: str,
) -> list[str]:
    """Determina las colecciones donde se indexará un documento.

    Ejemplos:
        exp01_global
        exp01_specialty_oncohematologia
        exp01_subspecialty_oncohematologia_leucemia_mieloide_cronica
    """

    if mode not in COLLECTION_MODES:
        raise ValueError(
            f"Modo de colección no soportado: {mode}. "
            f"Valores válidos: {sorted(COLLECTION_MODES)}"
        )

    specialty = _require_string(
        document.get("specialty"),
        "specialty",
    )

    doc_id = _require_string(
        document.get("doc_id"),
        "doc_id",
    )

    subspecialty = document.get("subspecialty")

    if not isinstance(subspecialty, list):
        raise ValueError(
            f"'subspecialty' debe ser una lista en {doc_id}"
        )

    # Identificador del conjunto de colecciones.
    # Por ejemplo: exp01, exp02...
    base = (_collection_component(prefix),)

    # --------------------------------------------------------
    # GLOBAL
    # --------------------------------------------------------

    if mode == "global":
        return [
            _build_collection_name(
                *base,
                "global",
            )
        ]

    # --------------------------------------------------------
    # ESPECIALIDAD
    # --------------------------------------------------------

    if mode == "specialty":
        return [
            _build_collection_name(
                *base,
                "specialty",
                specialty,
            )
        ]

    # --------------------------------------------------------
    # SUBESPECIALIDAD
    # --------------------------------------------------------

    if not subspecialty:
        raise ValueError(
            f"El documento {doc_id} no tiene subespecialidades "
            "asignadas y no puede indexarse en modo subspecialty."
        )

    normalized_subspecialties = {
        _collection_component(value)
        for value in subspecialty
    }

    collections = [
        _build_collection_name(
            *base,
            "subspecialty",
            specialty,
            sub,
        )
        for sub in sorted(normalized_subspecialties)
    ]

    if len(collections) != len(set(collections)):
        raise ValueError(
            f"Colisión en los nombres de colección de {doc_id}"
        )

    return collections

# ============================================================
# VALIDACIÓN DE CHUNKS
# ============================================================

def validate_chunk(
    chunk: dict[str, Any],
    chunk_index: int,
    source_file: Path,
) -> None:
    """Comprueba que un chunk tenga los campos necesarios."""

    if not isinstance(chunk, dict):
        raise ValueError(
            f"Chunk {chunk_index} inválido en {source_file}: "
            "se esperaba un objeto JSON."
        )

    _require_string(
        chunk.get("text"),
        f"chunks[{chunk_index}].text",
    )

    _require_string(
        chunk.get("group_name"),
        f"chunks[{chunk_index}].group_name",
    )

    # Se conservan las rutas originales de los campos JSON.
    fields = chunk.get("fields")

    if not isinstance(fields, list):
        raise ValueError(
            f"'fields' debe ser una lista en el chunk "
            f"{chunk_index} de {source_file}"
        )

    for field in fields:
        _require_string(
            field,
            f"chunks[{chunk_index}].fields",
        )

    token_count = chunk.get("token_count")

    if (
        not isinstance(token_count, int)
        or isinstance(token_count, bool)
        or token_count < 0
    ):
        raise ValueError(
            f"'token_count' inválido en el chunk "
            f"{chunk_index} de {source_file}"
        )


# ============================================================
# GENERACIÓN DE IDENTIFICADORES
# ============================================================


def generate_chunk_ids(
    doc_id: str,
    chunk_index: int,
    norm_id: str | None = None,
) -> tuple[str, str]:
    """Genera identificadores deterministas de chunks.

    Para normas utiliza su ID original.
    Para el resto mantiene el índice del chunk.
    """

    if norm_id is not None:

        norm_id = _require_string(
            norm_id,
            "norm_id",
        )

        chunk_id = (
            f"{doc_id}_norm_{_collection_component(norm_id)}"
        )

    else:

        chunk_id = (
            f"{doc_id}_chunk_{chunk_index:06d}"
        )

    point_id = str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            chunk_id,
        )
    )

    return chunk_id, point_id

# ============================================================
# LECTURA Y NORMALIZACIÓN DE DOCUMENTOS
# ============================================================

def iter_index_records(
    chunks_dir: Path,
    mode: str,
    prefix: str,
) -> Iterator[dict[str, Any]]:
    """Lee los resultados del chunking y genera registros indexables.

    Cada registro incluye:

        point_id:
            UUID determinista utilizado como ID en Qdrant.

        chunk_id:
            Identificador legible del chunk.

        text:
            Texto que debe enviarse al modelo de embeddings.

        collections:
            Lista de colecciones de destino.

        payload:
            Metadatos y texto que se almacenarán en Qdrant.

    Se utiliza un generador para no cargar todos los
    documentos y chunks en memoria simultáneamente.
    """

    chunks_dir = Path(chunks_dir)

    # --------------------------------------------------------
    # COMPROBAR DIRECTORIO
    # --------------------------------------------------------

    if not chunks_dir.is_dir():
        raise FileNotFoundError(
            f"No existe el directorio de chunks: {chunks_dir}"
        )

    # Buscar recursivamente los resultados del chunking,
    # independientemente de la especialidad o subespecialidad.
    #
    # Solo se leen JSON ubicados en carpetas chunk_results.
    # Se excluyen automáticamente metrics, document_ids.json
    # y otros archivos auxiliares.

    chunk_files = sorted(
        path
        for path in chunks_dir.rglob("*.json")
        if path.parent.name == "chunk_results"
    )

    if not chunk_files:
        raise FileNotFoundError(
            f"No se encontraron archivos de chunks en {chunks_dir}"
        )

    if not chunk_files:
        raise FileNotFoundError(
            f"No se encontraron archivos JSON en: {chunks_dir}"
        )

    # Permite detectar documentos con el mismo identificador.
    seen_doc_ids: set[str] = set()

    # --------------------------------------------------------
    # RECORRER DOCUMENTOS
    # --------------------------------------------------------

    for file_path in chunk_files:

        with file_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            document = json.load(file)

        # Validar que el documento contiene los metadatos
        # y la lista de chunks esperados.
        validate_document(
            document=document,
            source_file=file_path,
        )

        doc_id = document["doc_id"]

        # Evitar que un mismo documento aparezca dos veces
        # con el mismo doc_id en la entrada.
        if doc_id in seen_doc_ids:
            raise ValueError(
                f"Documento duplicado en los resultados: {doc_id}. "
                f"Archivo: {file_path}"
            )

        seen_doc_ids.add(doc_id)

        # ----------------------------------------------------
        # DETERMINAR COLECCIONES DE DESTINO
        # ----------------------------------------------------

        collections = get_collection_names(
            document=document,
            mode=mode,
            prefix=prefix,
        )

        # Recuperar los metadatos comunes a todos los chunks.
        document_metadata = {
            "doc_id": doc_id,
            "document_name": document["document_name"],
            "document_type": document["document_type"],
            "specialty": document["specialty"],
            "subspecialty": list(
                dict.fromkeys(document["subspecialty"])
            ),
        }

        # ----------------------------------------------------
        # PREPARAR CADA CHUNK
        # ----------------------------------------------------

        for chunk_index, chunk in enumerate(
            document["chunks"]
        ):

            validate_chunk(
                chunk=chunk,
                chunk_index=chunk_index,
                source_file=file_path,
            )

            # Crear identificadores
            norm_id = None

            if document["document_type"] == "normas":
                norm_id = _require_string(
                    chunk.get("norm_id"),
                    f"norm_id ({file_path})",
                )

            chunk_id, point_id = generate_chunk_ids(
                doc_id=doc_id,
                chunk_index=chunk_index,
                norm_id=norm_id,
            )

            # Construir el payload que se almacenará
            # junto al embedding en Qdrant.
            payload = {
                **document_metadata,

                "chunk_id": chunk_id,
                "chunk_index": chunk_index,

                "text": chunk["text"],
                "group_name": chunk["group_name"],
                "fields": list(chunk["fields"]),
                "token_count": chunk["token_count"],
            }
            # Incorporar metadatos adicionales de normas.json
            if document["document_type"] == "normas":
                payload.update({
                    field: chunk[field]
                    for field in NORM_METADATA_FIELDS
                    if field in chunk
                })

            # No se genera ningún embedding aquí.
            # El texto se enviará después a embedder.py.
            #
            # La lista collections indica a qdrant_store.py
            # dónde debe almacenar el mismo vector.
            yield {
                "point_id": point_id,
                "collections": collections,
                "payload": payload,
            }

