"""Gestión de identificadores persistentes para documentos clínicos.

Los identificadores se asignan a partir de la especialidad y la ruta
relativa del documento, sin extensión.

Ejemplos:
    urologia/guia.json           -> urologia/guia
    urologia/litiasis/guia.json  -> urologia/litiasis/guia

El registro permite conservar el mismo doc_id entre ejecuciones.

IMPORTANTE:
Mover o renombrar un documento puede generar una nueva clave y,
por tanto, un nuevo identificador.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import unicodedata
from pathlib import Path


STOPWORDS = {
    "a", "an", "and", "by", "for", "from", "in", "of", "on",
    "the", "to", "with",
    "de", "del", "el", "en", "la", "las", "los", "para",
    "por", "y", "con", "un", "una",
}

# ============================================================
# NORMALIZACIÓN
# ============================================================

def normalize_name(value: str) -> str:
    """Normaliza nombres para utilizarlos en claves e identificadores."""

    value = unicodedata.normalize("NFKD", value)
    value = "".join(
        char for char in value
        if not unicodedata.combining(char)
    )

    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")

def normalize_subspecialties(value: str | list[str] | None) -> list[str]:
    """Normaliza las subespecialidades a una lista de etiquetas únicas.

    Acepta:
        "litiasis"
        ["litiasis"]
        ["litiasis", "oncologia"]
        None

    Devuelve siempre list[str].
    """

    if value is None:
        return []

    if isinstance(value, str):
        value = [value]

    if not isinstance(value, list):
        raise ValueError(
            "subspecialties debe ser una cadena o una lista de cadenas"
        )

    result = []

    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(
                "Cada subespecialidad debe ser una cadena no vacía"
            )

        normalized = normalize_name(item)

        if normalized and normalized not in result:
            result.append(normalized)

    return result

# ============================================================
# IDENTIFICADORES PERSISTENTES
# ============================================================

def document_key(specialty: str, filename: str | Path) -> str:
    """Genera la clave única de un documento según su ruta relativa."""

    path = Path(filename)

    if path.is_absolute() or ".." in path.parts:
        raise ValueError(
            "filename debe ser una ruta relativa dentro de la especialidad"
        )

    parts = [
        normalize_name(specialty),
        *(normalize_name(part) for part in path.parts[:-1]),
        normalize_name(path.stem),
    ]

    if any(not part for part in parts):
        raise ValueError(
            "specialty o filename no contienen un nombre válido"
        )

    return "/".join(parts)


def document_prefix(specialty: str, filename: str | Path) -> str:
    """Genera el prefijo legible utilizado para construir el doc_id."""

    words = normalize_name(Path(filename).stem).split("_")
    words = [word for word in words if word and word not in STOPWORDS]

    short_title = "_".join(words[:4]) or "document"

    return f"{normalize_name(specialty)}_{short_title}"


def assign_document_ids(
    documents: list[tuple[str, str]],
    registry_path: Path,
) -> dict[str, str]:
    """Recupera o asigna IDs persistentes a los documentos.

    - Reutiliza los IDs existentes.
    - Evita colisiones mediante sufijos numéricos.
    - Asigna nuevos IDs en orden determinista.
    - Guarda el registro mediante sustitución atómica.
    """

    registry_path = Path(registry_path)
    registry_path.parent.mkdir(parents=True, exist_ok=True)

    # Cargar registro existente.
    registry = (
        json.loads(registry_path.read_text(encoding="utf-8"))
        if registry_path.exists()
        else {}
    )

    # Validar estructura e identificadores.
    if not isinstance(registry, dict) or any(
        not isinstance(key, str) or not isinstance(value, str)
        for key, value in registry.items()
    ):
        raise ValueError(
            "El registro debe ser un objeto string -> string"
        )

    if len(set(registry.values())) != len(registry):
        raise ValueError(
            "El registro contiene doc_id duplicados"
        )

    # Construir las claves de los documentos.
    requested = {
        document_key(specialty, filename): (specialty, filename)
        for specialty, filename in documents
    }

    if len(requested) != len(documents):
        raise ValueError(
            "Dos documentos tienen la misma clave normalizada"
        )

    used_ids = set(registry.values())
    modified = False

    # Asignar IDs únicamente a documentos nuevos.
    for key in sorted(requested):

        if key in registry:
            continue

        specialty, filename = requested[key]
        prefix = document_prefix(specialty, filename)

        number = 1
        while f"{prefix}_{number:03d}" in used_ids:
            number += 1

        doc_id = f"{prefix}_{number:03d}"

        registry[key] = doc_id
        used_ids.add(doc_id)
        modified = True

    # Guardar solamente si hay cambios o no existe el registro.
    if modified or not registry_path.exists():

        # Archivo temporal único en el mismo directorio.
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=registry_path.parent,
            prefix=f".{registry_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:

            json.dump(
                registry,
                tmp,
                ensure_ascii=False,
                indent=2,
            )

            temporary_path = Path(tmp.name)

        try:
            os.replace(temporary_path, registry_path)
        finally:
            temporary_path.unlink(missing_ok=True)

    return {
        key: registry[key]
        for key in requested
    }

# ============================================================
# METADATOS DOCUMENTALES
# ============================================================

def extract_document_name(data: dict, document_type: str) -> str:
    """Extrae el nombre completo según el tipo documental."""

    if document_type == "guideline":
        metadata = data.get("metadata")
        name = metadata.get("title") if isinstance(metadata, dict) else None

    elif document_type == "paper":
        name = data.get("title")

    elif document_type == "ficha_tecnica":
        name = data.get("medicine_name")

    else:
        raise ValueError(
            f"Tipo documental no soportado: {document_type}"
        )

    if not isinstance(name, str) or not name.strip():
        raise ValueError(
            f"No se encontró un nombre válido para {document_type}"
        )

    return name.strip()


def extract_taxonomy(
    data: dict,
    relative_path: Path,
    default_specialty: str | None = None,
) -> tuple[str, list[str]]:
    """Extrae la especialidad y subespecialidades del documento.

    Prioridad para specialty:
        1. Campo specialty del JSON.
        2. Carpeta de especialidad.
        3. Especialidad por defecto.

    Para subspecialty:
        - Acepta una cadena o una lista en el JSON.
        - Detecta la subespecialidad de la carpeta.
        - Devuelve siempre una lista de etiquetas únicas.
        - Comprueba las contradicciones entre JSON y carpetas.
    """

    path_parts = relative_path.parts

    # ========================================================
    # ESPECIALIDAD
    # ========================================================

    dir_specialty = (
        normalize_name(path_parts[0])
        if len(path_parts) >= 2
        else None
    )

    declared_specialty = data.get("specialty")

    if declared_specialty is not None:
        if (
            not isinstance(declared_specialty, str)
            or not declared_specialty.strip()
        ):
            raise ValueError(
                f"Especialidad inválida en {relative_path}"
            )

        declared_specialty = normalize_name(declared_specialty)

        if not declared_specialty:
            raise ValueError(
                f"Especialidad vacía tras normalizar: {relative_path}"
            )

    # Comprobar coherencia entre JSON y carpetas.
    if (
        dir_specialty
        and declared_specialty
        and dir_specialty != declared_specialty
    ):
        raise ValueError(
            f"Especialidad contradictoria en {relative_path}: "
            f"carpeta={dir_specialty}, JSON={declared_specialty}"
        )

    default = None

    if default_specialty is not None:
        if (
            not isinstance(default_specialty, str)
            or not default_specialty.strip()
        ):
            raise ValueError("default_specialty debe ser una cadena válida")

        default = normalize_name(default_specialty)

    specialty = declared_specialty or dir_specialty or default

    if not specialty:
        raise ValueError(
            f"No se pudo determinar la especialidad: {relative_path}"
        )

    # ========================================================
    # SUBESPECIALIDADES
    # ========================================================

    subspecialty = normalize_subspecialties(
        data.get("subspecialty")
    )

    dir_subspecialty = (
        normalize_name(path_parts[1])
        if len(path_parts) >= 3
        else None
    )

    if dir_subspecialty:

        # Si el JSON declara subespecialidades,
        # la de la carpeta debe estar incluida.
        if (
            subspecialty
            and dir_subspecialty not in subspecialty
        ):
            raise ValueError(
                f"Subespecialidad contradictoria en {relative_path}: "
                f"carpeta={dir_subspecialty}, "
                f"JSON={subspecialty}"
            )

        # Si no estaba declarada, añadir la de la carpeta.
        if dir_subspecialty not in subspecialty:
            subspecialty.insert(0, dir_subspecialty)

    return specialty, subspecialty
