"""Convierte los archivos normas.json en chunks compatibles con RAG-lab.

Entrada:
    data/input/<especialidad>/<subespecialidad>/normas.json

Salida:
    output/chunking/exp01/<especialidad>/<subespecialidad>/
        chunk_results/<doc_id>.json

Cada elemento de normas.json se convierte en un chunk independiente.
"""

import argparse
import json
import re
import unicodedata

from pathlib import Path
from transformers import AutoTokenizer


# ============================================================
# CONFIGURACIÓN
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_INPUT = PROJECT_ROOT / "data/input"
DEFAULT_OUTPUT = PROJECT_ROOT / "output/chunking/exp01"

DEFAULT_TOKENIZER = "Qwen/Qwen3-Embedding-4B"
DEFAULT_MAX_TOKENS = 32768


# ============================================================
# FUNCIONES AUXILIARES
# ============================================================

def normalize_name(value):
    """Normaliza nombres para IDs y metadatos."""

    value = unicodedata.normalize("NFKD", str(value))
    value = "".join(
        char for char in value
        if not unicodedata.combining(char)
    )

    value = value.lower().strip()
    value = re.sub(r"[^a-z0-9]+", "_", value)

    return value.strip("_")


def resolve_path(path):
    """Resuelve rutas relativas a la raíz del proyecto."""

    path = Path(path).expanduser()

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    return path.resolve()


def count_tokens(text, tokenizer):
    """Calcula el número de tokens con el tokenizer elegido."""

    return len(
        tokenizer.encode(
            text,
            add_special_tokens=False,
        )
    )


def clean_text(value):
    """Devuelve texto limpio o None."""

    if not isinstance(value, str):
        return None

    value = value.strip()
    return value if value else None


# ============================================================
# CONSTRUCCIÓN DEL TEXTO
# ============================================================

TEXT_FIELDS = [
    ("condición", "Condición"),
    ("escenario", "Escenario"),
    ("tipo", "Tipo"),
    ("subcondición", "Subcondición"),
    ("contenido", "Norma"),
    ("actualización", "Información complementaria"),
]


def build_norm_text(norm):
    """Construye el texto semántico de una norma."""

    sections = []
    used_fields = []

    for field, label in TEXT_FIELDS:

        value = clean_text(norm.get(field))

        if value is None:
            continue

        sections.append(f"{label}: {value}")
        used_fields.append(field)

    if not clean_text(norm.get("contenido")):
        raise ValueError(
            "La norma no contiene un campo 'contenido' válido."
        )

    text = "\n\n".join(sections)

    return text, used_fields


# ============================================================
# METADATOS
# ============================================================

def extract_norm_metadata(norm):
    """Conserva la información de procedencia de la norma."""

    return {
        "norm_id": norm.get("id"),
        "source_file": "normas.json",
        "source_doi": norm.get("doi"),
        "source_url": norm.get("enlace"),
        "source_citation": norm.get("cita_ama"),
        "source_type": norm.get("fuente_tipo"),
        "source_date": norm.get("fecha_fuente"),
        "importance": norm.get("importancia"),
        "priority": norm.get("nivel_prioridad"),
        "evidence_level": norm.get("nivel_evidencia"),
        "recommendation_grade": norm.get(
            "grado_recomendacion"
        ),
        "condition": norm.get("condición"),
        "scenario": norm.get("escenario"),
        "norm_type": norm.get("tipo"),
        "subcondition": norm.get("subcondición"),
        "tags": norm.get("tags") or [],
        "complementary_citations": norm.get(
            "citas_complementarias"
        ) or [],
    }


# ============================================================
# CHUNKING DE UNA NORMA
# ============================================================

def chunk_norm(
    norm,
    index,
    doc_id,
    tokenizer,
    max_tokens,
):
    """Convierte una norma en un único chunk."""

    if not isinstance(norm, dict):
        raise ValueError(
            f"La norma en posición {index} no es un diccionario."
        )

    norm_id = clean_text(norm.get("id"))

    if norm_id is None:
        raise ValueError(
            f"La norma en posición {index} no tiene un ID válido."
        )

    text, fields = build_norm_text(norm)

    token_count = count_tokens(
        text=text,
        tokenizer=tokenizer,
    )

    if token_count > max_tokens:
        raise ValueError(
            f"La norma {norm_id} contiene {token_count} tokens, "
            f"superando el máximo de {max_tokens}. "
            "Es necesario revisarla antes de indexarla."
        )

    metadata = extract_norm_metadata(norm)

    chunk = {
        "chunk_id": f"{doc_id}_{normalize_name(norm_id)}",
        "chunk_index": index,
        "text": text,
        "group_name": normalize_name(
            norm.get("tipo") or "normas"
        ),
        "fields": fields,
        "token_count": token_count,
        **metadata,
    }

    return chunk


# ============================================================
# PROCESAR ARCHIVO normas.json
# ============================================================

def process_norms_file(
    input_file,
    input_root,
    output_root,
    tokenizer,
    max_tokens,
    overwrite=False,
    dry_run=False,
):
    """Procesa un archivo de normas de una subespecialidad."""

    relative_path = input_file.relative_to(input_root)

    if len(relative_path.parts) != 3:
        raise ValueError(
            f"Se esperaba especialidad/subespecialidad/normas.json: "
            f"{relative_path}"
        )

    specialty_name = relative_path.parts[0]
    subspecialty_name = relative_path.parts[1]

    specialty = normalize_name(specialty_name)
    subspecialty = normalize_name(subspecialty_name)

    doc_id = (
        f"{specialty}_{subspecialty}_normas"
    )

    output_file = (
        output_root
        / relative_path.parent
        / "chunk_results"
        / f"{doc_id}.json"
    )

    if output_file.exists() and not overwrite:
        raise FileExistsError(
            f"Ya existe el resultado: {output_file}\n"
            "Utiliza --overwrite si quieres reemplazarlo."
        )

    with input_file.open(
        "r",
        encoding="utf-8-sig",
    ) as file:
        norms = json.load(file)

    if not isinstance(norms, list):
        raise ValueError(
            f"{relative_path}: se esperaba una lista JSON."
        )

    chunks = []
    seen_ids = set()

    for index, norm in enumerate(norms, start=1):

        if not isinstance(norm, dict):
            raise ValueError(
                f"{relative_path}: elemento {index} inválido."
            )

        norm_id = clean_text(norm.get("id"))

        if not norm_id:
            raise ValueError(
                f"{relative_path}: norma {index} sin ID."
            )

        normalized_id = normalize_name(norm_id)

        if normalized_id in seen_ids:
            raise ValueError(
                f"{relative_path}: ID duplicado: {norm_id}"
            )

        seen_ids.add(normalized_id)

        try:
            chunk = chunk_norm(
                norm=norm,
                index=index,
                doc_id=doc_id,
                tokenizer=tokenizer,
                max_tokens=max_tokens,
            )

        except ValueError as exc:
            raise ValueError(
                f"Error en {relative_path}, norma {norm_id}: {exc}"
            ) from exc

        chunks.append(chunk)

    total_tokens = sum(
        chunk["token_count"]
        for chunk in chunks
    )

    document = {
        "doc_id": doc_id,
        "document_name": "normas.json",
        "document_type": "normas",
        "specialty": specialty,
        "subspecialty": [subspecialty],
        "source_file": "normas.json",
        "source_relative_path": str(relative_path),
        "original_token_count": total_tokens,
        "number_of_chunks": len(chunks),
        "chunks": chunks,
    }

    if not dry_run:
        output_file.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        mode = "w" if overwrite else "x"

        with output_file.open(
            mode,
            encoding="utf-8",
        ) as file:
            json.dump(
                document,
                file,
                ensure_ascii=False,
                indent=2,
            )

    return {
        "input_file": str(relative_path),
        "output_file": str(
            output_file.relative_to(output_root)
        ),
        "number_of_chunks": len(chunks),
        "total_tokens": total_tokens,
    }


# ============================================================
# ARGUMENTOS
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="Chunking de normas.json para RAG-lab."
    )

    parser.add_argument(
        "--input-dir",
        default=str(DEFAULT_INPUT),
        help="Directorio con especialidades y subespecialidades.",
    )

    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT),
        help="Directorio de salida del chunking.",
    )

    parser.add_argument(
        "--tokenizer",
        default=DEFAULT_TOKENIZER,
        help="Modelo/tokenizer para calcular tokens.",
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Permite reemplazar archivos de normas ya generados.",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Valida y procesa sin escribir archivos.",
    )

    return parser.parse_args()


# ============================================================
# MAIN
# ============================================================

def main():

    args = parse_args()

    input_root = resolve_path(args.input_dir)
    output_root = resolve_path(args.output_dir)

    if not input_root.is_dir():
        raise FileNotFoundError(
            f"No existe el directorio: {input_root}"
        )

    if args.max_tokens < 1:
        raise ValueError(
            "max_tokens debe ser positivo."
        )

    # Buscar normas.json en todas las subespecialidades.
    norm_files = sorted(
        path
        for path in input_root.glob("*/*/normas.json")
        if path.is_file()
    )

    if not norm_files:
        raise FileNotFoundError(
            f"No se encontraron archivos normas.json en {input_root}"
        )

    print("\n" + "=" * 65)
    print("CHUNKING DE NORMAS")
    print("=" * 65)
    print(f"Directorio: {input_root}")
    print(f"Salida: {output_root}")
    print(f"Archivos encontrados: {len(norm_files)}")
    print(f"Tokenizer: {args.tokenizer}")
    print(f"Máximo tokens por norma: {args.max_tokens}")
    print(f"Dry-run: {args.dry_run}")

    print("\nCargando tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer
    )

    results = []

    for number, input_file in enumerate(norm_files, start=1):

        result = process_norms_file(
            input_file=input_file,
            input_root=input_root,
            output_root=output_root,
            tokenizer=tokenizer,
            max_tokens=args.max_tokens,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
        )

        results.append(result)

        print(
            f"[{number}/{len(norm_files)}] "
            f"{result['input_file']} "
            f"→ {result['number_of_chunks']} chunks"
        )

    total_chunks = sum(
        result["number_of_chunks"]
        for result in results
    )

    total_tokens = sum(
        result["total_tokens"]
        for result in results
    )

    print("\n" + "=" * 65)
    print("CHUNKING DE NORMAS FINALIZADO")
    print("=" * 65)
    print(f"Archivos procesados: {len(results)}")
    print(f"Chunks generados: {total_chunks}")
    print(f"Tokens totales: {total_tokens}")
    print("=" * 65)


if __name__ == "__main__":
    main()
