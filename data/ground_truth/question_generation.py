"""
Genera hasta dos preguntas clínicas válidas por documento
JSON de Oncohematología.

Entrada:
    data/input/Oncohematología/<subspecialty>/*.json
    (excluye normas.json).

Salida:
    data/ground_truth/generated_questions.jsonl

Campos:
    - question_id
    - question
    - gold_answer
    - specialty
    - subspecialty

Funcionalidades:
    - Selección aleatoria reproducible de secciones completas.
    - Máximo de 30.000 caracteres de contenido por documento.
    - Validación individual de preguntas y respuestas.
    - Detección global de duplicados exactos y semánticos.
    - Reutilización de embeddings previamente calculados.

Uso:
    python data/ground_truth/question_generation.py --dry-run
    python data/ground_truth/question_generation.py
    python data/ground_truth/question_generation.py --model gpt-4o-mini
"""

from __future__ import annotations

import argparse
import json
import os
import re
import hashlib
import random
import sys
import numpy as np
from pathlib import Path
from typing import Any
from urllib import request
from urllib.error import HTTPError

from tqdm import tqdm

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*_args, **_kwargs):
        return False

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"

sys.path.insert(0, str(SRC_DIR))

from chunking.metadata import normalize_name

DEFAULT_INPUT_DIR = REPO_ROOT / "data" / "input" / "Oncohematología"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "ground_truth" / "generated_questions.jsonl"

QUESTIONS_PER_DOCUMENT = 2
MAX_PROMPT_CHARACTERS = 30_000
SEMANTIC_DUPLICATE_THRESHOLD = 0.88

load_dotenv(REPO_ROOT / ".env")
DEFAULT_API_BASE = os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
DEFAULT_MODEL = os.environ.get("OPENAI_MODEL") or os.environ.get("QUESTIONS_MODEL") or "gpt-5.6-luna"
DEFAULT_API_KEY = os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_KEY") or ""


def normalize_text(value: Any) -> str:
    """Normaliza texto eliminando espaciados repetidos y cadenas vacías."""
    if value is None:
        return ""
    text = str(value).strip()
    return " ".join(text.split())


def read_json_document(path: Path) -> dict[str, Any]:
    """Carga un documento JSON y valida que sea un diccionario."""
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"El archivo {path} no contiene un JSON dict: {type(payload).__name__}")
    return payload


def build_document_sections(
    document: dict[str, Any],
) -> list[str]:
    """Extrae secciones completas y no vacías del documento."""

    def extract_text(value: Any) -> str:
        if value is None:
            return ""

        if isinstance(value, str):
            return value.strip()

        if isinstance(value, list):
            return "\n".join(
                text
                for item in value
                if (text := extract_text(item))
            )

        if isinstance(value, dict):
            return "\n".join(
                f"{key}: {text}"
                for key, item in value.items()
                if (text := extract_text(item))
            )

        if isinstance(value, (int, float)):
            return str(value)

        return ""

    priority_fields = [
        # Identificación del medicamento
        "medicine_name",
        "active_ingredient",
        "strength",
        "pharmaceutical_form",
        "route_of_administration",
        "composition",

        # Información clínica
        "clinical_indications",
        "clinical_posology",
        "clinical_contraindications",
        "clinical_warnings",
        "clinical_interactions",
        "clinical_pregnancy",
        "clinical_adverse",
        "clinical_overdose",

        # Farmacología
        "pharmacology",
        "pharmaceutical",

        # Información regulatoria
        "marketing_authorisation_holder",
        "marketing_authorisation_number",

        # Artículos y guías clínicas
        "clinical_background",
        "objectives",
        "clinical_question",
        "population",
        "interventions",
        "comparators",
        "outcomes",
        "main_findings",
        "secondary_results",
        "safety_results",
        "clinical_implications",
        "practice_implications",
        "main_conclusion",
        "narrative_summary",
        "document_sections",
        "content",
    ]

    excluded_fields = {
        "_id",
        "id",
        "metadata",
        "source",
        "filename",
        "path",
        "relative_path",
        "title",
        "document_type",
        "type",
        "specialty",
        "subspecialty",
    }

    sections = []

    def add_section(title: str, value: Any) -> None:
        text = extract_text(value).strip()

        if text:
            sections.append(f"{title}:\n{text}")

    def process_field(field: str, value: Any) -> None:

        # Separar las secciones internas de documentos
        # que contienen una estructura jerárquica.
        if field in {"document_sections", "content"}:

            if isinstance(value, dict):
                for key, item in value.items():
                    add_section(f"{field} / {key}", item)

            elif isinstance(value, list):
                for i, item in enumerate(value, start=1):
                    add_section(f"{field} / {i}", item)

            else:
                add_section(field, value)

        else:
            add_section(field, value)

    # Procesar primero los campos prioritarios.
    for field in priority_fields:
        if field in document:
            process_field(field, document[field])

    # Incorporar otros campos potencialmente relevantes.
    for field, value in document.items():
        if field not in priority_fields and field not in excluded_fields:
            process_field(field, value)

    return sections


def select_random_window(
    sections: list[str],
    max_characters: int = MAX_PROMPT_CHARACTERS,
    seed: int = 42,
) -> str:
    """
    Selecciona una ventana reproducible de secciones completas
    que se aproxime al máximo de caracteres sin superarlo.
    """

    # Eliminar posibles secciones vacías.
    sections = [
        section.strip()
        for section in sections
        if section and section.strip()
    ]

    if not sections:
        return ""

    full_text = "\n\n".join(sections)

    # Si el documento completo cabe, utilizarlo.
    if len(full_text) <= max_characters:
        return full_text

    # Semilla reproducible y específica del documento.
    digest = hashlib.sha256(
        f"{seed}".encode("utf-8")
    ).digest()

    rng = random.Random(
        int.from_bytes(digest[:8], "big")
    )

    windows = []

    for start in range(len(sections)):

        current_length = 0
        last_valid_end = None

        for end in range(start, len(sections)):

            section_length = len(sections[end])
            separator_length = 2 if end > start else 0

            new_length = (
                current_length
                + section_length
                + separator_length
            )

            if new_length > max_characters:
                break

            current_length = new_length
            last_valid_end = end + 1

        # Guardar la ventana más larga para cada posición inicial.
        if last_valid_end is not None:
            windows.append(
                (start, last_valid_end, current_length)
            )

    if not windows:
        return ""

    best_length = max(
        length for _, _, length in windows
    )

    # Aceptar ventanas cercanas a la longitud óptima.
    eligible_windows = [
        window
        for window in windows
        if window[2] >= best_length * 0.95
    ]

    start, end, _ = rng.choice(eligible_windows)

    selected_sections = sections[start:end]

    selected_text = "\n\n".join(selected_sections)

    print(
        f"Ventana seleccionada: "
        f"secciones {start + 1}–{end} "
        f"de {len(sections)} | "
        f"{len(selected_text):,} caracteres "
        f"de {len(full_text):,}"
    )

    return selected_text


def build_prompt(
    document: dict[str, Any],
    specialty: str,
    doc_type: str,
    max_questions: int,
    sections: list[str],
) -> str:
    """Configura el prompt para generar preguntas clínicas y respuestas de referencia."""
    title = normalize_text(
        document.get("title")
        or document.get("metadata", {}).get("title")
        or "Documento médico"
    )
    clean_text = select_random_window(
        sections
    )

    if not clean_text.strip():
        raise ValueError(
            "No se pudo seleccionar ninguna sección "
            "completa dentro del límite de caracteres"
        )

    print("\n--- CONTENIDO EXTRAÍDO ---")
    print("Título:", title)
    print("Secciones disponibles:", len(sections))
    print(
        "Caracteres totales:",
        len("\n\n".join(sections)),
    )
    print("Caracteres seleccionados:", len(clean_text))
    print("Primeros 500 caracteres seleccionados:")
    print(repr(clean_text[:500]))
    print("--------------------------\n")

    return f"""Eres un experto en medicina y en evaluación de sistemas RAG (retrieval-augmented generation).

Tu objetivo es generar preguntas clínicas realistas, similares a las que formularía un profesional sanitario al consultar un chatbot especializado en medicina.

Utiliza el documento suministrado exclusivamente como fuente de información para identificar preguntas relevantes y elaborar sus respuestas de referencia.

Genera exactamente {max_questions} preguntas clínicas.

INSTRUCCIONES PARA UN TEST DE RAG:

1. FORMULACIÓN DE LAS PREGUNTAS
- Formula preguntas autónomas, naturales y clínicamente relevantes, como las que podría realizar un médico durante su práctica asistencial o al consultar información científica.
- Las preguntas deben poder entenderse sin conocer el documento del que proceden.
- Las preguntas deben abordar directamente cuestiones clínicas o científicas, no el contenido de un documento como tal.
- No utilices expresiones como "según el documento", "qué se menciona", "qué describe el texto", "qué indica el artículo" o "qué recomienda esta guía".
- Incluye el contexto clínico necesario para que cada pregunta sea suficientemente específica y no resulte ambigua.

2. SELECCIÓN DEL CONTENIDO
- Todas las preguntas deben poder responderse utilizando exclusivamente información explícita del documento suministrado.
- Prioriza información clínica concreta y verificable: recomendaciones, indicaciones, contraindicaciones, criterios diagnósticos, manejo, seguimiento, riesgos, criterios de exclusión o evidencia relevante, resultados, procedimientos, riesgos, características de enfermedades y evidencia científica.
- Evita preguntas demasiado generales, triviales, redundantes o con múltiples interpretaciones.
- No generes varias preguntas que puedan responderse esencialmente con la misma información.
- Si el documento contiene información muy específica, formula preguntas igualmente específicas, sin ampliar su alcance mediante conocimiento externo.
- Procura que las preguntas evalúen aspectos diferentes del contenido.

3. RESPUESTAS DE REFERENCIA
- Cada respuesta debe responder directamente a su pregunta.
- Utiliza únicamente la evidencia presente en el documento.
- Incluye la información necesaria para que la respuesta sea precisa y verificable, sin añadir conocimiento externo.

4. VALIDACIÓN FINAL
Antes de devolver las preguntas, comprueba que:
- Cada pregunta podría formularse a un chatbot clínico sin mencionar ni conocer el documento original.
- Ninguna pregunta hace referencia al documento, artículo, estudio, texto o guía como objeto de consulta.
- La respuesta está respaldada por información explícita del documento.
- La pregunta es suficientemente específica para tener una respuesta de referencia clara.

FORMATO DE SALIDA:
- Devuelve exclusivamente un JSON válido con una lista de objetos.
- Cada objeto debe tener exactamente estos campos:
  {{
    "question": "pregunta clínica autónoma, clara y específica",
    "gold_answer": "respuesta de referencia basada exclusivamente en la evidencia suministrada"
  }}
- No incluyas markdown ni bloques de código.
- Genera exactamente {max_questions} preguntas por documento siempre que exista información suficiente.

Especialidad: {specialty}
Tipo de documento: {doc_type}
Título: {title}

Texto del documento:
{clean_text}
"""

def extract_json_payload(content: str) -> list[dict[str, Any]]:
    """Extrae una lista de preguntas desde contenido JSON o markdown con bloques JSON."""
    stripped = content.strip()
    if not stripped:
        return []
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.DOTALL)
    if match:
        stripped = match.group(1)
    payload = json.loads(stripped)
    if isinstance(payload, dict):
        if isinstance(payload.get("questions"), list):
            return payload["questions"]
        if isinstance(payload.get("data"), list):
            return payload["data"]
        if isinstance(payload.get("items"), list):
            return payload["items"]
        return [payload]
    if isinstance(payload, list):
        return payload
    raise ValueError(f"La respuesta del modelo no tenía el formato JSON esperado: {type(payload).__name__}")

def call_model(prompt: str, model: str, api_base: str, api_key: str) -> list[dict[str, Any]]:
    """Llama al endpoint compatible con OpenAI para obtener las preguntas."""
    url = api_base.rstrip("/") + "/chat/completions"
    data = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Eres un asistente clínico que responde con JSON válido."},
            {"role": "user", "content": prompt},
        ],
        "max_completion_tokens": 6000,
    }
    payload = json.dumps(data).encode("utf-8")
    req = request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=180) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        choice = body["choices"][0]
        usage = body.get("usage", {})

        print("\n--- INFORMACIÓN DE GENERACIÓN ---")
        print("Motivo de finalización:", choice.get("finish_reason"))
        print("Tokens de entrada:", usage.get("prompt_tokens"))
        print("Tokens de salida:", usage.get("completion_tokens"))
        print(
            "Tokens de razonamiento:",
            usage.get("completion_tokens_details", {}).get("reasoning_tokens")
        )
        print("--------------------------------\n")

    except HTTPError as e:
        error_body = e.read().decode("utf-8", errors="replace")
        print(f"\nError HTTP {e.code} al llamar al modelo {model}")
        print(f"Detalle de la API: {error_body}")
        raise
    message = body["choices"][0]["message"]["content"]
    items = extract_json_payload(message)
    return items

def build_mock_questions(
    document: dict[str, Any],
    specialty: str,
    doc_type: str,
    max_questions: int,
) -> list[dict[str, Any]]:
    """Genera preguntas simuladas para probar el pipeline."""

    title = normalize_text(
        document.get("title")
        or document.get("metadata", {}).get("title")
        or "Documento médico"
    )

    mock_questions = [
        {
            "question": (
                f"¿Cuáles son las principales indicaciones "
                f"clínicas relacionadas con {title}?"
            ),
            "gold_answer": (
                "Respuesta simulada para comprobar "
                "el funcionamiento del pipeline."
            ),
        },
        {
            "question": (
                f"¿Qué precauciones clínicas deben "
                f"considerarse en relación con {title}?"
            ),
            "gold_answer": (
                "Respuesta simulada para comprobar "
                "el funcionamiento del pipeline."
            ),
        },
    ]

    return mock_questions[:max_questions]


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Escribe la salida final en JSONL con identificadores consecutivos."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("x", encoding="utf-8") as handle:

        for i, record in enumerate(records, start=1):

            record_with_id = {
                "question_id": f"Q-{i:03d}",
                **record,
            }

            handle.write(
                json.dumps(record_with_id, ensure_ascii=False) + "\n"
            )


def discover_documents(input_dir: Path) -> list[tuple[Path, str, str]]:
    """Descubre documentos y normaliza la clasificación igual que Qdrant."""

    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"No existe la carpeta de entrada: {input_dir}"
        )

    specialty = normalize_name(input_dir.name)

    documents = []

    for path in sorted(input_dir.glob("*/*.json")):

        if not path.is_file() or path.name.casefold() == "normas.json":
            continue

        relative = path.relative_to(input_dir)

        subspecialty = normalize_name(relative.parts[0])

        documents.append((path, specialty, subspecialty))

    return documents


def validate_question(
    question: str,
    gold_answer: str,
) -> list[str]:
    """Comprueba criterios básicos de calidad."""

    errors = []

    question = normalize_text(question)
    gold_answer = normalize_text(gold_answer)

    if not question:
        errors.append("Pregunta vacía")

    if not gold_answer:
        errors.append("Respuesta vacía")

    if len(question.split()) < 7:
        errors.append("Pregunta demasiado corta")

    if len(gold_answer.split()) < 5:
        errors.append("Respuesta demasiado corta")

    if not question.endswith("?"):
        errors.append("Pregunta sin interrogación final")
    
    forbidden_patterns = [
        r"\bsegún (el|la|este|esta) "
        r"(documento|artículo|guía|texto|estudio|publicación|informe)\b",

        r"\ben (este|esta|el|la) "
        r"(documento|artículo|guía|texto|publicación|informe)\b",

        r"\bqué (menciona|describe|indica|recomienda|establece|recoge) "
        r"(el|la|este|esta) "
        r"(artículo|texto|documento|guía|informe)\b",

        r"\b(documento|texto|artículo|fragmento) "
        r"(proporcionado|suministrado|adjunto|anterior)\b",

        r"\bqué se (menciona|describe|indica|recomienda)\b",

        r"\bsegún la información (proporcionada|suministrada)\b",
    ]

    for pattern in forbidden_patterns:
        if re.search(pattern, question, flags=re.IGNORECASE):
            errors.append("Referencia explícita al documento")
            break

    if question.casefold() == gold_answer.casefold():
        errors.append("Pregunta y respuesta idénticas")

    return errors

def filter_semantic_duplicates(
    candidates: list[dict],
    existing_records: list[dict],
    existing_embeddings: list[np.ndarray],
    model,
    threshold: float = SEMANTIC_DUPLICATE_THRESHOLD,
) -> tuple[list[dict], list[np.ndarray]]:
    """
    Descarta individualmente preguntas semánticamente duplicadas.

    Calcula únicamente los embeddings de las nuevas preguntas
    y reutiliza los embeddings de las preguntas ya aceptadas.
    """

    if not candidates:
        return [], []

    if len(existing_records) != len(existing_embeddings):
        raise ValueError(
            "El número de registros y embeddings no coincide"
        )

    # Calcular los embeddings nuevos en un único batch.
    new_embeddings = model.encode(
        [record["question"] for record in candidates],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    accepted_records = []
    accepted_embeddings = []

    # Construir una sola vez la matriz de embeddings anteriores.
    historical_matrix = (
        np.stack(existing_embeddings)
        if existing_embeddings
        else None
    )

    for record, embedding in zip(candidates, new_embeddings):

        similar_question = None
        max_similarity = -1.0

        # Comparar con las preguntas de documentos anteriores.
        if historical_matrix is not None:

            similarities = historical_matrix @ embedding

            idx = int(np.argmax(similarities))
            score = float(similarities[idx])

            if score > max_similarity:
                max_similarity = score
                similar_question = (
                    existing_records[idx]["question"]
                )

        # Comparar con las preguntas ya aceptadas
        # del documento actual.
        if accepted_embeddings:

            current_matrix = np.stack(accepted_embeddings)

            similarities = current_matrix @ embedding

            idx = int(np.argmax(similarities))
            score = float(similarities[idx])

            if score > max_similarity:
                max_similarity = score
                similar_question = (
                    accepted_records[idx]["question"]
                )

        # Descartar únicamente la pregunta duplicada.
        if max_similarity >= threshold:

            tqdm.write(
                f"\n[DUPLICADO SEMÁNTICO]\n"
                f"Pregunta descartada: {record['question']}\n"
                f"Pregunta conservada: {similar_question}\n"
                f"Similitud: {max_similarity:.3f}\n"
            )

            continue

        # Conservar la pregunta y su embedding.
        accepted_records.append(record)
        accepted_embeddings.append(embedding)

    return accepted_records, accepted_embeddings

def main() -> None:
    parser = argparse.ArgumentParser(description="Genera dos preguntas por JSON clínico, excluyendo normas.json.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--api-base", type=str, default=DEFAULT_API_BASE)
    parser.add_argument("--api-key", type=str, default=DEFAULT_API_KEY)
    parser.add_argument("--dry-run", action="store_true", help="Prueba sin llamadas a la API; las preguntas son simuladas.")
    args = parser.parse_args()

    try:
        documents = discover_documents(args.input_dir.resolve())
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not documents:
        parser.error(f"No se encontraron archivos JSON de documentos (sin normas.json) en {args.input_dir}")
    if not args.dry_run and not args.api_key:
        parser.error("Falta la API key. Define OPENAI_API_KEY o usa --api-key.")

    output_path = args.output.resolve()
    if output_path.exists():
        parser.error(f"El archivo de salida ya existe y no se sobrescribirá: {output_path}")

    records: list[dict[str, str]] = []

    # Embeddings de las preguntas aceptadas globalmente.
    existing_embeddings: list[np.ndarray] = []

    errors = 0

    # Estadísticas por documento.
    documents_with_two = 0
    documents_with_one = 0
    documents_without_questions = 0

    # Estadísticas por pregunta.
    invalid_questions = 0
    exact_duplicates = 0
    semantic_duplicates = 0

    # Detección rápida de duplicados exactos globales.
    existing_questions: set[str] = set()

    print(f"Documentos encontrados: {len(documents)}; objetivo: {QUESTIONS_PER_DOCUMENT} preguntas/documento")

    embedding_model = None

    if not args.dry_run:

        from sentence_transformers import SentenceTransformer

        embedding_model = SentenceTransformer(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )

    for file_path, specialty, subspecialty in tqdm(documents, desc="Generando preguntas", unit="doc"):
        try:
            document = read_json_document(file_path)

            sections = build_document_sections(document)

            if not sections:
                raise ValueError(
                    "El documento no contiene secciones "
                    "clínicas utilizables"
                )
            metadata = document.get("metadata")
            if not isinstance(metadata, dict):
                metadata = {}
            document["metadata"] = metadata
            document["title"] = normalize_text(
                document.get("title") or document.get("medicine_name")
                or metadata.get("title") or file_path.stem
            )
            doc_type = normalize_text(
                document.get("document_type") or metadata.get("document_type")
                or document.get("type") or metadata.get("type") or "unknown"
            )

            prompt = build_prompt(
                document,
                specialty,
                doc_type,
                QUESTIONS_PER_DOCUMENT,
                sections=sections,
            )

            if args.dry_run:

                questions = build_mock_questions(
                    document,
                    specialty,
                    doc_type,
                    QUESTIONS_PER_DOCUMENT,
                )

            else:

                questions = call_model(
                    prompt,
                    args.model,
                    args.api_base,
                    args.api_key,
                )

            valid = []

            # Preguntas válidas del documento actual.
            local_questions = set()

            for question in questions:

                if not isinstance(question, dict):
                    invalid_questions += 1
                    continue

                if not isinstance(question.get("question"), str):
                    invalid_questions += 1
                    continue

                if not isinstance(question.get("gold_answer"), str):
                    invalid_questions += 1
                    continue

                q = normalize_text(question.get("question"))
                a = normalize_text(question.get("gold_answer"))

                validation_errors = validate_question(q, a)

                # Descartar únicamente la pregunta incorrecta.
                if validation_errors:

                    invalid_questions += 1

                    tqdm.write(
                        f"[PREGUNTA DESCARTADA] {file_path.name}: "
                        f"{'; '.join(validation_errors)}"
                    )

                    continue

                question_key = q.casefold()

                # Duplicados exactos globales y locales.
                if (
                    question_key in existing_questions
                    or question_key in local_questions
                ):

                    exact_duplicates += 1

                    tqdm.write(
                        f"[DUPLICADO EXACTO] {file_path.name}: {q}"
                    )

                    continue

                valid.append({
                    "question": q,
                    "gold_answer": a,
                    "specialty": specialty,
                    "subspecialty": subspecialty,
                })

                local_questions.add(question_key)

            # Detección de duplicados semánticos.
            if embedding_model is not None and valid:

                questions_before_filter = len(valid)

                valid, new_embeddings = filter_semantic_duplicates(
                    candidates=valid,
                    existing_records=records,
                    existing_embeddings=existing_embeddings,
                    model=embedding_model,
                    threshold=SEMANTIC_DUPLICATE_THRESHOLD,
                )

                semantic_duplicates += (
                    questions_before_filter - len(valid)
                )

                # Conservar como máximo dos preguntas por documento.
                valid = valid[:QUESTIONS_PER_DOCUMENT]

                new_embeddings = new_embeddings[
                    :QUESTIONS_PER_DOCUMENT
                ]

                # Incorporar únicamente embeddings aceptados.
                existing_embeddings.extend(new_embeddings)

            else:
                valid = valid[:QUESTIONS_PER_DOCUMENT]

            # Guardar todas las preguntas que han superado los filtros.
            records.extend(valid)

            # Actualizar el conjunto de preguntas exactas.
            existing_questions.update(
                record["question"].casefold()
                for record in valid
            )

            # Registrar el resultado del documento.
            if len(valid) == 2:

                documents_with_two += 1

            elif len(valid) == 1:

                documents_with_one += 1

                tqdm.write(
                    f"[DOCUMENTO PARCIAL] {file_path.name}: "
                    "1 pregunta válida conservada"
                )

            else:

                documents_without_questions += 1

                tqdm.write(
                    f"[SIN PREGUNTAS VÁLIDAS] {file_path.name}"
                )

        except (OSError, UnicodeError, json.JSONDecodeError, ValueError, HTTPError, KeyError, TypeError) as exc:
            errors += 1
            tqdm.write(f"[ERROR] {file_path}: {type(exc).__name__}: {exc}")
            continue

    if not records:
        parser.error(
            "No se pudo generar ninguna pregunta válida; "
            "no se ha creado el archivo de salida."
        )

    write_jsonl(output_path, records)

    print("\n" + "=" * 50)
    print("RESUMEN DE GENERACIÓN")
    print("=" * 50)

    print("\nDOCUMENTOS")
    print(f"Documentos encontrados: {len(documents)}")
    print(f"Documentos con 2 preguntas: {documents_with_two}")
    print(f"Documentos con 1 pregunta: {documents_with_one}")
    print(
        f"Documentos sin preguntas válidas: "
        f"{documents_without_questions}"
    )
    print(f"Documentos con error: {errors}")

    print("\nPREGUNTAS")
    print(f"Preguntas conservadas: {len(records)}")
    print(f"Preguntas inválidas: {invalid_questions}")
    print(f"Duplicados exactos: {exact_duplicates}")
    print(f"Duplicados semánticos: {semantic_duplicates}")

    print(
        f"Total de preguntas descartadas: "
        f"{invalid_questions + exact_duplicates + semantic_duplicates}"
    )

    print("\nSALIDA")
    print(f"Archivo: {output_path}")
    print("=" * 50)


if __name__ == "__main__":
    main()