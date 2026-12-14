
"""Evaluación de relevancia de chunks mediante LLM-as-a-Judge."""

from __future__ import annotations

import json
import torch

from typing import Any
from transformers import AutoModelForCausalLM, AutoTokenizer


# Estado privado del worker.
_tokenizer = None
_model = None
_device = None
_digit_ids = None
_include_reason = False
_model_name = None
_judge_version = None


def initialize_judge_worker(
    device: str,
    model_name: str,
    judge_version: str,
    include_reason: bool,
) -> None:
    """Carga una copia del juez en el dispositivo indicado."""

    global _tokenizer, _model, _device, _digit_ids
    global _include_reason, _model_name, _judge_version

    _device = device
    _model_name = model_name
    _judge_version = judge_version
    _include_reason = include_reason

    if device == "cpu":
        torch.set_num_threads(1)

    _tokenizer = AutoTokenizer.from_pretrained(model_name)
    _tokenizer.padding_side = "left"

    if _tokenizer.pad_token_id is None:
        if _tokenizer.eos_token is None:
            raise RuntimeError(
                "El tokenizer no tiene pad_token ni eos_token."
            )
        _tokenizer.pad_token = _tokenizer.eos_token

    _model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype="auto",
        device_map={"": device},
    )

    _model.eval()

    _digit_ids = []

    for digit in ("0", "1", "2"):
        ids = _tokenizer.encode(
            digit,
            add_special_tokens=False,
        )

        if len(ids) != 1:
            raise RuntimeError(
                f"El dígito {digit} no es un único token: {ids}"
            )

        _digit_ids.append(ids[0])


def warmup_judge_worker() -> str:
    """Confirma que el modelo está cargado."""

    if _model is None:
        raise RuntimeError("El modelo no está inicializado.")

    if _device.startswith("cuda:"):
        gpu_id = int(_device.split(":")[1])

        free_bytes, total_bytes = torch.cuda.mem_get_info(
            gpu_id
        )

        return (
            f"{_device}: "
            f"{free_bytes / 1024**3:.1f}/"
            f"{total_bytes / 1024**3:.1f} GiB libres"
        )

    return "cpu"


def build_judge_prompt(
    task: dict[str, Any],
    include_reason: bool,
) -> str:
    """Construye la rúbrica de evaluación biomédica."""

    prompt = f"""
You are evaluating the usefulness of a retrieved document chunk
for answering a question in a biomedical RAG system.

Your task is to determine whether the RETRIEVED CHUNK provides
sufficient evidence to answer the QUESTION correctly.

The GOLD ANSWER is a short reference answer. It identifies the
expected factual information, but it may omit important context,
explanations, qualifications, or alternative valid formulations.

QUESTION:
{task["question"]}

GOLD ANSWER:
{task["gold_answer"]}

RETRIEVED CHUNK:
{task["chunk"].get("text", "")}

EVALUATION PRINCIPLES:

1. Evaluate the chunk primarily in relation to the QUESTION.
Use the GOLD ANSWER to identify the expected factual answer,
not as a string to match or an exhaustive description.

2. Determine whether a reader could answer the question correctly
using the chunk alone, without relying on external knowledge.

3. Accept equivalent terminology, synonyms, paraphrases, and
more detailed explanations that support the same answer.

4. Do not penalize a chunk for containing additional relevant
information beyond the short gold answer.

5. Merely mentioning a term from the gold answer is not enough.
The chunk must establish the factual relationship needed
to answer the question.

6. Do not infer missing facts from general biomedical knowledge.
Only information explicitly stated or directly supported
by the chunk can justify a score of 2.

7. Check important qualifiers such as patient population,
clinical context, conditions, negation, units, and numerical
values when they are relevant to the question.

8. If the chunk contradicts the expected answer, do not
assign 2, even if it contains matching terminology.

SCORING:

2 = SUFFICIENT EVIDENCE
The chunk directly answers the question or provides enough
factual evidence to derive a correct answer consistent with
the gold answer. No essential information is missing.

1 = PARTIAL EVIDENCE
The chunk provides information genuinely useful for answering
the question, but lacks at least one essential fact or
relationship needed for a complete, reliable answer.

0 = INSUFFICIENT OR IRRELEVANT EVIDENCE
The chunk does not provide useful evidence for answering
the question. This includes superficial keyword overlap,
unrelated mentions, or information that cannot support
the expected answer.

IMPORTANT:
Judge answerability and factual support, not textual similarity.
A short gold answer does not imply that the supporting evidence
must also be short.
"""

    if include_reason:
        return prompt + """
Return only a JSON object with an integer score (0, 1, or 2)
and a brief reason explaining the evidence or missing information.

{"score": 2, "reason": "Brief reason"}
"""

    return prompt + """
Return only a JSON object with an integer score (0, 1, or 2).

{"score": 2}
"""


def format_chat_prompt(prompt: str) -> str:
    """Aplica el formato conversacional del modelo."""

    messages = [
        {
            "role": "system",
            "content": "You are a strict information retrieval evaluator.",
        },
        {
            "role": "user",
            "content": prompt,
        },
    ]

    return _tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def parse_llm_json(raw_response: str) -> tuple:
    """Extrae y valida la respuesta del modelo."""

    if not raw_response:
        return None, "", "Respuesta vacía."

    text = raw_response.strip()

    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.startswith("json"):
            text = text[4:].strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")

        if start == -1 or end <= start:
            return None, "", f"No se encontró JSON: {raw_response}"

        try:
            parsed = json.loads(text[start:end + 1])
        except json.JSONDecodeError as error:
            return None, "", f"JSON inválido: {error}"

    if not isinstance(parsed, dict):
        return None, "", "La respuesta no es un objeto JSON."

    score = parsed.get("score")

    if score is None or isinstance(score, bool):
        return None, "", "Score ausente o inválido."

    if isinstance(score, float) and not score.is_integer():
        return None, "", "Score no entero."

    try:
        score = int(score)
    except (TypeError, ValueError):
        return None, "", "Score no convertible a entero."

    if score not in (0, 1, 2):
        return None, "", f"Score no válido: {score}"

    reason = parsed.get("reason", "")

    if not isinstance(reason, str):
        reason = str(reason)

    return score, reason, ""


def row_for_task(
    task: dict[str, Any],
    score: int | None,
    reason: str = "",
    error: str = "",
    probs: list[float] | None = None,
) -> dict[str, Any]:
    """Convierte una evaluación en una fila del CSV."""

    chunk = task["chunk"]

    return {
        "question_id": task["question_id"],
        "question": task["question"],
        "gold_answer": task["gold_answer"],
        "rank": task["rank"],
        "method": task.get("method"),
        "collection_mode": task.get("collection_mode"),
        "search_scope": task.get("search_scope"),
        "source_collection": chunk.get("source_collection"),
        "document_id": chunk.get("document_id"),
        "document_type": chunk.get("document_type"),
        "specialty": chunk.get("specialty"),
        "subspecialty": chunk.get("subspecialty"),
        "chunk_id": chunk.get("chunk_id"),
        "chunk_index": chunk.get("chunk_index"),
        "chunk_text": chunk.get("text", ""),
        "relevance_score": score,
        "llm_reason": reason,
        "judge_error": error,
        "judge_version": (
            f"{_judge_version}-reason"
            if _include_reason
            else f"{_judge_version}-score-only"
        ),
        "p0": probs[0] if probs is not None else None,
        "p1": probs[1] if probs is not None else None,
        "p2": probs[2] if probs is not None else None,
    }


def generate_judge_batch(
    tasks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Evalúa un lote de chunks."""

    if _model is None or _tokenizer is None:
        raise RuntimeError("El worker no está inicializado.")

    prompts = [
        format_chat_prompt(
            build_judge_prompt(task, _include_reason)
        )
        for task in tasks
    ]

    if not _include_reason:
        prompts = [
            prompt + '{"score": '
            for prompt in prompts
        ]

    inputs = _tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        add_special_tokens=False,
    )

    inputs = {
        key: value.to(_device)
        for key, value in inputs.items()
    }

    if _include_reason:
        with torch.inference_mode():
            outputs = _model.generate(
                **inputs,
                max_new_tokens=160,
                do_sample=False,
                pad_token_id=_tokenizer.pad_token_id,
            )

        prompt_length = inputs["input_ids"].shape[1]
        rows = []

        for task, output in zip(tasks, outputs):
            raw_response = _tokenizer.decode(
                output[prompt_length:],
                skip_special_tokens=True,
            )

            score, reason, error = parse_llm_json(
                raw_response
            )

            rows.append(
                row_for_task(task, score, reason, error)
            )

        return rows

    # Modo score-only: probabilidades de los tokens 0, 1 y 2.
    with torch.inference_mode():
        logits = _model(
            **inputs,
            logits_to_keep=1,
        ).logits[:, -1, :]

    probs = torch.softmax(
        logits[:, _digit_ids].float(),
        dim=-1,
    ).cpu()

    rows = []

    for task, prob in zip(tasks, probs):
        score = int(prob.argmax())

        rows.append(
            row_for_task(
                task=task,
                score=score,
                probs=prob.tolist(),
            )
        )

    return rows


def judge_batch(
    tasks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Evalúa un lote, reduciendo su tamaño si falta VRAM."""

    try:
        return generate_judge_batch(tasks)

    except torch.cuda.OutOfMemoryError as error:
        if len(tasks) > 1:
            torch.cuda.empty_cache()

            midpoint = len(tasks) // 2

            return (
                judge_batch(tasks[:midpoint])
                + judge_batch(tasks[midpoint:])
            )

        failure = f"CUDA out of memory: {error}"

    except Exception as error:
        failure = str(error)

    return [
        row_for_task(task, None, error=failure)
        for task in tasks
    ]
