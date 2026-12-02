
"""Ejecuta LLM-as-a-Judge sobre los resultados de retrieval."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing
import random
import sys
import time

from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    wait,
)
from contextlib import ExitStack
from itertools import islice
from pathlib import Path
from typing import Any, Iterator

import torch


# ============================================================
# RUTAS DEL PROYECTO
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# ============================================================
# IMPORTS DEL PROYECTO
# ============================================================

from evaluation.judge import (
    initialize_judge_worker,
    warmup_judge_worker,
    judge_batch,
)


# ============================================================
# CAMPOS DEL CSV DE RESULTADOS
# ============================================================

CSV_FIELDNAMES = [
    "question_id",
    "question",
    "gold_answer",
    "rank",
    "method",
    "collection_mode",
    "search_scope",
    "source_collection",
    "document_id",
    "document_type",
    "specialty",
    "subspecialty",
    "chunk_id",
    "chunk_index",
    "chunk_text",
    "relevance_score",
    "llm_reason",
    "judge_error",
    "judge_version",
    "p0",
    "p1",
    "p2",
]


# ============================================================
# FUNCIONES AUXILIARES
# ============================================================

def resolve_path(value: str | Path) -> Path:
    """Resuelve rutas respecto a la raíz del proyecto."""

    path = Path(value).expanduser()

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    return path.resolve()


def load_json(path: Path) -> Any:
    """Carga un archivo JSON."""

    if not path.is_file():
        raise FileNotFoundError(f"No existe: {path}")

    with path.open(encoding="utf-8") as file:
        return json.load(file)


def positive_int(value: Any, name: str) -> int:
    """Valida que un valor sea un entero positivo."""

    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 1
    ):
        raise ValueError(
            f"{name} debe ser un entero positivo."
        )

    return value


def parse_gpu_ids(value: str) -> list[int]:
    """Convierte una cadena como '0,1,2' en IDs GPU."""

    if not value.strip():
        return []

    try:
        ids = [
            int(x.strip())
            for x in value.split(",")
        ]

    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Utiliza --gpu-ids 0,1,2"
        ) from error

    if (
        any(x < 0 for x in ids)
        or len(ids) != len(set(ids))
    ):
        raise argparse.ArgumentTypeError(
            "Los IDs de GPU deben ser únicos y no negativos."
        )

    return ids


# ============================================================
# ARGUMENTOS CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    """Define los argumentos de ejecución."""

    parser = argparse.ArgumentParser(
        description="LLM-as-a-Judge para retrieval clínico."
    )

    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Configuración del experimento.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--gpu-ids",
        type=parse_gpu_ids,
        default=None,
    )

    parser.add_argument(
        "--cpu",
        action="store_true",
    )

    parser.add_argument(
        "--include-reason",
        action="store_true",
    )

    parser.add_argument(
        "--restart",
        action="store_true",
    )

    parser.add_argument(
        "--sample-questions",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
    )

    return parser.parse_args()


# ============================================================
# GENERACIÓN DE TAREAS DE EVALUACIÓN
# ============================================================

def iter_judge_tasks(
    results: list[dict[str, Any]],
    top_k: int | None,
    done_keys: set[tuple[str, str]],
) -> Iterator[dict[str, Any]]:
    """Convierte los resultados del retrieval en tareas."""

    seen_keys = set()

    for result in results:

        question_id = str(result["question_id"])
        question = result["question"]
        gold_answer = result["gold_answer"]

        chunks = result.get(
            "retrieved_chunks", []
        )

        if not isinstance(chunks, list):
            raise ValueError(
                f"retrieved_chunks inválido en {question_id}"
            )

        selected = (
            chunks
            if top_k is None
            else chunks[:top_k]
        )

        for position, chunk in enumerate(
            selected,
            start=1,
        ):

            chunk_id = chunk.get("chunk_id")

            if not chunk_id:
                raise ValueError(
                    f"Falta chunk_id en la pregunta {question_id}."
                )

            key = (
                question_id,
                str(chunk_id),
            )

            if key in seen_keys:
                raise ValueError(
                    f"Chunk duplicado en {question_id}: {chunk_id}"
                )

            seen_keys.add(key)

            if key in done_keys:
                continue

            yield {
                "question_id": question_id,
                "question": question,
                "gold_answer": gold_answer,
                "rank": chunk.get(
                    "rank",
                    position,
                ),
                "method": result.get("method"),
                "collection_mode": result.get(
                    "collection_mode"
                ),
                "search_scope": result.get(
                    "search_scope"
                ),
                "chunk": chunk,
            }


# ============================================================
# AGRUPACIÓN EN LOTES
# ============================================================

def batched(
    iterator: Iterator[dict[str, Any]],
    batch_size: int,
) -> Iterator[list[dict[str, Any]]]:
    """Agrupa tareas en lotes."""

    while batch := list(
        islice(iterator, batch_size)
    ):
        yield batch


# ============================================================
# SELECCIÓN DE GPU / CPU
# ============================================================

def select_devices(
    gpu_ids: list[int],
    force_cpu: bool,
) -> list[str]:
    """Selecciona los dispositivos para los workers."""

    if force_cpu:
        return ["cpu"]

    if not gpu_ids:
        return ["cpu"]

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Se han solicitado GPU, "
            "pero CUDA no está disponible."
        )

    count = torch.cuda.device_count()

    if any(
        x < 0 or x >= count
        for x in gpu_ids
    ):
        raise ValueError(
            f"GPU no disponibles. GPUs visibles: {count}"
        )

    return [
        f"cuda:{gpu_id}"
        for gpu_id in gpu_ids
    ]


# ============================================================
# MANIFIESTO DE LA EVALUACIÓN
# ============================================================

def build_manifest(
    retrieval_file: Path,
    results: list[dict[str, Any]],
    model_name: str,
    judge_version: str,
    include_reason: bool,
    top_k: int | None,
    sample_questions: int | None,
    seed: int,
) -> dict[str, Any]:
    """Identifica los datos y parámetros de evaluación."""

    return {
        "retrieval_file": str(retrieval_file),

        "retrieval_sha256": hashlib.sha256(
            retrieval_file.read_bytes()
        ).hexdigest(),

        "question_ids": [
            str(item["question_id"])
            for item in results
        ],

        "model_name": model_name,
        "judge_version": judge_version,
        "include_reason": include_reason,
        "top_k": top_k,
        "sample_questions": sample_questions,
        "seed": seed,
    }


# ============================================================
# REANUDACIÓN DE EVALUACIONES
# ============================================================

def prepare_resume(
    output_file: Path,
    manifest_file: Path,
    manifest: dict[str, Any],
    restart: bool,
) -> set[tuple[str, str]]:
    """Recupera filas válidas de una ejecución anterior."""

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if restart:
        output_file.unlink(missing_ok=True)
        manifest_file.unlink(missing_ok=True)

    if output_file.exists():

        if not manifest_file.exists():
            raise RuntimeError(
                "Existe un CSV sin manifiesto de configuración. "
                "Usa --restart si quieres recalcularlo."
            )

        previous_manifest = load_json(
            manifest_file
        )

        if previous_manifest != manifest:
            raise RuntimeError(
                "La configuración o el retrieval han cambiado. "
                "Utiliza otro archivo de salida o --restart."
            )

        with output_file.open(
            "r",
            newline="",
            encoding="utf-8",
        ) as file:
            rows = list(
                csv.DictReader(file)
            )

        if rows and set(rows[0]) != set(
            CSV_FIELDNAMES
        ):
            raise RuntimeError(
                "El CSV existente tiene un esquema incompatible."
            )

        successful = [
            row
            for row in rows
            if row.get("relevance_score")
            in {"0", "1", "2"}
            and not row.get("judge_error")
        ]

        done_keys = {
            (
                row["question_id"],
                row["chunk_id"],
            )
            for row in successful
        }

        # Los chunks fallidos volverán a evaluarse.
        with output_file.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=CSV_FIELDNAMES,
            )

            writer.writeheader()
            writer.writerows(successful)

        print(
            f"Reanudación: {len(successful)} evaluaciones "
            "correctas conservadas."
        )

        return done_keys

    if manifest_file.exists():
        raise RuntimeError(
            "Existe un manifiesto sin CSV. "
            "Usa --restart para iniciar otra evaluación."
        )

    with manifest_file.open(
        "x",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            ensure_ascii=False,
            indent=2,
        )

    return set()


# ============================================================
# EJECUTORES MULTIGPU
# ============================================================

def create_executor(
    stack: ExitStack,
    device: str,
    model_name: str,
    judge_version: str,
    include_reason: bool,
) -> ProcessPoolExecutor:
    """Crea un proceso dedicado a un dispositivo."""

    return stack.enter_context(
        ProcessPoolExecutor(
            max_workers=1,

            mp_context=multiprocessing.get_context(
                "spawn"
            ),

            initializer=initialize_judge_worker,

            initargs=(
                device,
                model_name,
                judge_version,
                include_reason,
            ),
        )
    )


# ============================================================
# EJECUCIÓN PRINCIPAL
# ============================================================

def main() -> None:

    args = parse_args()

    config = load_json(
        resolve_path(args.config)
    )

    paths = config["paths"]
    judge = config["judge"]
    execution = config["execution"]

    # --------------------------------------------------------
    # RUTAS DEL EXPERIMENTO
    # --------------------------------------------------------

    retrieval_file = resolve_path(
        paths["retrieval_file"]
    )

    output_file = resolve_path(
        paths["output_file"]
    )

    # --------------------------------------------------------
    # CONFIGURACIÓN DEL JUEZ
    # --------------------------------------------------------

    model_name = judge["model_name"]
    judge_version = judge["version"]

    top_k = (
        args.top_k
        if args.top_k is not None
        else judge.get("top_k")
    )

    if top_k is not None:
        top_k = positive_int(
            top_k,
            "top_k",
        )

    batch_size = positive_int(
        args.batch_size
        if args.batch_size is not None
        else execution.get("batch_size", 1),
        "batch_size",
    )

    include_reason = (
        args.include_reason
        or judge.get("include_reason", False)
    )

    sample_questions = (
        args.sample_questions
        if args.sample_questions is not None
        else execution.get("sample_questions")
    )

    if sample_questions is not None:
        sample_questions = positive_int(
            sample_questions,
            "sample_questions",
        )

    seed = (
        args.seed
        if args.seed is not None
        else execution.get("seed", 42)
    )

    gpu_ids = (
        args.gpu_ids
        if args.gpu_ids is not None
        else execution.get("gpu_ids", [0])
    )

    devices = select_devices(
        gpu_ids,
        args.cpu,
    )

    # --------------------------------------------------------
    # CARGAR RESULTADOS DE RETRIEVAL
    # --------------------------------------------------------

    results = load_json(
        retrieval_file
    )

    if not isinstance(results, list):
        raise ValueError(
            "El retrieval debe contener "
            "una lista de resultados."
        )

    # --------------------------------------------------------
    # MUESTREO OPCIONAL
    # --------------------------------------------------------

    if sample_questions is not None:

        if sample_questions > len(results):
            raise ValueError(
                "La muestra supera "
                "el número de preguntas."
            )

        results = random.Random(seed).sample(
            results,
            sample_questions,
        )

        # Evitar mezclar pruebas con la evaluación completa.
        output_file = output_file.with_name(
            f"{output_file.stem}"
            f"_sample{sample_questions}_seed{seed}.csv"
        )

    # --------------------------------------------------------
    # PREPARAR MANIFIESTO Y REANUDACIÓN
    # --------------------------------------------------------

    manifest_file = output_file.with_suffix(
        ".meta.json"
    )

    manifest = build_manifest(
        retrieval_file=retrieval_file,
        results=results,
        model_name=model_name,
        judge_version=judge_version,
        include_reason=include_reason,
        top_k=top_k,
        sample_questions=sample_questions,
        seed=seed,
    )

    done_keys = prepare_resume(
        output_file=output_file,
        manifest_file=manifest_file,
        manifest=manifest,
        restart=args.restart,
    )

    # --------------------------------------------------------
    # PREPARAR TAREAS
    # --------------------------------------------------------

    tasks = iter_judge_tasks(
        results,
        top_k,
        done_keys,
    )

    total = sum(
        1
        for _ in iter_judge_tasks(
            results,
            top_k,
            done_keys,
        )
    )

    # --------------------------------------------------------
    # MOSTRAR CONFIGURACIÓN
    # --------------------------------------------------------

    print("=" * 70)
    print("LLM-AS-A-JUDGE")
    print("=" * 70)

    print(f"Retrieval:  {retrieval_file}")
    print(f"Modelo:     {model_name}")
    print(f"Versión:    {judge_version}")
    print(f"Preguntas:  {len(results)}")
    print(f"Pendientes: {total}")
    print(f"GPU/CPU:    {', '.join(devices)}")
    print(f"Batch size: {batch_size}")
    print(f"Salida:     {output_file}")

    if total == 0:
        print("No quedan chunks pendientes.")
        return

    # --------------------------------------------------------
    # DISTRIBUIR TAREAS ENTRE WORKERS
    # --------------------------------------------------------

    task_batches = iter(
        batched(
            tasks,
            batch_size,
        )
    )

    start_time = time.perf_counter()

    completed = 0
    failed = 0

    with ExitStack() as stack:

        executors = [
            create_executor(
                stack=stack,
                device=device,
                model_name=model_name,
                judge_version=judge_version,
                include_reason=include_reason,
            )
            for device in devices
        ]

        # Comprobar que todos los modelos se han cargado.
        warmups = [
            executor.submit(
                warmup_judge_worker
            )
            for executor in executors
        ]

        for future in warmups:
            print(
                f"Modelo cargado: {future.result()}"
            )

        # ----------------------------------------------------
        # CSV DE RESULTADOS
        # ----------------------------------------------------

        with output_file.open(
            "a",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=CSV_FIELDNAMES,
            )

            if file.tell() == 0:
                writer.writeheader()

            # Una tarea activa por worker.
            pending = {}

            for index, executor in enumerate(
                executors
            ):

                batch = next(
                    task_batches,
                    None,
                )

                if batch is not None:
                    future = executor.submit(
                        judge_batch,
                        batch,
                    )

                    pending[future] = index

            while pending:

                ready, _ = wait(
                    pending,
                    return_when=FIRST_COMPLETED,
                )

                for future in ready:

                    worker_index = pending.pop(
                        future
                    )

                    rows = future.result()

                    for row in rows:
                        writer.writerow(row)
                        completed += 1

                        if row["judge_error"]:
                            failed += 1

                    file.flush()

                    print(
                        f"Evaluados: {completed}/{total} | "
                        f"Errores: {failed}"
                    )

                    next_batch = next(
                        task_batches,
                        None,
                    )

                    if next_batch is not None:

                        next_future = executors[
                            worker_index
                        ].submit(
                            judge_batch,
                            next_batch,
                        )

                        pending[next_future] = (
                            worker_index
                        )

    # --------------------------------------------------------
    # RESUMEN FINAL
    # --------------------------------------------------------

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 70)
    print("EVALUACIÓN FINALIZADA")
    print("=" * 70)

    print(f"Chunks evaluados: {completed}")
    print(f"Errores: {failed}")
    print(f"Tiempo: {elapsed:.2f} s")
    print(f"Resultados: {output_file}")


# ============================================================
# PUNTO DE ENTRADA
# ============================================================

if __name__ == "__main__":
    main()
