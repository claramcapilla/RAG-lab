
"""Ejecuta reranking sobre los resultados de retrieval."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time

from pathlib import Path
from typing import Any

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

from reranking.reranker import (
    load_reranker,
    rerank_question,
)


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
        raise FileNotFoundError(
            f"No existe el archivo: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def positive_int(value: Any, name: str) -> int:
    """Comprueba que un valor sea un entero positivo."""

    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 1
    ):
        raise ValueError(
            f"{name} debe ser un entero positivo."
        )

    return value


def resolve_device(configured_device: str) -> str:
    """Selecciona CPU o GPU para el CrossEncoder."""

    if configured_device == "auto":
        return (
            "cuda:0"
            if torch.cuda.is_available()
            else "cpu"
        )

    if configured_device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Se ha solicitado CUDA, pero no está disponible."
            )

        if ":" in configured_device:
            gpu_id = int(configured_device.split(":")[1])

            if gpu_id < 0 or gpu_id >= torch.cuda.device_count():
                raise ValueError(
                    f"GPU no disponible: {configured_device}"
                )

    elif configured_device != "cpu":
        raise ValueError(
            "device debe ser auto, cpu o cuda:N."
        )

    return configured_device


def build_output_paths(
    output_dir: Path,
    output_name: str,
    candidate_k: int,
    output_k: list[int],
) -> dict[int, Path]:
    """Construye los nombres de los resultados."""

    if (
        not isinstance(output_name, str)
        or not output_name.strip()
        or Path(output_name).name != output_name
        or not output_name.startswith("reranking")
        or not output_name[len("reranking"):].isdigit()
    ):
        raise ValueError(
            "output_name debe ser un identificador "
            "como 'reranking01'."
        )

    return {
        k: output_dir / (
            f"{output_name}_c{candidate_k}_top{k}.json"
        )
        for k in output_k
    }


def save_results(
    output_file: Path,
    results: list[dict[str, Any]],
) -> None:
    """Guarda los resultados sin sobrescribir archivos."""

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_file.open("x", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=2,
        )


# ============================================================
# ARGUMENTOS CLI
# ============================================================

def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description="Reranking de resultados de retrieval."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/reranking_config.json"),
        help="Configuración de reranking.",
    )

    return parser.parse_args()


# ============================================================
# EJECUCIÓN PRINCIPAL
# ============================================================

def main() -> None:

    start_time = time.perf_counter()

    args = parse_args()

    # --------------------------------------------------------
    # 1. CARGAR CONFIGURACIÓN
    # --------------------------------------------------------

    config_file = resolve_path(args.config)
    config = load_json(config_file)

    paths = config["paths"]
    options = config["reranking"]

    # --------------------------------------------------------
    # 2. RESOLVER RUTAS
    # --------------------------------------------------------

    input_file = resolve_path(
        paths["retrieval_file"]
    )

    output_dir = resolve_path(
        paths["output_dir"]
    )

    output_name = paths["output_name"]

    # --------------------------------------------------------
    # 3. PARÁMETROS DE RERANKING
    # --------------------------------------------------------

    model_name = options["model_name"]

    batch_size = positive_int(
        options.get("batch_size", 8),
        "batch_size",
    )

    max_length = positive_int(
        options.get("max_length", 512),
        "max_length",
    )

    candidate_k = positive_int(
        options["candidate_k"],
        "candidate_k",
    )

    raw_output_k = options["output_k"]

    if (
        not isinstance(raw_output_k, list)
        or not raw_output_k
    ):
        raise ValueError(
            "output_k debe ser una lista no vacía."
        )

    for k in raw_output_k:
        positive_int(k, "output_k")

    output_k = sorted(set(raw_output_k))

    if any(k > candidate_k for k in output_k):
        raise ValueError(
            "Los valores de output_k no pueden "
            "superar candidate_k."
        )

    device = resolve_device(
        options.get("device", "auto")
    )

    # --------------------------------------------------------
    # 4. PREPARAR ARCHIVOS DE SALIDA
    # --------------------------------------------------------

    output_paths = build_output_paths(
        output_dir=output_dir,
        output_name=output_name,
        candidate_k=candidate_k,
        output_k=output_k,
    )

    for output_file in output_paths.values():

        if output_file.exists():
            raise FileExistsError(
                f"El resultado ya existe: {output_file}\n"
                "Utiliza otro output_name para no sobrescribirlo."
            )

    # --------------------------------------------------------
    # 5. CARGAR RESULTADOS DE RETRIEVAL
    # --------------------------------------------------------

    results = load_json(input_file)

    if not isinstance(results, list):
        raise ValueError(
            "El retrieval debe contener una lista de preguntas."
        )

    if not results:
        raise ValueError(
            "El archivo de retrieval está vacío."
        )

    max_output_k = max(output_k)

    for result in results:

        if "retrieved_chunks" in result:
            hits = result["retrieved_chunks"]
            hit_groups = [hits]

        elif "strategies" in result:
            hit_groups = list(result["strategies"].values())

        else:
            raise ValueError(
                "Estructura de retrieval desconocida."
            )

        for hits in hit_groups:
            if not isinstance(hits, list):
                raise ValueError(
                    "Los chunks deben estar en una lista."
                )

            if len(hits) < max_output_k:
                raise ValueError(
                    "El retrieval no contiene suficientes "
                    f"candidatos para generar top-{max_output_k}. "
                    f"Pregunta: {result.get('question_id')}. "
                    f"Chunks disponibles: {len(hits)}."
                )

    # --------------------------------------------------------
    # 6. MOSTRAR CONFIGURACIÓN
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("INICIO DE RERANKING")
    print("=" * 70)

    print(f"Retrieval:    {input_file}")
    print(f"Modelo:       {model_name}")
    print(f"Dispositivo:  {device}")
    print(f"Candidatos:   {candidate_k}")
    print(f"Top-k:        {output_k}")
    print(f"Preguntas:    {len(results)}")

    # --------------------------------------------------------
    # 7. CARGAR CROSSENCODER
    # --------------------------------------------------------

    reranker = load_reranker(
        model_name=model_name,
        device=device,
        max_length=max_length,
    )

    # --------------------------------------------------------
    # 8. EJECUTAR RERANKING
    # --------------------------------------------------------

    outputs = {
        k: []
        for k in output_k
    }

    total_inference_seconds = 0.0

    for index, result in enumerate(
        results,
        start=1,
    ):

        reranked_data, elapsed = rerank_question(
            result=result,
            reranker=reranker,
            batch_size=batch_size,
            candidate_k=candidate_k,
        )

        total_inference_seconds += elapsed

        for k in output_k:

            output_result = copy.deepcopy(result)

            # Formato actual de RAG-lab.
            if "retrieved_chunks" in reranked_data:

                output_result["retrieved_chunks"] = (
                    copy.deepcopy(
                        reranked_data["retrieved_chunks"][:k]
                    )
                )

            # Formato antiguo con varias estrategias.
            else:

                output_result["strategies"] = {
                    strategy: copy.deepcopy(hits[:k])
                    for strategy, hits
                    in reranked_data["strategies"].items()
                }

            # Registrar configuración aplicada.
            output_result["reranker_model"] = model_name

            output_result["reranking_candidates"] = (
                candidate_k
            )

            output_result["reranking_top_k"] = k

            output_result["reranking_seconds"] = elapsed

            outputs[k].append(output_result)

        if index % 10 == 0 or index == len(results):
            print(
                f"Preguntas procesadas: "
                f"{index}/{len(results)}"
            )

    # --------------------------------------------------------
    # 9. GUARDAR RESULTADOS
    # --------------------------------------------------------

    for k, output_results in outputs.items():

        output_file = output_paths[k]

        save_results(
            output_file=output_file,
            results=output_results,
        )

        print(f"Guardado: {output_file}")

    # --------------------------------------------------------
    # 10. RESUMEN FINAL
    # --------------------------------------------------------

    total_seconds = time.perf_counter() - start_time

    print("\n" + "=" * 70)
    print("RERANKING FINALIZADO")
    print("=" * 70)

    print(
        f"Preguntas: {len(results)}"
    )

    print(
        f"Tiempo de inferencia: "
        f"{total_inference_seconds:.2f} s"
    )

    print(
        f"Tiempo total: {total_seconds:.2f} s"
    )

    print("=" * 70)


# ============================================================
# PUNTO DE ENTRADA
# ============================================================

if __name__ == "__main__":
    main()
