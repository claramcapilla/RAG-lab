"""Ejecuta reranking sobre todos los chunks recuperados."""

from __future__ import annotations

import argparse
import json
import sys
import time
import logging

from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm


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


def build_output_path(
    output_dir: Path,
    output_name: str,
) -> Path:
    """Construye la ruta del archivo de resultados."""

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

    return output_dir / f"{output_name}.json"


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

def setup_logger(log_file: Path) -> logging.Logger:
    """Configura el registro de ejecución en archivo y terminal."""

    log_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    logger = logging.getLogger("reranking")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Evitar duplicar handlers.
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Guardar mensajes en un archivo.
    file_handler = logging.FileHandler(
        log_file,
        mode="a",
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    # Mostrar mensajes por terminal.
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger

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

    device = resolve_device(
        options.get("device", "auto")
    )

    # --------------------------------------------------------
    # 4. PREPARAR ARCHIVO DE SALIDA
    # --------------------------------------------------------

    output_file = build_output_path(
        output_dir=output_dir,
        output_name=output_name,
    )

    if output_file.exists():

        raise FileExistsError(
            f"El resultado ya existe: {output_file}\n"
            "Utiliza otro output_name para no sobrescribirlo."
        )

    # Configurar archivo de log.
    log_file = output_file.with_suffix(".log")
    logger = setup_logger(log_file)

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

    # Validar la estructura antes de cargar el modelo.
    for result in results:

        if not isinstance(result, dict):
            raise ValueError(
                "Cada resultado debe ser un diccionario."
            )

        if "retrieved_chunks" not in result:
            raise ValueError(
                "Falta 'retrieved_chunks' en la pregunta "
                f"{result.get('question_id')}."
            )

        if not isinstance(result["retrieved_chunks"], list):
            raise ValueError(
                "'retrieved_chunks' debe ser una lista."
            )

    total_chunks = sum(
        len(result["retrieved_chunks"])
        for result in results
    )

    # --------------------------------------------------------
    # 6. MOSTRAR CONFIGURACIÓN
    # --------------------------------------------------------

    logger.info("=" * 70)
    logger.info("INICIO DE RERANKING")
    logger.info("=" * 70)

    logger.info(f"Retrieval:      {input_file}")
    logger.info(f"Configuración:  {config_file}")
    logger.info(f"Salida:         {output_file}")
    logger.info(f"Modelo:         {model_name}")
    logger.info(f"Dispositivo:    {device}")
    logger.info(f"Batch size:     {batch_size}")
    logger.info(f"Max length:     {max_length}")
    logger.info(f"Preguntas:      {len(results)}")
    logger.info(f"Chunks totales: {total_chunks}")

    # --------------------------------------------------------
    # 7. CARGAR CROSSENCODER
    # --------------------------------------------------------

    logger.info("Cargando modelo de reranking...")

    model_start = time.perf_counter()

    reranker = load_reranker(
        model_name=model_name,
        device=device,
        max_length=max_length,
    )

    model_load_seconds = time.perf_counter() - model_start

    logger.info(
        f"Modelo cargado correctamente en "
        f"{model_load_seconds:.2f} s."
    )

    # --------------------------------------------------------
    # 8. EJECUTAR RERANKING
    # --------------------------------------------------------

    output_results = []
    total_inference_seconds = 0.0

    for index, result in enumerate(
        tqdm(
            results,
            desc="Aplicando reranking",
            unit="pregunta",
        ),
        start=1,
    ):

        try:
            reranked_result, elapsed = rerank_question(
                result=result,
                reranker=reranker,
                batch_size=batch_size,
            )

            total_inference_seconds += elapsed

            original_count = len(
                result["retrieved_chunks"]
            )

            reranked_count = len(
                reranked_result["retrieved_chunks"]
            )

            if original_count != reranked_count:
                raise RuntimeError(
                    "El número de chunks ha cambiado durante "
                    f"el reranking de {result.get('question_id')}. "
                    f"Originales: {original_count}. "
                    f"Reordenados: {reranked_count}."
                )

            output_results.append(reranked_result)

            # Registrar el progreso cada 10 preguntas.
            if index % 10 == 0 or index == len(results):
                logger.info(
                    f"Preguntas procesadas: {index}/{len(results)}"
                    f" | Tiempo acumulado de inferencia: "
                    f"{total_inference_seconds:.2f} s"
                )

        except Exception:
            logger.exception(
                f"Error durante el reranking de "
                f"{result.get('question_id')}"
            )
            raise

    # --------------------------------------------------------
    # 9. GUARDAR RESULTADOS
    # --------------------------------------------------------

    save_results(
        output_file=output_file,
        results=output_results,
    )

    # --------------------------------------------------------
    # 10. RESUMEN FINAL
    # --------------------------------------------------------

    total_seconds = time.perf_counter() - start_time

    total_reranked_chunks = sum(
        len(result["retrieved_chunks"])
        for result in output_results
    )

    logger.info("=" * 70)
    logger.info("RERANKING FINALIZADO")
    logger.info("=" * 70)

    logger.info(
        f"Preguntas procesadas:  {len(output_results)}"
    )

    logger.info(
        f"Chunks originales:     {total_chunks}"
    )

    logger.info(
        f"Chunks reordenados:    {total_reranked_chunks}"
    )

    logger.info(
        f"Tiempo de carga del modelo: "
        f"{model_load_seconds:.2f} s"
    )

    logger.info(
        f"Tiempo de inferencia:  "
        f"{total_inference_seconds:.2f} s"
    )

    logger.info(
        f"Tiempo medio/pregunta: "
        f"{total_inference_seconds / len(results):.4f} s"
    )

    if total_reranked_chunks > 0:
        logger.info(
            f"Tiempo medio/chunk:    "
            f"{total_inference_seconds / total_reranked_chunks:.4f} s"
        )

    logger.info(
        f"Tiempo total:          {total_seconds:.2f} s"
    )

    logger.info(f"Archivo de salida:     {output_file}")
    logger.info(f"Archivo de log:        {log_file}")

    logger.info("=" * 70)

# ============================================================
# PUNTO DE ENTRADA
# ============================================================

if __name__ == "__main__":
    main()