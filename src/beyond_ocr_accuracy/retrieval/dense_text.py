from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from beyond_ocr_accuracy.config import load_config
from beyond_ocr_accuracy.retrieval.text_knn import (
    run_embedding_retrieval_config,
)

DEFAULT_SYSTEM_NAME = "BGE-M3 dense OCR-text retrieval"


def run_dense_text(config_path: str | Path) -> dict[str, Any]:
    config = load_config(config_path)
    return run_dense_text_config(config)


def run_dense_text_config(config: dict[str, Any]) -> dict[str, Any]:
    retrieval_config = config["dense_text_retrieval"]
    return run_embedding_retrieval_config(
        config,
        section_name="dense_text_retrieval",
        system_name=str(retrieval_config.get("system_name", DEFAULT_SYSTEM_NAME)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build and evaluate a strong dense OCR-text retriever."
    )
    parser.add_argument("--config", required=True, help="Study YAML config path.")
    args = parser.parse_args()
    print(json.dumps(run_dense_text(args.config), indent=2))


if __name__ == "__main__":
    main()
