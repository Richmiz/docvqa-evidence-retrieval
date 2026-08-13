from __future__ import annotations

import argparse

from beyond_ocr_accuracy.config import load_config
from beyond_ocr_accuracy.data.load_datasets import load_normalized_records
from beyond_ocr_accuracy.utils import write_jsonl


def build_split(config_path: str) -> str:
    config = load_config(config_path)
    output_path = config["dataset"]["output_jsonl"]
    document_records = load_normalized_records(config)
    write_jsonl(output_path, (record.to_dict() for record in document_records))
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a normalized JSONL dataset split.")
    parser.add_argument("--config", required=True, help="Path to an experiment YAML file.")
    args = parser.parse_args()

    output_path = build_split(args.config)
    print(f"Wrote normalized split to {output_path}")


if __name__ == "__main__":
    main()
