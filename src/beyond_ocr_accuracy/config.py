from __future__ import annotations

from pathlib import Path
from typing import Any

from beyond_ocr_accuracy.utils import load_yaml

REQUIRED_DATASET_KEYS = ("id", "split", "output_jsonl")
REQUIRED_TEXT_RETRIEVAL_KEYS = ("model_name", "top_k", "predictions_path")
REQUIRED_DOCUMENT_SPLIT_KEYS = (
    "input_jsonl",
    "query_manifest_path",
    "corpus_manifest_path",
    "development_queries_path",
    "final_test_queries_path",
    "corpus_jsonl_path",
    "summary_path",
)
REQUIRED_BM25_RETRIEVAL_KEYS = ("top_k", "predictions_path", "metrics_path")
REQUIRED_DENSE_RETRIEVAL_KEYS = ("model_name", "top_k", "predictions_path", "metrics_path")
REQUIRED_HYBRID_RETRIEVAL_KEYS = (
    "text_predictions_path",
    "visual_predictions_path",
    "candidate_depth",
    "top_k",
    "rrf_k_values",
    "rrf_text_weights",
    "rrf_tuning_path",
    "rrf_predictions_path",
    "rrf_metrics_path",
    "normalized_score_tuning_path",
    "normalized_score_predictions_path",
    "normalized_score_metrics_path",
    "locked_config_path",
)


REQUIRED_OCR_AUDIT_KEYS = (
    "corpus_jsonl",
    "text_predictions_path",
    "visual_predictions_path",
    "sample_size",
    "manifest_jsonl_path",
    "annotation_csv_path",
    "summary_path",
    "instructions_path",
)


def load_config(path: str | Path) -> dict[str, Any]:
    config = load_yaml(path)
    validate_config(config, path)
    return config


def validate_config(config: dict[str, Any], path: str | Path = "<config>") -> None:
    missing_sections = [
        section
        for section in ("experiment", "dataset", "text_retrieval")
        if not isinstance(config.get(section), dict)
    ]
    if missing_sections:
        joined = ", ".join(missing_sections)
        raise ValueError(f"Missing required config section(s) in {path}: {joined}")

    _require_keys(config["dataset"], REQUIRED_DATASET_KEYS, "dataset", path)
    _require_keys(config["text_retrieval"], REQUIRED_TEXT_RETRIEVAL_KEYS, "text_retrieval", path)
    if "document_split" in config:
        document_split = config["document_split"]
        if not isinstance(document_split, dict):
            raise ValueError(f"document_split must be a mapping in {path}")
        _require_keys(
            document_split,
            REQUIRED_DOCUMENT_SPLIT_KEYS,
            "document_split",
            path,
        )
    if "bm25_retrieval" in config:
        _require_keys(
            config["bm25_retrieval"],
            REQUIRED_BM25_RETRIEVAL_KEYS,
            "bm25_retrieval",
            path,
        )
    if "dense_text_retrieval" in config:
        _require_keys(
            config["dense_text_retrieval"],
            REQUIRED_DENSE_RETRIEVAL_KEYS,
            "dense_text_retrieval",
            path,
        )
    if "hybrid_retrieval" in config:
        _require_keys(
            config["hybrid_retrieval"],
            REQUIRED_HYBRID_RETRIEVAL_KEYS,
            "hybrid_retrieval",
            path,
        )

    if "ocr_audit" in config:
        _require_keys(
            config["ocr_audit"],
            REQUIRED_OCR_AUDIT_KEYS,
            "ocr_audit",
            path,
        )


def _require_keys(
    section: dict[str, Any],
    required_keys: tuple[str, ...],
    section_name: str,
    path: str | Path,
) -> None:
    missing = [key for key in required_keys if key not in section]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"Missing required {section_name} key(s) in {path}: {joined}")
