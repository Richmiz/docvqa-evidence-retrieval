from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from beyond_ocr_accuracy.config import load_config
from beyond_ocr_accuracy.utils import read_jsonl, write_jsonl

NUMERIC_TOKEN_PATTERN = re.compile(r"[-+]?\d[\d,.:/%-]*")
TOKEN_PATTERN = re.compile(r"\w+", flags=re.UNICODE)
TABLE_FORM_TERMS = (
    "table",
    "row",
    "column",
    "form",
    "invoice",
    "statement",
    "schedule",
    "application",
    "account",
    "subtotal",
    "balance",
    "quantity",
)


def build_ocr_audit(
    config: dict[str, Any],
    *,
    project_root: str | Path = ".",
) -> dict[str, Any]:
    audit = config["ocr_audit"]
    root = Path(project_root).resolve()
    corpus_path = _resolve(root, audit["corpus_jsonl"])
    text_path = _resolve(root, audit["text_predictions_path"])
    visual_path = _resolve(root, audit["visual_predictions_path"])
    sample_size = int(audit.get("sample_size", 300))
    seed = int(audit.get("seed", config["experiment"].get("seed", 42)))
    top_k = int(audit.get("diagnostic_k", 5))
    double_code_fraction = float(audit.get("double_code_fraction", 0.20))
    visual_only_target = int(audit.get("visual_only_target", sample_size // 3))

    if sample_size < 1:
        raise ValueError("OCR audit sample_size must be positive")
    if not 0 <= double_code_fraction <= 1:
        raise ValueError("double_code_fraction must be between zero and one")

    corpus = read_jsonl(corpus_path)
    if sample_size > len(corpus):
        raise ValueError(f"OCR audit sample_size={sample_size} exceeds corpus size={len(corpus)}")
    visual_only_pages, diagnostic_counts = _visual_only_pages(
        read_jsonl(text_path),
        read_jsonl(visual_path),
        top_k=top_k,
    )
    pages = [
        _page_features(
            record,
            root=root,
            visual_only_pages=visual_only_pages,
        )
        for record in corpus
    ]
    _assign_quantile_bins(pages, "ocr_token_count", "text_length_bin")
    _assign_quantile_bins(
        pages,
        "visual_complexity_score",
        "visual_complexity_bin",
    )
    _assign_quantile_bins(pages, "numeric_token_density", "numeric_density_bin")
    selected = _balanced_sample(
        pages,
        sample_size=sample_size,
        seed=seed,
        visual_only_target=visual_only_target,
    )
    double_code_count = int(round(sample_size * double_code_fraction))
    double_coded_ids = {
        page["page_id"]
        for page in sorted(
            selected,
            key=lambda page: _stable_rank(seed + 1, page["page_id"]),
        )[:double_code_count]
    }
    records = []
    for index, page in enumerate(selected, start=1):
        records.append(
            {
                "audit_id": f"ocr-audit-{index:04d}",
                **page,
                "double_code_required": page["page_id"] in double_coded_ids,
                "annotation_status": "pending",
                "reference_region": "",
                "reference_transcription": "",
                "annotator_1": "",
                "annotator_2": "",
                "annotator_2_transcription": "",
                "adjudicated_transcription": "",
                "independent_ocr_engine": str(audit.get("independent_ocr_engine", "PaddleOCR")),
                "independent_ocr_text": "",
                "annotation_notes": "",
            }
        )

    manifest_path = _resolve(root, audit["manifest_jsonl_path"])
    annotation_path = _resolve(root, audit["annotation_csv_path"])
    summary_path = _resolve(root, audit["summary_path"])
    instructions_path = _resolve(root, audit["instructions_path"])
    write_jsonl(manifest_path, records)
    _write_annotation_csv(records, annotation_path)
    _write_instructions(instructions_path, records, audit)

    summary = {
        "algorithm_version": "ocr-audit-balanced-greedy-v2",
        "seed": seed,
        "sample_size": sample_size,
        "corpus_pages": len(corpus),
        "diagnostic_k": top_k,
        "double_code_fraction": double_code_fraction,
        "double_code_pages": double_code_count,
        "visual_only_target": min(visual_only_target, len(visual_only_pages)),
        "source_sha256": {
            "corpus": _sha256(corpus_path),
            "text_predictions": _sha256(text_path),
            "visual_predictions": _sha256(visual_path),
        },
        "diagnostic_query_counts": diagnostic_counts,
        "selected_distribution": _selected_distribution(records),
        "annotation_gate": {
            "status": "blocked_pending_human_transcription",
            "required_completed_pages": sample_size,
            "required_double_coded_pages": double_code_count,
            "metrics_blocked": [
                "character_error_rate",
                "word_error_rate",
                "token_coverage",
                "numeric_token_accuracy",
                "reading_order_indicators",
                "empirical_corruption_levels",
            ],
        },
        "outputs": {
            "manifest_jsonl": str(manifest_path),
            "annotation_csv": str(annotation_path),
            "summary": str(summary_path),
            "instructions": str(instructions_path),
        },
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def compute_ocr_metrics(
    reference: str,
    hypothesis: str,
) -> dict[str, float | int]:
    reference_normalized = _normalize_transcription(reference)
    hypothesis_normalized = _normalize_transcription(hypothesis)
    reference_characters = list(reference_normalized)
    hypothesis_characters = list(hypothesis_normalized)
    reference_tokens = TOKEN_PATTERN.findall(reference_normalized)
    hypothesis_tokens = TOKEN_PATTERN.findall(hypothesis_normalized)
    reference_numeric = NUMERIC_TOKEN_PATTERN.findall(reference_normalized)
    hypothesis_numeric = NUMERIC_TOKEN_PATTERN.findall(hypothesis_normalized)

    character_edits = _levenshtein(
        reference_characters,
        hypothesis_characters,
    )
    word_edits = _levenshtein(reference_tokens, hypothesis_tokens)
    token_overlap = sum((Counter(reference_tokens) & Counter(hypothesis_tokens)).values())
    numeric_overlap = sum((Counter(reference_numeric) & Counter(hypothesis_numeric)).values())
    return {
        "reference_characters": len(reference_characters),
        "reference_words": len(reference_tokens),
        "reference_numeric_tokens": len(reference_numeric),
        "character_edits": character_edits,
        "word_edits": word_edits,
        "character_error_rate": character_edits / max(len(reference_characters), 1),
        "word_error_rate": word_edits / max(len(reference_tokens), 1),
        "token_coverage": token_overlap / max(len(reference_tokens), 1),
        "numeric_token_accuracy": numeric_overlap / max(len(reference_numeric), 1),
    }


def evaluate_completed_annotations(
    annotation_csv: str | Path,
    output_csv: str | Path,
    *,
    hypothesis_column: str,
) -> dict[str, Any]:
    with Path(annotation_csv).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    evaluated = []
    pending = []
    for row in rows:
        reference = (
            row.get("adjudicated_transcription") or row.get("reference_transcription") or ""
        ).strip()
        hypothesis = (row.get(hypothesis_column) or "").strip()
        if not reference or not hypothesis:
            pending.append(str(row.get("audit_id", "")))
            continue
        evaluated.append(
            {
                "audit_id": row["audit_id"],
                "page_id": row["page_id"],
                "hypothesis_column": hypothesis_column,
                **compute_ocr_metrics(reference, hypothesis),
            }
        )
    output = Path(output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_rows_csv(evaluated, output)
    metric_names = (
        "character_error_rate",
        "word_error_rate",
        "token_coverage",
        "numeric_token_accuracy",
    )
    return {
        "evaluated_pages": len(evaluated),
        "pending_pages": len(pending),
        "pending_audit_ids": pending,
        "macro_metrics": {
            metric: float(np.mean([row[metric] for row in evaluated])) if evaluated else None
            for metric in metric_names
        },
        "output_csv": str(output),
    }


def _page_features(
    record: dict[str, Any],
    *,
    root: Path,
    visual_only_pages: set[str],
) -> dict[str, Any]:
    page_id = str(record.get("page_id") or record.get("document_id") or "")
    if not page_id:
        raise ValueError("Canonical corpus record is missing page_id")
    text = str(record.get("ocr_text") or "")
    question = str(record.get("question") or "")
    image_path = _resolve(root, str(record.get("image_path") or ""))
    image_metrics = _image_metrics(image_path)
    tokens = TOKEN_PATTERN.findall(text)
    numeric_tokens = NUMERIC_TOKEN_PATTERN.findall(text)
    layout_text = f"{question}\n{text}".lower()
    layout_stratum = (
        "table_form" if any(term in layout_text for term in TABLE_FORM_TERMS) else "prose_other"
    )
    return {
        "page_id": page_id,
        "example_id": str(record.get("example_id") or ""),
        "document_id": str(record.get("document_id") or ""),
        "image_path": str(record.get("image_path") or ""),
        "question": question,
        "provided_ocr_text": text,
        "ocr_character_count": len(text),
        "ocr_token_count": len(tokens),
        "numeric_token_count": len(numeric_tokens),
        "numeric_token_density": len(numeric_tokens) / max(len(tokens), 1),
        "has_numeric_content": bool(numeric_tokens),
        "layout_stratum": layout_stratum,
        "visual_only_top5_page": page_id in visual_only_pages,
        **image_metrics,
    }


def _image_metrics(path: Path) -> dict[str, float | int]:
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("OpenCV is required to build the OCR audit") from error
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not read audit image: {path}")
    height, width = image.shape
    longest = max(height, width)
    if longest > 1024:
        scale = 1024 / longest
        image = cv2.resize(
            image,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    histogram = np.bincount(image.ravel(), minlength=256).astype(np.float64)
    probabilities = histogram[histogram > 0] / histogram.sum()
    entropy = float(-np.sum(probabilities * np.log2(probabilities)) / 8.0)
    edges = cv2.Canny(image, 100, 200)
    edge_density = float(np.mean(edges > 0))
    complexity = 0.7 * entropy + 0.3 * min(edge_density * 5.0, 1.0)
    megapixels = max((height * width) / 1_000_000, 1e-9)
    return {
        "image_width": int(width),
        "image_height": int(height),
        "image_entropy_normalized": entropy,
        "edge_density": edge_density,
        "visual_complexity_score": complexity,
        "ocr_tokens_per_megapixel": 0.0,
        "_image_megapixels": megapixels,
    }


def _assign_quantile_bins(
    pages: list[dict[str, Any]],
    value_key: str,
    bin_key: str,
) -> None:
    ordered = sorted(
        pages,
        key=lambda page: (float(page[value_key]), str(page["page_id"])),
    )
    total = len(ordered)
    for index, page in enumerate(ordered):
        if index < total / 3:
            label = "low"
        elif index < 2 * total / 3:
            label = "medium"
        else:
            label = "high"
        page[bin_key] = label
        if value_key == "ocr_token_count":
            value = float(page[value_key])
            megapixels = float(page.pop("_image_megapixels"))
            page["ocr_tokens_per_megapixel"] = value / megapixels


def _balanced_sample(
    pages: list[dict[str, Any]],
    *,
    sample_size: int,
    seed: int,
    visual_only_target: int,
) -> list[dict[str, Any]]:
    available_visual_only = sum(int(page["visual_only_top5_page"]) for page in pages)
    target_visual_only = min(visual_only_target, available_visual_only)
    targets: dict[str, int] = {}
    for field in ("text_length_bin", "visual_complexity_bin", "numeric_density_bin"):
        for value in ("low", "medium", "high"):
            targets[f"{field}:{value}"] = math.ceil(sample_size / 3)
    for value in ("table_form", "prose_other"):
        targets[f"layout_stratum:{value}"] = math.ceil(sample_size / 2)
    targets["visual_only_top5_page:True"] = target_visual_only
    targets["visual_only_top5_page:False"] = sample_size - target_visual_only

    selected: list[dict[str, Any]] = []
    remaining = list(pages)
    counts: Counter[str] = Counter()
    while len(selected) < sample_size:
        best_index = max(
            range(len(remaining)),
            key=lambda index: (
                _deficit_score(remaining[index], targets, counts),
                -_stable_rank(seed, remaining[index]["page_id"]),
            ),
        )
        page = remaining.pop(best_index)
        selected.append(page)
        counts.update(_sampling_categories(page))
    return selected


def _sampling_categories(page: dict[str, Any]) -> tuple[str, ...]:
    return (
        f"text_length_bin:{page['text_length_bin']}",
        f"visual_complexity_bin:{page['visual_complexity_bin']}",
        f"numeric_density_bin:{page['numeric_density_bin']}",
        f"layout_stratum:{page['layout_stratum']}",
        f"visual_only_top5_page:{page['visual_only_top5_page']}",
    )


def _deficit_score(
    page: dict[str, Any],
    targets: dict[str, int],
    counts: Counter[str],
) -> float:
    score = 0.0
    for category in _sampling_categories(page):
        target = targets[category]
        score += max(target - counts[category], 0) / max(target, 1)
    return score


def _visual_only_pages(
    text_rows: list[dict[str, Any]],
    visual_rows: list[dict[str, Any]],
    *,
    top_k: int,
) -> tuple[set[str], dict[str, int]]:
    text_by_query = _rows_by_query(text_rows, "text")
    visual_by_query = _rows_by_query(visual_rows, "visual")
    if set(text_by_query) != set(visual_by_query):
        raise ValueError("Text and visual audit prediction query sets differ")
    pages: set[str] = set()
    counts = Counter()
    for query_id, text_row in text_by_query.items():
        visual_row = visual_by_query[query_id]
        gold = str(text_row["gold_doc_id"])
        if gold != str(visual_row["gold_doc_id"]):
            raise ValueError(f"Gold page mismatch for audit query {query_id}")
        text_correct = gold in {str(hit["doc_id"]) for hit in text_row["hits"][:top_k]}
        visual_correct = gold in {str(hit["doc_id"]) for hit in visual_row["hits"][:top_k]}
        if text_correct and visual_correct:
            counts["both"] += 1
        elif text_correct:
            counts["text_only"] += 1
        elif visual_correct:
            counts["visual_only"] += 1
            pages.add(gold)
        else:
            counts["neither"] += 1
    return pages, dict(counts)


def _rows_by_query(
    rows: list[dict[str, Any]],
    label: str,
) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        query_id = str(row.get("query_id") or "")
        if not query_id:
            raise ValueError(f"{label} audit predictions contain a blank query ID")
        if query_id in indexed:
            raise ValueError(f"{label} audit predictions duplicate {query_id}")
        indexed[query_id] = row
    return indexed


def _selected_distribution(records: list[dict[str, Any]]) -> dict[str, Any]:
    fields = (
        "text_length_bin",
        "visual_complexity_bin",
        "numeric_density_bin",
        "layout_stratum",
        "has_numeric_content",
        "visual_only_top5_page",
        "double_code_required",
    )
    return {field: dict(Counter(str(record[field]) for record in records)) for field in fields}


def _write_annotation_csv(
    records: list[dict[str, Any]],
    path: Path,
) -> None:
    preferred = [
        "audit_id",
        "page_id",
        "image_path",
        "question",
        "text_length_bin",
        "visual_complexity_bin",
        "numeric_density_bin",
        "layout_stratum",
        "has_numeric_content",
        "visual_only_top5_page",
        "double_code_required",
        "provided_ocr_text",
        "reference_region",
        "reference_transcription",
        "annotator_1",
        "annotator_2",
        "annotator_2_transcription",
        "adjudicated_transcription",
        "independent_ocr_engine",
        "independent_ocr_text",
        "annotation_status",
        "annotation_notes",
    ]
    additional = sorted(set(records[0]) - set(preferred))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*preferred, *additional])
        writer.writeheader()
        writer.writerows(records)


def _write_rows_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_instructions(
    path: Path,
    records: list[dict[str, Any]],
    config: dict[str, Any],
) -> None:
    double_coded = sum(int(record["double_code_required"]) for record in records)
    text = f"""# DocVQA OCR Audit Annotation Instructions

## Scope

Annotate all {len(records)} selected pages. Transcribe only the visible region
defined in `reference_region`. The default region is the complete page unless
the answer-bearing content cannot be transcribed reliably within the study
budget. Any region restriction must be described before transcription.

## Transcription rules

1. Preserve reading order, line breaks, punctuation, capitalization, and digits.
2. Do not silently correct spelling, OCR-like artifacts visible in the source,
   or document grammar.
3. Mark illegible spans as `[ILLEGIBLE]`; never guess.
4. Enter the primary transcription in `reference_transcription`.
5. Set `annotation_status` to `complete` only after checking the image again.
6. Record uncertainty and region exceptions in `annotation_notes`.

## Double coding and adjudication

{double_coded} pages have `double_code_required=True`. A second annotator must
work independently and enter `annotator_2_transcription`. Disagreements must be
resolved into `adjudicated_transcription`; do not overwrite either original.

## Independent OCR

The planned independent engine is
`{config.get("independent_ocr_engine", "PaddleOCR")}`. Its output belongs in
`independent_ocr_text`. Human transcriptions must be completed without seeing
either OCR system's output beyond the locked provided-OCR column.

## Completion gate

CER, WER, token coverage, numeric-token accuracy, and empirical corruption
levels must not be reported until every required transcription and adjudication
is complete.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _levenshtein(reference: list[str], hypothesis: list[str]) -> int:
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for row, reference_item in enumerate(reference, start=1):
        current = [row]
        for column, hypothesis_item in enumerate(hypothesis, start=1):
            current.append(
                min(
                    current[column - 1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + int(reference_item != hypothesis_item),
                )
            )
        previous = current
    return previous[-1]


def _normalize_transcription(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(normalized.split())


def _stable_rank(seed: int, value: str) -> int:
    digest = hashlib.sha256(f"{seed}:{value}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(str(value).replace("\\", "/"))
    if path.is_absolute():
        return path
    return root / path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the stratified human-verified OCR audit package."
    )
    parser.add_argument(
        "--config",
        default="configs/docvqa_development.yaml",
    )
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    summary = build_ocr_audit(
        load_config(config_path),
        project_root=config_path.parent.parent,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
