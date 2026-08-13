from __future__ import annotations

import csv
import json

from PIL import Image, ImageDraw

from beyond_ocr_accuracy.ocr.audit import (
    build_ocr_audit,
    compute_ocr_metrics,
)
from beyond_ocr_accuracy.utils import read_jsonl, write_jsonl


def _prediction(
    query_id: str,
    gold_doc_id: str,
    ranked_doc_ids: list[str],
    system: str,
) -> dict:
    return {
        "query_id": query_id,
        "gold_doc_id": gold_doc_id,
        "question": f"What is on {gold_doc_id}?",
        "system": system,
        "hits": [
            {
                "query_id": query_id,
                "doc_id": doc_id,
                "score": float(len(ranked_doc_ids) - rank),
                "rank": rank,
                "metadata": {},
            }
            for rank, doc_id in enumerate(ranked_doc_ids, start=1)
        ],
    }


def test_compute_ocr_metrics_counts_character_word_and_numeric_errors() -> None:
    metrics = compute_ocr_metrics("Total 100", "Total 10")

    assert metrics["character_edits"] == 1
    assert metrics["word_edits"] == 1
    assert metrics["character_error_rate"] == 1 / 9
    assert metrics["word_error_rate"] == 0.5
    assert metrics["token_coverage"] == 0.5
    assert metrics["numeric_token_accuracy"] == 0.0


def test_build_ocr_audit_is_deterministic_and_writes_annotation_gate(
    tmp_path,
) -> None:
    corpus_path = tmp_path / "corpus.jsonl"
    text_path = tmp_path / "text.jsonl"
    visual_path = tmp_path / "visual.jsonl"
    records = []
    text_predictions = []
    visual_predictions = []
    for index in range(6):
        page_id = f"page-{index}"
        image_path = tmp_path / f"{page_id}.png"
        image = Image.new("L", (160, 100), color=255)
        draw = ImageDraw.Draw(image)
        for line in range(index + 1):
            draw.line((5, 10 + line * 10, 150, 10 + line * 10), fill=0)
        image.save(image_path)
        records.append(
            {
                "example_id": f"q{index}",
                "document_id": page_id,
                "page_id": page_id,
                "image_path": str(image_path),
                "question": (
                    "What is the table total?" if index % 2 == 0 else "Who signed the letter?"
                ),
                "ocr_text": (
                    f"Table total {index * 100}" if index % 2 == 0 else "Signed by Example Person"
                ),
                "answers": ["answer"],
                "source_dataset": "fixture",
            }
        )
        wrong = f"page-{(index + 1) % 6}"
        text_predictions.append(_prediction(f"q{index}", page_id, [wrong, page_id], "BM25"))
        visual_predictions.append(_prediction(f"q{index}", page_id, [page_id, wrong], "ColQwen"))
    write_jsonl(corpus_path, records)
    write_jsonl(text_path, text_predictions)
    write_jsonl(visual_path, visual_predictions)
    config = {
        "experiment": {"seed": 7},
        "ocr_audit": {
            "corpus_jsonl": str(corpus_path),
            "text_predictions_path": str(text_path),
            "visual_predictions_path": str(visual_path),
            "sample_size": 4,
            "seed": 7,
            "diagnostic_k": 1,
            "double_code_fraction": 0.5,
            "visual_only_target": 2,
            "independent_ocr_engine": "PaddleOCR",
            "manifest_jsonl_path": str(tmp_path / "audit.jsonl"),
            "annotation_csv_path": str(tmp_path / "annotations.csv"),
            "summary_path": str(tmp_path / "summary.json"),
            "instructions_path": str(tmp_path / "instructions.md"),
        },
    }

    first = build_ocr_audit(config, project_root=tmp_path)
    first_ids = [
        record["page_id"] for record in read_jsonl(config["ocr_audit"]["manifest_jsonl_path"])
    ]
    second = build_ocr_audit(config, project_root=tmp_path)
    second_ids = [
        record["page_id"] for record in read_jsonl(config["ocr_audit"]["manifest_jsonl_path"])
    ]

    assert first_ids == second_ids
    assert len(first_ids) == 4
    assert first["double_code_pages"] == 2
    assert first["annotation_gate"]["status"] == ("blocked_pending_human_transcription")
    assert second["selected_distribution"]["visual_only_top5_page"]["True"] >= 2
    assert set(second["selected_distribution"]["numeric_density_bin"]) <= {"low", "medium", "high"}
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["source_sha256"]["corpus"]
    with (tmp_path / "annotations.csv").open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    assert sum(row["double_code_required"] == "True" for row in rows) == 2
    assert all(row["numeric_density_bin"] for row in rows)
    assert (tmp_path / "instructions.md").exists()
