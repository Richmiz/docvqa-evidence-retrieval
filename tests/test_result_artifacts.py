from __future__ import annotations

import json
from pathlib import Path

from beyond_ocr_accuracy.analysis.result_artifacts import (
    build_failure_examples,
    build_qwen_bucket_table,
    build_top5_bucket_table,
)


def test_build_top5_bucket_table_uses_text_visual_labels(tmp_path: Path) -> None:
    diagnostics_path = tmp_path / "reports/tables/diagnostics.csv"
    diagnostics_path.parent.mkdir(parents=True)
    diagnostics_path.write_text(
        "section,queries_compared,both_top5_hit,text_only_top5_hit,"
        "visual_only_top5_hit,neither_top5_hit\n"
        "text_vs_visual_top5,10,3,1,4,2\n",
        encoding="utf-8",
    )
    config = {"visual_retrieval": {"diagnostics_path": "reports/tables/diagnostics.csv"}}

    frame = build_top5_bucket_table(config, tmp_path)

    assert frame["bucket"].tolist() == [
        "Text-only hit",
        "Visual-only hit",
        "Both hit",
        "Neither hit",
    ]
    assert frame["queries"].tolist() == [1, 4, 3, 2]
    assert frame.loc[1, "share"] == 0.4


def test_build_qwen_bucket_table_summarizes_each_source(tmp_path: Path) -> None:
    answers_path = tmp_path / "data/predictions/answers.jsonl"
    _write_jsonl(
        answers_path,
        [
            {
                "bucket": "colqwen_only",
                "source_system": "ColQwen retrieved page",
                "retrieved_is_gold": True,
                "exact_match": 1.0,
                "token_f1": 1.0,
                "anls": 1.0,
                "numeric_relaxed_accuracy": 0.0,
                "generation_seconds": 2.0,
            },
            {
                "bucket": "colqwen_only",
                "source_system": "ColQwen retrieved page",
                "retrieved_is_gold": False,
                "exact_match": 0.0,
                "token_f1": 0.0,
                "anls": 0.0,
                "numeric_relaxed_accuracy": 0.0,
                "generation_seconds": 4.0,
            },
        ],
    )
    config = {"generation": {"answers_path": "data/predictions/answers.jsonl"}}

    frame = build_qwen_bucket_table(config, tmp_path)

    assert frame.iloc[0]["bucket"] == "Visual-only hit"
    assert frame.iloc[0]["rows"] == 2
    assert frame.iloc[0]["retrieved_is_gold_rate"] == 0.5
    assert frame.iloc[0]["avg_generation_seconds"] == 3.0


def test_build_failure_examples_selects_requested_categories(tmp_path: Path) -> None:
    config = {
        "experiment": {"name": "demo"},
        "dataset": {"output_jsonl": "data/processed/examples.jsonl"},
        "ocr": {"output_jsonl": "data/processed/examples.jsonl"},
        "text_retrieval": {"predictions_path": "data/predictions/text.jsonl"},
        "visual_retrieval": {"predictions_path": "data/predictions/visual.jsonl"},
        "generation": {"answers_path": "data/predictions/answers.jsonl"},
    }
    _write_jsonl(
        tmp_path / "data/processed/examples.jsonl",
        [
            {
                "example_id": "q-ocr",
                "question": "Who is the editor?",
                "answers": ["Barbara Gibson"],
                "page_id": "gold-ocr",
                "image_path": "gold.png",
                "ocr_text": "BIOMEDICAL PERSPECTIVES 88888 888",
            }
        ],
    )
    _write_jsonl(
        tmp_path / "data/predictions/text.jsonl",
        [
            {
                "query_id": "q-ocr",
                "gold_doc_id": "gold-ocr",
                "question": "Who is the editor?",
                "hits": [{"doc_id": "wrong", "rank": 1}],
            }
        ],
    )
    _write_jsonl(
        tmp_path / "data/predictions/visual.jsonl",
        [
            {
                "query_id": "q-ocr",
                "gold_doc_id": "gold-ocr",
                "question": "Who is the editor?",
                "hits": [{"doc_id": "gold-ocr", "rank": 1}],
            }
        ],
    )
    _write_jsonl(
        tmp_path / "data/predictions/answers.jsonl",
        [
            _answer_row("q-wrong", "neither_hit", "Hybrid retrieved page", False),
            _answer_row(
                "q-table",
                "both_hit",
                "Gold/oracle page",
                True,
                question="Which item quantity is 25?",
                answer="C",
            ),
            _answer_row(
                "q-reason",
                "both_hit",
                "Gold/oracle page",
                True,
                question="Is this a pre-sleeved promotion?",
                gold_answers=["No"],
                answer="Yes",
            ),
        ],
    )

    rows = build_failure_examples(config, tmp_path)

    assert {row["category"] for row in rows} == {
        "OCR failure",
        "Wrong-page retrieval",
        "Layout/table confusion",
        "Qwen reasoning/reading error",
    }
    ocr_row = next(row for row in rows if row["category"] == "OCR failure")
    assert ocr_row["bucket"] == "Visual-only hit"
    assert "888" in ocr_row["ocr_snippet"]


def _answer_row(
    query_id: str,
    bucket: str,
    source_system: str,
    retrieved_is_gold: bool,
    *,
    question: str = "What is the Venue Owner Name?",
    gold_answers: list[str] | None = None,
    answer: str = "Wrong answer",
) -> dict:
    return {
        "query_id": query_id,
        "bucket": bucket,
        "source_system": source_system,
        "question": question,
        "gold_answers": gold_answers or ["Gold answer"],
        "gold_doc_id": "gold",
        "retrieved_doc_id": "gold" if retrieved_is_gold else "wrong",
        "retrieved_is_gold": retrieved_is_gold,
        "image_path": "page.png",
        "answer": answer,
        "exact_match": 0.0,
        "token_f1": 0.0,
        "anls": 0.0,
        "numeric_relaxed_accuracy": 0.0,
        "generation_seconds": 1.0,
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
