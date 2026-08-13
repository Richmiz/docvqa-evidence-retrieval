from __future__ import annotations

import json
from pathlib import Path

import pytest

from beyond_ocr_accuracy.generation.qwen_answers import (
    BM25_SOURCE_SYSTEM,
    COLQWEN_SOURCE_SYSTEM,
    ORACLE_SOURCE_SYSTEM,
    RRF_SOURCE_SYSTEM,
    create_generation_jobs,
)
from beyond_ocr_accuracy.generation.runner import (
    FINAL_SOURCE_ORDER,
    _validate_existing_answers,
    build_run_summary,
    select_manifest_rows,
)
from beyond_ocr_accuracy.schema import DocumentExample


def _prediction(query_id: str, gold_doc_id: str, top_doc_id: str) -> dict:
    return {
        "query_id": query_id,
        "gold_doc_id": gold_doc_id,
        "question": "Question?",
        "hits": [{"doc_id": top_doc_id, "rank": 1, "score": 1.0}],
    }


def test_feasibility_selects_first_25_locked_sample_ranks():
    rows = [{"query_id": f"q{rank}", "sample_rank": str(rank)} for rank in range(30, 0, -1)]

    selected = select_manifest_rows(rows, mode="feasibility", pilot_queries=25)

    assert [int(row["sample_rank"]) for row in selected] == list(range(1, 26))


def test_final_job_roster_uses_bm25_rrf_and_retrieval_bucket(tmp_path: Path):
    documents = [
        DocumentExample(
            "q1",
            "Question?",
            ["answer"],
            page_id="gold",
            image_path="gold.png",
        ),
        DocumentExample("bm25", "Evidence", page_id="bm25", image_path="bm25.png"),
        DocumentExample("visual", "Evidence", page_id="visual", image_path="visual.png"),
        DocumentExample("rrf", "Evidence", page_id="rrf", image_path="rrf.png"),
    ]
    manifest = [
        {
            "query_id": "q1",
            "gold_doc_id": "gold",
            "retrieval_bucket": "neither_hit",
        }
    ]

    jobs = create_generation_jobs(
        manifest,
        documents,
        [_prediction("q1", "gold", "bm25")],
        [_prediction("q1", "gold", "visual")],
        [_prediction("q1", "gold", "rrf")],
        project_root=tmp_path,
        run_id="run",
        prompt_hash="prompt",
        text_source_system=BM25_SOURCE_SYSTEM,
        hybrid_source_system=RRF_SOURCE_SYSTEM,
    )

    assert [job["source_system"] for job in jobs] == [
        BM25_SOURCE_SYSTEM,
        COLQWEN_SOURCE_SYSTEM,
        RRF_SOURCE_SYSTEM,
        ORACLE_SOURCE_SYSTEM,
    ]
    assert {job["bucket"] for job in jobs} == {"neither_hit"}


def test_feasibility_summary_uses_per_source_medians(tmp_path: Path):
    answer_path = tmp_path / "answers.jsonl"
    answer_path.write_text(json.dumps({"saved": True}) + "\n", encoding="utf-8")
    metric_path = tmp_path / "metrics.csv"
    rows = []
    for source_index, source in enumerate(FINAL_SOURCE_ORDER, start=1):
        for query_index, seconds in enumerate(
            [source_index * 10.0, source_index * 20.0],
            start=1,
        ):
            rows.append(
                {
                    "query_id": f"q{query_index}",
                    "source_system": source,
                    "generation_seconds": seconds,
                }
            )

    summary = build_run_summary(
        rows,
        mode="feasibility",
        selected_queries=2,
        total_main_queries=1000,
        practical_concurrency=1,
        run_id="run",
        prompt_hash="prompt",
        config_sha256="config",
        manifest_sha256="manifest",
        answer_path=answer_path,
        metric_path=metric_path,
        project_root=tmp_path,
        device_summary={"cuda:0": 1},
        precision_summary={"load_in_4bit": True},
        metric_rows=[],
    )

    expected_source_medians = [15.0, 30.0, 45.0, 60.0]
    observed = [
        summary["source_timing"][source]["median_seconds_per_job"] for source in FINAL_SOURCE_ORDER
    ]
    assert observed == expected_source_medians
    assert summary["precision_summary"]["load_in_4bit"] is True
    assert summary["main_projection"]["remaining_jobs"] == 3992
    assert summary["main_projection"]["estimated_full_wall_seconds"] == 150000.0


def test_resume_validation_rejects_foreign_manifest_hash():
    row = {
        "run_id": "run",
        "prompt_hash": "prompt",
        "manifest_sha256": "other-manifest",
        "config_sha256": "config",
    }

    with pytest.raises(ValueError, match="another protocol"):
        _validate_existing_answers(
            [row],
            run_id="run",
            prompt_hash="prompt",
            manifest_sha256="manifest",
            config_sha256="config",
        )
