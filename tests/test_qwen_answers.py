from __future__ import annotations

from pathlib import Path

from beyond_ocr_accuracy.generation.qwen_answers import (
    COLQWEN_SOURCE_SYSTEM,
    HYBRID_SOURCE_SYSTEM,
    MINILM_SOURCE_SYSTEM,
    ORACLE_SOURCE_SYSTEM,
    build_stratified_subset_manifest,
    create_generation_jobs,
    pending_generation_jobs,
    score_answer_row,
    summarize_answer_metrics,
)
from beyond_ocr_accuracy.schema import DocumentExample


def _prediction(query_id: str, gold_doc_id: str, top_doc_id: str) -> dict:
    return {
        "query_id": query_id,
        "gold_doc_id": gold_doc_id,
        "question": f"Question {query_id}?",
        "hits": [{"doc_id": top_doc_id, "score": 1.0, "rank": 1}],
    }


def test_stratified_subset_selection_is_deterministic() -> None:
    text_predictions = [
        _prediction("q1", "gold-1", "gold-1"),
        _prediction("q2", "gold-2", "miss-2"),
        _prediction("q3", "gold-3", "gold-3"),
        _prediction("q4", "gold-4", "miss-4"),
    ]
    visual_predictions = [
        _prediction("q1", "gold-1", "miss-1"),
        _prediction("q2", "gold-2", "gold-2"),
        _prediction("q3", "gold-3", "gold-3"),
        _prediction("q4", "gold-4", "miss-4b"),
    ]

    first_manifest = build_stratified_subset_manifest(
        text_predictions,
        visual_predictions,
        per_bucket=1,
        seed=42,
    )
    second_manifest = build_stratified_subset_manifest(
        text_predictions,
        visual_predictions,
        per_bucket=1,
        seed=42,
    )

    assert first_manifest == second_manifest
    assert [row["bucket"] for row in first_manifest] == [
        "minilm_only",
        "colqwen_only",
        "both_hit",
        "neither_hit",
    ]
    assert {row["query_id"] for row in first_manifest} == {"q1", "q2", "q3", "q4"}


def test_create_generation_jobs_maps_all_evidence_sources(tmp_path: Path) -> None:
    documents = [
        DocumentExample(
            "q1",
            "Question q1?",
            ["answer one"],
            page_id="gold-1",
            image_path="gold1.png",
        ),
        DocumentExample(
            "q2",
            "Question q2?",
            ["answer two"],
            page_id="gold-2",
            image_path="gold2.png",
        ),
        DocumentExample(
            "q3",
            "Question q3?",
            ["answer three"],
            page_id="gold-3",
            image_path="gold3.png",
        ),
        DocumentExample(
            "q4",
            "Question q4?",
            ["answer four"],
            page_id="gold-4",
            image_path="gold4.png",
        ),
        DocumentExample("d1", "Evidence", page_id="miss-1", image_path="miss1.png"),
        DocumentExample("d2", "Evidence", page_id="miss-2", image_path="miss2.png"),
        DocumentExample("d3", "Evidence", page_id="miss-4", image_path="miss4.png"),
        DocumentExample("d4", "Evidence", page_id="miss-4b", image_path="miss4b.png"),
        DocumentExample("d5", "Evidence", page_id="hybrid-1", image_path="hybrid1.png"),
        DocumentExample("d6", "Evidence", page_id="hybrid-2", image_path="hybrid2.png"),
        DocumentExample("d7", "Evidence", page_id="hybrid-3", image_path="hybrid3.png"),
        DocumentExample("d8", "Evidence", page_id="hybrid-4", image_path="hybrid4.png"),
    ]
    text_predictions = [
        _prediction("q1", "gold-1", "gold-1"),
        _prediction("q2", "gold-2", "miss-2"),
        _prediction("q3", "gold-3", "gold-3"),
        _prediction("q4", "gold-4", "miss-4"),
    ]
    visual_predictions = [
        _prediction("q1", "gold-1", "miss-1"),
        _prediction("q2", "gold-2", "gold-2"),
        _prediction("q3", "gold-3", "gold-3"),
        _prediction("q4", "gold-4", "miss-4b"),
    ]
    hybrid_predictions = [
        _prediction("q1", "gold-1", "hybrid-1"),
        _prediction("q2", "gold-2", "hybrid-2"),
        _prediction("q3", "gold-3", "hybrid-3"),
        _prediction("q4", "gold-4", "hybrid-4"),
    ]
    manifest = build_stratified_subset_manifest(
        text_predictions,
        visual_predictions,
        per_bucket=1,
        seed=42,
    )

    jobs = create_generation_jobs(
        manifest,
        documents,
        text_predictions,
        visual_predictions,
        hybrid_predictions,
        project_root=tmp_path,
    )

    assert len(jobs) == 16
    assert [job["source_system"] for job in jobs[:4]] == [
        MINILM_SOURCE_SYSTEM,
        COLQWEN_SOURCE_SYSTEM,
        HYBRID_SOURCE_SYSTEM,
        ORACLE_SOURCE_SYSTEM,
    ]
    oracle_job = jobs[3]
    assert oracle_job["retrieved_doc_id"] == oracle_job["gold_doc_id"]
    assert oracle_job["retrieved_is_gold"] is True
    assert oracle_job["image_path"] == str(tmp_path / "gold1.png")


def test_answer_scoring_and_summary_metrics() -> None:
    rows = [
        score_answer_row(
            {
                "query_id": "q1",
                "source_system": MINILM_SOURCE_SYSTEM,
                "gold_answers": ["Total Revenue"],
                "answer": "total revenue",
                "retrieved_is_gold": True,
                "generation_seconds": 2.0,
            }
        ),
        score_answer_row(
            {
                "query_id": "q1",
                "source_system": ORACLE_SOURCE_SYSTEM,
                "gold_answers": ["Total Revenue"],
                "answer": "wrong",
                "retrieved_is_gold": True,
                "generation_seconds": 4.0,
            }
        ),
    ]

    summary = summarize_answer_metrics(rows)

    minilm_row = next(row for row in summary if row["source_system"] == MINILM_SOURCE_SYSTEM)
    oracle_row = next(row for row in summary if row["source_system"] == ORACLE_SOURCE_SYSTEM)
    assert minilm_row["exact_match"] == 1.0
    assert minilm_row["avg_generation_seconds"] == 2.0
    assert oracle_row["exact_match"] == 0.0


def test_pending_generation_jobs_skips_completed_source_pairs() -> None:
    jobs = [
        {
            "query_id": "q1",
            "source_system": MINILM_SOURCE_SYSTEM,
            "run_id": "study-v1",
            "prompt_hash": "hash-a",
        },
        {
            "query_id": "q1",
            "source_system": COLQWEN_SOURCE_SYSTEM,
            "run_id": "study-v1",
            "prompt_hash": "hash-a",
        },
    ]
    completed = [{**jobs[0]}]

    assert pending_generation_jobs(jobs, completed) == [jobs[1]]
    changed_prompt = [{**jobs[0], "prompt_hash": "hash-b"}]
    assert pending_generation_jobs(changed_prompt, completed) == changed_prompt
