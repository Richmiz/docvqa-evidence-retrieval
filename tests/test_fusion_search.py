from __future__ import annotations

import json

import pytest

from beyond_ocr_accuracy.retrieval.fusion_search import (
    PredictionPair,
    load_prediction_pairs,
    normalized_score_fusion,
    paired_bootstrap_rows,
    reciprocal_rank_fusion,
    run_hybrid_config,
)
from beyond_ocr_accuracy.schema import RetrievalHit
from beyond_ocr_accuracy.utils import read_jsonl, write_jsonl


def _hit(query_id: str, doc_id: str, score: float, rank: int) -> RetrievalHit:
    return RetrievalHit(
        query_id=query_id,
        doc_id=doc_id,
        score=score,
        rank=rank,
    )


def _prediction(
    query_id: str,
    gold_doc_id: str,
    system: str,
    doc_ids: list[str],
    scores: list[float],
) -> dict:
    return {
        "query_id": query_id,
        "gold_doc_id": gold_doc_id,
        "question": f"What is shown for {query_id}?",
        "system": system,
        "hits": [
            _hit(query_id, doc_id, score, rank).to_dict()
            for rank, (doc_id, score) in enumerate(
                zip(doc_ids, scores, strict=True),
                start=1,
            )
        ],
    }


def test_rrf_records_source_ranks_and_missing_contributions() -> None:
    text = [_hit("q1", "a", 12.0, 1), _hit("q1", "b", 11.0, 2)]
    visual = [_hit("q1", "b", 0.9, 1), _hit("q1", "c", 0.8, 2)]

    fused = reciprocal_rank_fusion(
        text,
        visual,
        k=10,
        text_weight=0.5,
        visual_weight=1.0,
    )

    assert fused[0].doc_id == "b"
    assert fused[0].metadata["text_rank"] == 2
    assert fused[0].metadata["visual_rank"] == 1
    assert fused[0].metadata["fusion_method"] == "reciprocal_rank_fusion"
    a = next(hit for hit in fused if hit.doc_id == "a")
    assert a.metadata["visual_contribution"] == 0.0


def test_normalized_score_fusion_is_invariant_to_positive_affine_scaling() -> None:
    text = [_hit("q1", "a", 100.0, 1), _hit("q1", "b", 90.0, 2)]
    scaled_text = [
        _hit("q1", "a", 1000.0, 1),
        _hit("q1", "b", 900.0, 2),
    ]
    visual = [_hit("q1", "b", 0.9, 1), _hit("q1", "a", 0.8, 2)]

    first = normalized_score_fusion(text, visual, alpha=0.5)
    second = normalized_score_fusion(scaled_text, visual, alpha=0.5)

    assert [hit.doc_id for hit in first] == [hit.doc_id for hit in second]
    assert [hit.score for hit in first] == pytest.approx([hit.score for hit in second])


def test_rrf_rejects_mixed_query_ids() -> None:
    with pytest.raises(ValueError, match="different queries"):
        reciprocal_rank_fusion(
            [_hit("q1", "a", 1.0, 1)],
            [_hit("q2", "b", 1.0, 1)],
        )


def test_paired_bootstrap_accepts_locked_final_system_subset() -> None:
    text_hits = (_hit("q1", "gold", 1.0, 1),)
    visual_hits = (_hit("q1", "wrong", 1.0, 1),)
    pair = PredictionPair(
        query_id="q1",
        gold_doc_id="gold",
        question="What is shown?",
        text_system="BM25",
        visual_system="ColQwen",
        text_hits=text_hits,
        visual_hits=visual_hits,
    )
    rows = paired_bootstrap_rows(
        [pair],
        {
            "BM25 OCR-text retrieval": [text_hits],
            "ColQwen visual retrieval": [visual_hits],
            "RRF hybrid": [text_hits],
        },
        samples=10,
        seed=7,
    )

    assert len(rows) == 8
    assert {row["system_a"] for row in rows} == {"RRF hybrid"}
    assert {row["system_b"] for row in rows} == {
        "BM25 OCR-text retrieval",
        "ColQwen visual retrieval",
    }


def test_load_prediction_pairs_treats_candidate_depth_as_upper_bound(tmp_path) -> None:
    text_path = tmp_path / "text.jsonl"
    visual_path = tmp_path / "visual.jsonl"
    write_jsonl(
        text_path,
        [_prediction("q1", "gold", "BM25", ["gold", "other"], [2.0, 1.0])],
    )
    write_jsonl(
        visual_path,
        [_prediction("q1", "gold", "ColQwen", ["other", "gold"], [0.9, 0.8])],
    )

    pairs = load_prediction_pairs(text_path, visual_path, candidate_depth=100)

    assert len(pairs) == 1
    assert [hit.doc_id for hit in pairs[0].text_hits] == ["gold", "other"]
    assert [hit.doc_id for hit in pairs[0].visual_hits] == ["other", "gold"]


def test_run_hybrid_config_writes_auditable_outputs(tmp_path) -> None:
    text_path = tmp_path / "text.jsonl"
    visual_path = tmp_path / "visual.jsonl"
    text_rows = [
        _prediction(
            "q1",
            "gold-1",
            "BM25",
            ["wrong-1", "gold-1", "other-1"],
            [3.0, 2.0, 1.0],
        ),
        _prediction(
            "q2",
            "gold-2",
            "BM25",
            ["gold-2", "wrong-2", "other-2"],
            [3.0, 2.0, 1.0],
        ),
        _prediction(
            "q3",
            "gold-3",
            "BM25",
            ["wrong-3", "other-3", "gold-3"],
            [3.0, 2.0, 1.0],
        ),
    ]
    visual_rows = [
        _prediction(
            "q1",
            "gold-1",
            "ColQwen",
            ["gold-1", "wrong-1", "other-1"],
            [0.9, 0.8, 0.7],
        ),
        _prediction(
            "q2",
            "gold-2",
            "ColQwen",
            ["wrong-2", "gold-2", "other-2"],
            [0.9, 0.8, 0.7],
        ),
        _prediction(
            "q3",
            "gold-3",
            "ColQwen",
            ["gold-3", "wrong-3", "other-3"],
            [0.9, 0.8, 0.7],
        ),
    ]
    write_jsonl(text_path, text_rows)
    write_jsonl(visual_path, visual_rows)
    outputs = {
        "rrf_tuning_path": tmp_path / "rrf_tuning.csv",
        "normalized_score_tuning_path": tmp_path / "score_tuning.csv",
        "rrf_predictions_path": tmp_path / "rrf.jsonl",
        "normalized_score_predictions_path": tmp_path / "score.jsonl",
        "rrf_metrics_path": tmp_path / "rrf_metrics.csv",
        "normalized_score_metrics_path": tmp_path / "score_metrics.csv",
        "depth_sensitivity_path": tmp_path / "depth.csv",
        "gain_loss_path": tmp_path / "gain_loss.csv",
        "question_type_path": tmp_path / "question_type.csv",
        "bootstrap_path": tmp_path / "bootstrap.csv",
        "locked_config_path": tmp_path / "locked.json",
    }
    config = {
        "experiment": {"name": "fixture"},
        "hybrid_retrieval": {
            "mode": "tune_development",
            "text_predictions_path": str(text_path),
            "visual_predictions_path": str(visual_path),
            "candidate_depth": 3,
            "top_k": 3,
            "rrf_k_values": [10, 60],
            "rrf_text_weights": [0.5, 1.0],
            "rrf_visual_weight": 1.0,
            "normalized_score_method": "robust_z_sigmoid",
            "normalized_score_alphas": [0.25, 0.5, 0.75],
            "selection_metric": "recall@5",
            "tie_break_metric": "mrr",
            "depth_values": [1, 3],
            "bootstrap_samples": 20,
            "bootstrap_seed": 7,
            **{key: str(path) for key, path in outputs.items()},
        },
    }

    result = run_hybrid_config(config)

    assert result["rrf"]["queries"] == 3
    assert len(read_jsonl(outputs["rrf_predictions_path"])) == 3
    for path in outputs.values():
        assert path.exists()
        assert path.stat().st_size > 0
    locked = json.loads(outputs["locked_config_path"].read_text())
    assert locked["development_only"] is True
    assert locked["rrf"]["k"] in {10, 60}
    first_hit = read_jsonl(outputs["rrf_predictions_path"])[0]["hits"][0]
    assert "text_rank" in first_hit["metadata"]
    assert "visual_rank" in first_hit["metadata"]


def test_run_hybrid_config_rejects_final_test_tuning(tmp_path) -> None:
    config = {
        "experiment": {"name": "fixture"},
        "hybrid_retrieval": {
            "mode": "tune_development",
            "text_predictions_path": str(tmp_path / "final_test_text.jsonl"),
            "visual_predictions_path": str(tmp_path / "visual.jsonl"),
            "candidate_depth": 3,
            "top_k": 3,
        },
    }

    with pytest.raises(ValueError, match="cannot read final-test"):
        run_hybrid_config(config)
