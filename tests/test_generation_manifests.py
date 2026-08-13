from __future__ import annotations

import pytest

from beyond_ocr_accuracy.generation.manifests import (
    _write_immutable_text,
    build_population_check,
    build_population_rows,
    select_generation_samples,
)


def _fixture_population():
    query_rows = []
    bm25 = {}
    visual = {}
    rrf = {}
    bucket_hits = [
        (True, False),
        (True, False),
        (False, True),
        (False, True),
        (True, True),
        (True, True),
        (False, False),
        (False, False),
    ]
    for index, (text_hit, visual_hit) in enumerate(bucket_hits):
        query_id = f"q{index}"
        gold_doc_id = f"d{index}"
        query_rows.append(
            {
                "query_id": query_id,
                "gold_doc_id": gold_doc_id,
                "document_group_id": f"group-{index // 2}",
                "image_path": f"images/{index}.png",
                "question": f"What is value {index}?",
                "answers": [str(index), f"value {index}"],
            }
        )
        bm25[query_id] = {
            "gold_doc_id": gold_doc_id,
            "top1_doc_id": gold_doc_id if text_hit else f"text-wrong-{index}",
        }
        visual[query_id] = {
            "gold_doc_id": gold_doc_id,
            "top1_doc_id": gold_doc_id if visual_hit else f"visual-wrong-{index}",
        }
        rrf[query_id] = {
            "gold_doc_id": gold_doc_id,
            "top1_doc_id": gold_doc_id if index % 2 == 0 else f"rrf-wrong-{index}",
        }
    return build_population_rows(query_rows, bm25, visual, rrf)


def test_locked_sampling_is_deterministic_and_flags_overlap():
    population = _fixture_population()
    kwargs = {
        "main_size": 4,
        "main_seed": 42005,
        "diagnostic_per_bucket": 2,
        "diagnostic_seed": 42006,
        "protocol_id": "protocol-v1",
        "prompt_hash": "prompt-hash",
    }

    first = select_generation_samples(population, **kwargs)
    second = select_generation_samples(population, **kwargs)

    assert first == second
    main_rows, diagnostic_rows, summary = first
    assert len(main_rows) == 4
    assert len({row["query_id"] for row in main_rows}) == 4
    assert {row["inclusion_probability"] for row in main_rows} == {0.5}
    assert {row["sampling_weight"] for row in main_rows} == {2.0}

    assert len(diagnostic_rows) == 8
    assert {row["retrieval_bucket"] for row in diagnostic_rows} == {
        "text_only",
        "visual_only",
        "both_hit",
        "neither_hit",
    }
    assert all(row["estimate_role"] == "conditional_diagnostic_only" for row in diagnostic_rows)
    assert all(row["inclusion_probability"] == "" for row in diagnostic_rows)
    assert summary["diagnostic_sampling"]["total_overlap_with_main"] == 4
    assert all(
        bucket["selected"] == 2 for bucket in summary["diagnostic_sampling"]["buckets"].values()
    )


def test_population_check_reports_required_distributions():
    population = _fixture_population()
    main_rows, _, _ = select_generation_samples(
        population,
        main_size=4,
        main_seed=7,
        diagnostic_per_bucket=1,
        diagnostic_seed=9,
        protocol_id="protocol-v1",
        prompt_hash="prompt-hash",
    )

    rows = build_population_check(population, main_rows)
    keys = {(row["metric"], row["category"]) for row in rows}

    assert ("unique_document_groups", "all") in keys
    assert ("mean", "question_tokens") in keys
    assert ("median", "answer_tokens") in keys
    assert ("retrieval_bucket_share", "text_only") in keys
    assert ("top1_hit_rate", "BM25") in keys
    population_bucket_rows = [row for row in rows if row["metric"] == "retrieval_bucket_share"]
    assert {row["population_value"] for row in population_bucket_rows} == {0.25}


def test_population_join_rejects_missing_prediction_query():
    population = _fixture_population()
    assert len(population) == 8

    query_rows = [
        {
            "query_id": "q",
            "gold_doc_id": "d",
            "document_group_id": "g",
            "question": "Question?",
            "answers": ["answer"],
        }
    ]
    row = {"gold_doc_id": "d", "top1_doc_id": "d"}
    with pytest.raises(ValueError, match="ColQwen query IDs"):
        build_population_rows(query_rows, {"q": row}, {}, {"q": row})


def test_immutable_writer_accepts_identical_and_rejects_difference(tmp_path):
    path = tmp_path / "artifact.txt"
    _write_immutable_text(path, "locked\n", force=False)
    _write_immutable_text(path, "locked\n", force=False)

    with pytest.raises(FileExistsError, match="immutable artifact"):
        _write_immutable_text(path, "changed\n", force=False)
