from __future__ import annotations

import numpy as np

from beyond_ocr_accuracy.analysis.answer_analysis import (
    SOURCE_ORDER,
    bootstrap_mean_ci,
    build_error_annotation_sample,
    build_error_decomposition,
    build_main_table,
    paired_bootstrap_delta_ci,
)


def _row(
    query_id: str,
    source: str,
    *,
    retrieved_is_gold: bool,
    exact_match: float,
    anls: float,
    answer_type: str = "short_text",
) -> dict:
    return {
        "query_id": query_id,
        "source_system": source,
        "retrieved_is_gold": retrieved_is_gold,
        "exact_match": exact_match,
        "token_f1": anls,
        "anls": anls,
        "numeric_relaxed_accuracy": exact_match,
        "answer_type_proxy": answer_type,
        "gold_doc_id": f"gold-{query_id}",
        "retrieved_doc_id": f"retrieved-{query_id}-{source}",
        "question": f"Question {query_id}?",
        "gold_answers": ["answer"],
        "answer": "prediction",
        "image_path": f"images/{query_id}.png",
    }


def test_bootstrap_helpers_are_deterministic_and_paired():
    values = np.asarray([0.0, 1.0, 1.0, 0.0])
    first = bootstrap_mean_ci(values, samples=500, seed=7)
    second = bootstrap_mean_ci(values, samples=500, seed=7)
    assert first == second
    assert first[0] == 0.5

    values_a = np.asarray([1.0, 1.0, 0.0, 1.0])
    values_b = np.asarray([0.0, 1.0, 0.0, 0.0])
    delta, lower, upper = paired_bootstrap_delta_ci(
        values_a,
        values_b,
        samples=1000,
        seed=9,
    )
    assert delta == 0.5
    assert lower <= delta <= upper


def test_main_table_limits_numeric_metric_to_numeric_queries():
    rows = []
    for source in SOURCE_ORDER:
        rows.append(
            _row(
                "q-numeric",
                source,
                retrieved_is_gold=True,
                exact_match=1.0,
                anls=1.0,
                answer_type="numeric",
            )
        )
        rows.append(
            _row(
                "q-text",
                source,
                retrieved_is_gold=True,
                exact_match=0.0,
                anls=0.0,
            )
        )

    table = build_main_table(rows, bootstrap_samples=100, seed=11)

    assert len(table) == 4
    assert all(row["numeric_relaxed_accuracy_n"] == 1 for row in table)
    assert all(row["numeric_relaxed_accuracy"] == 1.0 for row in table)
    assert all(row["exact_match"] == 0.5 for row in table)


def test_error_decomposition_is_mutually_exclusive_and_oracle_anchored():
    bm25, colqwen, rrf, oracle = SOURCE_ORDER
    rows = [
        _row("q1", bm25, retrieved_is_gold=False, exact_match=0.0, anls=0.0),
        _row("q1", colqwen, retrieved_is_gold=True, exact_match=0.0, anls=0.0),
        _row("q1", rrf, retrieved_is_gold=False, exact_match=1.0, anls=1.0),
        _row("q1", oracle, retrieved_is_gold=True, exact_match=1.0, anls=1.0),
        _row("q2", bm25, retrieved_is_gold=False, exact_match=0.0, anls=0.0),
        _row("q2", colqwen, retrieved_is_gold=True, exact_match=1.0, anls=1.0),
        _row("q2", rrf, retrieved_is_gold=True, exact_match=1.0, anls=1.0),
        _row("q2", oracle, retrieved_is_gold=True, exact_match=0.0, anls=0.0),
    ]

    matrix, summary = build_error_decomposition(rows)

    assert len(matrix) == 6
    by_cell = {(row["query_id"], row["source_system"]): row for row in matrix}
    assert (
        by_cell[("q1", bm25)]["category__anls_at_least_0.5"]
        == "retrieval_associated_loss_supported_by_oracle"
    )
    assert (
        by_cell[("q1", colqwen)]["category__anls_at_least_0.5"]
        == "generation_failure_given_gold_page"
    )
    assert (
        by_cell[("q1", rrf)]["category__anls_at_least_0.5"] == "answer_correct_despite_wrong_page"
    )
    assert (
        by_cell[("q2", bm25)]["category__anls_at_least_0.5"]
        == "unresolved_wrong_page_and_oracle_failure"
    )
    for rule in ("exact_match", "anls_at_least_0.5"):
        for source in SOURCE_ORDER[:-1]:
            assert (
                sum(
                    row["count"]
                    for row in summary
                    if row["correctness_rule"] == rule and row["source_system"] == source
                )
                == 2
            )


def test_annotation_sample_is_balanced_and_marks_twenty_percent_double_code():
    rows = []
    for source_index, source in enumerate(SOURCE_ORDER):
        for index in range(60):
            rows.append(
                _row(
                    f"q-{source_index}-{index}",
                    source,
                    retrieved_is_gold=index % 2 == 0,
                    exact_match=0.0,
                    anls=0.0,
                )
            )

    form, key = build_error_annotation_sample(rows, sample_size=200, seed=42008)

    assert len(form) == 200
    assert len(key) == 200
    assert sum(bool(row["double_code_required"]) for row in form) == 40
    assert len({row["query_id"] for row in form}) == 200
    counts = {source: 0 for source in SOURCE_ORDER}
    for row in key:
        counts[row["source_system"]] += 1
    assert set(counts.values()) == {50}
