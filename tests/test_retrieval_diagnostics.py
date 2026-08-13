from beyond_ocr_accuracy.analysis.retrieval_diagnostics import (
    compare_prediction_sets,
    compare_prediction_sets_named,
    summarize_dataset,
    summarize_predictions,
)


def test_summarize_predictions_counts_hits_and_misses() -> None:
    rows = [
        {"query_id": "q1", "gold_doc_id": "a", "hits": [{"doc_id": "a", "rank": 1}]},
        {
            "query_id": "q2",
            "gold_doc_id": "b",
            "hits": [{"doc_id": "c", "rank": 1}, {"doc_id": "b", "rank": 2}],
        },
        {"query_id": "q3", "gold_doc_id": "d", "hits": [{"doc_id": "e", "rank": 1}]},
    ]

    summary = summarize_predictions(rows, k=2)

    assert summary["top1_hits"] == 1
    assert summary["top2_hits"] == 2
    assert summary["top2_misses"] == 1
    assert summary["recall@1"] == 1 / 3
    assert summary["recall@2"] == 2 / 3


def test_compare_prediction_sets_counts_clean_noisy_flips() -> None:
    clean = [
        {"query_id": "q1", "gold_doc_id": "a", "hits": [{"doc_id": "a", "rank": 1}]},
        {"query_id": "q2", "gold_doc_id": "b", "hits": [{"doc_id": "x", "rank": 1}]},
    ]
    noisy = [
        {"query_id": "q1", "gold_doc_id": "a", "hits": [{"doc_id": "a", "rank": 1}]},
        {"query_id": "q2", "gold_doc_id": "b", "hits": [{"doc_id": "b", "rank": 1}]},
    ]

    comparison = compare_prediction_sets(clean, noisy, k=1)

    assert comparison["both_top1_hit"] == 1
    assert comparison["clean_only_top1_hit"] == 0
    assert comparison["noisy_only_top1_hit"] == 1
    assert comparison["neither_top1_hit"] == 0


def test_compare_prediction_sets_named_counts_text_visual_flips() -> None:
    text = [
        {"query_id": "q1", "gold_doc_id": "a", "hits": [{"doc_id": "a", "rank": 1}]},
        {"query_id": "q2", "gold_doc_id": "b", "hits": [{"doc_id": "x", "rank": 1}]},
        {"query_id": "q3", "gold_doc_id": "c", "hits": [{"doc_id": "c", "rank": 1}]},
        {"query_id": "q4", "gold_doc_id": "d", "hits": [{"doc_id": "x", "rank": 1}]},
    ]
    visual = [
        {"query_id": "q1", "gold_doc_id": "a", "hits": [{"doc_id": "a", "rank": 1}]},
        {"query_id": "q2", "gold_doc_id": "b", "hits": [{"doc_id": "b", "rank": 1}]},
        {"query_id": "q3", "gold_doc_id": "c", "hits": [{"doc_id": "x", "rank": 1}]},
        {"query_id": "q4", "gold_doc_id": "d", "hits": [{"doc_id": "x", "rank": 1}]},
    ]

    comparison = compare_prediction_sets_named(
        text,
        visual,
        k=1,
        left_label="text",
        right_label="visual",
    )

    assert comparison["both_top1_hit"] == 1
    assert comparison["text_only_top1_hit"] == 1
    assert comparison["visual_only_top1_hit"] == 1
    assert comparison["neither_top1_hit"] == 1


def test_summarize_dataset_counts_duplicate_retrieval_rows() -> None:
    records = [
        {"example_id": "q1", "page_id": "p1", "ocr_text": "hello world"},
        {"example_id": "q2", "page_id": "p1", "ocr_text": ""},
        {"example_id": "q3", "page_id": "p2", "ocr_text": "another"},
    ]

    summary = summarize_dataset(records)

    assert summary["examples"] == 3
    assert summary["unique_retrieval_ids"] == 2
    assert summary["duplicate_query_rows"] == 1
    assert summary["missing_ocr_text"] == 1
