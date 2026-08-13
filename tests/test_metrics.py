import pytest

import beyond_ocr_accuracy.retrieval.text_knn as text_knn_module
from beyond_ocr_accuracy.evaluation.qa_metrics import anls, exact_match, token_f1
from beyond_ocr_accuracy.evaluation.retrieval_metrics import evaluate_rankings
from beyond_ocr_accuracy.retrieval.text_knn import _retrieval_corpus
from beyond_ocr_accuracy.schema import DocumentExample


def test_retrieval_metrics() -> None:
    metrics = evaluate_rankings(
        ["a", "b"], [["a", "c"], ["c", "b"]], cutoffs=(1, 2), ndcg_cutoffs=(2,)
    )

    assert metrics["recall@1"] == 0.5
    assert metrics["recall@2"] == 1.0
    assert metrics["ndcg@2"] == pytest.approx(0.8154648768)
    assert metrics["mrr"] == 0.75


def test_qa_metrics() -> None:
    assert exact_match("Total Revenue", ["total revenue"]) == 1.0
    assert token_f1("total revenue 2024", ["revenue 2024"]) > 0.0
    assert anls("invoice no 123", ["invoice number 123"]) > 0.5


def test_retrieval_corpus_deduplicates_pages_and_keeps_best_text() -> None:
    documents = [
        DocumentExample(example_id="q1", question="Q1", page_id="page-1", ocr_text="short"),
        DocumentExample(
            example_id="q2",
            question="Q2",
            page_id="page-1",
            ocr_text="a much longer page text",
        ),
        DocumentExample(example_id="q3", question="Q3", page_id="page-2", ocr_text="other"),
    ]

    corpus, removed = _retrieval_corpus(documents)

    assert removed == 1
    assert [document.retrieval_id for document in corpus] == ["page-1", "page-2"]
    assert corpus[0].ocr_text == "a much longer page text"


def test_text_embedding_device_auto_prefers_cuda(monkeypatch) -> None:
    monkeypatch.setattr(text_knn_module, "_cuda_is_available", lambda: True)

    assert text_knn_module._resolve_embedding_device("auto") == "cuda"


def test_text_embedding_device_auto_falls_back_to_cpu(monkeypatch) -> None:
    monkeypatch.setattr(text_knn_module, "_cuda_is_available", lambda: False)

    assert text_knn_module._resolve_embedding_device("auto") == "cpu"


def test_text_embedding_device_cuda_requires_visible_cuda(monkeypatch) -> None:
    monkeypatch.setattr(text_knn_module, "_cuda_is_available", lambda: False)

    with pytest.raises(RuntimeError):
        text_knn_module._resolve_embedding_device("cuda")
