from __future__ import annotations

import numpy as np
import pytest

from beyond_ocr_accuracy.retrieval.bm25 import BM25Retriever, run_bm25_config
from beyond_ocr_accuracy.retrieval.common import load_retrieval_run_data
from beyond_ocr_accuracy.retrieval.text_knn import TextKnnRetriever
from beyond_ocr_accuracy.schema import DocumentExample
from beyond_ocr_accuracy.utils import read_jsonl, write_jsonl


def _record(
    query_id: str,
    page_id: str,
    question: str,
    ocr_text: str,
) -> dict:
    return DocumentExample(
        example_id=query_id,
        question=question,
        answers=["answer"],
        document_id=page_id,
        page_id=page_id,
        ocr_text=ocr_text,
        source_dataset="fixture",
    ).to_dict()


def test_load_retrieval_run_data_uses_separate_query_and_corpus(tmp_path) -> None:
    query_path = tmp_path / "queries.jsonl"
    corpus_path = tmp_path / "corpus.jsonl"
    write_jsonl(
        query_path,
        [_record("q1", "page-2", "What is the total?", "")],
    )
    write_jsonl(
        corpus_path,
        [
            _record("c1", "page-1", "unused", "University notice"),
            _record("c2", "page-2", "unused", "Invoice total 42"),
        ],
    )
    config = {
        "bm25_retrieval": {
            "input_jsonl": str(query_path),
            "corpus_jsonl": str(corpus_path),
            "deduplicate_corpus": True,
        }
    }

    run_data = load_retrieval_run_data(config, "bm25_retrieval")

    assert len(run_data.queries) == 1
    assert len(run_data.corpus) == 2
    assert run_data.queries[0].example_id == "q1"
    assert {document.retrieval_id for document in run_data.corpus} == {
        "page-1",
        "page-2",
    }


def test_load_retrieval_run_data_rejects_missing_gold_page(tmp_path) -> None:
    query_path = tmp_path / "queries.jsonl"
    corpus_path = tmp_path / "corpus.jsonl"
    write_jsonl(query_path, [_record("q1", "missing", "Question?", "")])
    write_jsonl(corpus_path, [_record("c1", "page-1", "unused", "Evidence")])
    config = {
        "bm25_retrieval": {
            "input_jsonl": str(query_path),
            "corpus_jsonl": str(corpus_path),
        }
    }

    with pytest.raises(ValueError, match="gold pages"):
        load_retrieval_run_data(config, "bm25_retrieval")


def test_bm25_ranks_matching_ocr_page_first() -> None:
    documents = [
        DocumentExample(
            example_id="c1",
            question="unused",
            page_id="page-1",
            ocr_text="University of California notice",
        ),
        DocumentExample(
            example_id="c2",
            question="unused",
            page_id="page-2",
            ocr_text="Invoice total amount 42",
        ),
    ]
    retriever = BM25Retriever()
    retriever.build(documents)

    hits = retriever.search(
        ["What is the invoice total amount?"],
        top_k=2,
        query_ids=["q1"],
    )[0]

    assert [hit.doc_id for hit in hits] == ["page-2", "page-1"]
    assert [hit.rank for hit in hits] == [1, 2]


def test_bm25_run_writes_top_k_predictions_and_metrics(tmp_path) -> None:
    query_path = tmp_path / "queries.jsonl"
    corpus_path = tmp_path / "corpus.jsonl"
    predictions_path = tmp_path / "predictions.jsonl"
    metrics_path = tmp_path / "metrics.csv"
    index_path = tmp_path / "bm25.json.gz"
    write_jsonl(
        query_path,
        [_record("q1", "page-2", "What is the invoice total?", "")],
    )
    write_jsonl(
        corpus_path,
        [
            _record("c1", "page-1", "unused", "University notice"),
            _record("c2", "page-2", "unused", "Invoice total 42"),
        ],
    )
    config = {
        "experiment": {"name": "fixture"},
        "evaluation": {"metrics": ["recall@1", "recall@2"]},
        "bm25_retrieval": {
            "input_jsonl": str(query_path),
            "corpus_jsonl": str(corpus_path),
            "top_k": 2,
            "k1": 1.2,
            "b": 0.75,
            "deduplicate_corpus": True,
            "index_path": str(index_path),
            "predictions_path": str(predictions_path),
            "metrics_path": str(metrics_path),
        },
    }

    metrics = run_bm25_config(config)

    rows = read_jsonl(predictions_path)
    assert metrics["recall@1"] == 1.0
    assert metrics["ndcg@10"] == 1.0
    assert len(rows[0]["hits"]) == 2
    assert rows[0]["hits"][0]["doc_id"] == "page-2"
    assert metrics_path.exists()
    assert index_path.exists()


class FakeSentenceTransformer:
    max_seq_length = 512

    def encode(self, texts, **kwargs):
        vectors = []
        for text in texts:
            lowered = text.lower()
            vectors.append([1.0, 0.0] if "invoice" in lowered else [0.0, 1.0])
        return np.asarray(vectors, dtype=np.float32)


def test_embedding_retriever_applies_prefixes_and_uses_shared_corpus() -> None:
    documents = [
        DocumentExample(
            example_id="c1",
            question="unused",
            page_id="page-1",
            ocr_text="university notice",
        ),
        DocumentExample(
            example_id="c2",
            question="unused",
            page_id="page-2",
            ocr_text="invoice total",
        ),
    ]
    retriever = TextKnnRetriever(
        model_name="fixture",
        device="cpu",
        document_prefix="passage: ",
        query_prefix="query: ",
        system_name="fixture dense",
        model=FakeSentenceTransformer(),
    )
    retriever.build(documents)

    hits = retriever.search(
        ["invoice amount"],
        top_k=2,
        query_ids=["q1"],
    )[0]

    assert hits[0].doc_id == "page-2"
    assert hits[0].metadata["system"] == "fixture dense"
