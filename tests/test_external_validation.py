from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from beyond_ocr_accuracy.external_validation import (
    parse_serialized_list,
    prepare_mpdocvqa_records,
)
from beyond_ocr_accuracy.retrieval.bm25 import BM25Retriever
from beyond_ocr_accuracy.retrieval.common import candidate_doc_ids_from_queries
from beyond_ocr_accuracy.retrieval.text_knn import TextKnnRetriever
from beyond_ocr_accuracy.schema import DocumentExample
from beyond_ocr_accuracy.utils import read_jsonl


def _image_bytes(color: str) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), color=color).save(buffer, format="JPEG")
    return buffer.getvalue()


def _record(question_id: str, answer_page_idx: int) -> dict:
    return {
        "questionId": question_id,
        "question": f"question {question_id}",
        "doc_id": "doc-a",
        "page_ids": "['doc-a_p0', 'doc-a_p1']",
        "answers": "['answer']",
        "answer_page_idx": str(answer_page_idx),
        "data_split": "val",
        "image_1": {"bytes": _image_bytes("white"), "path": None},
        "image_2": {"bytes": _image_bytes("black"), "path": None},
    }


def test_parse_serialized_list_supports_dataset_strings() -> None:
    assert parse_serialized_list("['a', 'b']", field_name="pages") == ["a", "b"]
    assert parse_serialized_list('["a", "b"]', field_name="pages") == ["a", "b"]
    with pytest.raises(ValueError, match="decode to a list"):
        parse_serialized_list("'a'", field_name="pages")


def test_prepare_mpdocvqa_records_deduplicates_pages(tmp_path) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname='test'\n", encoding="utf-8")
    summary = prepare_mpdocvqa_records(
        [_record("q1", 0), _record("q2", 1)],
        project_root=tmp_path,
        image_dir="images",
        query_output_path="queries.jsonl",
        corpus_output_path="corpus.jsonl",
        summary_output_path="summary.json",
        dataset_id="test/mpdocvqa",
        dataset_commit="abc123",
        split="val",
        expected_rows=2,
    )
    assert summary["queries"] == 2
    assert summary["documents"] == 1
    assert summary["unique_pages"] == 2
    assert summary["images_written"] == 2
    assert summary["duplicate_image_references_reused"] == 2
    queries = read_jsonl(tmp_path / "queries.jsonl")
    corpus = read_jsonl(tmp_path / "corpus.jsonl")
    assert queries[1]["page_id"] == "doc-a_p1"
    assert queries[0]["metadata"]["candidate_page_ids"] == ["doc-a_p0", "doc-a_p1"]
    assert len(corpus) == 2
    assert all((tmp_path / row["image_path"]).exists() for row in corpus)


def test_candidate_metadata_requires_gold_and_unique_ids() -> None:
    query = DocumentExample(
        example_id="q1",
        question="question",
        page_id="p1",
        metadata={"candidate_page_ids": ["p1", "p2"]},
    )
    assert candidate_doc_ids_from_queries([query], "candidate_page_ids") == [["p1", "p2"]]
    query.metadata["candidate_page_ids"] = ["p2"]
    with pytest.raises(ValueError, match="Gold page"):
        candidate_doc_ids_from_queries([query], "candidate_page_ids")


def _document(page_id: str, document_id: str, text: str) -> DocumentExample:
    return DocumentExample(
        example_id=f"page-{page_id}",
        question="",
        document_id=document_id,
        page_id=page_id,
        ocr_text=text,
    )


def test_bm25_scoped_search_never_returns_another_document() -> None:
    retriever = BM25Retriever()
    retriever.build(
        [
            _document("a1", "a", "alpha"),
            _document("a2", "a", "beta"),
            _document("b1", "b", "target target target"),
        ]
    )
    hits = retriever.search(
        ["target"],
        top_k=100,
        query_ids=["q1"],
        candidate_doc_ids=[["a1", "a2"]],
    )[0]
    assert [hit.doc_id for hit in hits] == ["a1", "a2"]


class _FakeEmbeddingModel:
    max_seq_length = 2048

    def encode(self, texts, **kwargs):
        del kwargs
        mapping = {
            "alpha": [0.0, 1.0],
            "beta": [0.5, 0.0],
            "target": [1.0, 0.0],
            "target target": [1.0, 0.0],
        }
        return np.asarray([mapping[text] for text in texts], dtype="float32")


def test_dense_scoped_search_never_returns_another_document() -> None:
    retriever = TextKnnRetriever(model=_FakeEmbeddingModel(), device="cpu")
    retriever.build(
        [
            _document("a1", "a", "alpha"),
            _document("a2", "a", "beta"),
            _document("b1", "b", "target target"),
        ],
        batch_size=2,
    )
    hits = retriever.search(
        ["target"],
        top_k=100,
        query_ids=["q1"],
        candidate_doc_ids=[["a1", "a2"]],
    )[0]
    assert [hit.doc_id for hit in hits] == ["a2", "a1"]
