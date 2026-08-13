from beyond_ocr_accuracy.schema import DocumentExample
from beyond_ocr_accuracy.utils import read_jsonl, write_jsonl


def test_document_example_required_fields() -> None:
    document_record = DocumentExample(
        example_id="q1",
        question="What is the invoice total?",
        answers=["42"],
        page_id="page-1",
    )

    assert document_record.example_id
    assert document_record.question
    assert document_record.answers == ["42"]
    assert document_record.retrieval_id == "page-1"


def test_document_example_jsonl_roundtrip(tmp_path) -> None:
    document_record = DocumentExample(
        example_id="q1",
        question="What is the invoice total?",
        answers=["42"],
        document_id="doc-1",
        page_id="page-1",
        ocr_text="Total 42",
    )
    path = tmp_path / "document_records.jsonl"

    write_jsonl(path, [document_record.to_dict()])
    records = read_jsonl(path)

    restored = DocumentExample.from_dict(records[0])
    assert restored.example_id == "q1"
    assert restored.question
    assert restored.answers == ["42"]
    assert restored.retrieval_id == "page-1"
