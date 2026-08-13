from __future__ import annotations

import json

import pytest

from beyond_ocr_accuracy.data.document_split import (
    answer_type_proxy,
    build_document_split,
    create_document_split,
)


def _record(
    query_id: str,
    document_id: str,
    answer: str,
    *,
    page_id: str | None = None,
) -> dict:
    return {
        "example_id": query_id,
        "question": f"Question {query_id}?",
        "answers": [answer],
        "document_id": document_id,
        "page_id": page_id or document_id,
        "image_path": f"images/{query_id}.png",
        "ocr_text": f"Evidence for {query_id}",
        "source_dataset": "fixture",
        "metadata": {},
    }


def test_document_groups_do_not_cross_partitions() -> None:
    records = [
        _record(f"q{group}-{index}", f"doc-{group}", str(index))
        for group in range(20)
        for index in range(1 + group % 3)
    ]

    split = create_document_split(
        records,
        development_fraction=0.20,
        seed=42,
        candidate_trials=128,
    )

    assert not (split.development_group_ids & split.final_test_group_ids)
    assert len(split.query_rows) == len(records)
    assert len(split.development_records) + len(split.final_test_records) == len(records)

    split_by_document: dict[str, set[str]] = {}
    for row in split.query_rows:
        split_by_document.setdefault(row["document_group_id"], set()).add(row["split"])
    assert all(len(partitions) == 1 for partitions in split_by_document.values())


def test_grouped_split_is_deterministic() -> None:
    records = [
        _record(f"q{index}", f"doc-{index // 2}", "yes" if index % 2 else "42")
        for index in range(40)
    ]

    first = create_document_split(records, seed=11, candidate_trials=64)
    second = create_document_split(records, seed=11, candidate_trials=64)

    assert first.development_group_ids == second.development_group_ids
    assert first.query_rows == second.query_rows


def test_answer_type_proxy() -> None:
    assert answer_type_proxy(["Yes"]) == "yes_no"
    assert answer_type_proxy(["EUR 42.50"]) == "numeric"
    assert answer_type_proxy(["University of California"]) == "short_text"
    assert answer_type_proxy(["a longer answer with several words"]) == "long_text"
    assert answer_type_proxy([]) == "empty"


def test_build_document_split_writes_immutable_outputs(tmp_path) -> None:
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    records = []
    for index in range(10):
        record = _record(f"q{index}", f"doc-{index}", str(index))
        image_path = image_dir / f"q{index}.png"
        image_path.write_bytes(b"fixture-image")
        record["image_path"] = str(image_path)
        records.append(record)

    input_path = tmp_path / "input.jsonl"
    input_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    config_path = tmp_path / "study.yaml"
    config_path.write_text(
        f"""
experiment:
  name: fixture
  seed: 42
dataset:
  id: fixture
  split: validation
  output_jsonl: {input_path.as_posix()}
text_retrieval:
  model_name: fixture
  top_k: 5
  predictions_path: predictions.jsonl
document_split:
  input_jsonl: {input_path.as_posix()}
  development_fraction: 0.20
  seed: 42
  candidate_trials: 32
  hash_images: true
  query_manifest_path: outputs/query_manifest.csv
  corpus_manifest_path: outputs/corpus_manifest.csv
  development_queries_path: outputs/development.jsonl
  final_test_queries_path: outputs/final_test.jsonl
  corpus_jsonl_path: outputs/corpus.jsonl
  summary_path: outputs/summary.json
""",
        encoding="utf-8",
    )

    first = build_document_split(config_path)
    second = build_document_split(config_path)

    assert first == second
    assert first["group_overlap"] == 0
    assert first["query_count"] == 10
    assert (tmp_path / "outputs" / "query_manifest.csv").exists()

    changed_manifest = tmp_path / "outputs" / "query_manifest.csv"
    changed_manifest.write_text("different\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="immutable artifact"):
        build_document_split(config_path)
