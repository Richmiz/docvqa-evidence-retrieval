from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Any

from beyond_ocr_accuracy.config import load_config
from beyond_ocr_accuracy.schema import DocumentExample
from beyond_ocr_accuracy.utils import ensure_parent, read_jsonl

ALGORITHM_VERSION = "group_random_search_v1"
ANSWER_TYPE_ORDER = ("yes_no", "numeric", "short_text", "long_text", "empty")

QUERY_MANIFEST_COLUMNS = [
    "query_id",
    "gold_doc_id",
    "document_group_id",
    "split",
    "split_seed",
    "question",
    "answer_type_proxy",
    "source_dataset",
]

CORPUS_MANIFEST_COLUMNS = [
    "corpus_id",
    "document_group_id",
    "selected_example_id",
    "image_path",
    "image_sha256",
    "ocr_text_sha256",
    "ocr_characters",
    "ocr_provenance",
    "source_dataset",
]


@dataclass(frozen=True, slots=True)
class DocumentSplit:
    development_group_ids: frozenset[str]
    final_test_group_ids: frozenset[str]
    query_rows: tuple[dict[str, Any], ...]
    development_records: tuple[dict[str, Any], ...]
    final_test_records: tuple[dict[str, Any], ...]


def build_document_split(
    config_path: str | Path,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Build immutable document-grouped query and corpus manifests."""

    config_file = Path(config_path).resolve()
    project_root = _infer_project_root(config_file)
    config = load_config(config_file)
    split_config = config["document_split"]

    input_path = _project_path(project_root, split_config["input_jsonl"])
    raw_records = read_jsonl(input_path)
    if not raw_records:
        raise ValueError(f"Document split input is empty: {input_path}")

    documents = [DocumentExample.from_dict(record) for record in raw_records]
    _validate_documents(documents)

    development_fraction = float(split_config.get("development_fraction", 0.20))
    seed = int(split_config.get("seed", config["experiment"].get("seed", 42)))
    candidate_trials = int(split_config.get("candidate_trials", 2048))
    group_key = str(split_config.get("group_key", "document_id"))

    split = create_document_split(
        raw_records,
        development_fraction=development_fraction,
        seed=seed,
        candidate_trials=candidate_trials,
        group_key=group_key,
    )
    canonical_corpus = _canonical_corpus_records(raw_records)

    query_manifest_path = _project_path(project_root, split_config["query_manifest_path"])
    corpus_manifest_path = _project_path(project_root, split_config["corpus_manifest_path"])
    development_queries_path = _project_path(project_root, split_config["development_queries_path"])
    final_test_queries_path = _project_path(project_root, split_config["final_test_queries_path"])
    corpus_jsonl_path = _project_path(project_root, split_config["corpus_jsonl_path"])
    summary_path = _project_path(project_root, split_config["summary_path"])

    corpus_manifest_rows = build_corpus_manifest(
        canonical_corpus,
        project_root=project_root,
        group_key=group_key,
        ocr_provenance=str(split_config.get("ocr_provenance", "unspecified")),
        hash_images=bool(split_config.get("hash_images", True)),
    )
    summary = build_split_summary(
        split,
        input_path=input_path,
        development_fraction=development_fraction,
        seed=seed,
        candidate_trials=candidate_trials,
        group_key=group_key,
        canonical_corpus_size=len(canonical_corpus),
    )
    summary["outputs"] = {
        "query_manifest_path": _relative_display(query_manifest_path, project_root),
        "corpus_manifest_path": _relative_display(corpus_manifest_path, project_root),
        "development_queries_path": _relative_display(development_queries_path, project_root),
        "final_test_queries_path": _relative_display(final_test_queries_path, project_root),
        "corpus_jsonl_path": _relative_display(corpus_jsonl_path, project_root),
        "summary_path": _relative_display(summary_path, project_root),
    }

    _write_immutable_csv(
        query_manifest_path,
        split.query_rows,
        QUERY_MANIFEST_COLUMNS,
        force=force,
    )
    _write_immutable_csv(
        corpus_manifest_path,
        corpus_manifest_rows,
        CORPUS_MANIFEST_COLUMNS,
        force=force,
    )
    _write_immutable_jsonl(
        development_queries_path,
        split.development_records,
        force=force,
    )
    _write_immutable_jsonl(
        final_test_queries_path,
        split.final_test_records,
        force=force,
    )
    _write_immutable_jsonl(corpus_jsonl_path, canonical_corpus, force=force)
    _write_immutable_text(
        summary_path,
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        force=force,
    )
    return summary


def create_document_split(
    records: Sequence[dict[str, Any]],
    *,
    development_fraction: float = 0.20,
    seed: int = 42,
    candidate_trials: int = 2048,
    group_key: str = "document_id",
) -> DocumentSplit:
    """Assign complete document groups to development or final test."""

    if not 0.0 < development_fraction < 1.0:
        raise ValueError("development_fraction must be between 0 and 1")
    if candidate_trials < 1:
        raise ValueError("candidate_trials must be at least 1")

    documents = [DocumentExample.from_dict(record) for record in records]
    _validate_documents(documents)

    groups: dict[str, list[int]] = defaultdict(list)
    answer_types: list[str] = []
    for index, document in enumerate(documents):
        groups[_document_group_id(document, group_key)].append(index)
        answer_types.append(answer_type_proxy(document.answers))

    group_ids = sorted(groups)
    if len(group_ids) < 2:
        raise ValueError("At least two document groups are required for a split")

    development_group_ids = _choose_development_groups(
        group_ids,
        groups,
        answer_types,
        development_fraction=development_fraction,
        seed=seed,
        candidate_trials=candidate_trials,
    )
    final_test_group_ids = frozenset(group_ids) - development_group_ids
    if not development_group_ids or not final_test_group_ids:
        raise RuntimeError("Grouped split produced an empty partition")

    query_rows: list[dict[str, Any]] = []
    development_records: list[dict[str, Any]] = []
    final_test_records: list[dict[str, Any]] = []

    for raw_record, document, answer_type in zip(records, documents, answer_types, strict=True):
        document_group_id = _document_group_id(document, group_key)
        split_name = "development" if document_group_id in development_group_ids else "final_test"
        query_rows.append(
            {
                "query_id": document.example_id,
                "gold_doc_id": document.retrieval_id,
                "document_group_id": document_group_id,
                "split": split_name,
                "split_seed": seed,
                "question": document.question,
                "answer_type_proxy": answer_type,
                "source_dataset": document.source_dataset or "",
            }
        )
        if split_name == "development":
            development_records.append(dict(raw_record))
        else:
            final_test_records.append(dict(raw_record))

    return DocumentSplit(
        development_group_ids=development_group_ids,
        final_test_group_ids=final_test_group_ids,
        query_rows=tuple(query_rows),
        development_records=tuple(development_records),
        final_test_records=tuple(final_test_records),
    )


def build_corpus_manifest(
    canonical_records: Sequence[dict[str, Any]],
    *,
    project_root: str | Path,
    group_key: str = "document_id",
    ocr_provenance: str = "unspecified",
    hash_images: bool = True,
) -> list[dict[str, Any]]:
    root = Path(project_root)
    rows: list[dict[str, Any]] = []
    for raw_record in canonical_records:
        document = DocumentExample.from_dict(raw_record)
        image_path = _resolve_image_path(document.image_path, root)
        if not image_path.exists():
            raise FileNotFoundError(
                f"Missing corpus image for {document.retrieval_id}: {image_path}"
            )
        ocr_text = document.ocr_text or ""
        rows.append(
            {
                "corpus_id": document.retrieval_id,
                "document_group_id": _document_group_id(document, group_key),
                "selected_example_id": document.example_id,
                "image_path": _relative_display(image_path, root),
                "image_sha256": _sha256_file(image_path) if hash_images else "",
                "ocr_text_sha256": _sha256_text(ocr_text),
                "ocr_characters": len(ocr_text),
                "ocr_provenance": ocr_provenance,
                "source_dataset": document.source_dataset or "",
            }
        )
    return rows


def build_split_summary(
    split: DocumentSplit,
    *,
    input_path: str | Path,
    development_fraction: float,
    seed: int,
    candidate_trials: int,
    group_key: str,
    canonical_corpus_size: int,
) -> dict[str, Any]:
    query_rows = list(split.query_rows)
    development_rows = [row for row in query_rows if row["split"] == "development"]
    final_test_rows = [row for row in query_rows if row["split"] == "final_test"]
    input_file = Path(input_path)
    return {
        "algorithm_version": ALGORITHM_VERSION,
        "candidate_trials": candidate_trials,
        "canonical_corpus_pages": canonical_corpus_size,
        "development_fraction_requested": development_fraction,
        "development_groups": len(split.development_group_ids),
        "development_queries": len(development_rows),
        "development_query_fraction_actual": len(development_rows) / len(query_rows),
        "final_test_groups": len(split.final_test_group_ids),
        "final_test_queries": len(final_test_rows),
        "group_key": group_key,
        "group_overlap": len(split.development_group_ids & split.final_test_group_ids),
        "input_jsonl": str(input_file),
        "input_sha256": _sha256_file(input_file),
        "query_count": len(query_rows),
        "seed": seed,
        "answer_type_counts": {
            "all": _ordered_counts(query_rows),
            "development": _ordered_counts(development_rows),
            "final_test": _ordered_counts(final_test_rows),
        },
    }


def answer_type_proxy(answers: Sequence[str]) -> str:
    normalized = [str(answer).strip() for answer in answers if str(answer).strip()]
    if not normalized:
        return "empty"
    answer = normalized[0]
    lowered = answer.casefold()
    if lowered in {"yes", "no"}:
        return "yes_no"
    if re.search(r"\d", answer):
        return "numeric"
    return "short_text" if len(answer.split()) <= 3 else "long_text"


def _choose_development_groups(
    group_ids: Sequence[str],
    groups: dict[str, list[int]],
    answer_types: Sequence[str],
    *,
    development_fraction: float,
    seed: int,
    candidate_trials: int,
) -> frozenset[str]:
    target_group_count = min(
        max(round(len(group_ids) * development_fraction), 1),
        len(group_ids) - 1,
    )
    overall_counts = Counter(answer_types)
    overall_total = len(answer_types)
    target_queries = overall_total * development_fraction

    best_score: tuple[float, str] | None = None
    best_groups: frozenset[str] | None = None
    for trial in range(candidate_trials):
        shuffled = list(group_ids)
        random.Random(seed + trial * 1_000_003).shuffle(shuffled)
        selected = frozenset(shuffled[:target_group_count])
        selected_indices = [index for group_id in selected for index in groups[group_id]]
        selected_counts = Counter(answer_types[index] for index in selected_indices)
        selected_total = len(selected_indices)

        query_fraction_error = abs(selected_total - target_queries) / overall_total
        distribution_error = sum(
            abs(
                selected_counts.get(answer_type, 0) / max(selected_total, 1)
                - overall_counts.get(answer_type, 0) / overall_total
            )
            for answer_type in ANSWER_TYPE_ORDER
        )
        score = (
            4.0 * query_fraction_error + distribution_error,
            "|".join(sorted(selected)),
        )
        if best_score is None or score < best_score:
            best_score = score
            best_groups = selected

    if best_groups is None:
        raise RuntimeError("Could not select development groups")
    return best_groups


def _canonical_corpus_records(
    records: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_retrieval_id: dict[str, dict[str, Any]] = {}
    for raw_record in records:
        document = DocumentExample.from_dict(raw_record)
        existing = by_retrieval_id.get(document.retrieval_id)
        if existing is None or _record_quality(raw_record) > _record_quality(existing):
            by_retrieval_id[document.retrieval_id] = dict(raw_record)
    return [by_retrieval_id[key] for key in sorted(by_retrieval_id)]


def _record_quality(record: dict[str, Any]) -> tuple[int, int, int, str]:
    document = DocumentExample.from_dict(record)
    ocr_text = (document.ocr_text or "").strip()
    return (
        int(bool(ocr_text)),
        len(ocr_text),
        int(bool(document.image_path)),
        document.example_id,
    )


def _document_group_id(document: DocumentExample, group_key: str) -> str:
    candidates: dict[str, str | None] = {
        "document_id": document.document_id,
        "page_id": document.page_id,
        "retrieval_id": document.retrieval_id,
    }
    if group_key not in candidates:
        raise ValueError("group_key must be document_id, page_id, or retrieval_id")
    return candidates[group_key] or document.document_id or document.page_id or document.example_id


def _validate_documents(documents: Sequence[DocumentExample]) -> None:
    ids = [document.example_id for document in documents]
    duplicate_ids = [item for item, count in Counter(ids).items() if count > 1]
    if duplicate_ids:
        raise ValueError(f"Duplicate query IDs: {duplicate_ids[:5]}")
    missing_questions = [
        document.example_id for document in documents if not document.question.strip()
    ]
    if missing_questions:
        raise ValueError(f"Missing question text: {missing_questions[:5]}")


def _ordered_counts(rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(str(row["answer_type_proxy"]) for row in rows)
    return {answer_type: counts.get(answer_type, 0) for answer_type in ANSWER_TYPE_ORDER}


def _resolve_image_path(image_path: str | None, project_root: Path) -> Path:
    if not image_path:
        raise ValueError("Corpus record is missing image_path")
    normalized = Path(str(image_path).replace("\\", "/"))
    return normalized if normalized.is_absolute() else project_root / normalized


def _project_path(project_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def _infer_project_root(config_path: Path) -> Path:
    for parent in (config_path.parent, *config_path.parents):
        if (parent / "pyproject.toml").exists():
            return parent
    return config_path.parent


def _relative_display(path: Path, project_root: Path) -> str:
    try:
        return path.relative_to(project_root).as_posix()
    except ValueError:
        return str(path)


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _write_immutable_csv(
    path: Path,
    rows: Iterable[dict[str, Any]],
    columns: Sequence[str],
    *,
    force: bool,
) -> None:
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(columns), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in columns})
    _write_immutable_text(path, buffer.getvalue(), force=force)


def _write_immutable_jsonl(
    path: Path,
    records: Iterable[dict[str, Any]],
    *,
    force: bool,
) -> None:
    content = "".join(
        json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records
    )
    _write_immutable_text(path, content, force=force)


def _write_immutable_text(path: Path, content: str, *, force: bool) -> None:
    if path.exists():
        existing = path.read_text(encoding="utf-8")
        if existing == content:
            return
        if not force:
            raise FileExistsError(f"Refusing to overwrite a different immutable artifact: {path}")
    ensure_parent(path).write_text(content, encoding="utf-8", newline="")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build document-grouped development and final-test manifests."
    )
    parser.add_argument("--config", required=True, help="Study YAML config path.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace differing manifests. Omit for immutable default behavior.",
    )
    args = parser.parse_args()
    summary = build_document_split(args.config, force=args.force)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
