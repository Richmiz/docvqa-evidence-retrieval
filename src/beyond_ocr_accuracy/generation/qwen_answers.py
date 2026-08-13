from __future__ import annotations

import csv
import hashlib
import json
import random
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from beyond_ocr_accuracy.evaluation.qa_metrics import (
    anls,
    exact_match,
    numeric_relaxed_accuracy,
    token_f1,
)
from beyond_ocr_accuracy.generation.prompts import DOCUMENT_QA_PROMPT
from beyond_ocr_accuracy.schema import DocumentExample
from beyond_ocr_accuracy.utils import ensure_parent, read_jsonl

BM25_SOURCE_SYSTEM = "BM25 retrieved page"
MINILM_SOURCE_SYSTEM = "MiniLM retrieved page"
COLQWEN_SOURCE_SYSTEM = "ColQwen retrieved page"
RRF_SOURCE_SYSTEM = "RRF hybrid retrieved page"
HYBRID_SOURCE_SYSTEM = "Hybrid retrieved page"
ORACLE_SOURCE_SYSTEM = "Gold/oracle page"

BUCKET_ORDER = ("minilm_only", "colqwen_only", "both_hit", "neither_hit")
SOURCE_SYSTEM_ORDER = (
    BM25_SOURCE_SYSTEM,
    COLQWEN_SOURCE_SYSTEM,
    RRF_SOURCE_SYSTEM,
    ORACLE_SOURCE_SYSTEM,
    MINILM_SOURCE_SYSTEM,
    HYBRID_SOURCE_SYSTEM,
)

MANIFEST_COLUMNS = [
    "query_id",
    "bucket",
    "bucket_rank",
    "bucket_size",
    "question",
    "gold_doc_id",
    "minilm_top1_doc_id",
    "colqwen_top1_doc_id",
    "minilm_top1_is_gold",
    "colqwen_top1_is_gold",
]

ANSWER_COLUMNS = [
    "query_id",
    "run_id",
    "prompt_hash",
    "bucket",
    "source_system",
    "question",
    "gold_answers",
    "gold_doc_id",
    "retrieved_doc_id",
    "retrieved_is_gold",
    "image_path",
    "answer",
    "exact_match",
    "token_f1",
    "anls",
    "numeric_relaxed_accuracy",
    "generation_seconds",
]


def build_stratified_subset_manifest(
    text_predictions: Sequence[dict[str, Any]],
    visual_predictions: Sequence[dict[str, Any]],
    *,
    per_bucket: int = 50,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Select MiniLM-only, ColQwen-only, both-hit, and neither-hit top-1 rows."""

    visual_by_query = _rows_by_query(visual_predictions, "visual")
    buckets: dict[str, list[dict[str, Any]]] = {bucket: [] for bucket in BUCKET_ORDER}

    for text_row in text_predictions:
        query_id = str(text_row["query_id"])
        visual_row = visual_by_query.get(query_id)
        if visual_row is None:
            raise ValueError(f"Missing visual prediction for query_id={query_id}")

        text_gold_doc_id = str(text_row["gold_doc_id"])
        visual_gold_doc_id = str(visual_row["gold_doc_id"])
        if text_gold_doc_id != visual_gold_doc_id:
            raise ValueError(
                f"Gold document mismatch for query {query_id}: "
                f"text={text_gold_doc_id}, visual={visual_gold_doc_id}"
            )

        minilm_top1_doc_id = _top1_doc_id(text_row)
        colqwen_top1_doc_id = _top1_doc_id(visual_row)
        minilm_hit = minilm_top1_doc_id == text_gold_doc_id
        colqwen_hit = colqwen_top1_doc_id == text_gold_doc_id
        bucket = _bucket_name(minilm_hit, colqwen_hit)
        buckets[bucket].append(
            {
                "query_id": query_id,
                "bucket": bucket,
                "question": text_row.get("question") or visual_row.get("question") or "",
                "gold_doc_id": text_gold_doc_id,
                "minilm_top1_doc_id": minilm_top1_doc_id or "",
                "colqwen_top1_doc_id": colqwen_top1_doc_id or "",
                "minilm_top1_is_gold": minilm_hit,
                "colqwen_top1_is_gold": colqwen_hit,
            }
        )

    missing = {bucket: len(rows) for bucket, rows in buckets.items() if len(rows) < per_bucket}
    if missing:
        counts = ", ".join(f"{bucket}={count}" for bucket, count in missing.items())
        raise ValueError(f"Not enough rows for per_bucket={per_bucket}: {counts}")

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for bucket in BUCKET_ORDER:
        picked = rng.sample(buckets[bucket], per_bucket)
        for bucket_rank, row in enumerate(picked, start=1):
            selected.append(
                {
                    **row,
                    "bucket_rank": bucket_rank,
                    "bucket_size": len(buckets[bucket]),
                }
            )
    return selected


def write_subset_manifest_csv(rows: Sequence[dict[str, Any]], output_path: str | Path) -> None:
    _write_csv(rows, output_path, MANIFEST_COLUMNS)


def create_generation_jobs(
    manifest_rows: Sequence[dict[str, Any]],
    documents: Sequence[DocumentExample | dict[str, Any]],
    text_predictions: Sequence[dict[str, Any]],
    visual_predictions: Sequence[dict[str, Any]],
    hybrid_predictions: Sequence[dict[str, Any]],
    *,
    project_root: str | Path | None = None,
    run_id: str = "legacy",
    prompt_hash: str | None = None,
    text_source_system: str = MINILM_SOURCE_SYSTEM,
    hybrid_source_system: str = HYBRID_SOURCE_SYSTEM,
) -> list[dict[str, Any]]:
    """Expand selected questions into text, ColQwen, hybrid, and oracle page jobs."""

    document_records = [
        document if isinstance(document, DocumentExample) else DocumentExample.from_dict(document)
        for document in documents
    ]
    resolved_prompt_hash = prompt_hash or document_qa_prompt_hash()
    documents_by_query = {document.example_id: document for document in document_records}
    documents_by_retrieval_id = _best_documents_by_retrieval_id(document_records)
    text_by_query = _rows_by_query(text_predictions, "text")
    visual_by_query = _rows_by_query(visual_predictions, "visual")
    hybrid_by_query = _rows_by_query(hybrid_predictions, "hybrid")

    jobs: list[dict[str, Any]] = []
    for manifest_row in manifest_rows:
        query_id = str(manifest_row["query_id"])
        query_document = documents_by_query.get(query_id)
        question = (
            query_document.question
            if query_document is not None
            else str(manifest_row.get("question") or "")
        )
        gold_answers = list(query_document.answers) if query_document is not None else []
        gold_doc_id = str(manifest_row["gold_doc_id"])

        source_doc_ids = [
            (text_source_system, _top1_doc_id(text_by_query[query_id])),
            (COLQWEN_SOURCE_SYSTEM, _top1_doc_id(visual_by_query[query_id])),
            (hybrid_source_system, _top1_doc_id(hybrid_by_query[query_id])),
            (ORACLE_SOURCE_SYSTEM, gold_doc_id),
        ]

        for source_system, retrieved_doc_id in source_doc_ids:
            if not retrieved_doc_id:
                raise ValueError(f"{source_system} has no top-1 hit for query_id={query_id}")
            evidence_document = documents_by_retrieval_id.get(str(retrieved_doc_id))
            if evidence_document is None:
                raise KeyError(
                    f"Could not map retrieved_doc_id={retrieved_doc_id} to an image path"
                )
            image_path = _resolved_image_path(evidence_document, project_root=project_root)
            jobs.append(
                {
                    "query_id": query_id,
                    "run_id": run_id,
                    "prompt_hash": resolved_prompt_hash,
                    "bucket": str(
                        manifest_row.get("retrieval_bucket") or manifest_row.get("bucket") or ""
                    ),
                    "source_system": source_system,
                    "question": question,
                    "gold_answers": gold_answers,
                    "gold_doc_id": gold_doc_id,
                    "retrieved_doc_id": str(retrieved_doc_id),
                    "retrieved_is_gold": str(retrieved_doc_id) == gold_doc_id,
                    "image_path": str(image_path),
                }
            )
    return jobs


def read_answer_rows(path: str | Path) -> list[dict[str, Any]]:
    if not Path(path).exists():
        return []
    return [score_answer_row(row) for row in read_jsonl(path)]


def pending_generation_jobs(
    jobs: Sequence[dict[str, Any]],
    completed_rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    completed_keys = {_answer_key(row) for row in completed_rows}
    return [job for job in jobs if _answer_key(job) not in completed_keys]


def run_qwen_answer_generation(
    jobs: Sequence[dict[str, Any]],
    generator: Any,
    output_path: str | Path,
    *,
    force: bool = False,
    max_new_tokens: int = 48,
    timer: Callable[[], float] = time.perf_counter,
    progress_callback: Callable[[dict[str, Any], int, int], None] | None = None,
) -> list[dict[str, Any]]:
    """Generate missing answers and append one scored JSONL row after each call."""

    output = ensure_parent(output_path)
    existing_rows = [] if force else read_answer_rows(output)
    rows_by_key = {_answer_key(row): row for row in existing_rows}
    pending_jobs = [job for job in jobs if _answer_key(job) not in rows_by_key]
    mode = "w" if force else "a"

    with output.open(mode, encoding="utf-8") as handle:
        for completed_count, job in enumerate(pending_jobs, start=1):
            key = _answer_key(job)
            start = timer()
            answer = generator.answer(
                job["image_path"],
                job["question"],
                max_new_tokens=max_new_tokens,
            )
            elapsed = timer() - start
            row = score_answer_row(
                {
                    **job,
                    "answer": answer,
                    "generation_seconds": elapsed,
                }
            )
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            rows_by_key[key] = row
            if progress_callback is not None:
                progress_callback(row, completed_count, len(pending_jobs))

    return [rows_by_key[_answer_key(job)] for job in jobs if _answer_key(job) in rows_by_key]


def score_answer_row(row: dict[str, Any]) -> dict[str, Any]:
    references = [str(answer) for answer in row.get("gold_answers") or []]
    prediction = str(row.get("answer") or "")
    return {
        **row,
        "exact_match": exact_match(prediction, references),
        "token_f1": token_f1(prediction, references),
        "anls": anls(prediction, references),
        "numeric_relaxed_accuracy": numeric_relaxed_accuracy(prediction, references),
    }


def summarize_answer_metrics(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["source_system"])].append(score_answer_row(row))

    summary_rows = []
    for source_system in SOURCE_SYSTEM_ORDER:
        source_rows = grouped.get(source_system, [])
        if not source_rows:
            continue
        summary_rows.append(
            {
                "source_system": source_system,
                "rows": len(source_rows),
                "retrieved_is_gold_rate": _mean_bool(
                    row.get("retrieved_is_gold") for row in source_rows
                ),
                "exact_match": _mean(row["exact_match"] for row in source_rows),
                "token_f1": _mean(row["token_f1"] for row in source_rows),
                "anls": _mean(row["anls"] for row in source_rows),
                "numeric_relaxed_accuracy": _mean(
                    row["numeric_relaxed_accuracy"] for row in source_rows
                ),
                "avg_generation_seconds": _mean(
                    float(row.get("generation_seconds", 0.0)) for row in source_rows
                ),
            }
        )
    return summary_rows


def write_answer_metrics_csv(
    answer_rows: Sequence[dict[str, Any]],
    output_path: str | Path,
) -> list[dict[str, Any]]:
    summary_rows = summarize_answer_metrics(answer_rows)
    _write_csv(
        summary_rows,
        output_path,
        [
            "source_system",
            "rows",
            "retrieved_is_gold_rate",
            "exact_match",
            "token_f1",
            "anls",
            "numeric_relaxed_accuracy",
            "avg_generation_seconds",
        ],
    )
    return summary_rows


def document_qa_prompt_hash() -> str:
    return hashlib.sha256(DOCUMENT_QA_PROMPT.encode("utf-8")).hexdigest()


def _rows_by_query(rows: Sequence[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    rows_by_query: dict[str, dict[str, Any]] = {}
    duplicates = []
    for row in rows:
        query_id = str(row["query_id"])
        if query_id in rows_by_query:
            duplicates.append(query_id)
        rows_by_query[query_id] = row
    if duplicates:
        raise ValueError(f"{label} predictions contain duplicate query ids: {duplicates[:5]}")
    return rows_by_query


def _top1_doc_id(row: dict[str, Any]) -> str | None:
    hits = row.get("hits") or []
    if not hits:
        return None
    return str(hits[0]["doc_id"])


def _bucket_name(minilm_hit: bool, colqwen_hit: bool) -> str:
    if minilm_hit and colqwen_hit:
        return "both_hit"
    if minilm_hit:
        return "minilm_only"
    if colqwen_hit:
        return "colqwen_only"
    return "neither_hit"


def _best_documents_by_retrieval_id(
    documents: Sequence[DocumentExample],
) -> dict[str, DocumentExample]:
    by_retrieval_id: dict[str, DocumentExample] = {}
    for document in documents:
        retrieval_id = document.retrieval_id
        existing = by_retrieval_id.get(retrieval_id)
        if existing is None or _document_quality(document) > _document_quality(existing):
            by_retrieval_id[retrieval_id] = document
    return by_retrieval_id


def _document_quality(document: DocumentExample) -> tuple[int, int]:
    return (int(bool(document.image_path)), len((document.ocr_text or "").strip()))


def _resolved_image_path(
    document: DocumentExample,
    *,
    project_root: str | Path | None = None,
) -> Path:
    if not document.image_path:
        raise ValueError(f"Document {document.retrieval_id} does not have an image_path")
    normalized = str(document.image_path).replace("\\", "/")
    path = Path(normalized)
    if path.is_absolute():
        return path
    if project_root is not None:
        return Path(project_root) / path
    return path


def _answer_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(row["query_id"]),
        str(row["source_system"]),
        str(row.get("run_id") or ""),
        str(row.get("prompt_hash") or ""),
    )


def _mean(values: Iterable[float]) -> float:
    value_list = [float(value) for value in values]
    if not value_list:
        return 0.0
    return sum(value_list) / len(value_list)


def _mean_bool(values: Iterable[Any]) -> float:
    return _mean(1.0 if bool(value) else 0.0 for value in values)


def _write_csv(rows: Sequence[dict[str, Any]], output_path: str | Path, columns: list[str]) -> None:
    output = ensure_parent(output_path)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})
