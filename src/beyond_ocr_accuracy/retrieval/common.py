from __future__ import annotations

import csv
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from beyond_ocr_accuracy.evaluation.retrieval_metrics import evaluate_rankings
from beyond_ocr_accuracy.schema import DocumentExample, RetrievalHit
from beyond_ocr_accuracy.utils import read_jsonl, write_jsonl


@dataclass(frozen=True, slots=True)
class RetrievalRunData:
    queries: tuple[DocumentExample, ...]
    corpus: tuple[DocumentExample, ...]
    query_path: str
    corpus_path: str
    duplicate_corpus_records_removed: int


def load_retrieval_run_data(
    config: dict[str, Any],
    section_name: str,
) -> RetrievalRunData:
    retrieval_config = config[section_name]
    query_path = _retrieval_input_path(config, section_name)
    query_records = read_jsonl(query_path)
    queries = [DocumentExample.from_dict(record) for record in query_records]
    _validate_queries(queries)

    configured_corpus_path = retrieval_config.get("corpus_jsonl")
    if configured_corpus_path:
        corpus_path = str(configured_corpus_path)
        corpus_records = read_jsonl(corpus_path)
    else:
        corpus_path = query_path
        corpus_records = query_records

    corpus_documents = [DocumentExample.from_dict(record) for record in corpus_records]
    if bool(retrieval_config.get("deduplicate_corpus", True)):
        corpus, removed = deduplicate_corpus(corpus_documents)
    else:
        corpus = corpus_documents
        removed = 0

    _validate_corpus(corpus)
    corpus_ids = {document.retrieval_id for document in corpus}
    missing_gold = sorted(
        {query.retrieval_id for query in queries if query.retrieval_id not in corpus_ids}
    )
    if missing_gold:
        raise ValueError(
            f"Query gold pages are missing from the configured corpus: {missing_gold[:5]}"
        )

    return RetrievalRunData(
        queries=tuple(queries),
        corpus=tuple(corpus),
        query_path=query_path,
        corpus_path=corpus_path,
        duplicate_corpus_records_removed=removed,
    )


def deduplicate_corpus(
    documents: Sequence[DocumentExample],
) -> tuple[list[DocumentExample], int]:
    by_retrieval_id: dict[str, DocumentExample] = {}
    duplicate_count = 0
    for document in documents:
        retrieval_id = document.retrieval_id
        existing = by_retrieval_id.get(retrieval_id)
        if existing is None:
            by_retrieval_id[retrieval_id] = document
            continue
        duplicate_count += 1
        if corpus_record_quality(document) > corpus_record_quality(existing):
            by_retrieval_id[retrieval_id] = document
    return list(by_retrieval_id.values()), duplicate_count


def corpus_record_quality(document: DocumentExample) -> tuple[int, int, int]:
    text = (document.ocr_text or "").strip()
    return (int(bool(text)), len(text), int(bool(document.image_path)))


def evaluation_cutoffs(config: dict[str, Any], top_k: int) -> tuple[int, ...]:
    configured_metrics = config.get("evaluation", {}).get("metrics", [])
    configured_cutoffs = {
        int(match.group(1))
        for metric in configured_metrics
        if (match := re.fullmatch(r"recall@(\d+)", str(metric).lower()))
    }
    cutoffs = configured_cutoffs or {1, 5, 10, 20}
    return tuple(sorted(cutoff for cutoff in cutoffs if cutoff <= top_k))


def evaluate_retrieval_run(
    queries: Sequence[DocumentExample],
    rankings: Sequence[Sequence[RetrievalHit]],
    *,
    cutoffs: Sequence[int],
) -> dict[str, float]:
    return evaluate_rankings(
        gold_ids=[query.retrieval_id for query in queries],
        ranked_ids=[[hit.doc_id for hit in hits] for hits in rankings],
        cutoffs=cutoffs,
        ndcg_cutoffs=(10,),
    )


def write_prediction_rows(
    output_path: str | Path,
    queries: Sequence[DocumentExample],
    rankings: Sequence[Sequence[RetrievalHit]],
    *,
    system_name: str,
) -> None:
    write_jsonl(
        output_path,
        (
            {
                "query_id": query.example_id,
                "gold_doc_id": query.retrieval_id,
                "question": query.question,
                "system": system_name,
                "hits": [hit.to_dict() for hit in hits],
            }
            for query, hits in zip(queries, rankings, strict=True)
        ),
    )


def write_metrics_csv(metrics: dict[str, Any], output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    preferred_columns = [
        "run_name",
        "system",
        "model_name",
        "queries",
        "corpus_documents",
        "top_k",
        "recall@1",
        "recall@5",
        "recall@10",
        "recall@20",
        "ndcg@10",
        "mrr",
        "build_seconds",
        "search_seconds",
        "avg_search_ms",
        "median_search_ms",
        "embedding_device",
        "query_path",
        "corpus_path",
        "duplicate_corpus_records_removed",
        "deduplicate_corpus",
        "index_size_bytes",
        "index_size_mb",
    ]
    columns = [column for column in preferred_columns if column in metrics]
    columns.extend(sorted(set(metrics) - set(columns)))
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerow({column: metrics.get(column) for column in columns})


def retrieval_text(document: DocumentExample) -> str:
    return (document.ocr_text or "").strip() or document.retrieval_id


def candidate_doc_ids_from_queries(
    queries: Sequence[DocumentExample],
    metadata_key: str | None,
) -> list[list[str]] | None:
    if not metadata_key:
        return None
    candidate_sets: list[list[str]] = []
    for query in queries:
        raw = query.metadata.get(metadata_key)
        if not isinstance(raw, list) or not raw:
            raise ValueError(
                f"Query {query.example_id} is missing candidate metadata '{metadata_key}'"
            )
        candidate_ids = [str(value) for value in raw]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError(f"Query {query.example_id} has duplicate candidate page IDs")
        if query.retrieval_id not in candidate_ids:
            raise ValueError(
                f"Gold page {query.retrieval_id} is absent from candidates for {query.example_id}"
            )
        candidate_sets.append(candidate_ids)
    return candidate_sets


def _retrieval_input_path(config: dict[str, Any], section_name: str) -> str:
    configured_input = config[section_name].get("input_jsonl")
    if configured_input:
        return str(configured_input)
    ocr_output = config.get("ocr", {}).get("output_jsonl")
    if ocr_output and Path(ocr_output).exists():
        return str(ocr_output)
    return str(config["dataset"]["output_jsonl"])


def _validate_queries(queries: Sequence[DocumentExample]) -> None:
    query_ids = [query.example_id for query in queries]
    if len(query_ids) != len(set(query_ids)):
        raise ValueError("Retrieval queries contain duplicate query IDs")
    missing_questions = [query.example_id for query in queries if not query.question]
    if missing_questions:
        raise ValueError(f"Retrieval queries are missing question text: {missing_questions[:5]}")


def _validate_corpus(corpus: Sequence[DocumentExample]) -> None:
    corpus_ids = [document.retrieval_id for document in corpus]
    if len(corpus_ids) != len(set(corpus_ids)):
        raise ValueError("Retrieval corpus contains duplicate page IDs after preparation")
    if not corpus:
        raise ValueError("Retrieval corpus is empty")
