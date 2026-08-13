from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import statistics
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from beyond_ocr_accuracy.config import load_config
from beyond_ocr_accuracy.retrieval.common import (
    candidate_doc_ids_from_queries,
    evaluate_retrieval_run,
    evaluation_cutoffs,
    load_retrieval_run_data,
    retrieval_text,
    write_metrics_csv,
    write_prediction_rows,
)
from beyond_ocr_accuracy.schema import DocumentExample, RetrievalHit

SYSTEM_NAME = "BM25 (OCR text)"
TOKEN_PATTERN = re.compile(r"\w+(?:[./:-]\w+)*", flags=re.UNICODE)


class BM25Retriever:
    def __init__(self, *, k1: float = 1.2, b: float = 0.75) -> None:
        if k1 <= 0:
            raise ValueError("BM25 k1 must be positive")
        if not 0 <= b <= 1:
            raise ValueError("BM25 b must be between 0 and 1")
        self.k1 = float(k1)
        self.b = float(b)
        self.documents: list[DocumentExample] = []
        self.document_lengths: list[int] = []
        self.average_document_length = 0.0
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.idf: dict[str, float] = {}
        self.last_query_seconds: list[float] = []

    def build(self, documents: Sequence[DocumentExample]) -> None:
        self.documents = list(documents)
        posting_builder: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.document_lengths = []
        for document_index, document in enumerate(self.documents):
            tokens = tokenize(retrieval_text(document))
            self.document_lengths.append(len(tokens))
            for token, frequency in Counter(tokens).items():
                posting_builder[token].append((document_index, frequency))

        document_count = len(self.documents)
        self.average_document_length = (
            sum(self.document_lengths) / document_count if document_count else 0.0
        )
        self.postings = dict(posting_builder)
        self.idf = {
            token: math.log(1.0 + (document_count - len(postings) + 0.5) / (len(postings) + 0.5))
            for token, postings in self.postings.items()
        }

    def search(
        self,
        questions: Sequence[str],
        *,
        top_k: int = 100,
        query_ids: Sequence[str] | None = None,
        candidate_doc_ids: Sequence[Sequence[str]] | None = None,
    ) -> list[list[RetrievalHit]]:
        if not self.documents:
            raise RuntimeError("Build the BM25 index before searching")
        if query_ids is not None and len(query_ids) != len(questions):
            raise ValueError("query_ids must match the number of questions")
        if candidate_doc_ids is not None and len(candidate_doc_ids) != len(questions):
            raise ValueError("candidate_doc_ids must match the number of questions")

        deterministic_order = sorted(
            range(len(self.documents)),
            key=lambda index: self.documents[index].retrieval_id,
        )
        index_by_doc_id = {
            document.retrieval_id: index for index, document in enumerate(self.documents)
        }
        rankings: list[list[RetrievalHit]] = []
        self.last_query_seconds = []
        for query_position, question in enumerate(questions):
            started = time.perf_counter()
            scores: dict[int, float] = defaultdict(float)
            if candidate_doc_ids is None:
                candidate_indices = deterministic_order
                allowed_indices: set[int] | None = None
            else:
                missing = [
                    doc_id
                    for doc_id in candidate_doc_ids[query_position]
                    if doc_id not in index_by_doc_id
                ]
                if missing:
                    raise ValueError(
                        f"Candidate pages are absent from the BM25 corpus: {missing[:5]}"
                    )
                candidate_indices = sorted(
                    (index_by_doc_id[doc_id] for doc_id in candidate_doc_ids[query_position]),
                    key=lambda index: self.documents[index].retrieval_id,
                )
                allowed_indices = set(candidate_indices)
            search_k = min(top_k, len(candidate_indices))
            for token, query_frequency in Counter(tokenize(question)).items():
                token_idf = self.idf.get(token)
                if token_idf is None:
                    continue
                for document_index, term_frequency in self.postings[token]:
                    if allowed_indices is not None and document_index not in allowed_indices:
                        continue
                    document_length = self.document_lengths[document_index]
                    length_ratio = (
                        document_length / self.average_document_length
                        if self.average_document_length
                        else 0.0
                    )
                    denominator = term_frequency + self.k1 * (1.0 - self.b + self.b * length_ratio)
                    scores[document_index] += (
                        query_frequency
                        * token_idf
                        * (term_frequency * (self.k1 + 1.0))
                        / denominator
                    )

            ranked_indices = sorted(
                scores,
                key=lambda index: (
                    -scores[index],
                    self.documents[index].retrieval_id,
                ),
            )
            if len(ranked_indices) < search_k:
                ranked_set = set(ranked_indices)
                ranked_indices.extend(
                    index for index in candidate_indices if index not in ranked_set
                )
            ranked_indices = ranked_indices[:search_k]
            query_id = query_ids[query_position] if query_ids is not None else str(query_position)
            hits = [
                RetrievalHit(
                    query_id=query_id,
                    doc_id=self.documents[document_index].retrieval_id,
                    score=float(scores.get(document_index, 0.0)),
                    rank=rank,
                    metadata={
                        "example_id": self.documents[document_index].example_id,
                        "system": SYSTEM_NAME,
                    },
                )
                for rank, document_index in enumerate(ranked_indices, start=1)
            ]
            rankings.append(hits)
            self.last_query_seconds.append(time.perf_counter() - started)
        return rankings

    def save_index(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "system": SYSTEM_NAME,
            "k1": self.k1,
            "b": self.b,
            "average_document_length": self.average_document_length,
            "documents": [
                {
                    "example_id": document.example_id,
                    "retrieval_id": document.retrieval_id,
                    "document_length": self.document_lengths[index],
                }
                for index, document in enumerate(self.documents)
            ],
            "idf": self.idf,
            "postings": {token: postings for token, postings in self.postings.items()},
        }
        open_function = gzip.open if output.suffix == ".gz" else open
        with open_function(output, "wt", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.casefold())


def run_bm25(config_path: str | Path) -> dict[str, Any]:
    config = load_config(config_path)
    return run_bm25_config(config)


def run_bm25_config(config: dict[str, Any]) -> dict[str, Any]:
    experiment_name = config["experiment"]["name"]
    retrieval_config = config["bm25_retrieval"]
    run_data = load_retrieval_run_data(config, "bm25_retrieval")
    retriever = BM25Retriever(
        k1=float(retrieval_config.get("k1", 1.2)),
        b=float(retrieval_config.get("b", 0.75)),
    )

    started = time.perf_counter()
    retriever.build(run_data.corpus)
    build_seconds = time.perf_counter() - started

    top_k = int(retrieval_config.get("top_k", 100))
    started = time.perf_counter()
    candidate_doc_ids = candidate_doc_ids_from_queries(
        run_data.queries,
        retrieval_config.get("candidate_page_ids_metadata_key"),
    )
    rankings = retriever.search(
        [query.question for query in run_data.queries],
        top_k=top_k,
        query_ids=[query.example_id for query in run_data.queries],
        candidate_doc_ids=candidate_doc_ids,
    )
    search_seconds = time.perf_counter() - started

    predictions_path = retrieval_config["predictions_path"]
    write_prediction_rows(
        predictions_path,
        run_data.queries,
        rankings,
        system_name=SYSTEM_NAME,
    )

    index_path = retrieval_config.get("index_path")
    if index_path:
        retriever.save_index(index_path)

    metrics = evaluate_retrieval_run(
        run_data.queries,
        rankings,
        cutoffs=evaluation_cutoffs(config, top_k),
    )
    metrics.update(
        {
            "run_name": experiment_name,
            "system": SYSTEM_NAME,
            "model_name": "Okapi BM25",
            "queries": len(run_data.queries),
            "corpus_documents": len(run_data.corpus),
            "top_k": top_k,
            "k1": retriever.k1,
            "b": retriever.b,
            "tokenizer": TOKEN_PATTERN.pattern,
            "build_seconds": build_seconds,
            "search_seconds": search_seconds,
            "avg_search_ms": search_seconds / max(len(run_data.queries), 1) * 1000,
            "median_search_ms": statistics.median(retriever.last_query_seconds) * 1000,
            "query_path": run_data.query_path,
            "corpus_path": run_data.corpus_path,
            "duplicate_corpus_records_removed": (run_data.duplicate_corpus_records_removed),
            "candidate_scope": (
                "metadata_restricted" if candidate_doc_ids is not None else "global_corpus"
            ),
            "deduplicate_corpus": bool(retrieval_config.get("deduplicate_corpus", True)),
        }
    )
    if index_path:
        index_size_bytes = Path(index_path).stat().st_size
        metrics["index_size_bytes"] = index_size_bytes
        metrics["index_size_mb"] = index_size_bytes / (1024 * 1024)

    write_metrics_csv(metrics, retrieval_config["metrics_path"])
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and evaluate BM25 over canonical OCR text.")
    parser.add_argument("--config", required=True, help="Study YAML config path.")
    args = parser.parse_args()
    print(json.dumps(run_bm25(args.config), indent=2))


if __name__ == "__main__":
    main()
