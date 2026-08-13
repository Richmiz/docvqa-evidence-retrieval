from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from beyond_ocr_accuracy.config import load_config
from beyond_ocr_accuracy.retrieval.common import (
    candidate_doc_ids_from_queries,
    deduplicate_corpus,
    evaluate_retrieval_run,
    evaluation_cutoffs,
    load_retrieval_run_data,
    retrieval_text,
    write_metrics_csv,
    write_prediction_rows,
)
from beyond_ocr_accuracy.schema import DocumentExample, RetrievalHit


class TextKnnRetriever:
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        model_commit: str | None = None,
        normalize_embeddings: bool = True,
        device: str = "auto",
        *,
        document_prefix: str = "",
        query_prefix: str = "",
        system_name: str = "MiniLM + KNN",
        trust_remote_code: bool = False,
        max_seq_length: int | None = None,
        model: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.model_commit = model_commit
        self.normalize_embeddings = normalize_embeddings
        self.device = _resolve_embedding_device(device)
        self.document_prefix = document_prefix
        self.query_prefix = query_prefix
        self.system_name = system_name
        if model is None:
            from sentence_transformers import SentenceTransformer

            model_kwargs: dict[str, Any] = {}
            if trust_remote_code:
                model_kwargs["trust_remote_code"] = True
            if model_commit:
                model_kwargs["revision"] = model_commit
            self.model = SentenceTransformer(
                model_name,
                device=self.device,
                **model_kwargs,
            )
        else:
            self.model = model
        if max_seq_length is not None:
            self.model.max_seq_length = int(max_seq_length)
        self.max_seq_length = getattr(self.model, "max_seq_length", None)
        self.index = None
        self.documents: list[DocumentExample] = []
        self.document_embeddings: Any | None = None

    def build(self, documents: Sequence[DocumentExample], batch_size: int = 32) -> None:
        import faiss

        self.documents = list(documents)
        texts = [self.document_prefix + retrieval_text(document) for document in self.documents]
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            show_progress_bar=True,
            normalize_embeddings=self.normalize_embeddings,
        ).astype("float32")
        self.document_embeddings = embeddings

        metric_index = faiss.IndexFlatIP(embeddings.shape[1])
        metric_index.add(embeddings)
        self.index = metric_index

    def search(
        self,
        questions: Sequence[str],
        top_k: int = 5,
        batch_size: int = 32,
        query_ids: Sequence[str] | None = None,
        candidate_doc_ids: Sequence[Sequence[str]] | None = None,
    ) -> list[list[RetrievalHit]]:
        if self.index is None:
            raise RuntimeError("Build an index before searching.")
        if query_ids is not None and len(query_ids) != len(questions):
            raise ValueError("query_ids must match the number of questions")
        if candidate_doc_ids is not None and len(candidate_doc_ids) != len(questions):
            raise ValueError("candidate_doc_ids must match the number of questions")
        if not self.documents:
            return [[] for _ in questions]

        query_embeddings = self.model.encode(
            [self.query_prefix + question for question in questions],
            batch_size=batch_size,
            convert_to_numpy=True,
            show_progress_bar=True,
            normalize_embeddings=self.normalize_embeddings,
        ).astype("float32")
        index_by_doc_id = {
            document.retrieval_id: index for index, document in enumerate(self.documents)
        }

        rankings: list[list[RetrievalHit]] = []
        for query_position, query_embedding in enumerate(query_embeddings):
            query_id = query_ids[query_position] if query_ids is not None else str(query_position)
            if candidate_doc_ids is None:
                search_k = min(top_k, len(self.documents))
                query_scores, query_indices = self.index.search(
                    query_embedding.reshape(1, -1), search_k
                )
                ranked_pairs = list(zip(query_scores[0], query_indices[0], strict=True))
            else:
                if self.document_embeddings is None:
                    raise RuntimeError("Document embeddings are unavailable for scoped search")
                missing = [
                    doc_id
                    for doc_id in candidate_doc_ids[query_position]
                    if doc_id not in index_by_doc_id
                ]
                if missing:
                    raise ValueError(
                        f"Candidate pages are absent from the dense corpus: {missing[:5]}"
                    )
                candidate_indices = [
                    index_by_doc_id[doc_id] for doc_id in candidate_doc_ids[query_position]
                ]
                candidate_scores = self.document_embeddings[candidate_indices] @ query_embedding
                ranked_pairs = sorted(
                    zip(candidate_scores, candidate_indices, strict=True),
                    key=lambda item: (-float(item[0]), self.documents[int(item[1])].retrieval_id),
                )[:top_k]
            query_hits: list[RetrievalHit] = []
            for rank, (score, document_index) in enumerate(
                ranked_pairs,
                start=1,
            ):
                if document_index < 0:
                    continue
                document = self.documents[int(document_index)]
                query_hits.append(
                    RetrievalHit(
                        query_id=query_id,
                        doc_id=document.retrieval_id,
                        score=float(score),
                        rank=rank,
                        metadata={
                            "example_id": document.example_id,
                            "system": self.system_name,
                        },
                    )
                )
            rankings.append(query_hits)
        return rankings

    def save_index(self, path: str | Path) -> None:
        if self.index is None:
            raise RuntimeError("No index has been built.")
        import faiss

        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(output))
        metadata_path = output.with_suffix(output.suffix + ".metadata.json")
        metadata = {
            "model_name": self.model_name,
            "system": self.system_name,
            "normalize_embeddings": self.normalize_embeddings,
            "max_seq_length": self.max_seq_length,
            "document_prefix": self.document_prefix,
            "query_prefix": self.query_prefix,
            "documents": [document.to_dict() for document in self.documents],
        }
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def run_text_knn(config_path: str | Path) -> dict[str, Any]:
    config = load_config(config_path)
    return run_text_knn_config(config)


def run_text_knn_config(config: dict[str, Any]) -> dict[str, Any]:
    return run_embedding_retrieval_config(
        config,
        section_name="text_retrieval",
        system_name="MiniLM + KNN",
    )


def run_embedding_retrieval_config(
    config: dict[str, Any],
    *,
    section_name: str,
    system_name: str,
) -> dict[str, Any]:
    experiment_name = config["experiment"]["name"]
    retrieval_config = config[section_name]
    run_data = load_retrieval_run_data(config, section_name)
    max_seq_length_value = retrieval_config.get("max_seq_length")
    retriever = TextKnnRetriever(
        model_name=retrieval_config["model_name"],
        model_commit=retrieval_config.get("model_commit"),
        normalize_embeddings=bool(retrieval_config.get("normalize_embeddings", True)),
        device=str(retrieval_config.get("device", "auto")),
        document_prefix=str(retrieval_config.get("document_prefix", "")),
        query_prefix=str(retrieval_config.get("query_prefix", "")),
        system_name=system_name,
        trust_remote_code=bool(retrieval_config.get("trust_remote_code", False)),
        max_seq_length=(int(max_seq_length_value) if max_seq_length_value is not None else None),
    )

    started = time.perf_counter()
    retriever.build(
        run_data.corpus,
        batch_size=int(retrieval_config.get("batch_size", 32)),
    )
    build_seconds = time.perf_counter() - started

    top_k = int(retrieval_config.get("top_k", 5))
    started = time.perf_counter()
    candidate_doc_ids = candidate_doc_ids_from_queries(
        run_data.queries,
        retrieval_config.get("candidate_page_ids_metadata_key"),
    )
    rankings = retriever.search(
        [query.question for query in run_data.queries],
        top_k=top_k,
        batch_size=int(retrieval_config.get("batch_size", 32)),
        query_ids=[query.example_id for query in run_data.queries],
        candidate_doc_ids=candidate_doc_ids,
    )
    search_seconds = time.perf_counter() - started

    index_path = retrieval_config.get("index_path")
    if index_path:
        retriever.save_index(index_path)

    write_prediction_rows(
        retrieval_config["predictions_path"],
        run_data.queries,
        rankings,
        system_name=system_name,
    )

    metrics = evaluate_retrieval_run(
        run_data.queries,
        rankings,
        cutoffs=evaluation_cutoffs(config, top_k),
    )
    metrics.update(
        {
            "run_name": experiment_name,
            "system": system_name,
            "model_name": retrieval_config["model_name"],
            "queries": len(run_data.queries),
            "corpus_documents": len(run_data.corpus),
            "top_k": top_k,
            "build_seconds": build_seconds,
            "search_seconds": search_seconds,
            "avg_search_ms": search_seconds / max(len(run_data.queries), 1) * 1000,
            "embedding_device": retriever.device,
            "max_seq_length": retriever.max_seq_length,
            "normalize_embeddings": retriever.normalize_embeddings,
            "query_path": run_data.query_path,
            "corpus_path": run_data.corpus_path,
            "duplicate_corpus_records_removed": (run_data.duplicate_corpus_records_removed),
            "candidate_scope": (
                "metadata_restricted" if candidate_doc_ids is not None else "global_corpus"
            ),
            "deduplicate_corpus": bool(retrieval_config.get("deduplicate_corpus", True)),
        }
    )
    if index_path and Path(index_path).exists():
        index_size_bytes = Path(index_path).stat().st_size
        metrics["index_size_bytes"] = index_size_bytes
        metrics["index_size_mb"] = index_size_bytes / (1024 * 1024)

    metrics_path = retrieval_config.get(
        "metrics_path",
        f"reports/tables/{experiment_name}_{section_name}_metrics.csv",
    )
    write_metrics_csv(metrics, metrics_path)
    return metrics


def _retrieval_text(document: DocumentExample) -> str:
    return retrieval_text(document)


def _retrieval_corpus(
    documents: list[DocumentExample],
    deduplicate: bool = True,
) -> tuple[list[DocumentExample], int]:
    if not deduplicate:
        return documents, 0
    return deduplicate_corpus(documents)


def _resolve_embedding_device(device: str) -> str:
    normalized = str(device or "auto").strip().lower()
    if normalized in {"auto", "gpu"}:
        return "cuda" if _cuda_is_available() else "cpu"
    if normalized == "cuda" and not _cuda_is_available():
        raise RuntimeError(
            "Text retrieval was configured with device='cuda', but torch cannot see CUDA "
            "in this environment. Use device='auto' to fall back to CPU, or install a "
            "CUDA-enabled torch build in the active notebook kernel."
        )
    if normalized in {"cuda", "cpu", "mps"}:
        return normalized
    raise ValueError("Text retrieval device must be auto, cuda, gpu, cpu, or mps.")


def _cuda_is_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and evaluate MiniLM/KNN text retrieval.")
    parser.add_argument("--config", required=True, help="Experiment YAML config path.")
    args = parser.parse_args()
    print(json.dumps(run_text_knn(args.config), indent=2))


if __name__ == "__main__":
    main()
