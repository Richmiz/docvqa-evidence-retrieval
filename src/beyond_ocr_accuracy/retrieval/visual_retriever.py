from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any

from PIL import Image

from beyond_ocr_accuracy.analysis.retrieval_diagnostics import (
    compare_prediction_sets_named,
    write_summary_csv,
)
from beyond_ocr_accuracy.config import load_config
from beyond_ocr_accuracy.evaluation.retrieval_metrics import evaluate_rankings
from beyond_ocr_accuracy.retrieval.common import (
    candidate_doc_ids_from_queries,
    evaluate_retrieval_run,
    evaluation_cutoffs,
    load_retrieval_run_data,
    write_prediction_rows,
)
from beyond_ocr_accuracy.retrieval.common import (
    write_metrics_csv as write_retrieval_metrics_csv,
)
from beyond_ocr_accuracy.schema import DocumentExample, RetrievalHit
from beyond_ocr_accuracy.utils import read_jsonl

SYSTEM_NAME = "ColQwen visual retrieval"


class VisualRetriever:
    """ColQwen/ColPali-style visual document retriever."""

    def __init__(
        self,
        model_name: str = "vidore/colqwen2-v1.0-hf",
        model_commit: str | None = None,
        *,
        device: str = "auto",
        dtype: str = "auto",
        require_cuda: bool = True,
        processor: Any | None = None,
        model: Any | None = None,
        torch_module: Any | None = None,
        image_project_root: str | Path | None = None,
    ) -> None:
        self.model_name = model_name
        self.model_commit = model_commit
        self._configured_device = device
        self._configured_dtype = dtype
        self.require_cuda = require_cuda
        self.image_project_root = Path(image_project_root) if image_project_root else None
        self.documents: list[DocumentExample] = []
        self.document_embeddings: list[Any] = []
        self.cache_used = False

        if processor is not None and model is not None:
            self.processor = processor
            self.model = model.eval() if hasattr(model, "eval") else model
            self.torch = torch_module or _import_torch()
            self.device = self._resolve_device(self.torch, device, require_cuda=False)
            return

        self.torch = torch_module or _import_torch()
        self.device = self._resolve_device(self.torch, device, require_cuda=require_cuda)
        self.processor, self.model = self._load_transformers_backend()

    def build(
        self,
        documents: list[DocumentExample],
        *,
        batch_size: int = 1,
        embedding_cache_path: str | Path | None = None,
        use_cache: bool = True,
    ) -> None:
        cache_path = Path(embedding_cache_path) if embedding_cache_path else None
        if cache_path and use_cache and cache_path.exists():
            self._load_embedding_cache(cache_path)
            self._validate_cached_corpus(documents, cache_path)
            self.cache_used = True
            return

        self.documents = documents
        self.document_embeddings = []
        for start in range(0, len(documents), batch_size):
            batch_documents = documents[start : start + batch_size]
            images = [
                _load_rgb_image(document, project_root=self.image_project_root)
                for document in batch_documents
            ]
            try:
                inputs = _prepare_image_inputs(self.processor, images, self.torch)
                inputs = inputs.to(self._model_device())
                with self.torch.inference_mode():
                    outputs = self.model(**inputs)
                embeddings = _as_embedding_list(outputs.embeddings, self.torch)
                self.document_embeddings.extend(embeddings)
            finally:
                for image in images:
                    image.close()

        if cache_path:
            self.save_embeddings(cache_path)

    def search(
        self,
        questions: list[str],
        *,
        top_k: int = 5,
        batch_size: int = 1,
        score_batch_size: int = 8,
        query_ids: Sequence[str] | None = None,
        candidate_doc_ids: Sequence[Sequence[str]] | None = None,
    ) -> list[list[RetrievalHit]]:
        if not self.document_embeddings:
            raise RuntimeError("Build or load visual embeddings before searching.")
        if query_ids is not None and len(query_ids) != len(questions):
            raise ValueError("query_ids must match the number of questions")
        if candidate_doc_ids is not None and len(candidate_doc_ids) != len(questions):
            raise ValueError("candidate_doc_ids must match the number of questions")

        rankings: list[list[RetrievalHit]] = []
        for start in range(0, len(questions), batch_size):
            batch_questions = questions[start : start + batch_size]
            inputs = _prepare_query_inputs(self.processor, batch_questions).to(self._model_device())
            with self.torch.inference_mode():
                outputs = self.model(**inputs)
            query_embeddings = _as_embedding_list(outputs.embeddings, self.torch)

            for offset, query_embedding in enumerate(query_embeddings):
                query_position = start + offset
                query_id = (
                    query_ids[query_position] if query_ids is not None else str(query_position)
                )
                rankings.append(
                    self._rank_documents(
                        query_embedding=query_embedding,
                        query_id=query_id,
                        top_k=top_k,
                        score_batch_size=score_batch_size,
                        candidate_doc_ids=(
                            candidate_doc_ids[query_position]
                            if candidate_doc_ids is not None
                            else None
                        ),
                    )
                )
        return rankings

    def save_embeddings(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        self.torch.save(
            {
                "model_name": self.model_name,
                "model_commit": self.model_commit,
                "documents": [document.to_dict() for document in self.documents],
                "embeddings": [embedding.detach().cpu() for embedding in self.document_embeddings],
            },
            output,
        )

    def _rank_documents(
        self,
        *,
        query_embedding: Any,
        query_id: str,
        top_k: int,
        score_batch_size: int,
        candidate_doc_ids: Sequence[str] | None = None,
    ) -> list[RetrievalHit]:
        scores_and_indices: list[tuple[float, int]] = []
        query_tensor = _query_for_scoring(query_embedding, self.torch)
        if candidate_doc_ids is None:
            document_indices = list(range(len(self.document_embeddings)))
        else:
            index_by_doc_id = {
                document.retrieval_id: index for index, document in enumerate(self.documents)
            }
            missing = [doc_id for doc_id in candidate_doc_ids if doc_id not in index_by_doc_id]
            if missing:
                raise ValueError(
                    f"Candidate pages are absent from the visual corpus: {missing[:5]}"
                )
            document_indices = [index_by_doc_id[doc_id] for doc_id in candidate_doc_ids]
        for start in range(0, len(document_indices), score_batch_size):
            batch_indices = document_indices[start : start + score_batch_size]
            batch_embeddings = [
                self.document_embeddings[index].to("cpu").to(self.torch.float32)
                for index in batch_indices
            ]
            scores = self.processor.score_retrieval(query_tensor, batch_embeddings)
            for offset, score in enumerate(_flatten_scores(scores)):
                scores_and_indices.append((float(score), batch_indices[offset]))

        ranked = sorted(
            scores_and_indices,
            key=lambda item: (-item[0], self.documents[item[1]].retrieval_id),
        )[:top_k]
        hits: list[RetrievalHit] = []
        for rank, (score, document_index) in enumerate(ranked, start=1):
            document = self.documents[document_index]
            hits.append(
                RetrievalHit(
                    query_id=query_id,
                    doc_id=document.retrieval_id,
                    score=score,
                    rank=rank,
                    metadata={"example_id": document.example_id, "system": SYSTEM_NAME},
                )
            )
        return hits

    def _load_embedding_cache(self, path: Path) -> None:
        payload = self.torch.load(path, map_location="cpu")
        cached_model = payload.get("model_name")
        cached_commit = payload.get("model_commit")
        if cached_model and cached_model != self.model_name:
            raise ValueError(
                f"Embedding cache was built for {cached_model}, not {self.model_name}: {path}"
            )
        if self.model_commit and cached_commit != self.model_commit:
            raise ValueError(f"Embedding cache commit differs from {self.model_commit}: {path}")
        self.documents = [DocumentExample.from_dict(record) for record in payload["documents"]]
        self.document_embeddings = [
            embedding.to("cpu").to(self.torch.float32) for embedding in payload["embeddings"]
        ]
        if len(self.documents) != len(self.document_embeddings):
            raise ValueError(
                f"Visual embedding cache has a document/embedding count mismatch: {path}"
            )

    def _validate_cached_corpus(
        self,
        expected_documents: Sequence[DocumentExample],
        cache_path: Path,
    ) -> None:
        cached_ids = [document.retrieval_id for document in self.documents]
        expected_ids = [document.retrieval_id for document in expected_documents]
        if len(cached_ids) != len(set(cached_ids)):
            raise ValueError(f"Visual embedding cache contains duplicate page IDs: {cache_path}")
        if set(cached_ids) != set(expected_ids):
            missing = sorted(set(expected_ids) - set(cached_ids))
            unexpected = sorted(set(cached_ids) - set(expected_ids))
            raise ValueError(
                "Visual embedding cache does not match the canonical corpus. "
                f"Missing={missing[:5]}, unexpected={unexpected[:5]}: {cache_path}"
            )

    def _load_transformers_backend(self) -> tuple[Any, Any]:
        from transformers import AutoProcessor, ColPaliForRetrieval

        pretrained_kwargs = {}
        if self.model_commit:
            pretrained_kwargs["revision"] = self.model_commit
        processor = AutoProcessor.from_pretrained(self.model_name, **pretrained_kwargs)
        dtype = _resolve_dtype(self.torch, self._configured_dtype, self.device)
        kwargs: dict[str, Any] = dict(pretrained_kwargs)
        if dtype is not None:
            kwargs["dtype"] = dtype
        if self.device == "cuda":
            kwargs["device_map"] = "auto"

        try:
            model = ColPaliForRetrieval.from_pretrained(self.model_name, **kwargs)
        except TypeError:
            if "dtype" in kwargs:
                kwargs["torch_dtype"] = kwargs.pop("dtype")
            model = ColPaliForRetrieval.from_pretrained(self.model_name, **kwargs)
        _patch_colpali_forward_for_missing_image_hidden_states(model)

        if self.device != "cuda" and hasattr(model, "to"):
            model = model.to(self.device)
        return processor, model.eval()

    def _resolve_device(self, torch: Any, device: str, *, require_cuda: bool) -> str:
        if device == "auto":
            resolved = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            resolved = device
        if require_cuda and resolved != "cuda":
            raise RuntimeError(
                "ColQwen visual retrieval is configured for a full GPU run, but PyTorch "
                "cannot see CUDA in this environment. Install a CUDA-enabled torch build "
                "in the active environment, then rerun the visual experiment."
            )
        return resolved

    def _model_device(self) -> Any:
        if hasattr(self.model, "device"):
            return self.model.device
        try:
            return next(self.model.parameters()).device
        except Exception:
            return self.device


def run_visual_retrieval(config_path: str) -> dict[str, Any]:
    config = load_config(config_path)
    return run_visual_retrieval_config(config, project_root=_infer_project_root(config_path))


def run_visual_retrieval_config(
    config: dict[str, Any],
    *,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    experiment_name = config["experiment"]["name"]
    retrieval_config = config["visual_retrieval"]
    root_path = Path(project_root) if project_root else None
    run_data = load_retrieval_run_data(config, "visual_retrieval")

    retriever = VisualRetriever(
        model_name=retrieval_config.get("model_name", "vidore/colqwen2-v1.0-hf"),
        model_commit=retrieval_config.get("model_commit"),
        device=retrieval_config.get("device", "auto"),
        dtype=retrieval_config.get("dtype", "auto"),
        require_cuda=bool(retrieval_config.get("require_cuda", True)),
        image_project_root=root_path,
    )
    embedding_cache_path = retrieval_config.get(
        "embedding_cache_path", f"data/indexes/{experiment_name}_colqwen_embeddings.pt"
    )
    started = time.perf_counter()
    retriever.build(
        list(run_data.corpus),
        batch_size=int(retrieval_config.get("batch_size", 1)),
        embedding_cache_path=embedding_cache_path,
        use_cache=bool(retrieval_config.get("use_cache", True)),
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
        batch_size=int(retrieval_config.get("query_batch_size", 1)),
        score_batch_size=int(retrieval_config.get("score_batch_size", 8)),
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
    metrics = evaluate_retrieval_run(
        run_data.queries,
        rankings,
        cutoffs=evaluation_cutoffs(config, top_k),
    )
    metrics.update(
        {
            "run_name": experiment_name,
            "system": SYSTEM_NAME,
            "model_name": retriever.model_name,
            "queries": len(run_data.queries),
            "corpus_documents": len(run_data.corpus),
            "top_k": top_k,
            "build_seconds": build_seconds,
            "search_seconds": search_seconds,
            "avg_search_ms": search_seconds / max(len(run_data.queries), 1) * 1000,
            "query_path": run_data.query_path,
            "corpus_path": run_data.corpus_path,
            "embedding_cache_used": retriever.cache_used,
            "embedding_cache_path": embedding_cache_path or "",
            "duplicate_corpus_records_removed": (run_data.duplicate_corpus_records_removed),
            "candidate_scope": (
                "metadata_restricted" if candidate_doc_ids is not None else "global_corpus"
            ),
            "deduplicate_corpus": bool(retrieval_config.get("deduplicate_corpus", True)),
        }
    )
    if embedding_cache_path and Path(embedding_cache_path).exists():
        index_size_bytes = Path(embedding_cache_path).stat().st_size
        metrics["index_size_bytes"] = index_size_bytes
        metrics["index_size_mb"] = index_size_bytes / (1024 * 1024)

    metrics_path = retrieval_config.get(
        "metrics_path", f"reports/tables/{experiment_name}_visual_metrics.csv"
    )
    write_retrieval_metrics_csv(metrics, metrics_path)
    _write_text_vs_visual_outputs(config, metrics, predictions_path)
    return metrics


def _visual_prediction_row(document: DocumentExample, hits: list[RetrievalHit]) -> dict[str, Any]:
    return {
        "query_id": document.example_id,
        "gold_doc_id": document.retrieval_id,
        "question": document.question,
        "hits": [{**hit.to_dict(), "system": SYSTEM_NAME} for hit in hits],
    }


def _visual_retrieval_input_path(config: dict[str, Any]) -> str:
    configured_input = config["visual_retrieval"].get("input_jsonl")
    if configured_input:
        return str(configured_input)

    ocr_output = config.get("ocr", {}).get("output_jsonl")
    if ocr_output and Path(ocr_output).exists():
        return str(ocr_output)

    return str(config["dataset"]["output_jsonl"])


def _write_text_vs_visual_outputs(
    config: dict[str, Any],
    visual_metrics: dict[str, Any],
    visual_predictions_path: str | Path,
) -> None:
    visual_config = config["visual_retrieval"]
    experiment_name = config["experiment"]["name"]
    text_predictions_path = config["text_retrieval"]["predictions_path"]
    if Path(text_predictions_path).exists():
        text_predictions = read_jsonl(text_predictions_path)
        visual_predictions = read_jsonl(visual_predictions_path)
        diagnostics = compare_prediction_sets_named(
            text_predictions,
            visual_predictions,
            k=int(visual_config.get("diagnostic_k", 5)),
            left_label="text",
            right_label="visual",
        )
        write_summary_csv(
            [{"section": "text_vs_visual_top5", **diagnostics}],
            visual_config.get(
                "diagnostics_path",
                f"reports/tables/{experiment_name}_text_vs_visual_diagnostics.csv",
            ),
        )

    comparison_path = visual_config.get(
        "comparison_path", f"reports/tables/{experiment_name}_text_vs_visual_metrics.csv"
    )
    _write_comparison_csv(
        rows=[_text_baseline_row(config), _comparison_row_from_metrics(visual_metrics)],
        output_path=comparison_path,
    )


def _text_baseline_row(config: dict[str, Any]) -> dict[str, Any]:
    text_config = config.get("text_retrieval", {})
    predictions_path = text_config.get("predictions_path")
    if predictions_path and Path(predictions_path).exists():
        predictions = read_jsonl(predictions_path)
        metrics = evaluate_rankings(
            gold_ids=[str(row["gold_doc_id"]) for row in predictions],
            ranked_ids=[[str(hit["doc_id"]) for hit in row.get("hits", [])] for row in predictions],
            cutoffs=(1, 5),
        )
        metrics["system"] = "MiniLM + KNN"
        return _comparison_row_from_metrics(metrics)

    metrics_path = text_config.get("metrics_path")
    if metrics_path and Path(metrics_path).exists():
        with Path(metrics_path).open("r", encoding="utf-8", newline="") as handle:
            row = next(csv.DictReader(handle))
        return _comparison_row_from_metrics(row)

    return {"system": "MiniLM + KNN", "recall@1": None, "recall@5": None, "mrr": None}


def _comparison_row_from_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "system": metrics.get("system"),
        "recall@1": metrics.get("recall@1"),
        "recall@5": metrics.get("recall@5"),
        "mrr": metrics.get("mrr"),
    }


def _write_comparison_csv(rows: list[dict[str, Any]], output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = ["system", "recall@1", "recall@5", "mrr"]
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _write_metrics_csv(metrics: dict[str, Any], output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    preferred_columns = [
        "run_name",
        "system",
        "queries",
        "recall@1",
        "recall@5",
        "mrr",
        "build_seconds",
        "search_seconds",
        "avg_search_ms",
        "corpus_documents",
        "unique_retrieval_ids",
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


def _load_rgb_image(
    document: DocumentExample,
    *,
    project_root: str | Path | None = None,
) -> Image.Image:
    if not document.image_path:
        raise ValueError(f"Missing image path for document {document.example_id}")
    image_path = _resolve_image_path(document.image_path, project_root=project_root)
    if not image_path.exists():
        raise FileNotFoundError(
            f"Missing image file for document {document.example_id}: {image_path}"
        )
    return Image.open(image_path).convert("RGB")


def _resolve_image_path(
    image_path: str | Path,
    *,
    project_root: str | Path | None = None,
) -> Path:
    raw_path = Path(image_path)
    normalized_path = Path(str(image_path).replace("\\", "/"))
    candidates = [raw_path, normalized_path]
    if project_root:
        root = Path(project_root)
        candidates.extend([root / raw_path, root / normalized_path])
    candidates.extend([Path.cwd() / raw_path, Path.cwd() / normalized_path])

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return normalized_path


def _infer_project_root(path: str | Path) -> Path:
    resolved = Path(path).resolve()
    for parent in (resolved.parent, *resolved.parents):
        if (parent / "pyproject.toml").exists() or (parent / "configs").exists():
            return parent
    return resolved.parent


def _prepare_image_inputs(processor: Any, images: list[Image.Image], torch: Any) -> Any:
    if hasattr(processor, "process_images"):
        inputs = processor.process_images(images=images, return_tensors="pt")
    else:
        try:
            inputs = processor(
                images=images,
                return_tensors="pt",
                return_mm_token_type_ids=True,
            )
        except TypeError:
            inputs = processor(images=images)
    return _ensure_mm_token_type_ids(inputs, processor, torch)


def _prepare_query_inputs(processor: Any, questions: list[str]) -> Any:
    if hasattr(processor, "process_queries"):
        return processor.process_queries(text=questions, return_tensors="pt")
    try:
        return processor(text=questions, return_tensors="pt")
    except TypeError:
        return processor(text=questions)


def _ensure_mm_token_type_ids(inputs: Any, processor: Any, torch: Any) -> Any:
    if "mm_token_type_ids" in inputs:
        return inputs
    if "input_ids" not in inputs:
        return inputs
    if "image_grid_thw" not in inputs and "video_grid_thw" not in inputs:
        return inputs

    input_ids = inputs["input_ids"]
    image_ids = _multimodal_token_ids(processor, "image")
    video_ids = _multimodal_token_ids(processor, "video")
    audio_ids = _multimodal_token_ids(processor, "audio")

    if hasattr(input_ids, "clone"):
        mm_token_type_ids = torch.zeros_like(input_ids)
        _fill_token_type_ids(mm_token_type_ids, input_ids, image_ids, token_type=1, torch=torch)
        _fill_token_type_ids(mm_token_type_ids, input_ids, video_ids, token_type=2, torch=torch)
        _fill_token_type_ids(mm_token_type_ids, input_ids, audio_ids, token_type=3, torch=torch)
    elif hasattr(processor, "create_mm_token_type_ids"):
        existing_image_ids = getattr(processor, "image_ids", None)
        existing_video_ids = getattr(processor, "video_ids", None)
        existing_audio_ids = getattr(processor, "audio_ids", None)
        processor.image_ids = image_ids
        processor.video_ids = video_ids
        processor.audio_ids = audio_ids
        try:
            mm_token_type_ids = processor.create_mm_token_type_ids(input_ids)
        finally:
            processor.image_ids = existing_image_ids
            processor.video_ids = existing_video_ids
            processor.audio_ids = existing_audio_ids
    else:
        return inputs

    inputs["mm_token_type_ids"] = mm_token_type_ids
    return inputs


def _fill_token_type_ids(
    output: Any,
    input_ids: Any,
    token_ids: list[int],
    *,
    token_type: int,
    torch: Any,
) -> None:
    if not token_ids:
        return
    token_tensor = torch.as_tensor(token_ids, device=input_ids.device)
    output[torch.isin(input_ids, token_tensor)] = token_type


def _multimodal_token_ids(processor: Any, modality: str) -> list[int]:
    ids = [
        int(token_id)
        for token_id in getattr(processor, f"{modality}_ids", []) or []
        if token_id is not None
    ]
    direct_id = getattr(processor, f"{modality}_token_id", None)
    if direct_id is not None:
        ids.append(int(direct_id))

    token = getattr(processor, f"{modality}_token", None)
    tokenizer = getattr(processor, "tokenizer", None)
    if token and tokenizer is not None and hasattr(tokenizer, "convert_tokens_to_ids"):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if isinstance(token_id, int) and token_id >= 0:
            ids.append(token_id)

    return sorted(set(ids))


def _patch_colpali_forward_for_missing_image_hidden_states(model: Any) -> None:
    if getattr(model, "_boa_colpali_forward_patched", False):
        return
    if not all(hasattr(model, name) for name in ("vlm", "embedding_proj_layer", "config")):
        return

    bound_forward = MethodType(_colpali_forward_without_required_image_hidden_states, model)
    if hasattr(model, "_old_forward"):
        model._old_forward = bound_forward
    else:
        model.forward = bound_forward
    model._boa_colpali_forward_patched = True


def _colpali_forward_without_required_image_hidden_states(
    self: Any,
    input_ids: Any | None = None,
    pixel_values: Any | None = None,
    attention_mask: Any | None = None,
    **kwargs: Any,
) -> Any:
    if pixel_values is not None:
        pixel_values = pixel_values.to(dtype=self.dtype)
    output_hidden_states = kwargs.pop("output_hidden_states", None)
    if output_hidden_states is None:
        output_hidden_states = self.config.output_hidden_states

    vlm_output = self.vlm(
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=pixel_values,
        output_hidden_states=True,
        **kwargs,
    )
    vlm_hidden_states = vlm_output.hidden_states if output_hidden_states else None
    last_hidden_states = vlm_output[0]
    proj_dtype = self.embedding_proj_layer.weight.dtype
    embeddings = self.embedding_proj_layer(last_hidden_states.to(proj_dtype))
    embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)

    if attention_mask is not None:
        embeddings = embeddings * attention_mask.unsqueeze(-1)

    output_cls = _colpali_output_class(self)
    output_kwargs = {
        "embeddings": embeddings,
        "past_key_values": getattr(vlm_output, "past_key_values", None),
        "hidden_states": vlm_hidden_states,
        "attentions": getattr(vlm_output, "attentions", None),
        "image_hidden_states": getattr(vlm_output, "image_hidden_states", None),
    }
    if output_cls is not None:
        return output_cls(**output_kwargs)
    return SimpleNamespace(**output_kwargs)


def _colpali_output_class(model: Any) -> Any | None:
    module = sys.modules.get(type(model).__module__)
    return getattr(module, "ColPaliForRetrievalOutput", None)


def _as_embedding_list(embeddings: Any, torch: Any) -> list[Any]:
    if isinstance(embeddings, list):
        return [embedding.detach().to("cpu").to(torch.float32) for embedding in embeddings]
    return [embedding.detach().to("cpu").to(torch.float32) for embedding in embeddings]


def _query_for_scoring(query_embedding: Any, torch: Any) -> Any:
    query = query_embedding.to("cpu").to(torch.float32)
    return query.unsqueeze(0) if getattr(query, "ndim", 0) == 2 else query


def _flatten_scores(scores: Any) -> list[float]:
    if hasattr(scores, "detach"):
        scores = scores.detach().cpu()
    if hasattr(scores, "tolist"):
        scores = scores.tolist()
    if scores and isinstance(scores[0], list):
        return [float(score) for score in scores[0]]
    return [float(score) for score in scores]


def _resolve_dtype(torch: Any, dtype: str, device: str) -> Any | None:
    if dtype in ("", "none", None):
        return None
    if dtype == "auto":
        return torch.bfloat16 if device == "cuda" else torch.float32
    if dtype == "bfloat16":
        return torch.bfloat16
    if dtype == "float16":
        return torch.float16
    if dtype == "float32":
        return torch.float32
    raise ValueError(f"Unsupported visual retrieval dtype: {dtype}")


def _import_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Visual retrieval requires torch in the active environment.") from exc
    return torch


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ColQwen visual retrieval.")
    parser.add_argument("--config", required=True, help="Path to an experiment YAML file.")
    args = parser.parse_args()

    metrics = run_visual_retrieval(args.config)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
