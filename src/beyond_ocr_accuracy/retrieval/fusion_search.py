from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from beyond_ocr_accuracy.config import load_config
from beyond_ocr_accuracy.evaluation.retrieval_metrics import evaluate_rankings
from beyond_ocr_accuracy.retrieval.common import write_metrics_csv
from beyond_ocr_accuracy.schema import RetrievalHit
from beyond_ocr_accuracy.utils import read_jsonl, write_jsonl


@dataclass(frozen=True, slots=True)
class PredictionPair:
    query_id: str
    gold_doc_id: str
    question: str
    text_system: str
    visual_system: str
    text_hits: tuple[RetrievalHit, ...]
    visual_hits: tuple[RetrievalHit, ...]


def reciprocal_rank_fusion(
    text_hits: Iterable[RetrievalHit],
    visual_hits: Iterable[RetrievalHit],
    *,
    k: int = 60,
    text_weight: float = 1.0,
    visual_weight: float = 1.0,
    top_k: int | None = None,
) -> list[RetrievalHit]:
    """Fuse two rankings without assuming comparable source-score scales."""

    if k <= 0:
        raise ValueError("RRF k must be positive")
    if text_weight < 0 or visual_weight < 0:
        raise ValueError("RRF weights must be non-negative")
    text = tuple(text_hits)
    visual = tuple(visual_hits)
    query_id = _shared_query_id(text, visual)
    candidates = _candidate_metadata(text, visual)

    ranked: list[tuple[str, float, int, dict[str, Any]]] = []
    for doc_id, metadata in candidates.items():
        text_rank = metadata.get("text_rank")
        visual_rank = metadata.get("visual_rank")
        text_contribution = text_weight / (k + int(text_rank)) if text_rank is not None else 0.0
        visual_contribution = (
            visual_weight / (k + int(visual_rank)) if visual_rank is not None else 0.0
        )
        score = text_contribution + visual_contribution
        best_source_rank = min(rank for rank in (text_rank, visual_rank) if rank is not None)
        audit = {
            **metadata,
            "fusion_method": "reciprocal_rank_fusion",
            "rrf_k": k,
            "text_weight": text_weight,
            "visual_weight": visual_weight,
            "text_contribution": text_contribution,
            "visual_contribution": visual_contribution,
        }
        ranked.append((doc_id, score, best_source_rank, audit))

    ranked.sort(key=lambda item: (-item[1], item[2], item[0]))
    if top_k is not None:
        ranked = ranked[:top_k]
    return [
        RetrievalHit(
            query_id=query_id,
            doc_id=doc_id,
            score=float(score),
            rank=rank,
            metadata=metadata,
        )
        for rank, (doc_id, score, _, metadata) in enumerate(ranked, start=1)
    ]


def normalized_score_fusion(
    text_hits: Iterable[RetrievalHit],
    visual_hits: Iterable[RetrievalHit],
    *,
    alpha: float = 0.5,
    method: str = "robust_z_sigmoid",
    top_k: int | None = None,
) -> list[RetrievalHit]:
    """Fuse per-query normalized scores as a secondary ablation."""

    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    text = tuple(text_hits)
    visual = tuple(visual_hits)
    query_id = _shared_query_id(text, visual)
    candidates = _candidate_metadata(text, visual)
    text_normalized = _normalize_scores(text, method)
    visual_normalized = _normalize_scores(visual, method)

    ranked: list[tuple[str, float, int, dict[str, Any]]] = []
    for doc_id, metadata in candidates.items():
        text_value = text_normalized.get(doc_id, 0.0)
        visual_value = visual_normalized.get(doc_id, 0.0)
        score = alpha * text_value + (1.0 - alpha) * visual_value
        text_rank = metadata.get("text_rank")
        visual_rank = metadata.get("visual_rank")
        best_source_rank = min(rank for rank in (text_rank, visual_rank) if rank is not None)
        audit = {
            **metadata,
            "fusion_method": "normalized_score_fusion",
            "normalization": method,
            "alpha_text": alpha,
            "alpha_visual": 1.0 - alpha,
            "text_normalized_score": text_value,
            "visual_normalized_score": visual_value,
            "text_contribution": alpha * text_value,
            "visual_contribution": (1.0 - alpha) * visual_value,
        }
        ranked.append((doc_id, score, best_source_rank, audit))

    ranked.sort(key=lambda item: (-item[1], item[2], item[0]))
    if top_k is not None:
        ranked = ranked[:top_k]
    return [
        RetrievalHit(
            query_id=query_id,
            doc_id=doc_id,
            score=float(score),
            rank=rank,
            metadata=metadata,
        )
        for rank, (doc_id, score, _, metadata) in enumerate(ranked, start=1)
    ]


def fuse_rankings(
    text_hits: Iterable[RetrievalHit],
    visual_hits: Iterable[RetrievalHit],
    alpha: float = 0.5,
) -> list[RetrievalHit]:
    """Backward-compatible wrapper using normalized, never raw, source scores."""

    return normalized_score_fusion(text_hits, visual_hits, alpha=alpha)


def run_hybrid_config(config: dict[str, Any]) -> dict[str, Any]:
    hybrid = config["hybrid_retrieval"]
    if str(hybrid.get("mode", "tune_development")) != "tune_development":
        raise ValueError(
            "Phase 3 runner supports mode='tune_development' only; "
            "final-test fusion must use a separately locked configuration."
        )
    candidate_depth = int(hybrid.get("candidate_depth", 100))
    output_top_k = int(hybrid.get("top_k", 100))
    if output_top_k > candidate_depth * 2:
        raise ValueError("Hybrid top_k cannot exceed the candidate union size")

    text_path = str(hybrid["text_predictions_path"])
    visual_path = str(hybrid["visual_predictions_path"])
    if "final_test" in text_path.lower() or "final_test" in visual_path.lower():
        raise ValueError("Development tuning cannot read final-test predictions")
    pairs = load_prediction_pairs(text_path, visual_path, candidate_depth)

    rrf_rows, selected_rrf = tune_rrf(
        pairs,
        k_values=tuple(int(value) for value in hybrid["rrf_k_values"]),
        text_weights=tuple(float(value) for value in hybrid["rrf_text_weights"]),
        visual_weight=float(hybrid.get("rrf_visual_weight", 1.0)),
        candidate_depth=candidate_depth,
        output_top_k=output_top_k,
        selection_metric=str(hybrid.get("selection_metric", "recall@5")),
        tie_break_metric=str(hybrid.get("tie_break_metric", "mrr")),
    )
    rrf_rankings = _rrf_rankings(
        pairs,
        k=int(selected_rrf["rrf_k"]),
        text_weight=float(selected_rrf["text_weight"]),
        visual_weight=float(selected_rrf["visual_weight"]),
        candidate_depth=candidate_depth,
        output_top_k=output_top_k,
    )

    score_rows, selected_score = tune_normalized_score_fusion(
        pairs,
        alphas=tuple(float(value) for value in hybrid["normalized_score_alphas"]),
        method=str(hybrid.get("normalized_score_method", "robust_z_sigmoid")),
        candidate_depth=candidate_depth,
        output_top_k=output_top_k,
        selection_metric=str(hybrid.get("selection_metric", "recall@5")),
        tie_break_metric=str(hybrid.get("tie_break_metric", "mrr")),
    )
    score_rankings = _normalized_rankings(
        pairs,
        alpha=float(selected_score["alpha_text"]),
        method=str(selected_score["normalization"]),
        candidate_depth=candidate_depth,
        output_top_k=output_top_k,
    )

    _write_tuning_csv(rrf_rows, hybrid["rrf_tuning_path"])
    _write_tuning_csv(score_rows, hybrid["normalized_score_tuning_path"])
    _write_prediction_rows(
        hybrid["rrf_predictions_path"],
        pairs,
        rrf_rankings,
        system_name="BM25 + ColQwen reciprocal-rank fusion",
    )
    _write_prediction_rows(
        hybrid["normalized_score_predictions_path"],
        pairs,
        score_rankings,
        system_name="BM25 + ColQwen normalized-score fusion",
    )

    base_metadata = {
        "run_name": config["experiment"]["name"],
        "queries": len(pairs),
        "candidate_depth": candidate_depth,
        "top_k": output_top_k,
        "text_system": pairs[0].text_system,
        "visual_system": pairs[0].visual_system,
        "text_predictions_path": text_path,
        "visual_predictions_path": visual_path,
        "development_only": True,
    }
    rrf_metrics = {
        **base_metadata,
        "system": "BM25 + ColQwen reciprocal-rank fusion",
        **_evaluate(pairs, rrf_rankings),
        "rrf_k": int(selected_rrf["rrf_k"]),
        "text_weight": float(selected_rrf["text_weight"]),
        "visual_weight": float(selected_rrf["visual_weight"]),
    }
    score_metrics = {
        **base_metadata,
        "system": "BM25 + ColQwen normalized-score fusion",
        **_evaluate(pairs, score_rankings),
        "normalization": str(selected_score["normalization"]),
        "alpha_text": float(selected_score["alpha_text"]),
        "alpha_visual": float(selected_score["alpha_visual"]),
    }
    write_metrics_csv(rrf_metrics, hybrid["rrf_metrics_path"])
    write_metrics_csv(
        score_metrics,
        hybrid["normalized_score_metrics_path"],
    )

    component_rankings = {
        "BM25 OCR-text retrieval": [list(pair.text_hits[:output_top_k]) for pair in pairs],
        "ColQwen visual retrieval": [list(pair.visual_hits[:output_top_k]) for pair in pairs],
        "RRF hybrid": rrf_rankings,
        "Normalized-score hybrid": score_rankings,
    }
    _write_depth_sensitivity(
        pairs,
        selected_rrf,
        tuple(int(value) for value in hybrid.get("depth_values", (5, 20, 100))),
        output_top_k,
        hybrid["depth_sensitivity_path"],
    )
    _write_gain_loss(
        pairs,
        rrf_rankings,
        hybrid["gain_loss_path"],
    )
    _write_question_type_metrics(
        pairs,
        component_rankings,
        hybrid["question_type_path"],
    )
    bootstrap_rows = paired_bootstrap_rows(
        pairs,
        component_rankings,
        samples=int(hybrid.get("bootstrap_samples", 2000)),
        seed=int(hybrid.get("bootstrap_seed", 42)),
    )
    _write_tuning_csv(bootstrap_rows, hybrid["bootstrap_path"])

    locked = {
        "development_only": True,
        "selection_metric": str(hybrid.get("selection_metric", "recall@5")),
        "tie_break_metric": str(hybrid.get("tie_break_metric", "mrr")),
        "text_system": pairs[0].text_system,
        "visual_system": pairs[0].visual_system,
        "candidate_depth": candidate_depth,
        "output_top_k": output_top_k,
        "text_predictions_sha256": _sha256(text_path),
        "visual_predictions_sha256": _sha256(visual_path),
        "rrf": {
            "k": int(selected_rrf["rrf_k"]),
            "text_weight": float(selected_rrf["text_weight"]),
            "visual_weight": float(selected_rrf["visual_weight"]),
            "metrics": _evaluate(pairs, rrf_rankings),
        },
        "normalized_score_ablation": {
            "method": str(selected_score["normalization"]),
            "alpha_text": float(selected_score["alpha_text"]),
            "alpha_visual": float(selected_score["alpha_visual"]),
            "metrics": _evaluate(pairs, score_rankings),
        },
        "bootstrap_samples": int(hybrid.get("bootstrap_samples", 2000)),
        "bootstrap_seed": int(hybrid.get("bootstrap_seed", 42)),
    }
    lock_path = Path(hybrid["locked_config_path"])
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(
        json.dumps(locked, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "rrf": rrf_metrics,
        "normalized_score": score_metrics,
        "locked_config_path": str(lock_path),
        "bootstrap_rows": len(bootstrap_rows),
    }


def load_prediction_pairs(
    text_path: str | Path,
    visual_path: str | Path,
    candidate_depth: int,
) -> list[PredictionPair]:
    if candidate_depth <= 0:
        raise ValueError("candidate_depth must be positive")
    text_rows = read_jsonl(text_path)
    visual_rows = read_jsonl(visual_path)
    text_by_query = _rows_by_query(text_rows, "text")
    visual_by_query = _rows_by_query(visual_rows, "visual")
    if set(text_by_query) != set(visual_by_query):
        missing_visual = sorted(set(text_by_query) - set(visual_by_query))
        missing_text = sorted(set(visual_by_query) - set(text_by_query))
        raise ValueError(
            "Text and visual prediction query sets differ: "
            f"missing_visual={missing_visual[:3]}, missing_text={missing_text[:3]}"
        )

    pairs: list[PredictionPair] = []
    for text_row in text_rows:
        query_id = str(text_row["query_id"])
        visual_row = visual_by_query[query_id]
        gold_doc_id = str(text_row["gold_doc_id"])
        if gold_doc_id != str(visual_row["gold_doc_id"]):
            raise ValueError(f"Gold page mismatch for query {query_id}")
        question = str(text_row.get("question", ""))
        visual_question = str(visual_row.get("question", ""))
        if question and visual_question and question != visual_question:
            raise ValueError(f"Question mismatch for query {query_id}")
        text_hits = _hits_from_row(text_row, candidate_depth, "text")
        visual_hits = _hits_from_row(visual_row, candidate_depth, "visual")
        pairs.append(
            PredictionPair(
                query_id=query_id,
                gold_doc_id=gold_doc_id,
                question=question or visual_question,
                text_system=str(text_row.get("system", "text")),
                visual_system=str(visual_row.get("system", "visual")),
                text_hits=text_hits,
                visual_hits=visual_hits,
            )
        )
    return pairs


def tune_rrf(
    pairs: Sequence[PredictionPair],
    *,
    k_values: Sequence[int],
    text_weights: Sequence[float],
    visual_weight: float,
    candidate_depth: int,
    output_top_k: int,
    selection_metric: str,
    tie_break_metric: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for k in k_values:
        for text_weight in text_weights:
            started = time.perf_counter()
            rankings = _rrf_rankings(
                pairs,
                k=k,
                text_weight=text_weight,
                visual_weight=visual_weight,
                candidate_depth=candidate_depth,
                output_top_k=output_top_k,
            )
            elapsed = time.perf_counter() - started
            rows.append(
                {
                    "method": "reciprocal_rank_fusion",
                    "rrf_k": k,
                    "text_weight": text_weight,
                    "visual_weight": visual_weight,
                    **_evaluate(pairs, rankings),
                    "fusion_seconds": elapsed,
                }
            )
    selected = _select_row(
        rows,
        selection_metric=selection_metric,
        tie_break_metric=tie_break_metric,
        deterministic_keys=("rrf_k", "text_weight"),
    )
    return rows, selected


def tune_normalized_score_fusion(
    pairs: Sequence[PredictionPair],
    *,
    alphas: Sequence[float],
    method: str,
    candidate_depth: int,
    output_top_k: int,
    selection_metric: str,
    tie_break_metric: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for alpha in alphas:
        started = time.perf_counter()
        rankings = _normalized_rankings(
            pairs,
            alpha=alpha,
            method=method,
            candidate_depth=candidate_depth,
            output_top_k=output_top_k,
        )
        elapsed = time.perf_counter() - started
        rows.append(
            {
                "method": "normalized_score_fusion",
                "normalization": method,
                "alpha_text": alpha,
                "alpha_visual": 1.0 - alpha,
                **_evaluate(pairs, rankings),
                "fusion_seconds": elapsed,
            }
        )
    selected = _select_row(
        rows,
        selection_metric=selection_metric,
        tie_break_metric=tie_break_metric,
        deterministic_keys=("alpha_text",),
    )
    return rows, selected


def paired_bootstrap_rows(
    pairs: Sequence[PredictionPair],
    systems: dict[str, Sequence[Sequence[RetrievalHit]]],
    *,
    samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    if samples <= 0:
        raise ValueError("bootstrap samples must be positive")
    vectors = {
        system: _per_query_metric_vectors(pairs, rankings) for system, rankings in systems.items()
    }
    comparisons = (
        ("RRF hybrid", "BM25 OCR-text retrieval"),
        ("RRF hybrid", "ColQwen visual retrieval"),
        ("Normalized-score hybrid", "RRF hybrid"),
        ("Normalized-score hybrid", "ColQwen visual retrieval"),
    )
    comparisons = tuple(
        (system_a, system_b)
        for system_a, system_b in comparisons
        if system_a in vectors and system_b in vectors
    )
    if not comparisons:
        raise ValueError("No registered paired-bootstrap comparison is available")
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for system_a, system_b in comparisons:
        for metric in ("recall@1", "recall@5", "ndcg@10", "mrr"):
            differences = vectors[system_a][metric] - vectors[system_b][metric]
            bootstrap = np.empty(samples, dtype=np.float64)
            for index in range(samples):
                sampled = rng.integers(0, len(differences), size=len(differences))
                bootstrap[index] = float(np.mean(differences[sampled]))
            rows.append(
                {
                    "system_a": system_a,
                    "system_b": system_b,
                    "metric": metric,
                    "difference": float(np.mean(differences)),
                    "ci_low": float(np.percentile(bootstrap, 2.5)),
                    "ci_high": float(np.percentile(bootstrap, 97.5)),
                    "samples": samples,
                    "seed": seed,
                }
            )
    return rows


def classify_question_type(question: str) -> str:
    lowered = question.lower()
    if any(token in lowered for token in ("chart", "graph", "figure", "plot")):
        return "chart_figure"
    if any(token in lowered for token in ("table", "row", "column", "cell", "layout")):
        return "table_layout"
    if any(
        token in lowered
        for token in (
            "how many",
            "how much",
            "amount",
            "total",
            "percent",
            "percentage",
            "date",
            "year",
            "month",
            "day",
            "number",
            "value",
            "price",
            "cost",
        )
    ) or any(character.isdigit() for character in lowered):
        return "number_date"
    if lowered.startswith(("what", "who", "which", "where", "when")):
        return "text_lookup"
    return "other"


def _rrf_rankings(
    pairs: Sequence[PredictionPair],
    *,
    k: int,
    text_weight: float,
    visual_weight: float,
    candidate_depth: int,
    output_top_k: int,
) -> list[list[RetrievalHit]]:
    return [
        reciprocal_rank_fusion(
            pair.text_hits[:candidate_depth],
            pair.visual_hits[:candidate_depth],
            k=k,
            text_weight=text_weight,
            visual_weight=visual_weight,
            top_k=output_top_k,
        )
        for pair in pairs
    ]


def _normalized_rankings(
    pairs: Sequence[PredictionPair],
    *,
    alpha: float,
    method: str,
    candidate_depth: int,
    output_top_k: int,
) -> list[list[RetrievalHit]]:
    return [
        normalized_score_fusion(
            pair.text_hits[:candidate_depth],
            pair.visual_hits[:candidate_depth],
            alpha=alpha,
            method=method,
            top_k=output_top_k,
        )
        for pair in pairs
    ]


def _evaluate(
    pairs: Sequence[PredictionPair],
    rankings: Sequence[Sequence[RetrievalHit]],
) -> dict[str, float]:
    return evaluate_rankings(
        [pair.gold_doc_id for pair in pairs],
        [[hit.doc_id for hit in ranking] for ranking in rankings],
        cutoffs=(1, 5, 10, 20),
        ndcg_cutoffs=(10,),
    )


def _candidate_metadata(
    text_hits: Sequence[RetrievalHit],
    visual_hits: Sequence[RetrievalHit],
) -> dict[str, dict[str, Any]]:
    candidates: dict[str, dict[str, Any]] = {}
    for hit in text_hits:
        candidates.setdefault(hit.doc_id, {}).update(
            {"text_rank": hit.rank, "text_raw_score": float(hit.score)}
        )
    for hit in visual_hits:
        candidates.setdefault(hit.doc_id, {}).update(
            {"visual_rank": hit.rank, "visual_raw_score": float(hit.score)}
        )
    return candidates


def _normalize_scores(
    hits: Sequence[RetrievalHit],
    method: str,
) -> dict[str, float]:
    if not hits:
        return {}
    scores = np.asarray([hit.score for hit in hits], dtype=np.float64)
    if method == "robust_z_sigmoid":
        median = float(np.median(scores))
        mad = float(np.median(np.abs(scores - median)))
        scale = 1.4826 * mad
        if scale <= 1e-12:
            scale = float(np.std(scores))
        if scale <= 1e-12:
            normalized = np.full_like(scores, 0.5)
        else:
            z_scores = np.clip((scores - median) / scale, -8.0, 8.0)
            normalized = 1.0 / (1.0 + np.exp(-z_scores))
    elif method == "rank_percentile":
        order = np.argsort(scores, kind="stable")
        normalized = np.empty_like(scores)
        normalized[order] = np.arange(1, len(scores) + 1) / len(scores)
    else:
        raise ValueError("normalization must be robust_z_sigmoid or rank_percentile")
    return {hit.doc_id: float(value) for hit, value in zip(hits, normalized, strict=True)}


def _shared_query_id(
    text_hits: Sequence[RetrievalHit],
    visual_hits: Sequence[RetrievalHit],
) -> str:
    query_ids = {hit.query_id for hit in (*text_hits, *visual_hits)}
    if len(query_ids) > 1:
        raise ValueError("Cannot fuse hits from different queries")
    return next(iter(query_ids), "")


def _rows_by_query(
    rows: Sequence[dict[str, Any]],
    label: str,
) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        query_id = str(row.get("query_id", ""))
        if not query_id:
            raise ValueError(f"{label} predictions contain a blank query ID")
        if query_id in indexed:
            raise ValueError(f"{label} predictions duplicate query {query_id}")
        indexed[query_id] = row
    return indexed


def _hits_from_row(
    row: dict[str, Any],
    candidate_depth: int,
    label: str,
) -> tuple[RetrievalHit, ...]:
    query_id = str(row["query_id"])
    raw_hits = list(row.get("hits", []))
    if not raw_hits:
        raise ValueError(f"{label} query {query_id} has no hits")
    hits: list[RetrievalHit] = []
    seen_docs: set[str] = set()
    for expected_rank, raw in enumerate(raw_hits[:candidate_depth], start=1):
        doc_id = str(raw["doc_id"])
        if doc_id in seen_docs:
            raise ValueError(f"{label} query {query_id} duplicates page {doc_id}")
        seen_docs.add(doc_id)
        rank = int(raw.get("rank", expected_rank))
        if rank != expected_rank:
            raise ValueError(f"{label} query {query_id} has non-contiguous ranks")
        hits.append(
            RetrievalHit(
                query_id=query_id,
                doc_id=doc_id,
                score=float(raw["score"]),
                rank=rank,
                metadata=dict(raw.get("metadata", {})),
            )
        )
    return tuple(hits)


def _select_row(
    rows: Sequence[dict[str, Any]],
    *,
    selection_metric: str,
    tie_break_metric: str,
    deterministic_keys: Sequence[str],
) -> dict[str, Any]:
    if not rows:
        raise ValueError("Fusion tuning grid is empty")
    for metric in (selection_metric, tie_break_metric):
        if metric not in rows[0]:
            raise ValueError(f"Unknown fusion selection metric: {metric}")
    return min(
        rows,
        key=lambda row: (
            -float(row[selection_metric]),
            -float(row[tie_break_metric]),
            *(float(row[key]) for key in deterministic_keys),
            float(row["fusion_seconds"]),
        ),
    )


def _write_prediction_rows(
    path: str | Path,
    pairs: Sequence[PredictionPair],
    rankings: Sequence[Sequence[RetrievalHit]],
    *,
    system_name: str,
) -> None:
    write_jsonl(
        path,
        (
            {
                "query_id": pair.query_id,
                "gold_doc_id": pair.gold_doc_id,
                "question": pair.question,
                "system": system_name,
                "hits": [hit.to_dict() for hit in ranking],
            }
            for pair, ranking in zip(pairs, rankings, strict=True)
        ),
    )


def _write_tuning_csv(
    rows: Sequence[dict[str, Any]],
    path: str | Path,
) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _write_depth_sensitivity(
    pairs: Sequence[PredictionPair],
    selected_rrf: dict[str, Any],
    depths: Sequence[int],
    output_top_k: int,
    path: str | Path,
) -> None:
    rows = []
    available_depth = min(min(len(pair.text_hits), len(pair.visual_hits)) for pair in pairs)
    for depth in sorted(set(depths)):
        if depth <= 0 or depth > available_depth:
            continue
        rankings = _rrf_rankings(
            pairs,
            k=int(selected_rrf["rrf_k"]),
            text_weight=float(selected_rrf["text_weight"]),
            visual_weight=float(selected_rrf["visual_weight"]),
            candidate_depth=depth,
            output_top_k=min(output_top_k, depth * 2),
        )
        rows.append(
            {
                "candidate_depth_per_system": depth,
                "union_output_depth": min(output_top_k, depth * 2),
                **_evaluate(pairs, rankings),
            }
        )
    _write_tuning_csv(rows, path)


def _write_gain_loss(
    pairs: Sequence[PredictionPair],
    hybrid_rankings: Sequence[Sequence[RetrievalHit]],
    path: str | Path,
) -> None:
    rows = []
    for cutoff in (1, 5):
        counts: dict[str, list[int]] = {
            category: [0, 0] for category in ("both", "text_only", "visual_only", "neither")
        }
        for pair, hybrid in zip(pairs, hybrid_rankings, strict=True):
            text_correct = pair.gold_doc_id in {hit.doc_id for hit in pair.text_hits[:cutoff]}
            visual_correct = pair.gold_doc_id in {hit.doc_id for hit in pair.visual_hits[:cutoff]}
            hybrid_correct = pair.gold_doc_id in {hit.doc_id for hit in hybrid[:cutoff]}
            if text_correct and visual_correct:
                category = "both"
            elif text_correct:
                category = "text_only"
            elif visual_correct:
                category = "visual_only"
            else:
                category = "neither"
            counts[category][0] += 1
            counts[category][1] += int(hybrid_correct)
        for category, (queries, hybrid_correct) in counts.items():
            rows.append(
                {
                    "cutoff": cutoff,
                    "component_category": category,
                    "queries": queries,
                    "hybrid_correct": hybrid_correct,
                    "hybrid_accuracy": hybrid_correct / queries if queries else 0.0,
                }
            )
    _write_tuning_csv(rows, path)


def _write_question_type_metrics(
    pairs: Sequence[PredictionPair],
    systems: dict[str, Sequence[Sequence[RetrievalHit]]],
    path: str | Path,
) -> None:
    rows = []
    question_types = [classify_question_type(pair.question) for pair in pairs]
    for question_type in sorted(set(question_types)):
        indices = [index for index, value in enumerate(question_types) if value == question_type]
        sliced_pairs = [pairs[index] for index in indices]
        for system, rankings in systems.items():
            sliced_rankings = [rankings[index] for index in indices]
            rows.append(
                {
                    "question_type": question_type,
                    "queries": len(indices),
                    "system": system,
                    **_evaluate(sliced_pairs, sliced_rankings),
                }
            )
    _write_tuning_csv(rows, path)


def _per_query_metric_vectors(
    pairs: Sequence[PredictionPair],
    rankings: Sequence[Sequence[RetrievalHit]],
) -> dict[str, np.ndarray]:
    vectors = {
        "recall@1": [],
        "recall@5": [],
        "ndcg@10": [],
        "mrr": [],
    }
    for pair, ranking in zip(pairs, rankings, strict=True):
        doc_ids = [hit.doc_id for hit in ranking]
        try:
            rank = doc_ids.index(pair.gold_doc_id) + 1
        except ValueError:
            rank = math.inf
        vectors["recall@1"].append(float(rank <= 1))
        vectors["recall@5"].append(float(rank <= 5))
        vectors["ndcg@10"].append(1.0 / math.log2(rank + 1) if rank <= 10 else 0.0)
        vectors["mrr"].append(1.0 / rank if math.isfinite(rank) else 0.0)
    return {metric: np.asarray(values, dtype=np.float64) for metric, values in vectors.items()}


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tune development-only BM25 + ColQwen fusion on development data."
    )
    parser.add_argument(
        "--config",
        default="configs/docvqa_development.yaml",
        help="Path to the study YAML configuration.",
    )
    args = parser.parse_args()
    result = run_hybrid_config(load_config(args.config))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
