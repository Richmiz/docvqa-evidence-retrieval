from __future__ import annotations

import math
from collections.abc import Sequence


def recall_at_k(gold_ids: Sequence[str], ranked_ids: Sequence[Sequence[str]], k: int) -> float:
    if len(gold_ids) != len(ranked_ids):
        raise ValueError("gold_ids and ranked_ids must have the same length")
    if not gold_ids:
        return 0.0
    hits = 0
    for gold_id, ranking in zip(gold_ids, ranked_ids, strict=True):
        if gold_id in ranking[:k]:
            hits += 1
    return hits / len(gold_ids)


def mean_reciprocal_rank(gold_ids: Sequence[str], ranked_ids: Sequence[Sequence[str]]) -> float:
    if len(gold_ids) != len(ranked_ids):
        raise ValueError("gold_ids and ranked_ids must have the same length")
    if not gold_ids:
        return 0.0
    total = 0.0
    for gold_id, ranking in zip(gold_ids, ranked_ids, strict=True):
        try:
            total += 1.0 / (ranking.index(gold_id) + 1)
        except ValueError:
            total += 0.0
    return total / len(gold_ids)


def ndcg_at_k(
    gold_ids: Sequence[str],
    ranked_ids: Sequence[Sequence[str]],
    k: int,
) -> float:
    """Compute nDCG for the single-relevant-page retrieval setting."""

    if len(gold_ids) != len(ranked_ids):
        raise ValueError("gold_ids and ranked_ids must have the same length")
    if not gold_ids:
        return 0.0
    total = 0.0
    for gold_id, ranking in zip(gold_ids, ranked_ids, strict=True):
        try:
            rank = ranking[:k].index(gold_id) + 1
        except ValueError:
            continue
        total += 1.0 / math.log2(rank + 1)
    return total / len(gold_ids)


def evaluate_rankings(
    gold_ids: Sequence[str],
    ranked_ids: Sequence[Sequence[str]],
    cutoffs: Sequence[int] = (1, 5, 10),
    ndcg_cutoffs: Sequence[int] = (),
) -> dict[str, float]:
    metrics = {f"recall@{k}": recall_at_k(gold_ids, ranked_ids, k) for k in cutoffs}
    metrics.update({f"ndcg@{k}": ndcg_at_k(gold_ids, ranked_ids, k) for k in ndcg_cutoffs})
    metrics["mrr"] = mean_reciprocal_rank(gold_ids, ranked_ids)
    return metrics
