from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence


def normalize_answer(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9.\s-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def exact_match(prediction: str, references: Sequence[str]) -> float:
    normalized_prediction = normalize_answer(prediction)
    return float(
        any(normalized_prediction == normalize_answer(reference) for reference in references)
    )


def token_f1(prediction: str, references: Sequence[str]) -> float:
    return max((_token_f1_single(prediction, reference) for reference in references), default=0.0)


def anls(prediction: str, references: Sequence[str], threshold: float = 0.5) -> float:
    scores = []
    for reference in references:
        distance = _levenshtein(normalize_answer(prediction), normalize_answer(reference))
        max_len = max(len(normalize_answer(prediction)), len(normalize_answer(reference)), 1)
        score = 1.0 - distance / max_len
        scores.append(score if score >= threshold else 0.0)
    return max(scores, default=0.0)


def numeric_relaxed_accuracy(
    prediction: str, references: Sequence[str], tolerance: float = 0.05
) -> float:
    pred_num = _first_number(prediction)
    if pred_num is None:
        return 0.0
    for reference in references:
        ref_num = _first_number(reference)
        if ref_num is None:
            continue
        allowed = tolerance * max(abs(ref_num), 1.0)
        if abs(pred_num - ref_num) <= allowed:
            return 1.0
    return 0.0


def _token_f1_single(prediction: str, reference: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    ref_tokens = normalize_answer(reference).split()
    if not pred_tokens or not ref_tokens:
        return float(pred_tokens == ref_tokens)
    overlap = Counter(pred_tokens) & Counter(ref_tokens)
    common = sum(overlap.values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def _first_number(text: str) -> float | None:
    match = re.search(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return float(match.group(0)) if match else None


def _levenshtein(left: str, right: str) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)

    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        for j, right_char in enumerate(right, start=1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            substitute = previous[j - 1] + int(left_char != right_char)
            current.append(min(insert, delete, substitute))
        previous = current
    return previous[-1]
