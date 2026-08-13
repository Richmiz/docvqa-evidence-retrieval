from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from beyond_ocr_accuracy.utils import read_jsonl


def summarize_predictions(predictions: list[dict[str, Any]], k: int = 5) -> dict[str, Any]:
    ranks = [_gold_rank(row) for row in predictions]
    query_count = len(predictions)
    reciprocal_total = sum(1 / rank for rank in ranks if rank is not None)
    return {
        "queries": query_count,
        "top1_hits": sum(rank == 1 for rank in ranks),
        f"top{k}_hits": sum(rank is not None and rank <= k for rank in ranks),
        f"top{k}_misses": sum(rank is None or rank > k for rank in ranks),
        "recall@1": _safe_divide(sum(rank == 1 for rank in ranks), query_count),
        f"recall@{k}": _safe_divide(
            sum(rank is not None and rank <= k for rank in ranks),
            query_count,
        ),
        "mrr": _safe_divide(reciprocal_total, query_count),
    }


def summarize_dataset(records: list[dict[str, Any]]) -> dict[str, Any]:
    retrieval_ids = [_retrieval_id(record) for record in records]
    unique_ids = set(retrieval_ids)
    word_counts = [len(str(record.get("ocr_text") or "").split()) for record in records]
    return {
        "examples": len(records),
        "unique_retrieval_ids": len(unique_ids),
        "duplicate_query_rows": max(len(records) - len(unique_ids), 0),
        "missing_ocr_text": sum(not bool(record.get("ocr_text")) for record in records),
        "avg_ocr_words": _safe_divide(sum(word_counts), len(word_counts)),
        "max_ocr_words": max(word_counts, default=0),
    }


def compare_prediction_sets(
    clean_predictions: list[dict[str, Any]],
    noisy_predictions: list[dict[str, Any]],
    k: int = 5,
) -> dict[str, Any]:
    return compare_prediction_sets_named(
        clean_predictions,
        noisy_predictions,
        k=k,
        left_label="clean",
        right_label="noisy",
    )


def compare_prediction_sets_named(
    left_predictions: list[dict[str, Any]],
    right_predictions: list[dict[str, Any]],
    k: int = 5,
    left_label: str = "left",
    right_label: str = "right",
) -> dict[str, Any]:
    left_hits = _topk_hit_ids(left_predictions, k=k)
    right_hits = _topk_hit_ids(right_predictions, k=k)
    query_ids = {row["query_id"] for row in left_predictions} | {
        row["query_id"] for row in right_predictions
    }
    return {
        "queries_compared": len(query_ids),
        f"both_top{k}_hit": len(left_hits & right_hits),
        f"{left_label}_only_top{k}_hit": len(left_hits - right_hits),
        f"{right_label}_only_top{k}_hit": len(right_hits - left_hits),
        f"neither_top{k}_hit": len(query_ids - (left_hits | right_hits)),
    }


def write_failure_report(
    dataset_records: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    output_path: str | Path,
    limit: int = 20,
    k: int = 5,
    title: str = "Retrieval Failure Examples",
) -> Path:
    records_by_id = {str(record.get("example_id")): record for record in dataset_records}
    misses = [row for row in predictions if (_gold_rank(row) is None or _gold_rank(row) > k)]
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        f"# {title}",
        "",
        f"Showing {min(limit, len(misses))} of {len(misses)} top-{k} misses.",
        "",
    ]
    for index, row in enumerate(misses[:limit], start=1):
        record = records_by_id.get(str(row.get("query_id")), {})
        answers = record.get("answers") or []
        answer_text = ", ".join(str(answer) for answer in answers) if answers else "n/a"
        lines.extend(
            [
                f"## {index}. {row.get('query_id')}",
                "",
                f"- Question: {row.get('question', record.get('question', ''))}",
                f"- Gold document/page: {row.get('gold_doc_id')}",
                f"- Gold answers: {answer_text}",
                "- Top hits:",
            ]
        )
        for hit in row.get("hits", [])[:k]:
            lines.append(
                f"  - rank {hit.get('rank')}: doc {hit.get('doc_id')} "
                f"(score {float(hit.get('score', 0.0)):.4f})"
            )
        lines.append("")

    output.write_text("\n".join(lines), encoding="utf-8")
    return output


def write_summary_csv(rows: list[dict[str, Any]], output_path: str | Path) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return output


def _gold_rank(prediction: dict[str, Any]) -> int | None:
    gold_doc_id = str(prediction.get("gold_doc_id"))
    for hit in prediction.get("hits", []):
        if str(hit.get("doc_id")) == gold_doc_id:
            return int(hit.get("rank", 0))
    return None


def _topk_hit_ids(predictions: list[dict[str, Any]], k: int) -> set[str]:
    return {
        str(row.get("query_id"))
        for row in predictions
        if (_gold_rank(row) is not None and int(_gold_rank(row) or 0) <= k)
    }


def _retrieval_id(record: dict[str, Any]) -> str:
    return str(record.get("page_id") or record.get("document_id") or record.get("example_id"))


def _safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create retrieval diagnostics and failure reports."
    )
    parser.add_argument("--dataset", required=True, help="Normalized dataset/OCR JSONL path.")
    parser.add_argument("--predictions", required=True, help="Clean prediction JSONL path.")
    parser.add_argument("--noisy-predictions", help="Optional noisy prediction JSONL path.")
    parser.add_argument("--summary-output", default="reports/tables/retrieval_diagnostics.csv")
    parser.add_argument("--failure-output", default="reports/failures/retrieval_failures.md")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    dataset_records = read_jsonl(args.dataset)
    predictions = read_jsonl(args.predictions)

    rows = [
        {"section": "dataset", **summarize_dataset(dataset_records)},
        {"section": "clean_predictions", **summarize_predictions(predictions, k=args.k)},
    ]
    if args.noisy_predictions:
        noisy_predictions = read_jsonl(args.noisy_predictions)
        rows.append(
            {"section": "noisy_predictions", **summarize_predictions(noisy_predictions, k=args.k)}
        )
        rows.append(
            {
                "section": "clean_vs_noisy_flip",
                **compare_prediction_sets(predictions, noisy_predictions, k=args.k),
            }
        )

    summary_path = write_summary_csv(rows, args.summary_output)
    failure_path = write_failure_report(
        dataset_records,
        predictions,
        args.failure_output,
        limit=args.limit,
        k=args.k,
    )
    print(f"Wrote diagnostics to {summary_path}")
    print(f"Wrote failure report to {failure_path}")


if __name__ == "__main__":
    main()
