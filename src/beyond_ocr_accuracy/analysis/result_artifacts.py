from __future__ import annotations

import argparse
import csv
import math
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import pandas as pd

from beyond_ocr_accuracy.config import load_config
from beyond_ocr_accuracy.utils import ensure_parent, read_jsonl

BUCKET_LABELS = {
    "minilm_only": "Text-only hit",
    "colqwen_only": "Visual-only hit",
    "both_hit": "Both hit",
    "neither_hit": "Neither hit",
}

TOP5_BUCKET_ROWS = (
    (
        "text_only_top5_hit",
        "Text-only hit",
        "MiniLM retrieved the gold page in the top 5 and ColQwen did not.",
    ),
    (
        "visual_only_top5_hit",
        "Visual-only hit",
        "ColQwen retrieved the gold page in the top 5 and MiniLM did not.",
    ),
    (
        "both_top5_hit",
        "Both hit",
        "Both MiniLM and ColQwen retrieved the gold page in the top 5.",
    ),
    (
        "neither_top5_hit",
        "Neither hit",
        "Neither MiniLM nor ColQwen retrieved the gold page in the top 5.",
    ),
)

QWEN_METRIC_COLUMNS = (
    "source_system",
    "rows",
    "retrieved_is_gold_rate",
    "exact_match",
    "token_f1",
    "anls",
    "numeric_relaxed_accuracy",
    "avg_generation_seconds",
)


def build_result_artifacts(
    config_path: str | Path,
    *,
    project_root: str | Path | None = None,
) -> dict[str, str]:
    """Build publication-facing tables, figures, and curated failure examples."""

    config_path = Path(config_path)
    root = _project_root(config_path, project_root)
    config = load_config(config_path)
    run_name = str(config["experiment"]["name"])

    tables_dir = root / "reports" / "tables"
    figures_dir = root / "reports" / "figures"
    failures_dir = root / "reports" / "failures"

    retrieval_table_path = tables_dir / f"{run_name}_retrieval_comparison_paper.csv"
    bucket_table_path = tables_dir / f"{run_name}_diagnostic_buckets_top5_paper.csv"
    qwen_table_path = tables_dir / f"{run_name}_qwen_answer_results_paper.csv"
    qwen_bucket_table_path = tables_dir / f"{run_name}_qwen_answer_results_by_bucket.csv"
    failure_table_path = tables_dir / f"{run_name}_paper_failure_examples.csv"
    failure_markdown_path = failures_dir / f"{run_name}_paper_failure_examples.md"

    retrieval_figure_path = figures_dir / f"{run_name}_retrieval_recall.png"
    bucket_figure_path = figures_dir / f"{run_name}_diagnostic_buckets_top5.png"
    qwen_figure_path = figures_dir / f"{run_name}_qwen_answer_results.png"

    retrieval_frame = build_retrieval_comparison_table(config, root)
    _write_frame(retrieval_frame, retrieval_table_path)
    plot_retrieval_recall(retrieval_frame, retrieval_figure_path)

    bucket_frame = build_top5_bucket_table(config, root)
    _write_frame(bucket_frame, bucket_table_path)
    plot_diagnostic_buckets(bucket_frame, bucket_figure_path)

    qwen_frame = build_qwen_summary_table(config, root)
    _write_frame(qwen_frame, qwen_table_path)
    plot_qwen_answer_results(qwen_frame, qwen_figure_path)

    qwen_bucket_frame = build_qwen_bucket_table(config, root)
    _write_frame(qwen_bucket_frame, qwen_bucket_table_path)

    failure_rows = build_failure_examples(config, root)
    _write_dict_rows(failure_rows, failure_table_path)
    write_failure_examples_markdown(failure_rows, failure_markdown_path)

    return {
        "retrieval_table": str(retrieval_table_path),
        "retrieval_figure": str(retrieval_figure_path),
        "diagnostic_bucket_table": str(bucket_table_path),
        "diagnostic_bucket_figure": str(bucket_figure_path),
        "qwen_answer_table": str(qwen_table_path),
        "qwen_answer_by_bucket_table": str(qwen_bucket_table_path),
        "qwen_answer_figure": str(qwen_figure_path),
        "failure_examples_table": str(failure_table_path),
        "failure_examples_markdown": str(failure_markdown_path),
    }


def build_retrieval_comparison_table(config: dict[str, Any], root: Path) -> pd.DataFrame:
    run_name = str(config["experiment"]["name"])
    text_metrics = _read_single_csv_row(root / config["text_retrieval"]["metrics_path"])
    visual_metrics = _read_single_csv_row(root / config["visual_retrieval"]["metrics_path"])
    hybrid_metrics_path = root / "reports" / "tables" / f"{run_name}_hybrid_metrics.csv"
    hybrid_frame = pd.read_csv(hybrid_metrics_path)

    rows = [
        _retrieval_row(text_metrics, "Text OCR embedding"),
        _retrieval_row(visual_metrics, "Visual page embedding"),
    ]
    for row in hybrid_frame.to_dict(orient="records"):
        if str(row.get("system", "")).startswith("Hybrid"):
            rows.append(_retrieval_row(row, "Text and visual rank fusion"))

    frame = pd.DataFrame(rows)
    return frame[
        [
            "system",
            "method_family",
            "queries",
            "recall@1",
            "recall@5",
            "mrr",
            "alpha",
            "text_weight",
            "visual_weight",
            "avg_search_ms",
            "index_size_mb",
        ]
    ]


def build_top5_bucket_table(config: dict[str, Any], root: Path) -> pd.DataFrame:
    diagnostics_path = root / config["visual_retrieval"]["diagnostics_path"]
    row = _read_single_csv_row(diagnostics_path)
    total = _as_int(row["queries_compared"])
    rows = []
    for column, label, definition in TOP5_BUCKET_ROWS:
        count = _as_int(row[column])
        rows.append(
            {
                "bucket": label,
                "bucket_id": column,
                "queries": count,
                "share": count / total if total else 0.0,
                "definition": definition,
            }
        )
    return pd.DataFrame(rows)


def build_qwen_summary_table(config: dict[str, Any], root: Path) -> pd.DataFrame:
    generation_config = config["generation"]
    metrics_path = root / generation_config["metrics_path"]
    frame = pd.read_csv(metrics_path)
    frame = frame[list(QWEN_METRIC_COLUMNS)]
    frame.insert(0, "subset", "balanced_200")
    return frame


def build_qwen_bucket_table(config: dict[str, Any], root: Path) -> pd.DataFrame:
    generation_config = config["generation"]
    answer_rows = read_jsonl(root / generation_config["answers_path"])
    if not answer_rows:
        return pd.DataFrame(
            columns=[
                "bucket",
                "bucket_id",
                *QWEN_METRIC_COLUMNS,
            ]
        )

    frame = pd.DataFrame(answer_rows)
    metric_rows = []
    for (bucket_id, source_system), group in frame.groupby(["bucket", "source_system"]):
        metric_rows.append(
            {
                "bucket": BUCKET_LABELS.get(str(bucket_id), str(bucket_id)),
                "bucket_id": bucket_id,
                "source_system": source_system,
                "rows": len(group),
                "retrieved_is_gold_rate": _mean_bool(group["retrieved_is_gold"]),
                "exact_match": _mean_float(group["exact_match"]),
                "token_f1": _mean_float(group["token_f1"]),
                "anls": _mean_float(group["anls"]),
                "numeric_relaxed_accuracy": _mean_float(group["numeric_relaxed_accuracy"]),
                "avg_generation_seconds": _mean_float(group["generation_seconds"]),
            }
        )

    result = pd.DataFrame(metric_rows)
    result["bucket_order"] = result["bucket_id"].map(
        {bucket: index for index, bucket in enumerate(BUCKET_LABELS)}
    )
    result["source_order"] = result["source_system"].map(
        {
            "MiniLM retrieved page": 0,
            "ColQwen retrieved page": 1,
            "Hybrid retrieved page": 2,
            "Gold/oracle page": 3,
        }
    )
    result = result.sort_values(["bucket_order", "source_order"])
    return result.drop(columns=["bucket_order", "source_order"])


def plot_retrieval_recall(frame: pd.DataFrame, output_path: str | Path) -> None:
    systems = frame["system"].tolist()
    x_positions = range(len(systems))
    width = 0.36

    fig, axis = plt.subplots(figsize=(9.5, 4.8))
    axis.bar(
        [position - width / 2 for position in x_positions],
        frame["recall@1"],
        width,
        label="Recall@1",
        color="#2f6f73",
    )
    axis.bar(
        [position + width / 2 for position in x_positions],
        frame["recall@5"],
        width,
        label="Recall@5",
        color="#d08c2f",
    )
    axis.set_ylim(0, 1)
    axis.set_ylabel("Recall")
    axis.set_title("DocVQA 5k Retrieval Recall")
    axis.set_xticks(list(x_positions))
    axis.set_xticklabels(systems, rotation=20, ha="right")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    _save_figure(fig, output_path)


def plot_diagnostic_buckets(frame: pd.DataFrame, output_path: str | Path) -> None:
    fig, axis = plt.subplots(figsize=(8, 4.6))
    bars = axis.barh(
        frame["bucket"], frame["queries"], color=["#5f7f95", "#3d8b74", "#c69543", "#8a6f95"]
    )
    axis.set_xlabel("Queries")
    axis.set_title("DocVQA 5k Text vs Visual Top-5 Buckets")
    axis.grid(axis="x", alpha=0.25)
    for bar, share in zip(bars, frame["share"], strict=False):
        axis.text(
            bar.get_width() + max(frame["queries"]) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{share:.1%}",
            va="center",
            fontsize=10,
        )
    fig.tight_layout()
    _save_figure(fig, output_path)


def plot_qwen_answer_results(frame: pd.DataFrame, output_path: str | Path) -> None:
    systems = frame["source_system"].tolist()
    x_positions = range(len(systems))
    width = 0.36

    fig, axis = plt.subplots(figsize=(9, 4.8))
    axis.bar(
        [position - width / 2 for position in x_positions],
        frame["exact_match"],
        width,
        label="Exact match",
        color="#356a9a",
    )
    axis.bar(
        [position + width / 2 for position in x_positions],
        frame["anls"],
        width,
        label="ANLS",
        color="#b06c48",
    )
    axis.set_ylim(0, 1)
    axis.set_ylabel("Score")
    axis.set_title("Qwen Answer Results On Balanced 200 Subset")
    axis.set_xticks(list(x_positions))
    axis.set_xticklabels(systems, rotation=20, ha="right")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    _save_figure(fig, output_path)


def build_failure_examples(config: dict[str, Any], root: Path) -> list[dict[str, Any]]:
    run_name = str(config["experiment"]["name"])
    documents_path = root / config.get("ocr", {}).get(
        "output_jsonl",
        config["dataset"]["output_jsonl"],
    )
    if not documents_path.exists():
        documents_path = root / config["dataset"]["output_jsonl"]

    documents = read_jsonl(documents_path)
    documents_by_query = {str(row["example_id"]): row for row in documents}
    text_predictions = read_jsonl(root / config["text_retrieval"]["predictions_path"])
    visual_predictions = read_jsonl(root / config["visual_retrieval"]["predictions_path"])
    qwen_answers = read_jsonl(root / config["generation"]["answers_path"])

    visual_by_query = _rows_by_query(visual_predictions)
    rows = [
        _ocr_failure_example(text_predictions, visual_by_query, documents_by_query),
        _wrong_page_example(qwen_answers),
        _layout_table_example(qwen_answers),
        _qwen_reasoning_example(qwen_answers),
    ]

    return [
        {
            "run_name": run_name,
            "category": row["category"],
            "query_id": row.get("query_id", ""),
            "bucket": BUCKET_LABELS.get(str(row.get("bucket", "")), row.get("bucket", "")),
            "source_system": row.get("source_system", ""),
            "question": row.get("question", ""),
            "gold_answers": _join_answers(row.get("gold_answers")),
            "model_answer": row.get("answer", ""),
            "gold_doc_id": row.get("gold_doc_id", ""),
            "retrieved_doc_id": row.get("retrieved_doc_id", ""),
            "retrieved_is_gold": row.get("retrieved_is_gold", ""),
            "text_top3_doc_ids": _join_list(row.get("text_top3_doc_ids", [])),
            "visual_top3_doc_ids": _join_list(row.get("visual_top3_doc_ids", [])),
            "ocr_words": row.get("ocr_words", ""),
            "ocr_snippet": row.get("ocr_snippet", ""),
            "image_path": row.get("image_path", ""),
            "why_it_matters": row.get("why_it_matters", ""),
        }
        for row in rows
        if row
    ]


def write_failure_examples_markdown(
    rows: Sequence[dict[str, Any]], output_path: str | Path
) -> None:
    output = ensure_parent(output_path)
    lines = [
        "# DocVQA 5k Failure Examples",
        "",
        (
            "Generated from existing retrieval and Qwen subset artifacts. The labels are "
            "analysis categories used for writeup examples, not new model predictions."
        ),
        "",
    ]
    for row in rows:
        lines.extend(
            [
                f"## {row['category']}",
                "",
                f"- Query ID: `{row['query_id']}`",
                f"- Bucket: {row['bucket']}",
                f"- Source: {row['source_system']}",
                f"- Question: {row['question']}",
                f"- Gold answer: {row['gold_answers']}",
                f"- Model answer: {row['model_answer'] or 'n/a'}",
                f"- Gold page: `{row['gold_doc_id']}`",
                f"- Retrieved page: `{row['retrieved_doc_id'] or 'n/a'}`",
                f"- Text top-3 pages: `{row['text_top3_doc_ids'] or 'n/a'}`",
                f"- Visual top-3 pages: `{row['visual_top3_doc_ids'] or 'n/a'}`",
                f"- OCR words: {row['ocr_words'] or 'n/a'}",
                f"- OCR snippet: {row['ocr_snippet'] or 'n/a'}",
                f"- Image path: `{row['image_path'] or 'n/a'}`",
                f"- Why it matters: {row['why_it_matters']}",
                "",
            ]
        )
    output.write_text("\n".join(lines), encoding="utf-8")


def _retrieval_row(row: dict[str, Any], method_family: str) -> dict[str, Any]:
    return {
        "system": row.get("system"),
        "method_family": method_family,
        "queries": _as_int(row.get("queries", 0)),
        "recall@1": _as_float(row.get("recall@1")),
        "recall@5": _as_float(row.get("recall@5")),
        "mrr": _as_float(row.get("mrr")),
        "alpha": _blank_nan(row.get("alpha")),
        "text_weight": _blank_nan(row.get("text_weight")),
        "visual_weight": _blank_nan(row.get("visual_weight")),
        "avg_search_ms": _blank_nan(row.get("avg_search_ms")),
        "index_size_mb": _blank_nan(row.get("index_size_mb")),
    }


def _ocr_failure_example(
    text_predictions: Sequence[dict[str, Any]],
    visual_by_query: dict[str, dict[str, Any]],
    documents_by_query: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    candidates = []
    for text_row in text_predictions:
        query_id = str(text_row["query_id"])
        visual_row = visual_by_query.get(query_id)
        document = documents_by_query.get(query_id)
        if visual_row is None or document is None:
            continue
        if _topk_hit(text_row, 5) or not _topk_hit(visual_row, 5):
            continue
        answers = document.get("answers") or []
        ocr_text = str(document.get("ocr_text") or "")
        answer_present = any(_normalize(answer) in _normalize(ocr_text) for answer in answers)
        if answer_present:
            continue
        visual_gold_rank = _gold_rank(visual_row, 5)
        candidates.append(
            {
                "category": "OCR failure",
                "query_id": query_id,
                "bucket": "colqwen_only",
                "source_system": "MiniLM text retrieval vs ColQwen visual retrieval",
                "question": text_row.get("question", ""),
                "gold_answers": answers,
                "gold_doc_id": text_row.get("gold_doc_id", ""),
                "retrieved_doc_id": "",
                "retrieved_is_gold": "",
                "text_top3_doc_ids": _top_doc_ids(text_row, 3),
                "visual_top3_doc_ids": _top_doc_ids(visual_row, 3),
                "ocr_words": len(_normalize(ocr_text).split()),
                "ocr_snippet": _snippet(ocr_text),
                "image_path": document.get("image_path", ""),
                "why_it_matters": (
                    "The OCR text does not contain the gold answer, MiniLM misses the gold page in "
                    "the top 5, and ColQwen still retrieves it visually."
                ),
                "_sort": (visual_gold_rank != 1, len(_normalize(ocr_text).split())),
            }
        )
    if not candidates:
        return {}
    return sorted(candidates, key=lambda row: row["_sort"])[0]


def _wrong_page_example(answer_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    candidates = [
        row
        for row in answer_rows
        if row.get("source_system") != "Gold/oracle page"
        and not bool(row.get("retrieved_is_gold"))
        and _as_float(row.get("exact_match")) == 0.0
    ]
    if not candidates:
        return {}
    row = sorted(candidates, key=lambda item: (_as_float(item.get("anls")), str(item["query_id"])))[
        0
    ]
    return {
        **row,
        "category": "Wrong-page retrieval",
        "why_it_matters": (
            "The generator answers from the retrieved page, but that page is not the gold page, so "
            "the answer is grounded in the wrong document."
        ),
    }


def _layout_table_example(answer_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    keywords = ("table", "quantity", "row", "column", "amount", "charge", "item", "numbered")
    candidates = [
        row
        for row in answer_rows
        if row.get("source_system") == "Gold/oracle page"
        and _as_float(row.get("exact_match")) == 0.0
        and not _answer_contains_gold(row)
        and any(keyword in str(row.get("question", "")).lower() for keyword in keywords)
    ]
    if not candidates:
        return {}

    def sort_key(row: dict[str, Any]) -> tuple[int, float, str]:
        question = str(row.get("question", "")).lower()
        has_table_word = int(
            not any(word in question for word in ("table", "quantity", "row", "column", "item"))
        )
        return (has_table_word, _as_float(row.get("anls")), str(row["query_id"]))

    row = sorted(candidates, key=sort_key)[0]
    return {
        **row,
        "category": "Layout/table confusion",
        "why_it_matters": (
            "The gold page was provided, but the model still selected the wrong table or layout "
            "cell, showing that retrieval is not the only source of error."
        ),
    }


def _qwen_reasoning_example(answer_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    yes_no_candidates = []
    for row in answer_rows:
        if (
            row.get("source_system") != "Gold/oracle page"
            or _as_float(row.get("exact_match")) != 0.0
        ):
            continue
        gold_answers = [_normalize(answer) for answer in row.get("gold_answers") or []]
        answer = _normalize(row.get("answer", ""))
        if "yes" in answer and any(gold == "no" for gold in gold_answers):
            yes_no_candidates.append(row)
        elif "no" in answer and any(gold == "yes" for gold in gold_answers):
            yes_no_candidates.append(row)

    candidates = yes_no_candidates or [
        row
        for row in answer_rows
        if row.get("source_system") == "Gold/oracle page"
        and _as_float(row.get("exact_match")) == 0.0
        and _as_float(row.get("anls")) == 0.0
    ]
    if not candidates:
        return {}
    row = sorted(candidates, key=lambda item: str(item["query_id"]))[0]
    return {
        **row,
        "category": "Qwen reasoning/reading error",
        "why_it_matters": (
            "The gold page was available, but Qwen produced the wrong answer, so this "
            "error belongs to answer extraction or reasoning rather than retrieval."
        ),
    }


def _read_single_csv_row(path: str | Path) -> dict[str, Any]:
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"Expected at least one row in {path}")
    return frame.iloc[0].to_dict()


def _write_frame(frame: pd.DataFrame, output_path: str | Path) -> None:
    output = ensure_parent(output_path)
    frame.to_csv(output, index=False)


def _write_dict_rows(rows: Sequence[dict[str, Any]], output_path: str | Path) -> None:
    if not rows:
        return
    output = ensure_parent(output_path)
    columns = list(rows[0])
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _save_figure(fig: plt.Figure, output_path: str | Path) -> None:
    output = ensure_parent(output_path)
    fig.savefig(output, dpi=220)
    plt.close(fig)


def _project_root(config_path: Path, project_root: str | Path | None) -> Path:
    if project_root is not None:
        return Path(project_root)
    resolved = config_path.resolve()
    if resolved.parent.name == "configs":
        return resolved.parent.parent
    return Path.cwd()


def _rows_by_query(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row["query_id"]): row for row in rows}


def _topk_hit(row: dict[str, Any], k: int) -> bool:
    return str(row["gold_doc_id"]) in _top_doc_ids(row, k)


def _gold_rank(row: dict[str, Any], k: int) -> int | None:
    gold_doc_id = str(row["gold_doc_id"])
    for index, doc_id in enumerate(_top_doc_ids(row, k), start=1):
        if doc_id == gold_doc_id:
            return index
    return None


def _top_doc_ids(row: dict[str, Any], k: int) -> list[str]:
    return [str(hit["doc_id"]) for hit in row.get("hits", [])[:k]]


def _normalize(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def _answer_contains_gold(row: dict[str, Any]) -> bool:
    answer = _normalize(row.get("answer", ""))
    if not answer:
        return False
    for gold_answer in row.get("gold_answers") or []:
        normalized_gold = _normalize(gold_answer)
        if normalized_gold and normalized_gold in answer:
            return True
    return False


def _snippet(value: Any, limit: int = 220) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if len(text) <= limit:
        return text
    return f"{text[: limit - 3]}..."


def _join_answers(value: Any) -> str:
    if isinstance(value, list):
        return " | ".join(str(item) for item in value)
    return str(value or "")


def _join_list(value: Sequence[Any]) -> str:
    return " | ".join(str(item) for item in value)


def _blank_nan(value: Any) -> Any:
    if value is None:
        return ""
    try:
        if math.isnan(float(value)):
            return ""
    except (TypeError, ValueError):
        pass
    return value


def _as_float(value: Any) -> float:
    value = _blank_nan(value)
    if value == "":
        return 0.0
    return float(value)


def _as_int(value: Any) -> int:
    value = _blank_nan(value)
    if value == "":
        return 0
    return int(float(value))


def _mean_float(values: Iterable[Any]) -> float:
    cleaned = [_as_float(value) for value in values]
    return sum(cleaned) / len(cleaned) if cleaned else 0.0


def _mean_bool(values: Iterable[Any]) -> float:
    return _mean_float(1.0 if bool(value) else 0.0 for value in values)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build DocVQA publication tables and figures.")
    parser.add_argument("--config", default="configs/docvqa_test.yaml")
    args = parser.parse_args()

    paths = build_result_artifacts(args.config)
    for label, path in paths.items():
        print(f"{label}: {path}")


if __name__ == "__main__":
    main()
