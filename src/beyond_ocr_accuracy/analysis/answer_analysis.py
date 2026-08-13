# ruff: noqa: E501

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from beyond_ocr_accuracy.config import load_config
from beyond_ocr_accuracy.generation.qwen_answers import (
    BM25_SOURCE_SYSTEM,
    COLQWEN_SOURCE_SYSTEM,
    ORACLE_SOURCE_SYSTEM,
    RRF_SOURCE_SYSTEM,
    score_answer_row,
)
from beyond_ocr_accuracy.utils import ensure_parent, read_jsonl

SOURCE_ORDER = (
    BM25_SOURCE_SYSTEM,
    COLQWEN_SOURCE_SYSTEM,
    RRF_SOURCE_SYSTEM,
    ORACLE_SOURCE_SYSTEM,
)
NON_ORACLE_SOURCES = SOURCE_ORDER[:-1]
METRICS = (
    "exact_match",
    "token_f1",
    "anls",
    "numeric_relaxed_accuracy",
)
COMPARISONS = (
    (COLQWEN_SOURCE_SYSTEM, BM25_SOURCE_SYSTEM),
    (RRF_SOURCE_SYSTEM, BM25_SOURCE_SYSTEM),
    (RRF_SOURCE_SYSTEM, COLQWEN_SOURCE_SYSTEM),
    (ORACLE_SOURCE_SYSTEM, BM25_SOURCE_SYSTEM),
    (ORACLE_SOURCE_SYSTEM, COLQWEN_SOURCE_SYSTEM),
    (ORACLE_SOURCE_SYSTEM, RRF_SOURCE_SYSTEM),
)
CORRECTNESS_RULES = ("exact_match", "anls_at_least_0.5")
ANNOTATION_LABELS = (
    "wrong_evidence_page",
    "correct_page_missed_text_span",
    "correct_page_table_or_reading_order_failure",
    "correct_page_chart_or_visual_interpretation_failure",
    "correct_page_numeric_or_unit_reasoning_failure",
    "answer_formatting_or_normalization_mismatch",
    "ambiguous_or_insufficient_ground_truth",
    "duplicate_or_near_duplicate_evidence_page",
)


def build_answer_analysis_artifacts(
    config_path: str | Path,
    *,
    bootstrap_samples: int = 10_000,
    bootstrap_seed: int = 42_007,
    annotation_seed: int = 42_008,
) -> dict[str, Any]:
    """Build representative answer statistics and automated error attribution."""

    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be at least 1")
    config_file = Path(config_path).resolve()
    project_root = _infer_project_root(config_file)
    config = load_config(config_file)
    generation = config["generation"]

    main_answer_path = _project_path(project_root, generation["main_answers_path"])
    diagnostic_answer_path = _project_path(project_root, generation["diagnostic_answers_path"])
    main_manifest_path = _project_path(project_root, generation["main_manifest_path"])
    diagnostic_manifest_path = _project_path(project_root, generation["diagnostic_manifest_path"])

    main_manifest = _read_csv(main_manifest_path)
    diagnostic_manifest = _read_csv(diagnostic_manifest_path)
    main_rows = _load_and_validate_answers(
        main_answer_path,
        manifest_rows=main_manifest,
        expected_queries=1000,
        label="main",
    )
    diagnostic_rows = _load_and_validate_answers(
        diagnostic_answer_path,
        manifest_rows=diagnostic_manifest,
        expected_queries=160,
        label="diagnostic",
    )
    _validate_cross_run_protocol(main_rows, diagnostic_rows)

    tables_dir = project_root / "outputs/tables"
    reproducibility_dir = project_root / "outputs/provenance"
    main_table_path = tables_dir / "answer_main.csv"
    diagnostic_table_path = tables_dir / "answer_diagnostic.csv"
    paired_ci_path = tables_dir / "answer_paired_ci.csv"
    decomposition_path = tables_dir / "answer_error_decomposition.csv"
    outcome_matrix_path = tables_dir / "answer_outcome_matrix.csv"
    annotation_path = project_root / "data/annotations/docvqa/qwen_error_annotation_200.csv"
    annotation_key_path = project_root / "data/manifests/docvqa/qwen_error_annotation_200_key.csv"
    annotation_instructions_path = reproducibility_dir / "qwen_error_annotation_instructions.md"
    summary_path = reproducibility_dir / "answer_analysis_summary.json"

    main_table = build_main_table(
        main_rows,
        bootstrap_samples=bootstrap_samples,
        seed=bootstrap_seed,
    )
    paired_table = build_paired_comparisons(
        main_rows,
        bootstrap_samples=bootstrap_samples,
        seed=bootstrap_seed,
    )
    diagnostic_table = build_diagnostic_table(
        diagnostic_rows,
        bootstrap_samples=bootstrap_samples,
        seed=bootstrap_seed,
    )
    outcome_matrix, decomposition_table = build_error_decomposition(main_rows)
    annotation_rows, annotation_key_rows = build_error_annotation_sample(
        main_rows,
        sample_size=200,
        seed=annotation_seed,
    )

    _write_csv(main_table_path, main_table)
    _write_csv(paired_ci_path, paired_table)
    _write_csv(diagnostic_table_path, diagnostic_table)
    _write_csv(decomposition_path, decomposition_table)
    _write_csv(outcome_matrix_path, outcome_matrix)
    _write_csv(annotation_path, annotation_rows)
    _write_csv(annotation_key_path, annotation_key_rows)
    ensure_parent(annotation_instructions_path).write_text(
        _annotation_instructions(annotation_seed),
        encoding="utf-8",
        newline="",
    )

    outputs = {
        "answer_main": _artifact(main_table_path, len(main_table), project_root),
        "answer_paired_ci": _artifact(paired_ci_path, len(paired_table), project_root),
        "answer_diagnostic": _artifact(diagnostic_table_path, len(diagnostic_table), project_root),
        "answer_error_decomposition": _artifact(
            decomposition_path, len(decomposition_table), project_root
        ),
        "answer_outcome_matrix": _artifact(outcome_matrix_path, len(outcome_matrix), project_root),
        "annotation_form": _artifact(annotation_path, len(annotation_rows), project_root),
        "annotation_key": _artifact(annotation_key_path, len(annotation_key_rows), project_root),
        "annotation_instructions": _artifact(annotation_instructions_path, 1, project_root),
    }
    summary = {
        "run_id": str(main_rows[0]["run_id"]),
        "prompt_hash": str(main_rows[0]["prompt_hash"]),
        "config_sha256": str(main_rows[0]["config_sha256"]),
        "bootstrap": {
            "method": "paired_nonparametric_query_bootstrap",
            "samples": bootstrap_samples,
            "seed": bootstrap_seed,
            "interval": "percentile_95",
        },
        "main_sampling_basis": "simple_random_sample_without_replacement",
        "main_queries": 1000,
        "main_answer_rows": len(main_rows),
        "diagnostic_sampling_basis": "conditional_bucket_sample_not_population_estimate",
        "diagnostic_queries": 160,
        "diagnostic_answer_rows": len(diagnostic_rows),
        "correctness_rules": list(CORRECTNESS_RULES),
        "numeric_metric_scope": "numeric answer_type_proxy queries only",
        "manual_annotation": {
            "sample_size": len(annotation_rows),
            "seed": annotation_seed,
            "double_code_rows": sum(bool(row["double_code_required"]) for row in annotation_rows),
            "selection_rule": ("50 ANLS<0.5 rows per source, preferring unique query IDs"),
        },
        "inputs": {
            "main_answers": _artifact(main_answer_path, len(main_rows), project_root),
            "diagnostic_answers": _artifact(
                diagnostic_answer_path, len(diagnostic_rows), project_root
            ),
            "main_manifest": _artifact(main_manifest_path, len(main_manifest), project_root),
            "diagnostic_manifest": _artifact(
                diagnostic_manifest_path, len(diagnostic_manifest), project_root
            ),
        },
        "outputs": outputs,
    }
    ensure_parent(summary_path).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="",
    )
    return summary


def build_main_table(
    rows: Sequence[dict[str, Any]],
    *,
    bootstrap_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    grouped = _rows_by_source(rows)
    output: list[dict[str, Any]] = []
    for source_index, source in enumerate(SOURCE_ORDER):
        source_rows = grouped[source]
        record: dict[str, Any] = {
            "sampling_basis": "simple_random_sample_without_replacement",
            "source_system": source,
            "queries": len(source_rows),
        }
        for metric_index, metric in enumerate(("retrieved_is_gold_rate", *METRICS)):
            values = _metric_values(source_rows, metric)
            point, lower, upper = bootstrap_mean_ci(
                values,
                samples=bootstrap_samples,
                seed=seed + source_index * 101 + metric_index,
            )
            record[metric] = point
            record[f"{metric}_ci_lower"] = lower
            record[f"{metric}_ci_upper"] = upper
            record[f"{metric}_n"] = len(values)
        output.append(record)
    return output


def build_paired_comparisons(
    rows: Sequence[dict[str, Any]],
    *,
    bootstrap_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    matrix = _answer_matrix(rows)
    query_ids = sorted(matrix)
    output: list[dict[str, Any]] = []
    for comparison_index, (system_a, system_b) in enumerate(COMPARISONS):
        for metric_index, metric in enumerate(METRICS):
            eligible = [
                query_id
                for query_id in query_ids
                if metric != "numeric_relaxed_accuracy"
                or matrix[query_id][system_a]["answer_type_proxy"] == "numeric"
            ]
            values_a = np.asarray(
                [float(matrix[query_id][system_a][metric]) for query_id in eligible]
            )
            values_b = np.asarray(
                [float(matrix[query_id][system_b][metric]) for query_id in eligible]
            )
            delta, lower, upper = paired_bootstrap_delta_ci(
                values_a,
                values_b,
                samples=bootstrap_samples,
                seed=seed + comparison_index * 1009 + metric_index,
            )
            output.append(
                {
                    "sampling_basis": "paired_main_query_sample",
                    "system_a": system_a,
                    "system_b": system_b,
                    "metric": metric,
                    "queries": len(eligible),
                    "system_a_mean": float(values_a.mean()),
                    "system_b_mean": float(values_b.mean()),
                    "paired_delta_a_minus_b": delta,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "bootstrap_samples": bootstrap_samples,
                    "bootstrap_seed": seed + comparison_index * 1009 + metric_index,
                    "ci_excludes_zero": lower > 0.0 or upper < 0.0,
                }
            )
    return output


def build_diagnostic_table(
    rows: Sequence[dict[str, Any]],
    *,
    bootstrap_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["bucket"]), str(row["source_system"]))].append(row)
    bucket_order = ("text_only", "visual_only", "both_hit", "neither_hit")
    output: list[dict[str, Any]] = []
    for bucket_index, bucket in enumerate(bucket_order):
        for source_index, source in enumerate(SOURCE_ORDER):
            group_rows = grouped[(bucket, source)]
            if len(group_rows) != 40:
                raise ValueError(f"Diagnostic group {bucket}/{source} has {len(group_rows)} rows")
            record: dict[str, Any] = {
                "sampling_basis": "conditional_diagnostic_not_population_estimate",
                "retrieval_bucket": bucket,
                "source_system": source,
                "queries": len(group_rows),
            }
            for metric_index, metric in enumerate(("retrieved_is_gold_rate", *METRICS)):
                values = _metric_values(group_rows, metric)
                point, lower, upper = bootstrap_mean_ci(
                    values,
                    samples=bootstrap_samples,
                    seed=(seed + 20_000 + bucket_index * 1009 + source_index * 101 + metric_index),
                )
                record[metric] = point
                record[f"{metric}_ci_lower"] = lower
                record[f"{metric}_ci_upper"] = upper
                record[f"{metric}_n"] = len(values)
            output.append(record)
    return output


def build_error_decomposition(
    rows: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    matrix = _answer_matrix(rows)
    outcome_rows: list[dict[str, Any]] = []
    counts: Counter[tuple[str, str, str]] = Counter()
    for query_id in sorted(matrix):
        oracle = matrix[query_id][ORACLE_SOURCE_SYSTEM]
        for source in NON_ORACLE_SOURCES:
            row = matrix[query_id][source]
            record: dict[str, Any] = {
                "query_id": query_id,
                "source_system": source,
                "retrieved_is_gold": bool(row["retrieved_is_gold"]),
                "source_exact_match": float(row["exact_match"]),
                "source_anls": float(row["anls"]),
                "oracle_exact_match": float(oracle["exact_match"]),
                "oracle_anls": float(oracle["anls"]),
                "gold_doc_id": str(row["gold_doc_id"]),
                "retrieved_doc_id": str(row["retrieved_doc_id"]),
            }
            for rule in CORRECTNESS_RULES:
                source_correct = _is_correct(row, rule)
                oracle_correct = _is_correct(oracle, rule)
                category = _oracle_attribution_category(
                    retrieved_is_gold=bool(row["retrieved_is_gold"]),
                    source_correct=source_correct,
                    oracle_correct=oracle_correct,
                )
                record[f"source_correct__{rule}"] = source_correct
                record[f"oracle_correct__{rule}"] = oracle_correct
                record[f"category__{rule}"] = category
                counts[(rule, source, category)] += 1
            outcome_rows.append(record)

    categories = (
        "evidence_and_generation_success",
        "generation_failure_given_gold_page",
        "answer_correct_despite_wrong_page",
        "retrieval_associated_loss_supported_by_oracle",
        "unresolved_wrong_page_and_oracle_failure",
    )
    decomposition_rows: list[dict[str, Any]] = []
    query_count = len(matrix)
    for rule in CORRECTNESS_RULES:
        for source in NON_ORACLE_SOURCES:
            for category in categories:
                count = counts[(rule, source, category)]
                decomposition_rows.append(
                    {
                        "sampling_basis": "representative_main_sample",
                        "correctness_rule": rule,
                        "source_system": source,
                        "category": category,
                        "count": count,
                        "percentage": count / query_count,
                        "queries": query_count,
                    }
                )
        oracle_correct = sum(
            _is_correct(matrix[query_id][ORACLE_SOURCE_SYSTEM], rule) for query_id in matrix
        )
        decomposition_rows.extend(
            [
                {
                    "sampling_basis": "representative_main_sample",
                    "correctness_rule": rule,
                    "source_system": ORACLE_SOURCE_SYSTEM,
                    "category": "oracle_success",
                    "count": oracle_correct,
                    "percentage": oracle_correct / query_count,
                    "queries": query_count,
                },
                {
                    "sampling_basis": "representative_main_sample",
                    "correctness_rule": rule,
                    "source_system": ORACLE_SOURCE_SYSTEM,
                    "category": "oracle_generation_limitation",
                    "count": query_count - oracle_correct,
                    "percentage": (query_count - oracle_correct) / query_count,
                    "queries": query_count,
                },
            ]
        )
    return outcome_rows, decomposition_rows


def build_error_annotation_sample(
    rows: Sequence[dict[str, Any]],
    *,
    sample_size: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if sample_size % len(SOURCE_ORDER) != 0:
        raise ValueError("Annotation sample size must divide evenly across sources")
    per_source = sample_size // len(SOURCE_ORDER)
    rng = random.Random(seed)
    used_query_ids: set[str] = set()
    selected: list[dict[str, Any]] = []
    for source_index, source in enumerate(SOURCE_ORDER):
        candidates = sorted(
            [row for row in rows if row["source_system"] == source and float(row["anls"]) < 0.5],
            key=lambda row: str(row["query_id"]),
        )
        source_rng = random.Random(seed + (source_index + 1) * 1_000_003)
        preferred = [row for row in candidates if str(row["query_id"]) not in used_query_ids]
        if len(preferred) >= per_source:
            picked = source_rng.sample(preferred, per_source)
        else:
            picked = source_rng.sample(preferred, len(preferred))
            remaining = [row for row in candidates if row not in picked]
            picked.extend(source_rng.sample(remaining, per_source - len(picked)))
        selected.extend(picked)
        used_query_ids.update(str(row["query_id"]) for row in picked)
    rng.shuffle(selected)
    double_code_ids = set(rng.sample(range(sample_size), round(sample_size * 0.20)))

    annotation_rows: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    for index, row in enumerate(selected):
        annotation_id = f"QA-{index + 1:04d}"
        double_code = index in double_code_ids
        annotation_rows.append(
            {
                "annotation_id": annotation_id,
                "query_id": row["query_id"],
                "question": row["question"],
                "gold_answers": json.dumps(row["gold_answers"], ensure_ascii=False),
                "generated_answer": row["answer"],
                "evidence_image_path": row["image_path"],
                "double_code_required": double_code,
                "annotator_1_id": "",
                "annotator_1_primary_label": "",
                "annotator_1_answer_visible_on_page": "",
                "annotator_1_notes": "",
                "annotator_2_id": "",
                "annotator_2_primary_label": "",
                "annotator_2_answer_visible_on_page": "",
                "annotator_2_notes": "",
                "adjudicated_primary_label": "",
                "adjudication_notes": "",
                "annotation_status": "pending",
            }
        )
        key_rows.append(
            {
                "annotation_id": annotation_id,
                "query_id": row["query_id"],
                "source_system": row["source_system"],
                "retrieved_is_gold": row["retrieved_is_gold"],
                "gold_doc_id": row["gold_doc_id"],
                "retrieved_doc_id": row["retrieved_doc_id"],
                "exact_match": row["exact_match"],
                "token_f1": row["token_f1"],
                "anls": row["anls"],
                "answer_type_proxy": row["answer_type_proxy"],
                "selection_seed": seed,
                "selection_stratum": row["source_system"],
                "double_code_required": double_code,
            }
        )
    return annotation_rows, key_rows


def bootstrap_mean_ci(
    values: np.ndarray,
    *,
    samples: int,
    seed: int,
) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    if not len(values):
        raise ValueError("Cannot bootstrap an empty vector")
    estimates = _bootstrap_means(values, samples=samples, seed=seed)
    lower, upper = np.quantile(estimates, [0.025, 0.975])
    return float(values.mean()), float(lower), float(upper)


def paired_bootstrap_delta_ci(
    values_a: np.ndarray,
    values_b: np.ndarray,
    *,
    samples: int,
    seed: int,
) -> tuple[float, float, float]:
    values_a = np.asarray(values_a, dtype=float)
    values_b = np.asarray(values_b, dtype=float)
    if values_a.shape != values_b.shape or not len(values_a):
        raise ValueError("Paired vectors must be nonempty and have equal shape")
    differences = values_a - values_b
    estimates = _bootstrap_means(differences, samples=samples, seed=seed)
    lower, upper = np.quantile(estimates, [0.025, 0.975])
    return float(differences.mean()), float(lower), float(upper)


def _bootstrap_means(values: np.ndarray, *, samples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    output = np.empty(samples, dtype=float)
    batch_size = min(1000, samples)
    for start in range(0, samples, batch_size):
        stop = min(start + batch_size, samples)
        indices = rng.integers(0, len(values), size=(stop - start, len(values)))
        output[start:stop] = values[indices].mean(axis=1)
    return output


def _load_and_validate_answers(
    path: Path,
    *,
    manifest_rows: Sequence[dict[str, Any]],
    expected_queries: int,
    label: str,
) -> list[dict[str, Any]]:
    raw_rows = [score_answer_row(row) for row in read_jsonl(path)]
    manifest_by_query = {str(row["query_id"]): row for row in manifest_rows}
    expected_query_ids = set(manifest_by_query)
    if len(expected_query_ids) != expected_queries:
        raise ValueError(
            f"{label} manifest has {len(expected_query_ids)} queries, expected {expected_queries}"
        )
    seen_keys: set[tuple[str, str]] = set()
    enriched: list[dict[str, Any]] = []
    for row in raw_rows:
        query_id = str(row["query_id"])
        source = str(row["source_system"])
        key = (query_id, source)
        if key in seen_keys:
            raise ValueError(f"Duplicate {label} answer key: {key}")
        seen_keys.add(key)
        if query_id not in manifest_by_query:
            raise ValueError(f"{label} answer query not in manifest: {query_id}")
        manifest = manifest_by_query[query_id]
        enriched.append(
            {
                **row,
                "answer_type_proxy": str(manifest["answer_type_proxy"]),
                "retrieval_bucket": str(manifest["retrieval_bucket"]),
            }
        )
    expected_keys = {
        (query_id, source) for query_id in expected_query_ids for source in SOURCE_ORDER
    }
    if seen_keys != expected_keys:
        missing = sorted(expected_keys - seen_keys)[:5]
        extra = sorted(seen_keys - expected_keys)[:5]
        raise ValueError(f"{label} answer matrix mismatch; missing={missing}, extra={extra}")
    return enriched


def _validate_cross_run_protocol(
    main_rows: Sequence[dict[str, Any]],
    diagnostic_rows: Sequence[dict[str, Any]],
) -> None:
    fields = ("run_id", "prompt_hash", "config_sha256")
    for field in fields:
        main_values = {str(row.get(field) or "") for row in main_rows}
        diagnostic_values = {str(row.get(field) or "") for row in diagnostic_rows}
        if len(main_values) != 1 or main_values != diagnostic_values:
            raise ValueError(
                f"Main and diagnostic {field} values differ: "
                f"main={main_values}, diagnostic={diagnostic_values}"
            )


def _rows_by_source(
    rows: Sequence[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["source_system"])].append(row)
    if set(grouped) != set(SOURCE_ORDER):
        raise ValueError(f"Unexpected source roster: {sorted(grouped)}")
    return grouped


def _answer_matrix(
    rows: Sequence[dict[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    matrix: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        query_id = str(row["query_id"])
        source = str(row["source_system"])
        if source in matrix[query_id]:
            raise ValueError(f"Duplicate answer matrix cell: {query_id}/{source}")
        matrix[query_id][source] = row
    incomplete = [
        query_id
        for query_id, source_rows in matrix.items()
        if set(source_rows) != set(SOURCE_ORDER)
    ]
    if incomplete:
        raise ValueError(f"Incomplete answer matrix queries: {incomplete[:5]}")
    return dict(matrix)


def _metric_values(rows: Sequence[dict[str, Any]], metric: str) -> np.ndarray:
    eligible = rows
    field = metric
    if metric == "retrieved_is_gold_rate":
        field = "retrieved_is_gold"
    elif metric == "numeric_relaxed_accuracy":
        eligible = [row for row in rows if row["answer_type_proxy"] == "numeric"]
    return np.asarray([float(row[field]) for row in eligible], dtype=float)


def _is_correct(row: dict[str, Any], rule: str) -> bool:
    if rule == "exact_match":
        return float(row["exact_match"]) >= 1.0
    if rule == "anls_at_least_0.5":
        return float(row["anls"]) >= 0.5
    raise ValueError(f"Unknown correctness rule: {rule}")


def _oracle_attribution_category(
    *,
    retrieved_is_gold: bool,
    source_correct: bool,
    oracle_correct: bool,
) -> str:
    if retrieved_is_gold and source_correct:
        return "evidence_and_generation_success"
    if retrieved_is_gold:
        return "generation_failure_given_gold_page"
    if source_correct:
        return "answer_correct_despite_wrong_page"
    if oracle_correct:
        return "retrieval_associated_loss_supported_by_oracle"
    return "unresolved_wrong_page_and_oracle_failure"


def _annotation_instructions(seed: int) -> str:
    labels = "\n".join(f"{index}. `{label}`" for index, label in enumerate(ANNOTATION_LABELS, 1))
    return f"""# Qwen error annotation instructions

This form contains 200 main-sample answer rows with ANLS below 0.5, selected with seed {seed}. The source system and automated retrieval status are withheld from the annotation form and retained only in the separate key.

## Primary labels

{labels}

## Precedence rules

1. Inspect the supplied evidence image before assigning a label.
2. If the image does not contain adequate evidence for any accepted gold answer, choose `wrong_evidence_page`, unless it is clearly a duplicate or near-duplicate page containing equivalent evidence.
3. Use a generator-error label only when the supplied page contains adequate evidence.
4. Use the table/reading-order or chart label before the generic missed-span label when layout is the evident cause.
5. Use numeric/unit reasoning before formatting when the numerical value or unit is substantively wrong.
6. Use formatting/normalization only when the prediction is semantically correct but the automatic metric rejects it.
7. Use ambiguous ground truth only when neither the prediction nor page evidence supports a defensible single accepted answer.

Rows marked `double_code_required=True` must be completed independently by two annotators. Do not expose the hidden key until both annotations are frozen. Adjudicate every disagreement and record the final primary label.
"""


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    output = ensure_parent(path)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def _artifact(path: Path, rows: int, project_root: Path) -> dict[str, Any]:
    return {
        "path": _relative_display(path, project_root),
        "sha256": _sha256_file(path),
        "rows": rows,
    }


def _project_path(project_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def _infer_project_root(config_path: Path) -> Path:
    for parent in (config_path.parent, *config_path.parents):
        if (parent / "pyproject.toml").exists():
            return parent
    return config_path.parent


def _relative_display(path: Path, project_root: Path) -> str:
    try:
        return path.relative_to(project_root).as_posix()
    except ValueError:
        return str(path)


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build paired answer statistics and error-attribution artifacts."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=42_007)
    parser.add_argument("--annotation-seed", type=int, default=42_008)
    args = parser.parse_args()
    summary = build_answer_analysis_artifacts(
        args.config,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
        annotation_seed=args.annotation_seed,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
