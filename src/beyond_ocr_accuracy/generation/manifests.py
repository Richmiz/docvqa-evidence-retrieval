from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from io import StringIO
from pathlib import Path
from typing import Any

from beyond_ocr_accuracy.config import load_config
from beyond_ocr_accuracy.data.document_split import answer_type_proxy
from beyond_ocr_accuracy.utils import ensure_parent

BUCKET_ORDER = ("text_only", "visual_only", "both_hit", "neither_hit")
TOKEN_PATTERN = re.compile(r"\S+")

MANIFEST_COLUMNS = [
    "query_id",
    "sample_design",
    "estimate_role",
    "selection_seed",
    "sample_rank",
    "sample_size",
    "population_size",
    "inclusion_probability",
    "sampling_weight",
    "document_group_id",
    "gold_doc_id",
    "image_path",
    "question",
    "gold_answers",
    "question_token_count",
    "answer_token_count",
    "answer_type_proxy",
    "bm25_top1_doc_id",
    "colqwen_top1_doc_id",
    "rrf_top1_doc_id",
    "bm25_top1_is_gold",
    "colqwen_top1_is_gold",
    "rrf_top1_is_gold",
    "retrieval_bucket",
    "bucket_rank",
    "bucket_sample_size",
    "bucket_population_size",
    "overlaps_main_sample",
    "protocol_id",
    "prompt_hash",
]

POPULATION_CHECK_COLUMNS = [
    "metric",
    "category",
    "population_value",
    "main_sample_value",
    "signed_difference",
    "absolute_difference",
]


def build_generation_manifests(
    config_path: str | Path,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Build the locked representative and retrieval-diagnostic Qwen manifests."""

    config_file = Path(config_path).resolve()
    project_root = _infer_project_root(config_file)
    config = load_config(config_file)
    generation = config["generation"]

    protocol_lock_path = project_root / "provenance" / "generation_protocol.json"
    if not protocol_lock_path.exists():
        raise FileNotFoundError(f"Missing frozen protocol: {protocol_lock_path}")
    protocol_lock = json.loads(protocol_lock_path.read_text(encoding="utf-8"))
    _validate_protocol_lock(
        protocol_lock,
        generation=generation,
        config_sha256=_sha256_file(config_file),
    )

    query_path = _project_path(project_root, config["document_split"]["final_test_queries_path"])
    bm25_path = _project_path(project_root, config["bm25_retrieval"]["predictions_path"])
    visual_path = _project_path(project_root, config["visual_retrieval"]["predictions_path"])
    rrf_path = _project_path(project_root, config["hybrid_retrieval"]["rrf_predictions_path"])

    query_rows, query_hash = _load_queries(query_path)
    bm25_rows, bm25_hash = _load_prediction_top1(bm25_path, "BM25")
    visual_rows, visual_hash = _load_prediction_top1(visual_path, "ColQwen")
    rrf_rows, rrf_hash = _load_prediction_top1(rrf_path, "RRF")

    locked_query_hash = str(protocol_lock.get("final_test_queries_sha256") or "")
    if query_hash != locked_query_hash:
        raise ValueError(
            "Final-test query hash differs from the frozen protocol: "
            f"expected={locked_query_hash}, observed={query_hash}"
        )

    population_rows = build_population_rows(
        query_rows,
        bm25_rows,
        visual_rows,
        rrf_rows,
    )
    main_rows, diagnostic_rows, sampling_summary = select_generation_samples(
        population_rows,
        main_size=int(generation["main_sample_size"]),
        main_seed=int(generation["main_sample_seed"]),
        diagnostic_per_bucket=int(generation["diagnostic_per_bucket"]),
        diagnostic_seed=int(generation["diagnostic_seed"]),
        protocol_id=str(generation["run_id"]),
        prompt_hash=str(generation["prompt_hash"]),
    )
    population_check_rows = build_population_check(population_rows, main_rows)

    main_path = _project_path(project_root, generation["main_manifest_path"])
    diagnostic_path = _project_path(project_root, generation["diagnostic_manifest_path"])
    population_check_path = project_root / "outputs/tables/answer_population_check.csv"
    summary_path = project_root / "outputs/provenance/qwen_sampling_summary.json"

    _write_immutable_csv(
        main_path,
        main_rows,
        MANIFEST_COLUMNS,
        force=force,
    )
    _write_immutable_csv(
        diagnostic_path,
        diagnostic_rows,
        MANIFEST_COLUMNS,
        force=force,
    )
    _write_immutable_csv(
        population_check_path,
        population_check_rows,
        POPULATION_CHECK_COLUMNS,
        force=force,
    )

    summary = {
        "protocol_id": str(generation["run_id"]),
        "prompt_hash": str(generation["prompt_hash"]),
        "sampling_algorithm_version": "paired_generation_sampling_v1",
        "answer_length_definition": (
            "minimum whitespace-token count among nonempty accepted references"
        ),
        "question_length_definition": "whitespace-token count",
        "population_queries": len(population_rows),
        **sampling_summary,
        "inputs": {
            "final_test_queries": _artifact_record(
                query_path, query_hash, len(query_rows), project_root
            ),
            "bm25_predictions": _artifact_record(
                bm25_path, bm25_hash, len(bm25_rows), project_root
            ),
            "colqwen_predictions": _artifact_record(
                visual_path, visual_hash, len(visual_rows), project_root
            ),
            "rrf_predictions": _artifact_record(rrf_path, rrf_hash, len(rrf_rows), project_root),
            "protocol_lock": _artifact_record(
                protocol_lock_path,
                _sha256_file(protocol_lock_path),
                1,
                project_root,
            ),
        },
        "outputs": {
            "main_manifest": _artifact_record(
                main_path, _sha256_file(main_path), len(main_rows), project_root
            ),
            "diagnostic_manifest": _artifact_record(
                diagnostic_path,
                _sha256_file(diagnostic_path),
                len(diagnostic_rows),
                project_root,
            ),
            "population_check": _artifact_record(
                population_check_path,
                _sha256_file(population_check_path),
                len(population_check_rows),
                project_root,
            ),
        },
    }
    _write_immutable_text(
        summary_path,
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        force=force,
    )
    return summary


def build_population_rows(
    query_rows: Sequence[dict[str, Any]],
    bm25_rows: dict[str, dict[str, Any]],
    visual_rows: dict[str, dict[str, Any]],
    rrf_rows: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Join query metadata to top-1 retrieval outcomes with strict ID checks."""

    queries_by_id: dict[str, dict[str, Any]] = {}
    duplicates: list[str] = []
    for row in query_rows:
        query_id = str(row["query_id"])
        if query_id in queries_by_id:
            duplicates.append(query_id)
        queries_by_id[query_id] = row
    if duplicates:
        raise ValueError(f"Duplicate final-test query IDs: {duplicates[:5]}")

    query_ids = set(queries_by_id)
    for label, prediction_rows in (
        ("BM25", bm25_rows),
        ("ColQwen", visual_rows),
        ("RRF", rrf_rows),
    ):
        prediction_ids = set(prediction_rows)
        if prediction_ids != query_ids:
            missing = sorted(query_ids - prediction_ids)[:5]
            extra = sorted(prediction_ids - query_ids)[:5]
            raise ValueError(
                f"{label} query IDs do not match final test; missing={missing}, extra={extra}"
            )

    population: list[dict[str, Any]] = []
    for query_id in sorted(query_ids):
        query = queries_by_id[query_id]
        gold_doc_id = str(query["gold_doc_id"])
        system_rows = (
            ("BM25", bm25_rows[query_id]),
            ("ColQwen", visual_rows[query_id]),
            ("RRF", rrf_rows[query_id]),
        )
        for label, system_row in system_rows:
            observed_gold = str(system_row["gold_doc_id"])
            if observed_gold != gold_doc_id:
                raise ValueError(
                    f"{label} gold mismatch for {query_id}: "
                    f"query={gold_doc_id}, prediction={observed_gold}"
                )
            if not system_row.get("top1_doc_id"):
                raise ValueError(f"{label} has no top-1 document for {query_id}")

        bm25_top1 = str(bm25_rows[query_id]["top1_doc_id"])
        visual_top1 = str(visual_rows[query_id]["top1_doc_id"])
        rrf_top1 = str(rrf_rows[query_id]["top1_doc_id"])
        bm25_hit = bm25_top1 == gold_doc_id
        visual_hit = visual_top1 == gold_doc_id
        answers = [str(value) for value in query.get("answers") or []]

        population.append(
            {
                "query_id": query_id,
                "document_group_id": str(query.get("document_group_id") or gold_doc_id),
                "gold_doc_id": gold_doc_id,
                "image_path": str(query.get("image_path") or ""),
                "question": str(query.get("question") or ""),
                "gold_answers": json.dumps(answers, ensure_ascii=False),
                "question_token_count": _token_count(query.get("question") or ""),
                "answer_token_count": _answer_token_count(answers),
                "answer_type_proxy": answer_type_proxy(answers),
                "bm25_top1_doc_id": bm25_top1,
                "colqwen_top1_doc_id": visual_top1,
                "rrf_top1_doc_id": rrf_top1,
                "bm25_top1_is_gold": bm25_hit,
                "colqwen_top1_is_gold": visual_hit,
                "rrf_top1_is_gold": rrf_top1 == gold_doc_id,
                "retrieval_bucket": _bucket_name(bm25_hit, visual_hit),
            }
        )
    return population


def select_generation_samples(
    population_rows: Sequence[dict[str, Any]],
    *,
    main_size: int,
    main_seed: int,
    diagnostic_per_bucket: int,
    diagnostic_seed: int,
    protocol_id: str,
    prompt_hash: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Apply locked SRS and disjoint-preferred conditional bucket sampling."""

    population = sorted(
        (dict(row) for row in population_rows),
        key=lambda row: str(row["query_id"]),
    )
    population_size = len(population)
    if not 0 < main_size <= population_size:
        raise ValueError(f"main_size must be in [1, {population_size}], observed {main_size}")
    if diagnostic_per_bucket < 1:
        raise ValueError("diagnostic_per_bucket must be at least 1")

    population_bucket_counts = Counter(str(row["retrieval_bucket"]) for row in population)
    unexpected_buckets = sorted(set(population_bucket_counts) - set(BUCKET_ORDER))
    if unexpected_buckets:
        raise ValueError(f"Unexpected retrieval buckets: {unexpected_buckets}")

    main_selected = random.Random(main_seed).sample(population, main_size)
    main_query_ids = {str(row["query_id"]) for row in main_selected}
    main_rows: list[dict[str, Any]] = []
    main_inclusion_probability = main_size / population_size
    for sample_rank, row in enumerate(main_selected, start=1):
        bucket = str(row["retrieval_bucket"])
        main_rows.append(
            {
                **row,
                "sample_design": "simple_random_sample_without_replacement",
                "estimate_role": "population_estimate",
                "selection_seed": main_seed,
                "sample_rank": sample_rank,
                "sample_size": main_size,
                "population_size": population_size,
                "inclusion_probability": main_inclusion_probability,
                "sampling_weight": 1.0 / main_inclusion_probability,
                "bucket_rank": "",
                "bucket_sample_size": "",
                "bucket_population_size": population_bucket_counts[bucket],
                "overlaps_main_sample": False,
                "protocol_id": protocol_id,
                "prompt_hash": prompt_hash,
            }
        )

    population_by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in population:
        population_by_bucket[str(row["retrieval_bucket"])].append(row)

    diagnostic_rows: list[dict[str, Any]] = []
    diagnostic_bucket_summary: dict[str, dict[str, int]] = {}
    for bucket_index, bucket in enumerate(BUCKET_ORDER):
        bucket_population = population_by_bucket.get(bucket, [])
        target = min(diagnostic_per_bucket, len(bucket_population))
        disjoint = [row for row in bucket_population if str(row["query_id"]) not in main_query_ids]
        overlapping = [row for row in bucket_population if str(row["query_id"]) in main_query_ids]
        bucket_rng = random.Random(diagnostic_seed + (bucket_index + 1) * 1_000_003)

        if len(disjoint) >= target:
            selected = bucket_rng.sample(disjoint, target)
        else:
            selected = bucket_rng.sample(disjoint, len(disjoint))
            selected.extend(bucket_rng.sample(overlapping, target - len(selected)))

        selected_overlap = sum(str(row["query_id"]) in main_query_ids for row in selected)
        diagnostic_bucket_summary[bucket] = {
            "population": len(bucket_population),
            "target": diagnostic_per_bucket,
            "selected": len(selected),
            "shortfall": diagnostic_per_bucket - len(selected),
            "available_disjoint": len(disjoint),
            "overlap_with_main": selected_overlap,
        }
        for bucket_rank, row in enumerate(selected, start=1):
            diagnostic_rows.append(
                {
                    **row,
                    "sample_design": ("conditional_retrieval_bucket_sample_disjoint_preferred"),
                    "estimate_role": "conditional_diagnostic_only",
                    "selection_seed": diagnostic_seed,
                    "sample_rank": len(diagnostic_rows) + 1,
                    "sample_size": "",
                    "population_size": population_size,
                    "inclusion_probability": "",
                    "sampling_weight": "",
                    "bucket_rank": bucket_rank,
                    "bucket_sample_size": len(selected),
                    "bucket_population_size": len(bucket_population),
                    "overlaps_main_sample": (str(row["query_id"]) in main_query_ids),
                    "protocol_id": protocol_id,
                    "prompt_hash": prompt_hash,
                }
            )

    diagnostic_size = len(diagnostic_rows)
    for row in diagnostic_rows:
        row["sample_size"] = diagnostic_size

    return (
        main_rows,
        diagnostic_rows,
        {
            "main_sampling": {
                "design": "simple_random_sample_without_replacement",
                "seed": main_seed,
                "sample_size": len(main_rows),
                "inclusion_probability": main_inclusion_probability,
                "sampling_weight": 1.0 / main_inclusion_probability,
            },
            "diagnostic_sampling": {
                "design": ("conditional_retrieval_bucket_sample_disjoint_preferred"),
                "seed": diagnostic_seed,
                "per_bucket_target": diagnostic_per_bucket,
                "sample_size": diagnostic_size,
                "total_overlap_with_main": sum(
                    bool(row["overlaps_main_sample"]) for row in diagnostic_rows
                ),
                "buckets": diagnostic_bucket_summary,
                "population_estimate_allowed": False,
            },
            "population_bucket_counts": {
                bucket: population_bucket_counts.get(bucket, 0) for bucket in BUCKET_ORDER
            },
        },
    )


def build_population_check(
    population_rows: Sequence[dict[str, Any]],
    main_rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compare the SRS against the complete final-test query population."""

    population = list(population_rows)
    sample = list(main_rows)
    if not population or not sample:
        raise ValueError("Population and main sample must both be nonempty")
    population_group_counts = Counter(str(row["document_group_id"]) for row in population)

    rows: list[dict[str, Any]] = []

    def add(
        metric: str,
        category: str,
        population_value: float | int,
        sample_value: float | int,
    ) -> None:
        signed_difference = float(sample_value) - float(population_value)
        rows.append(
            {
                "metric": metric,
                "category": category,
                "population_value": population_value,
                "main_sample_value": sample_value,
                "signed_difference": signed_difference,
                "absolute_difference": abs(signed_difference),
            }
        )

    add("query_count", "all", len(population), len(sample))
    add(
        "unique_document_groups",
        "all",
        len({str(row["document_group_id"]) for row in population}),
        len({str(row["document_group_id"]) for row in sample}),
    )
    add(
        "multiquery_group_query_share",
        "all",
        _multiquery_group_share(population, population_group_counts),
        _multiquery_group_share(sample, population_group_counts),
    )
    add(
        "largest_document_group_share",
        "all",
        _largest_group_share(population),
        _largest_group_share(sample),
    )

    for field, label in (
        ("question_token_count", "question_tokens"),
        ("answer_token_count", "answer_tokens"),
    ):
        population_values = [float(row[field]) for row in population]
        sample_values = [float(row[field]) for row in sample]
        add(
            "mean",
            label,
            statistics.fmean(population_values),
            statistics.fmean(sample_values),
        )
        add(
            "median",
            label,
            statistics.median(population_values),
            statistics.median(sample_values),
        )

    for bucket in BUCKET_ORDER:
        add(
            "retrieval_bucket_share",
            bucket,
            _category_share(population, "retrieval_bucket", bucket),
            _category_share(sample, "retrieval_bucket", bucket),
        )

    answer_types = sorted({str(row["answer_type_proxy"]) for row in population})
    for answer_type in answer_types:
        add(
            "answer_type_share",
            answer_type,
            _category_share(population, "answer_type_proxy", answer_type),
            _category_share(sample, "answer_type_proxy", answer_type),
        )

    for field, label in (
        ("bm25_top1_is_gold", "BM25"),
        ("colqwen_top1_is_gold", "ColQwen"),
        ("rrf_top1_is_gold", "RRF"),
    ):
        add(
            "top1_hit_rate",
            label,
            _boolean_mean(population, field),
            _boolean_mean(sample, field),
        )
    return rows


def _load_queries(path: Path) -> tuple[list[dict[str, Any]], str]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            digest.update(raw_line)
            if not raw_line.strip():
                continue
            raw = json.loads(raw_line)
            query_id = str(raw.get("example_id") or raw.get("query_id") or "")
            if not query_id:
                raise ValueError(f"Missing query ID at {path}:{line_number}")
            if query_id in seen:
                raise ValueError(f"Duplicate query ID at {path}:{line_number}: {query_id}")
            seen.add(query_id)
            gold_doc_id = str(
                raw.get("page_id") or raw.get("gold_doc_id") or raw.get("document_id") or ""
            )
            if not gold_doc_id:
                raise ValueError(f"Missing gold document at {path}:{line_number}")
            rows.append(
                {
                    "query_id": query_id,
                    "gold_doc_id": gold_doc_id,
                    "document_group_id": str(raw.get("document_id") or gold_doc_id),
                    "image_path": str(raw.get("image_path") or ""),
                    "question": str(raw.get("question") or ""),
                    "answers": list(raw.get("answers") or []),
                }
            )
    if not rows:
        raise ValueError(f"Final-test query file is empty: {path}")
    return rows, digest.hexdigest()


def _load_prediction_top1(
    path: Path,
    label: str,
) -> tuple[dict[str, dict[str, Any]], str]:
    rows: dict[str, dict[str, Any]] = {}
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            digest.update(raw_line)
            if not raw_line.strip():
                continue
            raw = json.loads(raw_line)
            query_id = str(raw.get("query_id") or "")
            if not query_id:
                raise ValueError(f"{label} missing query ID at {path}:{line_number}")
            if query_id in rows:
                raise ValueError(f"{label} duplicate query ID at {path}:{line_number}: {query_id}")
            hits = raw.get("hits") or []
            rows[query_id] = {
                "gold_doc_id": str(raw.get("gold_doc_id") or ""),
                "top1_doc_id": str(hits[0]["doc_id"]) if hits else "",
            }
    if not rows:
        raise ValueError(f"{label} prediction file is empty: {path}")
    return rows, digest.hexdigest()


def _validate_protocol_lock(
    protocol_lock: dict[str, Any],
    *,
    generation: dict[str, Any],
    config_sha256: str,
) -> None:
    answer_generation = protocol_lock["answer_generation"]
    main_sampling = answer_generation["main_sampling"]
    diagnostic_sampling = answer_generation["diagnostic_sampling"]
    expected_pairs = [
        ("protocol_id", protocol_lock["protocol_id"], generation["run_id"]),
        ("run_id", answer_generation["run_id"], generation["run_id"]),
        ("prompt_hash", answer_generation["prompt_hash"], generation["prompt_hash"]),
        (
            "main_sample_size",
            main_sampling["sample_size"],
            generation["main_sample_size"],
        ),
        ("main_sample_seed", main_sampling["seed"], generation["main_sample_seed"]),
        (
            "diagnostic_per_bucket",
            diagnostic_sampling["per_bucket"],
            generation["diagnostic_per_bucket"],
        ),
        (
            "diagnostic_seed",
            diagnostic_sampling["seed"],
            generation["diagnostic_seed"],
        ),
        (
            "resolved_final_config_sha256",
            protocol_lock["resolved_final_config_sha256"],
            config_sha256,
        ),
    ]
    mismatches = [
        f"{label}: lock={locked!r}, config={configured!r}"
        for label, locked, configured in expected_pairs
        if str(locked) != str(configured)
    ]
    if mismatches:
        raise ValueError("Frozen protocol mismatch: " + "; ".join(mismatches))
    if main_sampling.get("design") != "simple_random_sample_without_replacement":
        raise ValueError("Frozen main-sample design is not simple random sampling")
    if not bool(diagnostic_sampling.get("prefer_disjoint_from_main")):
        raise ValueError("Frozen diagnostic protocol does not prefer disjoint cases")


def _bucket_name(text_hit: bool, visual_hit: bool) -> str:
    if text_hit and visual_hit:
        return "both_hit"
    if text_hit:
        return "text_only"
    if visual_hit:
        return "visual_only"
    return "neither_hit"


def _token_count(value: Any) -> int:
    return len(TOKEN_PATTERN.findall(str(value).strip()))


def _answer_token_count(answers: Sequence[str]) -> int:
    counts = [_token_count(answer) for answer in answers if str(answer).strip()]
    return min(counts) if counts else 0


def _category_share(
    rows: Sequence[dict[str, Any]],
    field: str,
    category: str,
) -> float:
    return sum(str(row[field]) == category for row in rows) / len(rows)


def _boolean_mean(rows: Sequence[dict[str, Any]], field: str) -> float:
    return sum(bool(row[field]) for row in rows) / len(rows)


def _multiquery_group_share(
    rows: Sequence[dict[str, Any]],
    population_group_counts: Counter[str],
) -> float:
    return sum(population_group_counts[str(row["document_group_id"])] > 1 for row in rows) / len(
        rows
    )


def _largest_group_share(rows: Sequence[dict[str, Any]]) -> float:
    counts = Counter(str(row["document_group_id"]) for row in rows)
    return max(counts.values()) / len(rows)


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


def _artifact_record(
    path: Path,
    sha256: str,
    rows: int,
    project_root: Path,
) -> dict[str, Any]:
    return {
        "path": _relative_display(path, project_root),
        "sha256": sha256,
        "rows": rows,
    }


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _write_immutable_csv(
    path: Path,
    rows: Iterable[dict[str, Any]],
    columns: Sequence[str],
    *,
    force: bool,
) -> None:
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(columns), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in columns})
    _write_immutable_text(path, buffer.getvalue(), force=force)


def _write_immutable_text(path: Path, content: str, *, force: bool) -> None:
    if path.exists():
        existing = path.read_text(encoding="utf-8")
        if existing == content:
            return
        if not force:
            raise FileExistsError(f"Refusing to overwrite a different immutable artifact: {path}")
    ensure_parent(path).write_text(content, encoding="utf-8", newline="")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build locked representative and diagnostic Qwen manifests."
    )
    parser.add_argument("--config", required=True, help="Locked study YAML config.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace differing artifacts; omit to retain immutable behavior.",
    )
    args = parser.parse_args()
    summary = build_generation_manifests(args.config, force=args.force)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
