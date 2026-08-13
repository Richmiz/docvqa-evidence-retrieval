from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import statistics
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from beyond_ocr_accuracy.config import load_config
from beyond_ocr_accuracy.generation.qwen_answers import (
    BM25_SOURCE_SYSTEM,
    COLQWEN_SOURCE_SYSTEM,
    ORACLE_SOURCE_SYSTEM,
    RRF_SOURCE_SYSTEM,
    create_generation_jobs,
    pending_generation_jobs,
    read_answer_rows,
    run_qwen_answer_generation,
    write_answer_metrics_csv,
)
from beyond_ocr_accuracy.generation.qwen_vl import QwenVlGenerator
from beyond_ocr_accuracy.utils import ensure_parent

FINAL_SOURCE_ORDER = (
    BM25_SOURCE_SYSTEM,
    COLQWEN_SOURCE_SYSTEM,
    RRF_SOURCE_SYSTEM,
    ORACLE_SOURCE_SYSTEM,
)


def run_generation(
    config_path: str | Path,
    *,
    mode: str = "feasibility",
    pilot_queries: int = 25,
    practical_concurrency: int = 1,
) -> dict[str, Any]:
    """Run a restart-safe answer generation Qwen feasibility, main, or diagnostic job set."""

    if mode not in {"feasibility", "main", "diagnostic"}:
        raise ValueError("mode must be feasibility, main, or diagnostic")
    if pilot_queries < 1:
        raise ValueError("pilot_queries must be at least 1")
    if practical_concurrency < 1:
        raise ValueError("practical_concurrency must be at least 1")

    config_file = Path(config_path).resolve()
    project_root = _infer_project_root(config_file)
    config = load_config(config_file)
    generation = config["generation"]
    protocol_lock_path = _project_path(
        project_root,
        generation.get(
            "protocol_lock_path",
            "provenance/generation_protocol.json",
        ),
    )
    protocol_lock = json.loads(protocol_lock_path.read_text(encoding="utf-8"))
    _validate_generation_protocol(protocol_lock, generation)

    if mode in {"feasibility", "main"}:
        manifest_path = _project_path(project_root, generation["main_manifest_path"])
        answer_path = _project_path(project_root, generation["main_answers_path"])
        metric_path = (
            project_root
            / "outputs/tables/"
            / ("answer_feasibility_25x4.csv" if mode == "feasibility" else "answer_main.csv")
        )
    else:
        manifest_path = _project_path(project_root, generation["diagnostic_manifest_path"])
        answer_path = _project_path(project_root, generation["diagnostic_answers_path"])
        metric_path = project_root / "outputs/tables/answer_diagnostic.csv"

    manifest_rows = _read_manifest(manifest_path)
    selected_manifest_rows = select_manifest_rows(
        manifest_rows,
        mode=mode,
        pilot_queries=pilot_queries,
    )
    selected_query_ids = {str(row["query_id"]) for row in selected_manifest_rows}
    manifest_hash = _sha256_file(manifest_path)
    _validate_adopted_manifest(
        protocol_lock,
        manifest_path=manifest_path,
        manifest_sha256=manifest_hash,
        mode=mode,
    )

    query_path = _project_path(project_root, config["document_split"]["final_test_queries_path"])
    corpus_path = _project_path(project_root, config["document_split"]["corpus_jsonl_path"])
    query_records = _read_jsonl_selected(
        query_path,
        selected_query_ids,
        id_field="example_id",
    )
    corpus_records = _read_jsonl(corpus_path)
    bm25_predictions = _read_predictions_selected(
        _project_path(project_root, config["bm25_retrieval"]["predictions_path"]),
        selected_query_ids,
        "BM25",
    )
    visual_predictions = _read_predictions_selected(
        _project_path(project_root, config["visual_retrieval"]["predictions_path"]),
        selected_query_ids,
        "ColQwen",
    )
    rrf_predictions = _read_predictions_selected(
        _project_path(project_root, config["hybrid_retrieval"]["rrf_predictions_path"]),
        selected_query_ids,
        "RRF",
    )

    jobs = create_generation_jobs(
        selected_manifest_rows,
        [*corpus_records, *query_records],
        bm25_predictions,
        visual_predictions,
        rrf_predictions,
        project_root=project_root,
        run_id=str(generation["run_id"]),
        prompt_hash=str(generation["prompt_hash"]),
        text_source_system=BM25_SOURCE_SYSTEM,
        hybrid_source_system=RRF_SOURCE_SYSTEM,
    )
    config_hash = _sha256_file(config_file)
    for job in jobs:
        job["manifest_sha256"] = manifest_hash
        job["config_sha256"] = config_hash
        job["evaluation_mode"] = "main" if mode == "feasibility" else mode

    if len(jobs) != len(selected_manifest_rows) * len(FINAL_SOURCE_ORDER):
        raise RuntimeError(
            "Generation job expansion did not produce exactly four sources per query"
        )
    observed_sources = {str(job["source_system"]) for job in jobs}
    if observed_sources != set(FINAL_SOURCE_ORDER):
        raise RuntimeError(f"Generation source roster mismatch: {sorted(observed_sources)}")

    completed_rows = read_answer_rows(answer_path)
    _validate_existing_answers(
        completed_rows,
        run_id=str(generation["run_id"]),
        prompt_hash=str(generation["prompt_hash"]),
        manifest_sha256=manifest_hash,
        config_sha256=config_hash,
    )
    pending_jobs = pending_generation_jobs(jobs, completed_rows)

    print(f"answer generation mode: {mode}", flush=True)
    print(f"Run ID: {generation['run_id']}", flush=True)
    print(f"Config: {config_file}", flush=True)
    print(f"Manifest: {manifest_path}", flush=True)
    print(f"Manifest SHA256: {manifest_hash}", flush=True)
    print(f"Answer checkpoint: {answer_path}", flush=True)
    print(
        f"Selected queries: {len(selected_manifest_rows)}; "
        f"selected jobs: {len(jobs)}; pending jobs: {len(pending_jobs)}",
        flush=True,
    )

    device_summary: dict[str, int] | None = None
    precision_summary: dict[str, Any] | None = None
    if pending_jobs:
        generator = QwenVlGenerator(
            model_name=str(generation["model_name"]),
            model_commit=str(generation["model_commit"]),
            require_cuda=bool(generation.get("require_cuda", True)),
            allow_cpu_offload=bool(generation.get("allow_cpu_offload", False)),
            seed=int(generation.get("seed", 42)),
            load_in_4bit=bool(generation.get("load_in_4bit", False)),
            bnb_4bit_quant_type=str(generation.get("bnb_4bit_quant_type", "nf4")),
            bnb_4bit_compute_dtype=str(generation.get("bnb_4bit_compute_dtype", "bfloat16")),
            bnb_4bit_use_double_quant=bool(generation.get("bnb_4bit_use_double_quant", True)),
        )
        device_summary = dict(generator.device_summary)
        precision_summary = dict(generator.precision_summary)
        print(f"Qwen device summary: {device_summary}", flush=True)
        print(f"Qwen precision summary: {precision_summary}", flush=True)

        def report_progress(
            row: dict[str, Any],
            completed_count: int,
            total_count: int,
        ) -> None:
            print(
                f"{completed_count}/{total_count} saved: "
                f"{row['source_system']} | {row['query_id']} | "
                f"gold={row['retrieved_is_gold']} | "
                f"ANLS={float(row['anls']):.3f} | "
                f"{float(row['generation_seconds']):.1f}s",
                flush=True,
            )

        selected_answer_rows = run_qwen_answer_generation(
            jobs,
            generator,
            answer_path,
            max_new_tokens=int(generation.get("max_new_tokens", 48)),
            progress_callback=report_progress,
        )
    else:
        selected_answer_rows = [
            row for row in completed_rows if _answer_key(row) in {_answer_key(job) for job in jobs}
        ]
        print("All selected jobs were already checkpointed; model load skipped.", flush=True)

    if len(selected_answer_rows) != len(jobs):
        raise RuntimeError(
            f"Selected generation incomplete: {len(selected_answer_rows)}/{len(jobs)}"
        )
    metric_rows = write_answer_metrics_csv(selected_answer_rows, metric_path)

    summary = build_run_summary(
        selected_answer_rows,
        mode=mode,
        selected_queries=len(selected_manifest_rows),
        total_main_queries=len(manifest_rows) if mode in {"feasibility", "main"} else 0,
        practical_concurrency=practical_concurrency,
        run_id=str(generation["run_id"]),
        prompt_hash=str(generation["prompt_hash"]),
        config_sha256=config_hash,
        manifest_sha256=manifest_hash,
        answer_path=answer_path,
        metric_path=metric_path,
        project_root=project_root,
        device_summary=device_summary,
        precision_summary=precision_summary,
        metric_rows=metric_rows,
    )
    summary_path = _summary_path(project_root, mode)
    ensure_parent(summary_path).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="",
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return summary


def select_manifest_rows(
    rows: Sequence[dict[str, Any]],
    *,
    mode: str,
    pilot_queries: int = 25,
) -> list[dict[str, Any]]:
    if mode == "feasibility":
        if pilot_queries > len(rows):
            raise ValueError(f"pilot_queries={pilot_queries} exceeds manifest rows={len(rows)}")
        return sorted(rows, key=_sample_rank)[:pilot_queries]
    if mode in {"main", "diagnostic"}:
        return sorted(rows, key=_sample_rank)
    raise ValueError("mode must be feasibility, main, or diagnostic")


def build_run_summary(
    answer_rows: Sequence[dict[str, Any]],
    *,
    mode: str,
    selected_queries: int,
    total_main_queries: int,
    practical_concurrency: int,
    run_id: str,
    prompt_hash: str,
    config_sha256: str,
    manifest_sha256: str,
    answer_path: Path,
    metric_path: Path,
    project_root: Path,
    device_summary: dict[str, int] | None,
    precision_summary: dict[str, Any] | None,
    metric_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    timings: dict[str, list[float]] = defaultdict(list)
    for row in answer_rows:
        timings[str(row["source_system"])].append(float(row["generation_seconds"]))
    if set(timings) != set(FINAL_SOURCE_ORDER):
        raise ValueError(f"Timing rows do not cover the frozen source roster: {timings}")

    source_timing: dict[str, dict[str, float | int]] = {}
    for source in FINAL_SOURCE_ORDER:
        values = timings[source]
        source_timing[source] = {
            "jobs": len(values),
            "median_seconds_per_job": statistics.median(values),
            "mean_seconds_per_job": statistics.fmean(values),
            "minimum_seconds": min(values),
            "maximum_seconds": max(values),
        }

    summary: dict[str, Any] = {
        "mode": mode,
        "run_id": run_id,
        "prompt_hash": prompt_hash,
        "config_sha256": config_sha256,
        "manifest_sha256": manifest_sha256,
        "selected_queries": selected_queries,
        "completed_jobs": len(answer_rows),
        "practical_concurrency": practical_concurrency,
        "source_timing": source_timing,
        "device_summary": device_summary or {},
        "precision_summary": precision_summary or {},
        "answer_checkpoint": _relative_display(answer_path, project_root),
        "answer_checkpoint_sha256": _sha256_file(answer_path),
        "metric_table": _relative_display(metric_path, project_root),
        "metric_rows": list(metric_rows),
    }
    if mode == "feasibility":
        remaining_queries = total_main_queries - selected_queries
        full_seconds = (
            sum(
                float(source_timing[source]["median_seconds_per_job"]) * total_main_queries
                for source in FINAL_SOURCE_ORDER
            )
            / practical_concurrency
        )
        remaining_seconds = (
            sum(
                float(source_timing[source]["median_seconds_per_job"]) * remaining_queries
                for source in FINAL_SOURCE_ORDER
            )
            / practical_concurrency
        )
        summary["main_projection"] = {
            "total_queries": total_main_queries,
            "total_jobs": total_main_queries * len(FINAL_SOURCE_ORDER),
            "pilot_queries_completed": selected_queries,
            "pilot_jobs_completed": len(answer_rows),
            "remaining_queries_per_source": remaining_queries,
            "remaining_jobs": remaining_queries * len(FINAL_SOURCE_ORDER),
            "estimated_full_wall_seconds": full_seconds,
            "estimated_remaining_wall_seconds": remaining_seconds,
            "estimated_remaining_wall_hours": remaining_seconds / 3600.0,
            "formula": (
                "sum(source median seconds/job * remaining source jobs) / practical concurrency"
            ),
        }
    return summary


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Manifest is empty: {path}")
    query_ids = [str(row["query_id"]) for row in rows]
    if len(query_ids) != len(set(query_ids)):
        raise ValueError(f"Manifest contains duplicate query IDs: {path}")
    return rows


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"JSONL is empty: {path}")
    return rows


def _read_jsonl_selected(
    path: Path,
    selected_ids: set[str],
    *,
    id_field: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    found: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            row_id = str(row.get(id_field) or "")
            if row_id in selected_ids:
                if row_id in found:
                    raise ValueError(f"Duplicate selected ID in {path}: {row_id}")
                found.add(row_id)
                rows.append(row)
    missing = sorted(selected_ids - found)
    if missing:
        raise ValueError(f"Missing selected records in {path}: {missing[:5]}")
    return rows


def _read_predictions_selected(
    path: Path,
    selected_ids: set[str],
    label: str,
) -> list[dict[str, Any]]:
    rows = _read_jsonl_selected(path, selected_ids, id_field="query_id")
    missing_hits = [str(row["query_id"]) for row in rows if not (row.get("hits") or [])]
    if missing_hits:
        raise ValueError(f"{label} selected predictions lack hits: {missing_hits[:5]}")
    return rows


def _validate_existing_answers(
    rows: Sequence[dict[str, Any]],
    *,
    run_id: str,
    prompt_hash: str,
    manifest_sha256: str,
    config_sha256: str,
) -> None:
    mismatches: list[str] = []
    for index, row in enumerate(rows, start=1):
        expected = {
            "run_id": run_id,
            "prompt_hash": prompt_hash,
            "manifest_sha256": manifest_sha256,
            "config_sha256": config_sha256,
        }
        for field, expected_value in expected.items():
            if str(row.get(field) or "") != expected_value:
                mismatches.append(
                    f"row={index}, field={field}, "
                    f"observed={row.get(field)!r}, expected={expected_value!r}"
                )
                break
    if mismatches:
        raise ValueError(
            "Answer checkpoint contains rows from another protocol: " + "; ".join(mismatches[:5])
        )


def _validate_generation_protocol(
    protocol_lock: dict[str, Any],
    generation: dict[str, Any],
) -> None:
    answer_generation = protocol_lock["answer_generation"]
    expected_sources = list(FINAL_SOURCE_ORDER)
    checks = {
        "run_id": (answer_generation["run_id"], generation["run_id"]),
        "prompt_hash": (
            answer_generation["prompt_hash"],
            generation["prompt_hash"],
        ),
        "model_name": (
            answer_generation["model_name"],
            generation["model_name"],
        ),
        "model_commit": (
            answer_generation["model_commit"],
            generation["model_commit"],
        ),
        "max_new_tokens": (
            answer_generation["max_new_tokens"],
            generation["max_new_tokens"],
        ),
        "sources": (answer_generation["sources"], expected_sources),
    }
    if bool(generation.get("load_in_4bit", False)):
        quantization_fields = (
            "load_in_4bit",
            "bitsandbytes_version",
            "bnb_4bit_quant_type",
            "bnb_4bit_compute_dtype",
            "bnb_4bit_use_double_quant",
        )
        for field in quantization_fields:
            checks[field] = (answer_generation.get(field), generation.get(field))
        installed_version = importlib.metadata.version("bitsandbytes")
        configured_version = str(generation["bitsandbytes_version"])
        if installed_version != configured_version:
            raise ValueError(
                "bitsandbytes runtime differs from the locked protocol: "
                f"installed={installed_version}, configured={configured_version}"
            )
    mismatches = [
        f"{field}: lock={locked!r}, configured={configured!r}"
        for field, (locked, configured) in checks.items()
        if locked != configured
    ]
    if mismatches:
        raise ValueError("Frozen generation protocol mismatch: " + "; ".join(mismatches))


def _validate_adopted_manifest(
    protocol_lock: dict[str, Any],
    *,
    manifest_path: Path,
    manifest_sha256: str,
    mode: str,
) -> None:
    adopted = protocol_lock.get("adopted_sampling")
    if not adopted:
        return
    key = "main_manifest" if mode in {"feasibility", "main"} else "diagnostic_manifest"
    record = adopted[key]
    expected_hash = str(record["sha256"])
    if manifest_sha256 != expected_hash:
        raise ValueError(
            f"Locked protocol {key} hash mismatch: "
            f"expected={expected_hash}, observed={manifest_sha256}"
        )
    expected_name = Path(str(record["path"])).name
    if manifest_path.name != expected_name:
        raise ValueError(
            f"Locked protocol {key} path mismatch: "
            f"expected name={expected_name}, observed={manifest_path.name}"
        )


def _answer_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(row["query_id"]),
        str(row["source_system"]),
        str(row.get("run_id") or ""),
        str(row.get("prompt_hash") or ""),
    )


def _sample_rank(row: dict[str, Any]) -> tuple[int, str]:
    try:
        rank = int(row.get("sample_rank") or 0)
    except (TypeError, ValueError):
        rank = 0
    return rank, str(row["query_id"])


def _summary_path(project_root: Path, mode: str) -> Path:
    filename = {
        "feasibility": "qwen_feasibility_timing.json",
        "main": "qwen_main_run_summary.json",
        "diagnostic": "qwen_diagnostic_run_summary.json",
    }[mode]
    return project_root / "outputs/provenance" / filename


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
    parser = argparse.ArgumentParser(description="Run restart-safe Qwen answer generation.")
    parser.add_argument("--config", required=True, help="Locked study YAML config.")
    parser.add_argument(
        "--mode",
        choices=("feasibility", "main", "diagnostic"),
        default="feasibility",
    )
    parser.add_argument("--pilot-queries", type=int, default=25)
    parser.add_argument("--practical-concurrency", type=int, default=1)
    args = parser.parse_args()
    run_generation(
        args.config,
        mode=args.mode,
        pilot_queries=args.pilot_queries,
        practical_concurrency=args.practical_concurrency,
    )


if __name__ == "__main__":
    main()
