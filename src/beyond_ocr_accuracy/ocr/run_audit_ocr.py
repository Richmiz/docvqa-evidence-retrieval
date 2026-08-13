from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

from beyond_ocr_accuracy.config import load_config
from beyond_ocr_accuracy.ocr.run_ocr import run_ocr
from beyond_ocr_accuracy.utils import read_jsonl, write_jsonl


def run_independent_audit_ocr(
    config: dict[str, Any],
    *,
    project_root: str | Path = ".",
) -> dict[str, Any]:
    audit = config["ocr_audit"]
    root = Path(project_root).resolve()
    manifest_path = _resolve(root, audit["manifest_jsonl_path"])
    annotation_path = _resolve(root, audit["annotation_csv_path"])
    output_path = _resolve(
        root,
        audit.get(
            "independent_ocr_output_jsonl_path",
            "data/processed/docvqa/docvqa_ocr_audit_independent.jsonl",
        ),
    )
    summary_path = _resolve(
        root,
        audit.get(
            "independent_ocr_summary_path",
            "outputs/provenance/docvqa_ocr_audit_independent_summary.json",
        ),
    )
    engine_label = str(audit.get("independent_ocr_engine", "Tesseract"))
    backend = str(audit.get("independent_ocr_backend", "tesseract"))
    gpu = audit.get("independent_ocr_gpu", "cpu")
    checkpoint_interval = int(audit.get("independent_ocr_checkpoint_interval", 10))

    if not _has_complete_ocr_attempt_set(manifest_path, output_path):
        run_ocr(
            str(manifest_path),
            str(output_path),
            prefer_existing=True,
            engine=backend,
            gpu=gpu,
            checkpoint_interval=checkpoint_interval,
        )
    summary = merge_independent_ocr_results(
        manifest_path=manifest_path,
        annotation_path=annotation_path,
        ocr_output_path=output_path,
        engine_label=engine_label,
    )
    _refresh_instructions_engine(
        _resolve(root, audit["instructions_path"]),
        engine_label,
    )
    summary.update(
        {
            "backend": backend,
            "gpu": str(gpu),
            "checkpoint_interval": checkpoint_interval,
            "output_jsonl": str(output_path),
            "summary_path": str(summary_path),
        }
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def merge_independent_ocr_results(
    *,
    manifest_path: str | Path,
    annotation_path: str | Path,
    ocr_output_path: str | Path,
    engine_label: str,
) -> dict[str, Any]:
    manifest_path = Path(manifest_path)
    annotation_path = Path(annotation_path)
    ocr_output_path = Path(ocr_output_path)
    manifest = read_jsonl(manifest_path)
    ocr_records = read_jsonl(ocr_output_path)
    if len(ocr_records) != len(manifest):
        raise ValueError(
            "Independent OCR output count does not match the locked audit manifest: "
            f"{len(ocr_records)} != {len(manifest)}"
        )

    ocr_by_audit_id: dict[str, str] = {}
    for record in ocr_records:
        audit_id = str(record.get("audit_id") or "")
        if not audit_id:
            raise ValueError("Independent OCR output contains a blank audit_id")
        if audit_id in ocr_by_audit_id:
            raise ValueError(f"Independent OCR output duplicates {audit_id}")
        if "ocr_text" not in record:
            raise ValueError(
                f"Independent OCR output has not attempted {audit_id}: ocr_text field is absent"
            )
        ocr_by_audit_id[audit_id] = str(record.get("ocr_text") or "")

    manifest_ids = {str(record.get("audit_id") or "") for record in manifest}
    output_ids = set(ocr_by_audit_id)
    if manifest_ids != output_ids:
        missing = sorted(manifest_ids - output_ids)
        unexpected = sorted(output_ids - manifest_ids)
        raise ValueError(
            "Independent OCR audit IDs do not match the locked manifest. "
            f"missing={missing[:5]}, unexpected={unexpected[:5]}"
        )

    for record in manifest:
        audit_id = str(record["audit_id"])
        record["independent_ocr_engine"] = engine_label
        record["independent_ocr_text"] = ocr_by_audit_id[audit_id]
    write_jsonl(manifest_path, manifest)

    with annotation_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        annotation_rows = list(reader)
    if "independent_ocr_engine" not in fieldnames:
        fieldnames.append("independent_ocr_engine")
    if "independent_ocr_text" not in fieldnames:
        fieldnames.append("independent_ocr_text")

    annotation_ids = set()
    for row in annotation_rows:
        audit_id = str(row.get("audit_id") or "")
        annotation_ids.add(audit_id)
        if audit_id not in ocr_by_audit_id:
            raise ValueError(f"Annotation row {audit_id!r} is absent from OCR output")
        row["independent_ocr_engine"] = engine_label
        row["independent_ocr_text"] = ocr_by_audit_id[audit_id]
    if annotation_ids != manifest_ids:
        raise ValueError("Annotation audit IDs do not match the locked manifest")

    temporary_path = annotation_path.with_suffix(annotation_path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(annotation_rows)
    temporary_path.replace(annotation_path)

    nonblank = sum(bool(text.strip()) for text in ocr_by_audit_id.values())
    return {
        "status": "complete",
        "engine_label": engine_label,
        "audit_pages": len(manifest),
        "attempted_ocr_pages": len(ocr_by_audit_id),
        "nonblank_ocr_pages": nonblank,
        "blank_ocr_pages": len(manifest) - nonblank,
        "manifest_jsonl": str(manifest_path),
        "annotation_csv": str(annotation_path),
        "human_annotation_fields_preserved": True,
    }


def _has_complete_ocr_attempt_set(
    manifest_path: str | Path,
    output_path: str | Path,
) -> bool:
    output_path = Path(output_path)
    if not output_path.exists():
        return False
    manifest = read_jsonl(manifest_path)
    output = read_jsonl(output_path)
    if len(manifest) != len(output):
        return False
    manifest_ids = {str(record.get("audit_id") or "") for record in manifest}
    output_ids = {str(record.get("audit_id") or "") for record in output}
    return (
        manifest_ids == output_ids
        and len(output_ids) == len(output)
        and all("ocr_text" in record for record in output)
    )


def _refresh_instructions_engine(path: Path, engine_label: str) -> None:
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(
        r"(The planned independent engine is\s*\n`)[^`]+(`\.)",
        flags=re.MULTILINE,
    )
    updated, replacements = pattern.subn(
        lambda match: f"{match.group(1)}{engine_label}{match.group(2)}",
        text,
        count=1,
    )
    if replacements != 1:
        raise ValueError(f"Could not update the independent OCR label in {path}")
    path.write_text(updated, encoding="utf-8")


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(str(value).replace("\\", "/"))
    if path.is_absolute():
        return path
    return root / path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run resumable independent OCR on the locked audit and merge its output."
    )
    parser.add_argument(
        "--config",
        default="configs/docvqa_development.yaml",
    )
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    summary = run_independent_audit_ocr(
        load_config(config_path),
        project_root=config_path.parent.parent,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
