from __future__ import annotations

import csv

from beyond_ocr_accuracy.ocr.run_audit_ocr import merge_independent_ocr_results
from beyond_ocr_accuracy.utils import read_jsonl, write_jsonl


def test_merge_independent_ocr_preserves_human_fields(tmp_path) -> None:
    manifest_path = tmp_path / "audit.jsonl"
    output_path = tmp_path / "ocr.jsonl"
    annotation_path = tmp_path / "annotations.csv"
    manifest = [
        {
            "audit_id": "ocr-audit-0001",
            "page_id": "page-1",
            "independent_ocr_engine": "planned",
            "independent_ocr_text": "",
        },
        {
            "audit_id": "ocr-audit-0002",
            "page_id": "page-2",
            "independent_ocr_engine": "planned",
            "independent_ocr_text": "",
        },
    ]
    write_jsonl(manifest_path, manifest)
    write_jsonl(
        output_path,
        [
            {**manifest[0], "ocr_text": "first OCR"},
            {**manifest[1], "ocr_text": ""},
        ],
    )
    fieldnames = [
        "audit_id",
        "page_id",
        "reference_transcription",
        "annotation_notes",
        "independent_ocr_engine",
        "independent_ocr_text",
    ]
    with annotation_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(
            [
                {
                    "audit_id": "ocr-audit-0001",
                    "page_id": "page-1",
                    "reference_transcription": "human one",
                    "annotation_notes": "keep me",
                    "independent_ocr_engine": "planned",
                    "independent_ocr_text": "",
                },
                {
                    "audit_id": "ocr-audit-0002",
                    "page_id": "page-2",
                    "reference_transcription": "human two",
                    "annotation_notes": "",
                    "independent_ocr_engine": "planned",
                    "independent_ocr_text": "",
                },
            ]
        )

    summary = merge_independent_ocr_results(
        manifest_path=manifest_path,
        annotation_path=annotation_path,
        ocr_output_path=output_path,
        engine_label="Tesseract 5.3.4",
    )

    assert summary["status"] == "complete"
    assert summary["attempted_ocr_pages"] == 2
    assert summary["nonblank_ocr_pages"] == 1
    assert summary["blank_ocr_pages"] == 1
    assert read_jsonl(manifest_path)[0]["independent_ocr_text"] == "first OCR"
    with annotation_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["reference_transcription"] == "human one"
    assert rows[0]["annotation_notes"] == "keep me"
    assert rows[1]["independent_ocr_text"] == ""
