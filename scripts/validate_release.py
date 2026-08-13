from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".cff", ".csv", ".json", ".md", ".py", ".toml", ".yaml", ".yml"}
DISALLOWED_SUFFIXES = {
    ".bin",
    ".docx",
    ".faiss",
    ".ipynb",
    ".jpeg",
    ".jpg",
    ".jsonl",
    ".log",
    ".onnx",
    ".pdf",
    ".png",
    ".pt",
    ".pth",
    ".safetensors",
}
EXPECTED_TOP_LEVEL = {
    ".gitignore",
    "CITATION.cff",
    "README.md",
    "configs",
    "provenance",
    "pyproject.toml",
    "results",
    "scripts",
    "src",
    "tests",
}
EXPECTED_ROWS = {
    "results/docvqa_retrieval_metrics.csv": 5,
    "results/docvqa_development_fusion_search.csv": 16,
    "results/docvqa_retrieval_paired_intervals.csv": 16,
    "results/docvqa_fusion_overlap.csv": 8,
    "results/answer_metrics.csv": 4,
    "results/answer_paired_intervals.csv": 24,
    "results/answer_error_decomposition.csv": 34,
    "results/answer_diagnostic_metrics.csv": 16,
    "results/answer_sample_balance.csv": 19,
    "results/answer_audit_distribution.csv": 30,
    "results/mpdocvqa_retrieval_metrics.csv": 4,
    "results/mpdocvqa_retrieval_paired_intervals.csv": 16,
    "results/mpdocvqa_fusion_overlap.csv": 8,
    "provenance/docvqa_split_membership.csv": 5000,
    "provenance/generation_sample_membership.csv": 1160,
    "provenance/answer_audit_sample.csv": 200,
    "provenance/ocr_audit_sample.csv": 300,
}
PRIVATE_COLUMNS = {
    "adjudication_notes",
    "annotator_1",
    "annotator_1_id",
    "annotator_1_notes",
    "annotator_2",
    "annotator_2_id",
    "annotator_2_notes",
    "answers",
    "evidence_image_path",
    "generated_answer",
    "gold_answers",
    "image_path",
    "independent_ocr_text",
    "provided_ocr_text",
    "question",
    "reference_transcription",
}
MODEL_COMMITS = {
    "BAAI/bge-m3": "5617a9f61b028005a4858fdac845db406aefb181",
    "sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    "vidore/colqwen2-v1.0-hf": "0d3e414967fde994dd99a0ccc29bcb34b5355712",
    "Qwen/Qwen2.5-VL-3B-Instruct": "66285546d2b821cf421d4f5eb2576359d3770cd3",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fail(errors: list[str], message: str) -> None:
    errors.append(message)


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def validate_checksums(errors: list[str]) -> None:
    checksum_path = ROOT / "checksums.sha256"
    if not checksum_path.exists():
        return
    recorded: dict[str, str] = {}
    for line_number, line in enumerate(checksum_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2:
            fail(errors, f"Malformed checksum line {line_number}")
            continue
        digest, relative = parts
        recorded[relative] = digest
    expected_paths = sorted(
        path.relative_to(ROOT).as_posix()
        for path in ROOT.rglob("*")
        if path.is_file() and ".git" not in path.parts and path.name != "checksums.sha256"
    )
    if sorted(recorded) != expected_paths:
        fail(errors, "Checksum inventory does not match released files")
        return
    for relative, expected in recorded.items():
        observed = sha256(ROOT / relative)
        if observed != expected:
            fail(errors, f"Checksum mismatch: {relative}")


def main() -> int:
    errors: list[str] = []
    observed_top = {path.name for path in ROOT.iterdir() if path.name != ".git"}
    allowed_top = EXPECTED_TOP_LEVEL | {"checksums.sha256"}
    if observed_top != allowed_top and observed_top != EXPECTED_TOP_LEVEL:
        fail(errors, f"Unexpected top-level inventory: {sorted(observed_top ^ allowed_top)}")

    files = [path for path in ROOT.rglob("*") if path.is_file() and ".git" not in path.parts]
    name_terms = ["paper" + "_1", "rejec" + "tion", "rejec" + "ted", "revi" + "sion"]
    content_patterns = [
        re.compile(r"paper[ _-]?1", re.IGNORECASE),
        re.compile("rejec" + "tion", re.IGNORECASE),
        re.compile("rejec" + "ted", re.IGNORECASE),
        re.compile("revision" + "_v1", re.IGNORECASE),
        re.compile("docvqa" + "_revision", re.IGNORECASE),
        re.compile(r"phase[0-9]", re.IGNORECASE),
    ]
    local_markers = ["C:" + "\\Users", "E:" + "\\Richmond", "/" + "mnt/", "/" + "home/kofi"]
    for path in files:
        relative = path.relative_to(ROOT).as_posix()
        lower_name = relative.casefold()
        if any(term in lower_name for term in name_terms):
            fail(errors, f"Editorial or internal term in path: {relative}")
        if path.suffix.casefold() in DISALLOWED_SUFFIXES:
            fail(errors, f"Disallowed binary or case-level artifact: {relative}")
        if path.stat().st_size > 2 * 1024 * 1024:
            fail(errors, f"File exceeds 2 MiB release limit: {relative}")
        if path.suffix.casefold() in TEXT_SUFFIXES:
            text = path.read_text(encoding="utf-8")
            if any(pattern.search(text) for pattern in content_patterns):
                fail(errors, f"Editorial or internal term in content: {relative}")
            if any(marker in text for marker in local_markers):
                fail(errors, f"Machine-specific path in content: {relative}")

    for relative, expected_rows in EXPECTED_ROWS.items():
        path = ROOT / relative
        if not path.exists():
            fail(errors, f"Missing required table: {relative}")
            continue
        header, rows = read_csv(path)
        if len(rows) != expected_rows:
            fail(errors, f"Unexpected row count for {relative}: {len(rows)} != {expected_rows}")
        leaked = sorted(set(header) & PRIVATE_COLUMNS)
        if leaked:
            fail(errors, f"Private columns in {relative}: {leaked}")

    study_path = ROOT / "provenance/study_scope.json"
    protocol_path = ROOT / "provenance/generation_protocol.json"
    if study_path.exists():
        study = json.loads(study_path.read_text(encoding="utf-8"))
        if study.get("model_snapshots") != MODEL_COMMITS:
            fail(errors, "Model snapshot record differs from the locked identifiers")
    if protocol_path.exists():
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        config_digest = sha256(ROOT / "configs/docvqa_test.yaml")
        if protocol.get("resolved_final_config_sha256") != config_digest:
            fail(errors, "Generation protocol does not match configs/docvqa_test.yaml")
        answer = protocol.get("answer_generation", {})
        if answer.get("model_commit") != MODEL_COMMITS["Qwen/Qwen2.5-VL-3B-Instruct"]:
            fail(errors, "Generation model commit differs from the locked identifier")

    metric_path = ROOT / "results/docvqa_retrieval_metrics.csv"
    if metric_path.exists():
        _, rows = read_csv(metric_path)
        observed = {row["system_key"]: float(row["recall@1"]) for row in rows}
        expected = {
            "BM25": 0.33500125093820365,
            "BGE-M3": 0.2737052789592194,
            "MiniLM": 0.174881160870653,
            "ColQwen": 0.5591693770327746,
            "RRF": 0.5346509882411808,
        }
        for system, value in expected.items():
            if abs(observed.get(system, float("nan")) - value) > 1e-12:
                fail(errors, f"Unexpected DocVQA Recall@1 for {system}")

    validate_checksums(errors)
    if errors:
        print("Release validation failed:")
        for error in errors:
            print(f"- {error}")
        return 1
    print(f"Release validation passed: {len(files)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
