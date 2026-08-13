from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import shutil
import time
import urllib.parse
import urllib.request
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from PIL import Image

from beyond_ocr_accuracy.config import load_config
from beyond_ocr_accuracy.ocr.run_ocr import run_ocr
from beyond_ocr_accuracy.retrieval.bm25 import run_bm25_config
from beyond_ocr_accuracy.retrieval.dense_text import run_dense_text_config
from beyond_ocr_accuracy.retrieval.locked_fusion import run_locked_fusion
from beyond_ocr_accuracy.retrieval.visual_retriever import run_visual_retrieval_config
from beyond_ocr_accuracy.schema import DocumentExample
from beyond_ocr_accuracy.utils import read_jsonl, write_jsonl

IMAGE_COLUMNS = tuple(f"image_{index}" for index in range(1, 21))
PREPARATION_VERSION = "mpdocvqa-validation-document-scope-v1"


def parse_serialized_list(value: Any, *, field_name: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a list or serialized list")
    stripped = value.strip()
    if not stripped:
        return []
    parsed: Any
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        try:
            parsed = ast.literal_eval(stripped)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"Could not parse {field_name}: {stripped[:80]}") from exc
    if not isinstance(parsed, (list, tuple)):
        raise ValueError(f"{field_name} did not decode to a list")
    return [str(item) for item in parsed]


def prepare_mpdocvqa_records(
    records: Iterable[dict[str, Any]],
    *,
    project_root: str | Path,
    image_dir: str | Path,
    query_output_path: str | Path,
    corpus_output_path: str | Path,
    summary_output_path: str | Path,
    dataset_id: str,
    dataset_commit: str,
    split: str,
    expected_rows: int | None = None,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    images_root = _resolve_from_root(root, image_dir)
    images_root.mkdir(parents=True, exist_ok=True)
    query_path = _resolve_from_root(root, query_output_path)
    corpus_path = _resolve_from_root(root, corpus_output_path)
    summary_path = _resolve_from_root(root, summary_output_path)

    corpus_by_page: dict[str, DocumentExample] = {}
    queries: list[DocumentExample] = []
    question_ids: set[str] = set()
    documents: set[str] = set()
    reused_images = 0
    written_images = 0
    candidate_counts: list[int] = []

    for row_index, record in enumerate(records):
        question_id = str(record.get("questionId", "")).strip()
        question = str(record.get("question", "")).strip()
        document_id = str(record.get("doc_id", "")).strip()
        page_ids = parse_serialized_list(record.get("page_ids"), field_name="page_ids")
        answers = parse_serialized_list(record.get("answers"), field_name="answers")
        answer_page_index = _parse_answer_page_index(record.get("answer_page_idx"))
        if not question_id or not question or not document_id:
            raise ValueError(f"MP-DocVQA row {row_index} is missing a required identifier")
        if question_id in question_ids:
            raise ValueError(f"Duplicate MP-DocVQA questionId: {question_id}")
        if not page_ids or len(page_ids) > len(IMAGE_COLUMNS):
            raise ValueError(f"Invalid candidate page count for question {question_id}")
        if answer_page_index < 0 or answer_page_index >= len(page_ids):
            raise ValueError(f"Invalid answer_page_idx for question {question_id}")

        question_ids.add(question_id)
        documents.add(document_id)
        candidate_counts.append(len(page_ids))
        page_paths: dict[str, Path] = {}
        for page_position, page_id in enumerate(page_ids, start=1):
            image_value = record.get(f"image_{page_position}")
            if image_value is None:
                raise ValueError(
                    f"Missing image_{page_position} for question {question_id}, page {page_id}"
                )
            existing = corpus_by_page.get(page_id)
            if existing is not None:
                if existing.document_id != document_id:
                    raise ValueError(f"Page {page_id} is assigned to multiple documents")
                page_paths[page_id] = _resolve_from_root(root, str(existing.image_path))
                reused_images += 1
                continue

            image_bytes, extension = _encoded_image_bytes(image_value)
            image_path = images_root / f"{_safe_filename(page_id)}{extension}"
            if image_path.exists():
                if image_path.stat().st_size != len(image_bytes):
                    raise ValueError(f"Existing image differs from dataset bytes: {image_path}")
                reused_images += 1
            else:
                image_path.write_bytes(image_bytes)
                written_images += 1
            relative_image = _portable_path(image_path, root)
            corpus_by_page[page_id] = DocumentExample(
                example_id=f"mpdocvqa-page-{page_id}",
                question="",
                answers=[],
                document_id=document_id,
                page_id=page_id,
                image_path=relative_image,
                ocr_text=None,
                source_dataset=dataset_id,
                metadata={
                    "dataset_commit": dataset_commit,
                    "data_split": split,
                    "native_document_scope": True,
                },
            )
            page_paths[page_id] = image_path

        gold_page_id = page_ids[answer_page_index]
        queries.append(
            DocumentExample(
                example_id=f"mpdocvqa-{split}-{question_id}",
                question=question,
                answers=answers,
                document_id=document_id,
                page_id=gold_page_id,
                image_path=_portable_path(page_paths[gold_page_id], root),
                ocr_text=None,
                source_dataset=dataset_id,
                metadata={
                    "question_id": question_id,
                    "answer_page_idx": answer_page_index,
                    "candidate_page_ids": page_ids,
                    "candidate_count": len(page_ids),
                    "candidate_scope": "within_document",
                    "dataset_commit": dataset_commit,
                    "data_split": split,
                },
            )
        )

    if expected_rows is not None and len(queries) != expected_rows:
        raise ValueError(
            f"Prepared {len(queries)} rows, expected {expected_rows}; refusing partial freeze"
        )
    corpus = sorted(corpus_by_page.values(), key=lambda item: item.retrieval_id)
    write_jsonl(query_path, (query.to_dict() for query in queries))
    write_jsonl(corpus_path, (document.to_dict() for document in corpus))
    summary = {
        "preparation_version": PREPARATION_VERSION,
        "dataset_id": dataset_id,
        "dataset_commit": dataset_commit,
        "split": split,
        "candidate_scope": "within_document",
        "development_selection_reused_without_retuning": True,
        "queries": len(queries),
        "documents": len(documents),
        "unique_pages": len(corpus),
        "candidate_pages": {
            "minimum": min(candidate_counts, default=0),
            "maximum": max(candidate_counts, default=0),
            "mean": sum(candidate_counts) / max(len(candidate_counts), 1),
        },
        "images_written": written_images,
        "duplicate_image_references_reused": reused_images,
        "outputs": {
            "queries": _artifact_record(query_path, len(queries)),
            "corpus": _artifact_record(corpus_path, len(corpus)),
        },
    }
    _write_json(summary_path, summary)
    return summary


def load_and_prepare_dataset(
    config_path: str | Path,
    *,
    limit: int | None = None,
) -> dict[str, Any]:
    config_path = Path(config_path).resolve()
    root = _project_root(config_path)
    config = load_config(config_path)
    external = config["external_validation"]
    if limit is not None and not bool(external.get("allow_smoke_limit", False)):
        raise ValueError("A smoke limit is disabled in this locked external config")

    from datasets import Image as DatasetImage
    from datasets import load_dataset

    dataset = load_dataset(
        str(external["dataset_id"]),
        split=str(external["split"]),
        revision=str(external["dataset_commit"]),
        cache_dir=str(_resolve_from_root(root, external["cache_dir"])),
    )
    for column in IMAGE_COLUMNS:
        if column in dataset.column_names:
            dataset = dataset.cast_column(column, DatasetImage(decode=False))
    if limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))
    expected = None if limit is not None else int(external["expected_rows"])
    return prepare_mpdocvqa_records(
        dataset,
        project_root=root,
        image_dir=external["image_dir"],
        query_output_path=external["query_manifest_path"],
        corpus_output_path=external["corpus_manifest_path"],
        summary_output_path=external["preparation_summary_path"],
        dataset_id=str(external["dataset_id"]),
        dataset_commit=str(external["dataset_commit"]),
        split=str(external["split"]),
        expected_rows=expected,
    )


def run_external_ocr(config_path: str | Path) -> dict[str, Any]:
    config_path = Path(config_path).resolve()
    root = _project_root(config_path)
    config = load_config(config_path)
    external = config["external_validation"]
    ocr = config["ocr"]
    input_path = _resolve_from_root(root, external["corpus_manifest_path"])
    output_path = _resolve_from_root(root, ocr["output_jsonl"])
    if not input_path.exists():
        raise FileNotFoundError(f"Prepare MP-DocVQA before OCR: {input_path}")
    started = time.perf_counter()
    run_ocr(
        str(input_path),
        str(output_path),
        prefer_existing=True,
        engine=str(ocr.get("engine", "tesseract")),
        gpu=ocr.get("gpu", "cpu"),
        checkpoint_interval=int(ocr.get("checkpoint_interval", 10)),
        easyocr_batch_size=int(ocr.get("batch_size", 1)),
        fallback_to_cpu_on_cuda_error=bool(ocr.get("fallback_to_cpu_on_cuda_error", False)),
    )
    records = read_jsonl(output_path)
    completed = sum(bool(str(record.get("ocr_text") or "").strip()) for record in records)
    summary = {
        "engine": str(ocr.get("engine", "tesseract")),
        "records": len(records),
        "nonblank_ocr": completed,
        "blank_ocr": len(records) - completed,
        "elapsed_seconds": time.perf_counter() - started,
        "output": _artifact_record(output_path, len(records)),
    }
    summary_path = _resolve_from_root(root, external["ocr_summary_path"])
    _write_json(summary_path, summary)
    return summary


def run_external_retrieval(config_path: str | Path, system: str) -> dict[str, Any]:
    config_path = Path(config_path).resolve()
    root = _project_root(config_path)
    config = load_config(config_path)
    normalized = system.strip().lower()
    if normalized == "bm25":
        return run_bm25_config(config)
    if normalized in {"bge", "bge-m3", "bge_m3"}:
        return run_dense_text_config(config)
    if normalized in {"visual", "colqwen"}:
        return run_visual_retrieval_config(config, project_root=root)
    if normalized in {"hybrid", "rrf"}:
        return run_locked_fusion(config)
    raise ValueError(f"Unknown external retrieval system: {system}")


def build_preflight(
    config_path: str | Path,
    *,
    offline: bool = False,
) -> dict[str, Any]:
    config_path = Path(config_path).resolve()
    root = _project_root(config_path)
    config = load_config(config_path)
    external = config["external_validation"]
    disk = shutil.disk_usage(root)
    minimum_free = float(external.get("minimum_free_gib", 30.0))
    local_paths = {
        "queries": _resolve_from_root(root, external["query_manifest_path"]),
        "corpus": _resolve_from_root(root, external["corpus_manifest_path"]),
        "ocr_corpus": _resolve_from_root(root, config["ocr"]["output_jsonl"]),
        "bm25_predictions": _resolve_from_root(root, config["bm25_retrieval"]["predictions_path"]),
        "bge_m3_predictions": _resolve_from_root(
            root, config["dense_text_retrieval"]["predictions_path"]
        ),
        "colqwen_predictions": _resolve_from_root(
            root, config["visual_retrieval"]["predictions_path"]
        ),
        "rrf_predictions": _resolve_from_root(
            root, config["hybrid_retrieval"]["rrf_predictions_path"]
        ),
    }
    local = {
        name: {
            "path": _portable_path(path, root),
            "exists": path.exists(),
            "rows": _jsonl_rows(path) if path.exists() else 0,
        }
        for name, path in local_paths.items()
    }
    remote: dict[str, Any] = {"checked": False}
    remote_error = ""
    if not offline:
        try:
            remote = _fetch_hf_dataset_info(
                str(external["resolved_dataset_id"]),
                timeout_seconds=int(external.get("metadata_timeout_seconds", 20)),
            )
        except Exception as exc:  # network state is recorded, not hidden
            remote_error = f"{type(exc).__name__}: {exc}"
            remote = {"checked": True, "reachable": False, "error": remote_error}

    runtime = _runtime_gate()
    blockers: list[str] = []
    warnings: list[str] = []
    free_gib = disk.free / (1024**3)
    if free_gib < minimum_free:
        blockers.append(f"free_space_below_gate:{free_gib:.2f}GiB<{minimum_free:.2f}GiB")
    if remote.get("checked") and not remote.get("reachable", True):
        blockers.append("huggingface_metadata_unreachable")
    expected_commit = str(external["dataset_commit"])
    remote_commit = str(remote.get("commit") or "")
    if remote_commit and remote_commit != expected_commit:
        blockers.append("dataset_commit_mismatch")
    if not str(remote.get("license") or "").strip():
        warnings.append("license_not_declared_in_huggingface_mirror")
    warnings.append("hf_mirror_has_no_ocr_field_tesseract_is_disclosed_external_ocr")
    if not runtime["tesseract_available"]:
        blockers.append("tesseract_unavailable_in_active_runtime")
    if not runtime["cuda_available"]:
        warnings.append("cuda_unavailable_colqwen_cannot_run_in_active_runtime")

    if blockers:
        status = "blocked"
    elif not local["queries"]["exists"] or not local["corpus"]["exists"]:
        status = "ready_to_prepare"
    elif not local["ocr_corpus"]["exists"]:
        status = "ready_for_ocr"
    elif not local["bm25_predictions"]["exists"]:
        status = "ready_for_bm25"
    elif not local["bge_m3_predictions"]["exists"]:
        status = "ready_for_bge_m3"
    elif not local["colqwen_predictions"]["exists"]:
        status = "ready_for_colqwen"
    elif not local["rrf_predictions"]["exists"]:
        status = "ready_for_locked_rrf"
    else:
        status = "retrieval_outputs_complete"

    report = {
        "phase": 7,
        "protocol": PREPARATION_VERSION,
        "status": status,
        "dataset": {
            "requested_id": str(external["dataset_id"]),
            "resolved_id": str(external["resolved_dataset_id"]),
            "commit": expected_commit,
            "split": str(external["split"]),
            "expected_rows": int(external["expected_rows"]),
            "candidate_scope": "within_document",
        },
        "remote": remote,
        "disk": {
            "free_gib": free_gib,
            "minimum_free_gib": minimum_free,
            "gate_passed": free_gib >= minimum_free,
        },
        "local": local,
        "locked_transfer": {
            "retuning_allowed": False,
            "candidate_depth": int(config["hybrid_retrieval"]["candidate_depth"]),
            "rrf_k": 10,
            "rrf_text_weight": 0.25,
            "rrf_visual_weight": 1.0,
            "text_model": str(config["dense_text_retrieval"]["model_name"]),
            "visual_model": str(config["visual_retrieval"]["model_name"]),
        },
        "runtime": runtime,
        "blockers": blockers,
        "warnings": warnings,
        "remote_error": remote_error,
    }
    output = _resolve_from_root(root, external["preflight_path"])
    _write_json(output, report)
    return report


def _fetch_hf_dataset_info(dataset_id: str, *, timeout_seconds: int) -> dict[str, Any]:
    encoded = urllib.parse.quote(dataset_id, safe="")
    info_url = f"https://datasets-server.huggingface.co/info?dataset={encoded}"
    api_url = (
        "https://huggingface.co/api/datasets/"
        f"{dataset_id}?expand[]=sha&expand[]=usedStorage&expand[]=cardData"
    )
    info = _read_json_url(info_url, timeout_seconds)
    api = _read_json_url(api_url, timeout_seconds)
    dataset_info = info["dataset_info"]["default"]
    split_info = dataset_info.get("splits", {})
    return {
        "checked": True,
        "reachable": True,
        "commit": str(api.get("sha") or ""),
        "used_storage_bytes": int(api.get("usedStorage") or 0),
        "download_size_bytes": int(dataset_info.get("download_size") or 0),
        "dataset_size_bytes": int(dataset_info.get("dataset_size") or 0),
        "splits": {
            name: {
                "examples": int(details.get("num_examples") or 0),
                "bytes": int(details.get("num_bytes") or 0),
            }
            for name, details in split_info.items()
        },
        "features": sorted(dataset_info.get("features", {})),
        "license": str((api.get("cardData") or {}).get("license") or ""),
        "source_urls": [info_url, api_url],
    }


def _read_json_url(url: str, timeout_seconds: int) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"User-Agent": "docvqa-evidence-retrieval/1"})
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        return json.load(response)


def _runtime_gate() -> dict[str, Any]:
    tesseract_version = ""
    tesseract_error = ""
    try:
        import pytesseract

        tesseract_version = str(pytesseract.get_tesseract_version()).splitlines()[0]
    except Exception as exc:
        tesseract_error = f"{type(exc).__name__}: {exc}"
    cuda_available = False
    cuda_device = ""
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            cuda_device = str(torch.cuda.get_device_name(0))
    except Exception:
        pass
    return {
        "tesseract_available": bool(tesseract_version),
        "tesseract_version": tesseract_version,
        "tesseract_error": tesseract_error,
        "cuda_available": cuda_available,
        "cuda_device": cuda_device,
    }


def _encoded_image_bytes(value: Any) -> tuple[bytes, str]:
    if isinstance(value, dict):
        raw = value.get("bytes")
        if isinstance(raw, memoryview):
            raw = raw.tobytes()
        if isinstance(raw, bytes):
            return raw, _image_extension(raw)
        path_value = value.get("path")
        if path_value and Path(str(path_value)).exists():
            raw = Path(str(path_value)).read_bytes()
            return raw, _image_extension(raw)
    if isinstance(value, Image.Image):
        buffer = io.BytesIO()
        image_format = value.format or "PNG"
        value.save(buffer, format=image_format)
        raw = buffer.getvalue()
        return raw, _image_extension(raw)
    raise ValueError(f"Unsupported datasets Image value: {type(value).__name__}")


def _image_extension(raw: bytes) -> str:
    if raw.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return ".gif"
    with Image.open(io.BytesIO(raw)) as image:
        image_format = str(image.format or "PNG").lower()
    return ".jpg" if image_format == "jpeg" else f".{image_format}"


def _parse_answer_page_index(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("answer_page_idx cannot be boolean")
    try:
        return int(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid answer_page_idx: {value}") from exc


def _safe_filename(value: str) -> str:
    safe = "".join(
        character if character.isalnum() or character in "-_." else "_" for character in value
    )
    if not safe or safe in {".", ".."}:
        raise ValueError(f"Unsafe page identifier: {value}")
    return safe


def _portable_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _resolve_from_root(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _project_root(path: Path) -> Path:
    for parent in (path.parent, *path.parents):
        if (parent / "pyproject.toml").exists():
            return parent
    raise ValueError(f"Could not infer project root from {path}")


def _artifact_record(path: Path, rows: int) -> dict[str, Any]:
    return {"path": str(path), "rows": rows, "sha256": _sha256(path)}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _jsonl_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(bool(line.strip()) for line in handle)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare and run locked MP-DocVQA external retrieval validation."
    )
    parser.add_argument(
        "command",
        choices=("preflight", "prepare", "ocr", "bm25", "bge-m3", "colqwen", "rrf"),
    )
    parser.add_argument("--config", default="configs/mpdocvqa.yaml")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    if args.command == "preflight":
        result = build_preflight(args.config, offline=args.offline)
    elif args.command == "prepare":
        result = load_and_prepare_dataset(args.config, limit=args.limit)
    elif args.command == "ocr":
        result = run_external_ocr(args.config)
    else:
        result = run_external_retrieval(args.config, args.command)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
