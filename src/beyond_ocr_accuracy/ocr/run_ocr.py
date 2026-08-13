from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from beyond_ocr_accuracy.utils import read_jsonl, write_jsonl


def extract_text_from_image(
    image_path: str,
    engine: str = "auto",
    gpu: bool | str = "auto",
    easyocr_batch_size: int = 1,
    fallback_to_cpu_on_cuda_error: bool = False,
) -> str:
    extractor = _build_ocr_extractor(
        engine=engine,
        gpu=gpu,
        easyocr_batch_size=easyocr_batch_size,
        fallback_to_cpu_on_cuda_error=fallback_to_cpu_on_cuda_error,
    )
    return extractor(image_path)


def _build_ocr_extractor(
    engine: str = "auto",
    gpu: bool | str = "auto",
    easyocr_batch_size: int = 1,
    fallback_to_cpu_on_cuda_error: bool = False,
) -> Callable[[str], str]:
    engine = _normalize_ocr_engine(engine)
    if engine == "easyocr_gpu":
        engine = "easyocr"
        gpu = True

    pytesseract_error: Exception | None = None
    easyocr_error: Exception | None = None

    backend_order = _ocr_backend_order(engine)
    for backend in backend_order:
        if backend == "easyocr":
            try:
                return _build_easyocr_extractor(
                    gpu=gpu,
                    batch_size=easyocr_batch_size,
                    fallback_to_cpu_on_cuda_error=fallback_to_cpu_on_cuda_error,
                )
            except Exception as exc:  # pragma: no cover - depends on optional OCR deps
                easyocr_error = exc
                continue
        if backend == "tesseract":
            try:
                return _build_tesseract_extractor()
            except Exception as exc:  # pragma: no cover - depends on optional OCR deps
                pytesseract_error = exc
                continue

    raise RuntimeError(_ocr_dependency_message(pytesseract_error, easyocr_error))


def _build_tesseract_extractor() -> Callable[[str], str]:
    import pytesseract
    from PIL import Image

    pytesseract.get_tesseract_version()

    def _extract_with_tesseract(image_path: str) -> str:
        with Image.open(image_path) as image:
            return pytesseract.image_to_string(image)

    return _extract_with_tesseract


def _build_easyocr_extractor(
    gpu: bool | str = "auto",
    batch_size: int = 1,
    fallback_to_cpu_on_cuda_error: bool = False,
) -> Callable[[str], str]:
    import easyocr

    if batch_size < 1:
        raise ValueError("EasyOCR batch_size must be at least 1.")

    use_gpu = _resolve_easyocr_gpu(gpu)
    reader = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)

    def _extract_with_easyocr(image_path: str) -> str:
        nonlocal reader, use_gpu
        try:
            lines = reader.readtext(
                image_path,
                detail=0,
                paragraph=True,
                batch_size=batch_size,
            )
        except Exception as exc:
            if not use_gpu or not fallback_to_cpu_on_cuda_error or not _is_cuda_runtime_error(exc):
                raise
            print(
                "EasyOCR CUDA failed during OCR extraction; switching OCR to CPU "
                "and retrying the current image.",
                file=sys.stderr,
            )
            _release_cuda_cache()
            reader = easyocr.Reader(["en"], gpu=False, verbose=False)
            use_gpu = False
            lines = reader.readtext(
                image_path,
                detail=0,
                paragraph=True,
                batch_size=batch_size,
            )
        return "\n".join(str(line) for line in lines)

    return _extract_with_easyocr


def _is_cuda_runtime_error(exc: Exception) -> bool:
    messages = []
    current: BaseException | None = exc
    while current is not None:
        messages.append(type(current).__name__)
        messages.append(str(current))
        current = current.__cause__ or current.__context__
    message = " ".join(messages).lower()
    return any(
        marker in message
        for marker in (
            "acceleratorerror",
            "cuda",
            "cudart",
            "device-side assert",
        )
    )


def _release_cuda_cache() -> None:
    try:
        import torch
    except ImportError:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        return


def _normalize_ocr_engine(engine: str | None) -> str:
    normalized = str(engine or "auto").strip().lower().replace("-", "_")
    aliases = {
        "provided": "auto",
        "provided_or_gpu": "auto",
        "provided_or_easyocr_gpu": "easyocr_gpu",
    }
    normalized = aliases.get(normalized, normalized)
    allowed = {
        "auto",
        "provided_or_easyocr",
        "provided_or_tesseract",
        "easyocr",
        "easyocr_gpu",
        "tesseract",
    }
    if normalized not in allowed:
        raise ValueError(
            f"Unsupported OCR engine '{engine}'. Choose one of: {', '.join(sorted(allowed))}."
        )
    return normalized


def _ocr_backend_order(engine: str) -> tuple[str, ...]:
    if engine in {"auto", "provided_or_easyocr"}:
        return ("easyocr", "tesseract")
    if engine == "provided_or_tesseract":
        return ("tesseract", "easyocr")
    if engine in {"easyocr", "easyocr_gpu"}:
        return ("easyocr",)
    if engine == "tesseract":
        return ("tesseract",)
    raise ValueError(f"Unsupported OCR engine '{engine}'.")


def _resolve_easyocr_gpu(gpu: bool | str) -> bool:
    if isinstance(gpu, bool):
        return gpu

    value = str(gpu).strip().lower()
    if value in {"auto", "cuda", "gpu"}:
        return _cuda_is_available()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off", "cpu"}:
        return False
    raise ValueError("OCR gpu must be true, false, auto, cuda, gpu, or cpu.")


def _cuda_is_available(torch_module: Any | None = None) -> bool:
    try:
        torch = torch_module or __import__("torch")
    except ImportError:
        return False
    cuda = getattr(torch, "cuda", None)
    if cuda is None or not hasattr(cuda, "is_available"):
        return False
    return bool(cuda.is_available())


def _ocr_dependency_message(
    pytesseract_error: Exception | None,
    easyocr_error: Exception | None,
) -> str:
    details = []
    if pytesseract_error is not None:
        details.append(f"pytesseract unavailable: {pytesseract_error}")
    if easyocr_error is not None:
        details.append(f"easyocr unavailable: {easyocr_error}")
    detail_text = " ".join(details)
    if detail_text:
        detail_text = f" Details: {detail_text}"

    return (
        "OCR fallback needs an OCR backend in this notebook kernel. "
        f'Install the project OCR extras with: {sys.executable} -m pip install -e ".[ocr]". '
        "If using pytesseract, also install the system Tesseract binary "
        "(for Ubuntu/WSL: sudo apt-get install tesseract-ocr)."
        f"{detail_text}"
    )


def run_ocr(
    input_path: str,
    output_path: str,
    prefer_existing: bool = True,
    engine: str = "auto",
    gpu: bool | str = "auto",
    checkpoint_interval: int = 25,
    easyocr_batch_size: int = 1,
    fallback_to_cpu_on_cuda_error: bool = False,
) -> None:
    records = _resume_from_existing_output(
        read_jsonl(input_path),
        output_path=output_path,
        prefer_existing=prefer_existing,
    )
    project_root = _infer_project_root(input_path)
    extractor = (
        _build_ocr_extractor(
            engine=engine,
            gpu=gpu,
            easyocr_batch_size=easyocr_batch_size,
            fallback_to_cpu_on_cuda_error=fallback_to_cpu_on_cuda_error,
        )
        if _needs_ocr(records, prefer_existing, project_root=project_root)
        else None
    )
    updated = []
    total_records = len(records)
    for index, record in enumerate(_progress(records, desc="Extracting OCR text"), start=1):
        has_text = bool(record.get("ocr_text"))
        if prefer_existing and has_text:
            updated.append(record)
            continue

        image_path = record.get("image_path")
        resolved_image_path = _resolve_image_path(image_path, project_root=project_root)
        if extractor and resolved_image_path:
            try:
                record["ocr_text"] = extractor(str(resolved_image_path))
            except Exception as exc:
                write_jsonl(output_path, [*updated, record, *records[index:]])
                raise RuntimeError(
                    _ocr_runtime_failure_message(
                        index=index,
                        total=total_records,
                        output_path=output_path,
                    )
                ) from exc
        updated.append(record)
        if checkpoint_interval > 0 and index % checkpoint_interval == 0:
            write_jsonl(output_path, [*updated, *records[index:]])

    write_jsonl(output_path, updated)


def _resume_from_existing_output(
    input_records: list[dict],
    *,
    output_path: str | Path,
    prefer_existing: bool,
) -> list[dict]:
    if not prefer_existing or not Path(output_path).exists():
        return [dict(record) for record in input_records]

    existing_records = read_jsonl(output_path)
    existing_by_key = {
        _record_key(record, index): record
        for index, record in enumerate(existing_records)
        if record.get("ocr_text")
    }
    merged_records = []
    for index, input_record in enumerate(input_records):
        merged_record = dict(input_record)
        existing_record = existing_by_key.get(_record_key(input_record, index))
        if existing_record:
            merged_record["ocr_text"] = existing_record["ocr_text"]
        merged_records.append(merged_record)
    return merged_records


def _record_key(record: dict, index: int) -> str:
    for key in ("example_id", "question_id", "id"):
        value = record.get(key)
        if value not in (None, ""):
            return f"{key}:{value}"
    return f"row:{index}"


def _ocr_runtime_failure_message(
    *,
    index: int,
    total: int,
    output_path: str | Path,
) -> str:
    return (
        f"OCR failed at record {index}/{total}. A checkpoint was written to "
        f"{output_path}, so rerunning with prefer_existing=True will resume completed "
        "records instead of starting over. If the original traceback mentions CUDA, "
        "AcceleratorError, or cudaErrorUnknown, benchmark GPU vs CPU on a small pending "
        "sample before committing to the next long run."
    )


def _needs_ocr(records: list[dict], prefer_existing: bool, project_root: Path) -> bool:
    for record in records:
        if prefer_existing and record.get("ocr_text"):
            continue
        image_path = record.get("image_path")
        if _resolve_image_path(image_path, project_root=project_root):
            return True
    return False


def _resolve_image_path(image_path: object, project_root: Path) -> Path | None:
    if not image_path:
        return None
    raw_path = Path(str(image_path))
    normalized_path = Path(str(image_path).replace("\\", "/"))
    candidates = [
        raw_path,
        normalized_path,
        project_root / raw_path,
        project_root / normalized_path,
        Path.cwd() / raw_path,
        Path.cwd() / normalized_path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _infer_project_root(input_path: str | Path) -> Path:
    path = Path(input_path).resolve()
    for parent in (path.parent, *path.parents):
        if (parent / "pyproject.toml").exists() or (parent / "configs").exists():
            return parent
    return path.parent


def _progress(records: list[dict], desc: str) -> list[dict]:
    try:
        from tqdm import tqdm
    except ImportError:
        return records
    return tqdm(records, desc=desc)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fill missing OCR text in a normalized JSONL split."
    )
    parser.add_argument("--input", required=True, help="Input JSONL path.")
    parser.add_argument("--output", required=True, help="Output JSONL path.")
    parser.add_argument(
        "--overwrite-existing",
        action="store_true",
        help="Run OCR even when an OCR text field already exists.",
    )
    parser.add_argument(
        "--engine",
        default="auto",
        help=(
            "OCR backend order: auto/provided_or_easyocr tries EasyOCR first, "
            "provided_or_tesseract tries Tesseract first, or choose easyocr/tesseract."
        ),
    )
    parser.add_argument(
        "--gpu",
        default="auto",
        help="EasyOCR GPU setting: auto, true, false, cuda, gpu, or cpu.",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=25,
        help="Write a resumable OCR JSONL checkpoint after this many records. Use 0 to disable.",
    )
    parser.add_argument(
        "--easyocr-batch-size",
        type=int,
        default=1,
        help="EasyOCR recognizer batch size passed to reader.readtext.",
    )
    parser.add_argument(
        "--fallback-to-cpu-on-cuda-error",
        action="store_true",
        help="Retry EasyOCR on CPU if a CUDA runtime error happens during extraction.",
    )
    args = parser.parse_args()

    run_ocr(
        args.input,
        args.output,
        prefer_existing=not args.overwrite_existing,
        engine=args.engine,
        gpu=args.gpu,
        checkpoint_interval=args.checkpoint_interval,
        easyocr_batch_size=args.easyocr_batch_size,
        fallback_to_cpu_on_cuda_error=args.fallback_to_cpu_on_cuda_error,
    )
    print(f"Wrote OCR output to {args.output}")


if __name__ == "__main__":
    main()
