import sys
from types import SimpleNamespace

import pytest

import beyond_ocr_accuracy.ocr.run_ocr as run_ocr_module
from beyond_ocr_accuracy.ocr.run_ocr import (
    _normalize_ocr_engine,
    _ocr_backend_order,
    _resolve_easyocr_gpu,
    _resolve_image_path,
)
from beyond_ocr_accuracy.utils import read_jsonl, write_jsonl


def test_resolve_image_path_handles_windows_separators_from_project_root(tmp_path) -> None:
    image_path = tmp_path / "data" / "processed" / "images" / "000000.png"
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(b"fake")

    resolved = _resolve_image_path(
        "data\\processed\\images\\000000.png",
        project_root=tmp_path,
    )

    assert resolved == image_path


def test_resolve_image_path_returns_none_for_missing_images(tmp_path) -> None:
    resolved = _resolve_image_path("data\\processed\\images\\missing.png", project_root=tmp_path)

    assert resolved is None


def test_ocr_engine_alias_prefers_easyocr_gpu() -> None:
    assert _normalize_ocr_engine("provided_or_easyocr_gpu") == "easyocr_gpu"
    assert _ocr_backend_order("provided_or_easyocr") == ("easyocr", "tesseract")


def test_resolve_easyocr_gpu_auto_uses_cuda_when_available(monkeypatch) -> None:
    monkeypatch.setattr(run_ocr_module, "_cuda_is_available", lambda: True)

    assert _resolve_easyocr_gpu("auto") is True


def test_resolve_easyocr_gpu_cpu_disables_cuda() -> None:
    assert _resolve_easyocr_gpu("cpu") is False


def test_resolve_easyocr_gpu_rejects_unknown_value() -> None:
    with pytest.raises(ValueError):
        _resolve_easyocr_gpu("sometimes")


def test_run_ocr_resumes_existing_output(tmp_path, monkeypatch) -> None:
    image_path = tmp_path / "page.png"
    image_path.write_bytes(b"fake")
    input_path = tmp_path / "input.jsonl"
    output_path = tmp_path / "output.jsonl"
    write_jsonl(
        input_path,
        [
            {"example_id": "q1", "image_path": str(image_path), "ocr_text": ""},
            {"example_id": "q2", "image_path": str(image_path), "ocr_text": ""},
        ],
    )
    write_jsonl(
        output_path,
        [
            {"example_id": "q1", "image_path": str(image_path), "ocr_text": "already done"},
            {"example_id": "q2", "image_path": str(image_path), "ocr_text": ""},
        ],
    )
    monkeypatch.setattr(run_ocr_module, "_build_ocr_extractor", lambda **_: lambda _: "fresh")

    run_ocr_module.run_ocr(
        str(input_path),
        str(output_path),
        prefer_existing=True,
        checkpoint_interval=1,
    )

    records = read_jsonl(output_path)
    assert [record["ocr_text"] for record in records] == ["already done", "fresh"]


def test_run_ocr_writes_checkpoint_before_reraising_failure(tmp_path, monkeypatch) -> None:
    image_path = tmp_path / "page.png"
    image_path.write_bytes(b"fake")
    input_path = tmp_path / "input.jsonl"
    output_path = tmp_path / "output.jsonl"
    write_jsonl(
        input_path,
        [
            {"example_id": "q1", "image_path": str(image_path), "ocr_text": ""},
            {"example_id": "q2", "image_path": str(image_path), "ocr_text": ""},
        ],
    )
    calls = []

    def fake_extract(_path: str) -> str:
        calls.append(_path)
        if len(calls) == 2:
            raise RuntimeError("cudaErrorUnknown")
        return "first page"

    monkeypatch.setattr(run_ocr_module, "_build_ocr_extractor", lambda **_: fake_extract)

    with pytest.raises(RuntimeError, match="checkpoint"):
        run_ocr_module.run_ocr(
            str(input_path),
            str(output_path),
            prefer_existing=True,
            checkpoint_interval=0,
        )

    records = read_jsonl(output_path)
    assert [record.get("ocr_text") for record in records] == ["first page", ""]


def test_easyocr_cuda_failure_falls_back_to_cpu(monkeypatch) -> None:
    created_readers = []

    class FakeReader:
        def __init__(self, _languages, *, gpu, verbose):
            self.gpu = gpu
            created_readers.append(gpu)

        def readtext(self, _image_path, *, detail, paragraph, batch_size):
            if self.gpu:
                raise RuntimeError("cudaErrorUnknown")
            assert batch_size == 1
            return ["cpu text"]

    monkeypatch.setitem(sys.modules, "easyocr", SimpleNamespace(Reader=FakeReader))

    extractor = run_ocr_module._build_easyocr_extractor(
        gpu=True,
        fallback_to_cpu_on_cuda_error=True,
    )

    assert extractor("page.png") == "cpu text"
    assert created_readers == [True, False]


def test_easyocr_rejects_invalid_batch_size() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        run_ocr_module._build_easyocr_extractor(batch_size=0)
