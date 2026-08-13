from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from PIL import Image

from beyond_ocr_accuracy.schema import DocumentExample
from beyond_ocr_accuracy.utils import first_present

QUESTION_KEYS = ("question", "query", "prompt")
ANSWER_KEYS = ("answers", "answer", "label", "labels")
IMAGE_KEYS = ("image", "page_image", "document_image")
OCR_KEYS = ("ocr_text", "text", "document_text", "page_text", "words")
DOCUMENT_ID_KEYS = ("document_id", "doc_id", "docId", "image_id", "file_name")
PAGE_ID_KEYS = ("page_id", "page", "page_no", "page_number")


def load_hf_split(
    dataset_id: str,
    split: str,
    limit: int | None = None,
    trust_remote_code: bool = False,
    config_name: str | None = None,
) -> Iterable[dict[str, Any]]:
    """Load a Hugging Face dataset split lazily enough for small experiments."""

    from datasets import load_dataset

    load_kwargs: dict[str, Any] = {
        "split": split,
        "trust_remote_code": trust_remote_code,
    }
    if config_name:
        load_kwargs["name"] = config_name

    dataset = load_dataset(dataset_id, **load_kwargs)
    if limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))
    return dataset


def normalize_record(
    record: dict[str, Any],
    index: int,
    source_dataset: str,
    image_dir: str | Path | None = None,
) -> DocumentExample:
    question = first_present(record, QUESTION_KEYS)
    if question is None:
        raise ValueError(f"Could not find a question field in record {index}")

    raw_answers = first_present(record, ANSWER_KEYS)
    answers = _coerce_answers(raw_answers)

    document_id = _coerce_id(first_present(record, DOCUMENT_ID_KEYS)) or f"{source_dataset}-{index}"
    page_id = _coerce_id(first_present(record, PAGE_ID_KEYS)) or document_id
    image_path = _materialize_image(record, index, image_dir)
    ocr_text = _coerce_text(first_present(record, OCR_KEYS))

    metadata = {
        "original_keys": sorted(record.keys()),
    }

    return DocumentExample(
        example_id=f"{source_dataset}-{index}",
        question=str(question),
        answers=answers,
        document_id=document_id,
        page_id=page_id,
        image_path=image_path,
        ocr_text=ocr_text,
        source_dataset=source_dataset,
        metadata=metadata,
    )


def load_normalized_records(config: dict[str, Any]) -> list[DocumentExample]:
    dataset_config = config["dataset"]
    dataset_id = dataset_config["id"]
    split = dataset_config.get("split", "validation")
    limit = dataset_config.get("limit")
    image_dir = dataset_config.get("image_dir")
    trust_remote_code = bool(dataset_config.get("trust_remote_code", False))
    config_name = dataset_config.get("config_name")

    records = load_hf_split(dataset_id, split, limit, trust_remote_code, config_name)
    document_records: list[DocumentExample] = []
    desc_dataset = f"{dataset_id}/{config_name}" if config_name else dataset_id
    for index, record in enumerate(_progress(records, desc=f"Normalizing {desc_dataset}:{split}")):
        document_records.append(normalize_record(record, index, dataset_id, image_dir))
    return document_records


def _progress(records: Iterable[dict[str, Any]], desc: str) -> Iterable[dict[str, Any]]:
    try:
        from tqdm import tqdm
    except ImportError:
        return records
    return tqdm(records, desc=desc)


def _coerce_answers(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        for key in ("answers", "answer", "text"):
            if key in value:
                return _coerce_answers(value[key])
        return [str(value)]
    if isinstance(value, (list, tuple, set)):
        answers: list[str] = []
        for item in value:
            answers.extend(_coerce_answers(item))
        return answers
    return [str(value)]


def _coerce_id(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return "_".join(str(part) for part in value)
    return str(value)


def _coerce_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return " ".join(str(item) for item in value)
    if isinstance(value, dict):
        return " ".join(str(item) for item in value.values())
    return str(value)


def _materialize_image(
    record: dict[str, Any],
    index: int,
    image_dir: str | Path | None,
) -> str | None:
    image = first_present(record, IMAGE_KEYS)
    if image is None:
        return None
    if isinstance(image, str):
        return image
    if not isinstance(image, Image.Image):
        return None
    if image_dir is None:
        return None

    output_dir = Path(image_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{index:06d}.png"
    image.save(path)
    return str(path)
