from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class DocumentExample:
    """Normalized unit used by retrieval and QA experiments."""

    example_id: str
    question: str
    answers: list[str] = field(default_factory=list)
    document_id: str | None = None
    page_id: str | None = None
    image_path: str | None = None
    ocr_text: str | None = None
    source_dataset: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def retrieval_id(self) -> str:
        return self.page_id or self.document_id or self.example_id

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DocumentExample:
        fields = cls.__dataclass_fields__.keys()
        return cls(**{key: data.get(key) for key in fields})


@dataclass(slots=True)
class RetrievalHit:
    query_id: str
    doc_id: str
    score: float
    rank: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def as_path(value: str | Path) -> Path:
    return value if isinstance(value, Path) else Path(value)
