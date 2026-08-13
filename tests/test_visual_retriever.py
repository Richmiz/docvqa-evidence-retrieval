from __future__ import annotations

from types import SimpleNamespace

import pytest
from PIL import Image

from beyond_ocr_accuracy.retrieval.visual_retriever import (
    SYSTEM_NAME,
    VisualRetriever,
    _load_rgb_image,
    _patch_colpali_forward_for_missing_image_hidden_states,
    _text_baseline_row,
    _visual_prediction_row,
)
from beyond_ocr_accuracy.schema import DocumentExample
from beyond_ocr_accuracy.utils import write_jsonl


class FakeBatch(dict):
    def to(self, device: str) -> FakeBatch:
        self["device"] = device
        return self


class FakeProcessor:
    def __call__(self, *, images=None, text=None) -> FakeBatch:
        if images is not None:
            return FakeBatch(kind="images", count=len(images))
        texts = text if isinstance(text, list) else [text]
        return FakeBatch(kind="text", text=texts)

    def score_retrieval(self, query_embedding, document_embeddings):
        import torch

        query_value = float(query_embedding.flatten()[0])
        scores = [
            query_value * float(document_embedding.flatten()[0])
            for document_embedding in document_embeddings
        ]
        return torch.tensor([scores])


class FakeModel:
    device = "cpu"

    def eval(self) -> FakeModel:
        return self

    def __call__(self, *, kind: str, count=None, text=None, device=None, return_tensors=None):
        import torch

        if kind == "images":
            values = [float(index + 1) for index in range(count)]
        else:
            values = [1.0 for _ in text]
        embeddings = torch.tensor([[[value]] for value in values], dtype=torch.float32)
        return SimpleNamespace(embeddings=embeddings)


class FakeTokenizer:
    def convert_tokens_to_ids(self, token: str) -> int:
        return 99 if token == "<|image_pad|>" else -1


class FakeQwenStyleProcessor(FakeProcessor):
    image_ids = [None]
    image_token = "<|image_pad|>"
    tokenizer = FakeTokenizer()

    def process_images(self, *, images, return_tensors=None) -> FakeBatch:
        import torch

        return FakeBatch(
            input_ids=torch.tensor([[10, 99, 11]], dtype=torch.long),
            attention_mask=torch.ones((len(images), 3), dtype=torch.long),
            image_grid_thw=torch.tensor([[1, 1, 1]], dtype=torch.long),
        )

    def process_queries(self, *, text, return_tensors=None) -> FakeBatch:
        import torch

        texts = text if isinstance(text, list) else [text]
        return FakeBatch(
            kind="text",
            text=texts,
            input_ids=torch.tensor([[10, 11]], dtype=torch.long),
            attention_mask=torch.ones((len(texts), 2), dtype=torch.long),
        )


class FakeQwenStyleModel(FakeModel):
    def __call__(
        self,
        *,
        kind: str | None = None,
        count=None,
        text=None,
        input_ids=None,
        image_grid_thw=None,
        mm_token_type_ids=None,
        **kwargs,
    ):
        import torch

        if image_grid_thw is not None:
            assert mm_token_type_ids is not None
            assert int(mm_token_type_ids[0, 1]) == 1
            values = [1.0 for _ in range(input_ids.shape[0])]
        elif text is not None:
            values = [1.0 for _ in text]
        else:
            values = [1.0 for _ in range(input_ids.shape[0])]
        embeddings = torch.tensor([[[value]] for value in values], dtype=torch.float32)
        return SimpleNamespace(embeddings=embeddings)


class FakeVlmOutput:
    past_key_values = None
    hidden_states = ("hidden",)
    attentions = None

    def __init__(self, last_hidden_state):
        self.last_hidden_state = last_hidden_state

    def __getitem__(self, index: int):
        if index == 0:
            return self.last_hidden_state
        raise IndexError(index)


class FakeVlm:
    def __call__(self, *, input_ids, attention_mask, pixel_values, output_hidden_states, **kwargs):
        import torch

        batch_size, sequence_length = input_ids.shape
        return FakeVlmOutput(torch.ones((batch_size, sequence_length, 2), dtype=torch.float32))


class FakeConfig:
    output_hidden_states = False


class FakeBrokenColPaliModel:
    dtype = None
    config = FakeConfig()

    def __init__(self):
        import torch

        self.vlm = FakeVlm()
        self.embedding_proj_layer = torch.nn.Linear(2, 2, bias=False)

    def forward(self, **kwargs):
        raise AttributeError(
            "'Qwen2VLModelOutputWithPast' object has no attribute 'image_hidden_states'"
        )

    def __call__(self, **kwargs):
        return self.forward(**kwargs)


def test_visual_retriever_ranks_with_fake_processor_and_model(tmp_path) -> None:
    image_paths = []
    for index in range(2):
        image_path = tmp_path / f"page-{index}.png"
        Image.new("RGB", (4, 4), color=(index * 30, 0, 0)).save(image_path)
        image_paths.append(image_path)

    documents = [
        DocumentExample(
            example_id="q1",
            question="first page",
            page_id="page-1",
            image_path=str(image_paths[0]),
        ),
        DocumentExample(
            example_id="q2",
            question="second page",
            page_id="page-2",
            image_path=str(image_paths[1]),
        ),
    ]
    retriever = VisualRetriever(
        processor=FakeProcessor(),
        model=FakeModel(),
        require_cuda=False,
    )

    retriever.build(documents, batch_size=2)
    rankings = retriever.search(["which page?"], top_k=2, query_ids=["query-1"])

    assert rankings[0][0].doc_id == "page-2"
    assert rankings[0][0].metadata["system"] == SYSTEM_NAME
    assert [hit.rank for hit in rankings[0]] == [1, 2]


def test_visual_retriever_adds_missing_mm_token_type_ids(tmp_path) -> None:
    image_path = tmp_path / "page.png"
    Image.new("RGB", (4, 4)).save(image_path)
    document = DocumentExample(
        example_id="q1",
        question="Question?",
        page_id="page-1",
        image_path=str(image_path),
    )
    retriever = VisualRetriever(
        processor=FakeQwenStyleProcessor(),
        model=FakeQwenStyleModel(),
        require_cuda=False,
    )

    retriever.build([document])

    assert len(retriever.document_embeddings) == 1


def test_colpali_forward_patch_treats_missing_image_hidden_states_as_optional() -> None:
    import torch

    model = FakeBrokenColPaliModel()
    _patch_colpali_forward_for_missing_image_hidden_states(model)

    outputs = model(
        input_ids=torch.tensor([[10, 99, 11]], dtype=torch.long),
        pixel_values=torch.ones((1, 1, 2), dtype=torch.float32),
        attention_mask=torch.ones((1, 3), dtype=torch.long),
    )

    assert outputs.embeddings.shape == (1, 3, 2)
    assert outputs.image_hidden_states is None


def test_visual_prediction_row_adds_system_to_hits(tmp_path) -> None:
    image_path = tmp_path / "page.png"
    Image.new("RGB", (4, 4)).save(image_path)
    document = DocumentExample(
        example_id="q1",
        question="Question?",
        page_id="page-1",
        image_path=str(image_path),
    )
    retriever = VisualRetriever(
        processor=FakeProcessor(),
        model=FakeModel(),
        require_cuda=False,
    )
    retriever.build([document])
    hits = retriever.search(["Question?"], query_ids=["q1"])[0]

    row = _visual_prediction_row(document, hits)

    assert row["query_id"] == "q1"
    assert row["gold_doc_id"] == "page-1"
    assert row["hits"][0]["system"] == SYSTEM_NAME


def test_text_baseline_row_uses_current_predictions(tmp_path) -> None:
    predictions_path = tmp_path / "text_predictions.jsonl"
    write_jsonl(
        predictions_path,
        [
            {
                "query_id": "q1",
                "gold_doc_id": "page-1",
                "hits": [{"doc_id": "page-2"}, {"doc_id": "page-1"}],
            },
            {
                "query_id": "q2",
                "gold_doc_id": "page-2",
                "hits": [{"doc_id": "page-2"}, {"doc_id": "page-1"}],
            },
        ],
    )
    config = {
        "text_retrieval": {
            "predictions_path": str(predictions_path),
            "metrics_path": str(tmp_path / "stale_metrics.csv"),
        }
    }

    row = _text_baseline_row(config)

    assert row == {
        "system": "MiniLM + KNN",
        "recall@1": 0.5,
        "recall@5": 1.0,
        "mrr": 0.75,
    }


def test_load_rgb_image_handles_windows_separators_from_project_root(tmp_path) -> None:
    image_path = tmp_path / "data" / "processed" / "images" / "000000.png"
    image_path.parent.mkdir(parents=True)
    Image.new("RGB", (4, 4), color=(10, 20, 30)).save(image_path)
    document = DocumentExample(
        example_id="q1",
        question="Question?",
        page_id="page-1",
        image_path="data\\processed\\images\\000000.png",
    )

    image = _load_rgb_image(document, project_root=tmp_path)

    try:
        assert image.mode == "RGB"
        assert image.size == (4, 4)
    finally:
        image.close()


def test_visual_cache_is_reused_only_for_the_same_corpus_ids(tmp_path) -> None:
    image_paths = []
    for index in range(2):
        image_path = tmp_path / f"page-{index}.png"
        Image.new("RGB", (4, 4), color=(index * 30, 0, 0)).save(image_path)
        image_paths.append(image_path)

    documents = [
        DocumentExample(
            example_id="q1",
            question="first page",
            page_id="page-1",
            image_path=str(image_paths[0]),
        ),
        DocumentExample(
            example_id="q2",
            question="second page",
            page_id="page-2",
            image_path=str(image_paths[1]),
        ),
    ]
    cache_path = tmp_path / "visual_embeddings.pt"
    initial = VisualRetriever(
        processor=FakeProcessor(),
        model=FakeModel(),
        require_cuda=False,
    )
    initial.build(
        documents,
        batch_size=2,
        embedding_cache_path=cache_path,
        use_cache=False,
    )

    cached = VisualRetriever(
        processor=FakeProcessor(),
        model=FakeModel(),
        require_cuda=False,
    )
    cached.build(
        list(reversed(documents)),
        embedding_cache_path=cache_path,
        use_cache=True,
    )
    assert cached.cache_used is True

    mismatched = VisualRetriever(
        processor=FakeProcessor(),
        model=FakeModel(),
        require_cuda=False,
    )
    with pytest.raises(ValueError, match="canonical corpus"):
        mismatched.build(
            [documents[0]],
            embedding_cache_path=cache_path,
            use_cache=True,
        )
