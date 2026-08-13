from __future__ import annotations

import sys
from types import SimpleNamespace

from beyond_ocr_accuracy.data.load_datasets import load_hf_split


def test_load_hf_split_passes_hf_config_name(monkeypatch) -> None:
    calls: dict[str, object] = {}

    def fake_load_dataset(*args, **kwargs):
        calls["args"] = args
        calls["kwargs"] = kwargs
        return []

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=fake_load_dataset))

    load_hf_split(
        "lmms-lab/DocVQA",
        "validation",
        trust_remote_code=False,
        config_name="DocVQA",
    )

    assert calls["args"] == ("lmms-lab/DocVQA",)
    assert calls["kwargs"] == {
        "name": "DocVQA",
        "split": "validation",
        "trust_remote_code": False,
    }
