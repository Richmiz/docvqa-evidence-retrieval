from __future__ import annotations

from pathlib import Path
from typing import Any

from beyond_ocr_accuracy.generation.prompts import build_document_qa_prompt


class QwenVlGenerator:
    """Small guarded wrapper for Qwen2.5-VL document QA inference."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        *,
        model_commit: str | None = None,
        require_cuda: bool = True,
        allow_cpu_offload: bool = False,
        seed: int = 42,
        load_in_4bit: bool = False,
        bnb_4bit_quant_type: str = "nf4",
        bnb_4bit_compute_dtype: str = "bfloat16",
        bnb_4bit_use_double_quant: bool = True,
    ) -> None:
        try:
            import torch
            from transformers import (
                AutoProcessor,
                BitsAndBytesConfig,
                Qwen2_5_VLForConditionalGeneration,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Qwen answer generation requires torch, transformers with Qwen2.5-VL "
                "support, and Pillow in the active notebook kernel."
            ) from exc

        if require_cuda and not torch.cuda.is_available():
            raise RuntimeError(
                "Qwen answer generation is configured for a CUDA notebook run, but "
                "torch.cuda.is_available() is false. Use the WSL-backed Python "
                "(Beyond OCR) kernel or set generation.require_cuda to false for a "
                "small CPU smoke test."
            )

        self.torch = torch
        self.model_name = model_name
        self.model_commit = model_commit
        self.seed = seed
        _seed_torch(torch, seed)
        quantization_config = None
        if load_in_4bit:
            if not hasattr(torch, bnb_4bit_compute_dtype):
                raise ValueError(f"Unknown torch compute dtype: {bnb_4bit_compute_dtype}")
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=bnb_4bit_quant_type,
                bnb_4bit_compute_dtype=getattr(torch, bnb_4bit_compute_dtype),
                bnb_4bit_use_double_quant=bnb_4bit_use_double_quant,
            )
        self.processor = AutoProcessor.from_pretrained(model_name, revision=model_commit)
        self.model = _load_qwen_model(
            Qwen2_5_VLForConditionalGeneration,
            model_name,
            model_commit,
            quantization_config=quantization_config,
        )
        self.model.eval()
        self.precision_summary = {
            "load_in_4bit": load_in_4bit,
            "bnb_4bit_quant_type": (bnb_4bit_quant_type if load_in_4bit else None),
            "bnb_4bit_compute_dtype": (bnb_4bit_compute_dtype if load_in_4bit else None),
            "bnb_4bit_use_double_quant": (bnb_4bit_use_double_quant if load_in_4bit else None),
        }
        self.device_summary = _model_device_summary(self.model)
        if require_cuda and not allow_cpu_offload:
            offloaded_devices = _offloaded_devices(self.device_summary)
            if offloaded_devices:
                joined = ", ".join(offloaded_devices)
                raise RuntimeError(
                    "Qwen loaded with CPU/disk/meta offload, so generation will be "
                    f"extremely slow or stall. Offloaded devices: {joined}. Restart "
                    "the notebook kernel to clear VRAM, run the Qwen smoke batch first, "
                    "or switch to a smaller/quantized VL model before the full 800-job run."
                )

    def answer(self, image_path: str | Path, question: str, max_new_tokens: int = 64) -> str:
        from PIL import Image

        prompt = build_document_qa_prompt(question)
        image = Image.open(image_path).convert("RGB")
        try:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(
                self._input_device()
            )
            with self.torch.inference_mode():
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
            generated_ids = [
                output[input_ids.shape[-1] :]
                for input_ids, output in zip(inputs["input_ids"], output_ids, strict=True)
            ]
            decoded = self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            return decoded[0].strip()
        finally:
            image.close()

    def _input_device(self) -> Any:
        if hasattr(self.model, "device"):
            return self.model.device
        try:
            return next(self.model.parameters()).device
        except Exception:
            return "cuda" if self.torch.cuda.is_available() else "cpu"


def _load_qwen_model(
    model_cls: Any,
    model_name: str,
    model_commit: str | None,
    *,
    quantization_config: Any | None = None,
) -> Any:
    kwargs = {"device_map": "auto", "dtype": "auto", "revision": model_commit}
    if quantization_config is not None:
        kwargs["quantization_config"] = quantization_config
    try:
        return model_cls.from_pretrained(model_name, **kwargs)
    except TypeError:
        kwargs.pop("dtype")
        kwargs["torch_dtype"] = "auto"
        return model_cls.from_pretrained(model_name, **kwargs)


def _seed_torch(torch: Any, seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _model_device_summary(model: Any) -> dict[str, int]:
    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict) and device_map:
        summary: dict[str, int] = {}
        for device in device_map.values():
            name = _device_name(device)
            summary[name] = summary.get(name, 0) + 1
        return summary

    summary: dict[str, int] = {}
    for parameter in model.parameters():
        name = _device_name(parameter.device)
        summary[name] = summary.get(name, 0) + parameter.numel()
    return summary


def _device_name(device: Any) -> str:
    if isinstance(device, int):
        return f"cuda:{device}"
    return str(device)


def _offloaded_devices(device_summary: dict[str, int]) -> list[str]:
    return sorted(
        device
        for device in device_summary
        if device == "cpu" or device == "disk" or device.startswith("meta")
    )
