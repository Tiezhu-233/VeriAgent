"""
Model Client — adapter between the Agent and the Qwen2-VL model.

Provides ``QwenToolCallingClient`` which wraps the HuggingFace
Qwen2-VL pipeline behind a simple ``chat(messages) -> str`` interface
that the ``FactCheckAgent`` expects.

Also includes lightweight data classes used in the chat interface.
"""

import base64
import logging
import mimetypes
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .budget import Stop

logger = logging.getLogger(__name__)

# Lazy-loaded heavy imports
torch = None


def _ensure_torch():
    global torch
    if torch is None:
        import torch as _t

        torch = _t


# ---------------------------------------------------------------------------
# Simple data classes
# ---------------------------------------------------------------------------


class SimpleMessage:
    """Thin wrapper so that callers can construct messages easily."""

    __slots__ = ("role", "content")

    def __init__(self, role: str, content):
        self.role = role
        self.content = content  # str  |  list[dict]

    def to_dict(self) -> dict[str, Any]:
        return {"role": self.role, "content": self.content}


# ---------------------------------------------------------------------------
# Qwen2-VL client (local HuggingFace inference)
# ---------------------------------------------------------------------------


@dataclass
class ModelRequest:
    messages: list
    max_input_tokens: int = 4096
    max_output_tokens: int = 1024
    timeout: float = 90


@dataclass
class ModelReply:
    text: str
    model: str
    adapter: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    image_count: int = 0
    duration_ms: float = 0
    finish_reason: str = "stop"
    peak_gpu_bytes: int | None = None


class QwenToolCallingClient:
    supports_vision = True
    supports_tool_role = False
    supports_structured_output = False

    def __init__(
        self,
        base_model_path: str = "Qwen/Qwen2-VL-7B-Instruct",
        lora_adapter_path: str | None = None,
        device: str = "auto",
        max_new_tokens: int = 1024,
        do_sample: bool = False,
        temperature: float = 0.1,
        repetition_penalty: float = 1.2,
    ):
        """
        Args:
            base_model_path:    HF model id or local path for base model.
            lora_adapter_path:  Optional LoRA adapter directory.
            device:             Device map (``"auto"`` for multi-GPU).
            max_new_tokens:     Generation length cap.
            do_sample:          Whether to sample (False → greedy).
            temperature:        Sampling temperature (only if do_sample).
            repetition_penalty: Repetition penalty factor.
        """
        self.base_model_path = base_model_path
        self.lora_adapter_path = lora_adapter_path
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.do_sample = do_sample
        self.temperature = temperature
        self.repetition_penalty = repetition_penalty

        self.model = None
        self.processor = None
        self._loaded = False

    # ------------------------------------------------------------------
    # Lazy model loading
    # ------------------------------------------------------------------

    def load_model(self):
        """Load the Qwen2-VL model + processor (+ optional LoRA)."""
        if self._loaded:
            return

        if self.lora_adapter_path and not any(
            (Path(self.lora_adapter_path) / name).is_file()
            for name in ("adapter_model.safetensors", "adapter_model.bin")
        ):
            raise Stop("adapter_missing")
        _ensure_torch()

        from transformers import Qwen2VLForConditionalGeneration, Qwen2VLProcessor

        logger.info("Loading base model from %s …", self.base_model_path)
        print(f"Loading base model from {self.base_model_path} …")

        self.processor = Qwen2VLProcessor.from_pretrained(
            self.base_model_path,
            min_pixels=256 * 256,
            max_pixels=1280 * 1280,
        )

        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.base_model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map=self.device,
        )

        if self.lora_adapter_path:
            from peft import PeftModel

            logger.info("Loading LoRA adapter from %s …", self.lora_adapter_path)
            print(f"Loading LoRA adapter from {self.lora_adapter_path} …")
            self.model = PeftModel.from_pretrained(self.model, self.lora_adapter_path)

        self.model.eval()
        self._loaded = True
        print("Model loaded successfully!")

    # ------------------------------------------------------------------
    # Chat interface
    # ------------------------------------------------------------------

    def chat(self, messages):
        return self.generate(ModelRequest(messages, max_output_tokens=self.max_new_tokens)).text

    def generate(self, request):
        start = time.perf_counter()
        messages = request.messages
        if not self._loaded:
            self.load_model()

        _ensure_torch()
        from qwen_vl_utils import process_vision_info

        # -- Apply chat template and tokenise --
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        image_inputs, video_inputs = process_vision_info(messages)

        inputs = self.processor(
            text=[text],
            images=image_inputs if image_inputs else None,
            videos=video_inputs if video_inputs else None,
            padding=True,
            return_tensors="pt",
        )

        device = next(self.model.parameters()).device
        inputs = inputs.to(device)

        # -- Generate --
        gen_kwargs = {
            "max_new_tokens": min(self.max_new_tokens, request.max_output_tokens),
            "do_sample": self.do_sample,
            "repetition_penalty": self.repetition_penalty,
        }
        if self.do_sample:
            gen_kwargs["temperature"] = self.temperature

        if inputs.input_ids.shape[1] > request.max_input_tokens:
            raise Stop("context_overflow")
        gen_kwargs["max_time"] = request.timeout
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, **gen_kwargs)

        # Trim input tokens from generated output
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]

        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        return ModelReply(
            output_text,
            self.base_model_path,
            self.lora_adapter_path,
            inputs.input_ids.shape[1],
            len(generated_ids_trimmed[0]),
            len(image_inputs or []),
            (time.perf_counter() - start) * 1000,
            "length" if len(generated_ids_trimmed[0]) >= gen_kwargs["max_new_tokens"] else "stop",
            torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
        )


class OpenAICompatibleClient:
    supports_tool_role = False
    supports_structured_output = False

    def __init__(
        self,
        base_url="http://localhost:8000/v1",
        model="Qwen/Qwen2-VL-7B-Instruct",
        api_key="EMPTY",
        max_tokens=1024,
        temperature=0.1,
        supports_vision=False,
    ):
        self.base_url = base_url
        self.model = model
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.supports_vision = supports_vision

    def serialize(self, messages):
        count = 0
        result = []
        for msg in messages:
            content = msg["content"]
            if isinstance(content, list):
                parts = []
                for item in content:
                    if item["type"] == "text":
                        parts.append(item)
                    elif item["type"] == "image":
                        if not self.supports_vision:
                            raise Stop("vision_unsupported")
                        path = Path(item["image"])
                        mime = mimetypes.guess_type(str(path))[0]
                        if mime not in ("image/png", "image/jpeg", "image/webp"):
                            raise Stop("invalid_image")
                        payload = base64.b64encode(path.read_bytes()).decode("ascii")
                        parts.append(
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{mime};base64,{payload}"},
                            }
                        )
                        count += 1
                content = parts
            result.append({"role": msg["role"], "content": content})
        return result, count

    def generate(self, request):
        from openai import APITimeoutError, OpenAI

        messages, count = self.serialize(request.messages)
        start = time.perf_counter()
        try:
            with OpenAI(
                base_url=self.base_url, api_key=self.api_key, max_retries=0, timeout=request.timeout
            ) as client:
                r = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=min(request.max_output_tokens, self.max_tokens),
                    temperature=self.temperature,
                )
        except APITimeoutError:
            raise Stop("provider_timeout") from None
        return ModelReply(
            r.choices[0].message.content or "",
            self.model,
            None,
            r.usage.prompt_tokens if r.usage else None,
            r.usage.completion_tokens if r.usage else None,
            count,
            (time.perf_counter() - start) * 1000,
            r.choices[0].finish_reason,
        )

    def chat(self, messages):
        return self.generate(ModelRequest(messages, max_output_tokens=self.max_tokens)).text


def create_model(cfg):
    m = cfg["model"]
    if m["backend"] == "scripted":
        return None
    if m["backend"] == "openai":
        return OpenAICompatibleClient(
            m["base_url"],
            m["base_model_path"],
            m["api_key"],
            m["max_new_tokens"],
            m["temperature"],
            m["supports_vision"],
        )
    return QwenToolCallingClient(
        **{
            k: m[k]
            for k in (
                "base_model_path",
                "lora_adapter_path",
                "device",
                "max_new_tokens",
                "do_sample",
                "temperature",
                "repetition_penalty",
            )
        }
    )
