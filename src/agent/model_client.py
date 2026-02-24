"""
Model Client — adapter between the Agent and the Qwen2-VL model.

Provides ``QwenToolCallingClient`` which wraps the HuggingFace
Qwen2-VL pipeline behind a simple ``chat(messages) -> str`` interface
that the ``FactCheckAgent`` expects.

Also includes lightweight data classes used in the chat interface.
"""

import os
import logging
from typing import List, Dict, Any, Optional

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
        self.content = content      # str  |  list[dict]

    def to_dict(self) -> Dict[str, Any]:
        return {"role": self.role, "content": self.content}


# ---------------------------------------------------------------------------
# Qwen2-VL client (local HuggingFace inference)
# ---------------------------------------------------------------------------

class QwenToolCallingClient:
    """
    Chat-completion client backed by a local Qwen2-VL-7B-Instruct model
    (optionally with a LoRA adapter).

    The interface exposed to the agent is:

        response_text = client.chat(messages)

    where *messages* is a list of dicts with ``role`` / ``content`` keys
    (same schema used by ``ContextAwareInference``).
    """

    def __init__(
        self,
        base_model_path: str = "Qwen/Qwen2-VL-7B-Instruct",
        lora_adapter_path: Optional[str] = None,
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

        if self.lora_adapter_path and os.path.exists(self.lora_adapter_path):
            from peft import PeftModel
            logger.info("Loading LoRA adapter from %s …", self.lora_adapter_path)
            print(f"Loading LoRA adapter from {self.lora_adapter_path} …")
            self.model = PeftModel.from_pretrained(
                self.model, self.lora_adapter_path
            )

        self.model.eval()
        self._loaded = True
        print("Model loaded successfully!")

    # ------------------------------------------------------------------
    # Chat interface
    # ------------------------------------------------------------------

    def chat(self, messages: List[Dict[str, Any]]) -> str:
        """
        Run a single chat-completion turn.

        Args:
            messages: Conversation history (system / user / assistant roles).
                      User content may be a string or a list of
                      ``{"type": "text"/"image", ...}`` dicts.

        Returns:
            The model's response text (decoded, special tokens stripped).
        """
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
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
            "repetition_penalty": self.repetition_penalty,
        }
        if self.do_sample:
            gen_kwargs["temperature"] = self.temperature

        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, **gen_kwargs)

        # Trim input tokens from generated output
        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]

        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        return output_text


# ---------------------------------------------------------------------------
# (Optional) OpenAI-compatible client for external API backends
# ---------------------------------------------------------------------------

class OpenAICompatibleClient:
    """
    Thin wrapper around an OpenAI-compatible chat API (e.g. vLLM, Ollama,
    text-generation-inference).  Provides the same ``chat(messages) -> str``
    interface.

    NOT used by default — included for future flexibility.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        model: str = "Qwen/Qwen2-VL-7B-Instruct",
        api_key: str = "EMPTY",
        max_tokens: int = 1024,
        temperature: float = 0.1,
    ):
        self.base_url = base_url
        self.model = model
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.temperature = temperature

    def chat(self, messages: List[Dict[str, Any]]) -> str:
        """Send messages to the API and return the response text."""
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError(
                "openai package required for OpenAICompatibleClient. "
                "Install it with: pip install openai"
            )

        client = OpenAI(base_url=self.base_url, api_key=self.api_key)

        # Convert content lists to strings for text-only APIs
        normalised = []
        for msg in messages:
            content = msg["content"]
            if isinstance(content, list):
                text_parts = [
                    p["text"] for p in content if isinstance(p, dict) and p.get("type") == "text"
                ]
                content = "\n".join(text_parts)
            normalised.append({"role": msg["role"], "content": content})

        response = client.chat.completions.create(
            model=self.model,
            messages=normalised,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        return response.choices[0].message.content
