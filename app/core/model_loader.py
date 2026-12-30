"""Model and tokenizer loader for causal language models.

Manages single-instance loading, device placement, decoder layer discovery,
and thread-safe locking so PyTorch forward hooks never collide across requests.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.config import settings

logger = logging.getLogger(__name__)


class ModelManager:
    """Thread-safe manager for the local Hugging Face causal language model."""

    def __init__(
        self,
        model_name: str = settings.model_name,
        device: str = settings.device,
    ) -> None:
        self.model_name = model_name
        self.device = self._resolve_device(device)
        self.model: Optional[Any] = None
        self.tokenizer: Optional[Any] = None
        self.loaded: bool = False
        self.loading_error: Optional[str] = None
        self.lock = threading.Lock()

    @staticmethod
    def _resolve_device(requested_device: str) -> str:
        """Resolve the execution device safely (defaults to CPU if CUDA unavailable)."""
        if requested_device == "cuda" and torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def load(self) -> None:
        """Load the model and tokenizer into memory once."""
        with self.lock:
            if self.loaded and self.model is not None and self.tokenizer is not None:
                return

            logger.info("Loading model '%s' on device '%s'...", self.model_name, self.device)
            self.loading_error = None
            try:
                dtype = torch.float16 if self.device == "cuda" else torch.float32
                tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token

                model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    torch_dtype=dtype,
                )
                model.to(self.device)
                model.eval()

                self.tokenizer = tokenizer
                self.model = model
                self.loaded = True
                logger.info(
                    "Model '%s' loaded successfully (%d decoder layers).",
                    self.model_name,
                    self.get_num_layers(),
                )
            except Exception as exc:
                self.loading_error = str(exc)
                self.loaded = False
                logger.exception("Failed to load model '%s': %s", self.model_name, exc)
                raise

    def ensure_loaded(self) -> None:
        """Ensure the model is loaded before running inference or extraction."""
        if not self.loaded or self.model is None or self.tokenizer is None:
            self.load()

    def get_decoder_layers(self) -> Any:
        """Return the list/ModuleList of transformer decoder layers."""
        if self.model is None:
            raise RuntimeError("Model is not loaded.")

        # Standard Hugging Face Qwen2 / Llama / Mistral / Gemma structure
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model.layers
        # GPT-2 / GPT-Neo style
        if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            return self.model.transformer.h
        # GPT-NeoX / Pythia style
        if hasattr(self.model, "gpt_neox") and hasattr(self.model.gpt_neox, "layers"):
            return self.model.gpt_neox.layers

        raise RuntimeError(
            f"Unsupported model architecture for layer access: {type(self.model).__name__}"
        )

    def get_num_layers(self) -> int:
        """Return the total number of decoder layers in the loaded model."""
        if not self.loaded or self.model is None:
            return 0
        return len(self.get_decoder_layers())

    def get_hidden_size(self) -> int:
        """Return the hidden dimension size of the loaded model."""
        if not self.loaded or self.model is None:
            return 0
        return int(getattr(self.model.config, "hidden_size", 0))

    def format_prompt(self, prompt: str) -> str:
        """Format a user prompt using the model's chat template when available."""
        if self.tokenizer is None:
            return prompt
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(
            self.tokenizer, "chat_template", None
        ):
            messages = [{"role": "user", "content": prompt}]
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return prompt

    def get_status(self) -> dict[str, Any]:
        """Return current model status and metadata."""
        return {
            "model_name": self.model_name,
            "loaded": self.loaded,
            "device": self.device,
            "num_layers": self.get_num_layers(),
            "hidden_size": self.get_hidden_size(),
            "error": self.loading_error,
        }


# Global shared model manager instance
model_manager = ModelManager()
