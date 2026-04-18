from __future__ import annotations

import os
from typing import Any

import google.generativeai as genai

from utils.helpers import RetryConfig, retry_call, safe_json_loads


class GeminiClient:
    def __init__(self, api_key: str | None = None, model_name: str = "gemini-pro") -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is not set")

        genai.configure(api_key=self.api_key)
        self.model_name = model_name
        self._candidate_models = [
            model_name,
            "gemini-1.5-pro",
            "gemini-1.5-flash",
            "gemini-1.0-pro",
        ]
        self._model = self._build_model(self._candidate_models[0])

    def _build_model(self, model_name: str) -> genai.GenerativeModel:
        try:
            return genai.GenerativeModel(model_name=model_name)
        except Exception:  # noqa: BLE001
            # Fallback for environments where gemini-pro alias is unavailable.
            return genai.GenerativeModel(model_name="gemini-1.5-pro")

    def generate_text(self, prompt: str, temperature: float = 0.2, max_tokens: int = 2048) -> str:
        generation_config = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }

        def _call() -> str:
            last_error: Exception | None = None
            for candidate in self._candidate_models:
                try:
                    model = self._build_model(candidate)
                    response = model.generate_content(prompt, generation_config=generation_config)
                    text = getattr(response, "text", None)
                    if text:
                        self._model = model
                        self.model_name = candidate
                        return text
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    continue

            raise RuntimeError("Gemini returned empty response or all models failed") from last_error

        return retry_call(_call, RetryConfig(attempts=3, initial_delay_seconds=1.0, backoff_multiplier=2.0))

    def generate_json(self, prompt: str, default: Any) -> Any:
        instruction = (
            "Return ONLY valid JSON with no markdown fences.\n"
            "If uncertain, still return syntactically valid JSON.\n\n"
        )
        try:
            raw = self.generate_text(instruction + prompt)
            return safe_json_loads(raw, default)
        except Exception:  # noqa: BLE001
            return default

    def embed_text(self, text: str, model: str = "models/embedding-001") -> list[float]:
        def _call() -> list[float]:
            response = genai.embed_content(model=model, content=text)
            embedding = response.get("embedding")
            if not embedding:
                raise RuntimeError("Gemini embedding is empty")
            return embedding

        return retry_call(_call, RetryConfig(attempts=3, initial_delay_seconds=0.8, backoff_multiplier=1.8))

    def is_available(self) -> bool:
        try:
            _ = self.generate_text("Reply with: ok", temperature=0.0, max_tokens=8)
            return True
        except Exception:  # noqa: BLE001
            return False
