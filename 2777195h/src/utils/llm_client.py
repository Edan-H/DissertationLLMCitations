"""Reusable LLM client for OpenAI-compatible APIs."""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

from generate_multicond_openai import build_user_prompt


@dataclass(slots=True)
class ModelConfig:
    name: str  # e.g. "gpt-4o-mini", "mistral-small-latest"
    base_url: str  # e.g. "https://api.openai.com/v1"
    api_key_env: str  # env var name, e.g. "OPENAI_API_KEY"
    model_id: str  # model string sent to the API
    temperature: float = 0.7
    top_p: float = 1.0
    max_tokens: int = 900
    rate_limit_seconds: float = 0.3
    read_timeout: int = 180
    retries: int = 8
    backoff_seconds: float = 2.0


# Preset model configurations

OPENAI_GPT4O_MINI = ModelConfig(
    name="gpt-4o-mini",
    base_url="https://api.openai.com/v1",
    api_key_env="OPENAI_API_KEY",
    model_id="gpt-4o-mini",
)

MISTRAL_SMALL = ModelConfig(
    name="mistral-small",
    base_url="https://api.mistral.ai/v1",
    api_key_env="MISTRAL_API_KEY",
    model_id="mistral-small-latest",
)

OPENAI_GPT4O = ModelConfig(
    name="gpt-4o",
    base_url="https://api.openai.com/v1",
    api_key_env="OPENAI_API_KEY",
    model_id="gpt-4o",
)

QWEN3_OLLAMA = ModelConfig(
    name="qwen3",
    base_url="http://localhost:11434/v1",
    api_key_env="OLLAMA_API_KEY",
    model_id="qwen3:latest",
    rate_limit_seconds=0.0,
)

MODEL_REGISTRY: dict[str, ModelConfig] = {
    "gpt-4o": OPENAI_GPT4O,
    "gpt-4o-mini": OPENAI_GPT4O_MINI,
    "mistral-small": MISTRAL_SMALL,
    "qwen3": QWEN3_OLLAMA,
}


def load_model_config(name_or_path: str) -> ModelConfig:
    """Resolve a ModelConfig from the registry or a JSON file path."""
    if name_or_path in MODEL_REGISTRY:
        return MODEL_REGISTRY[name_or_path]
    path = Path(name_or_path)
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        return ModelConfig(**data)
    raise ValueError(
        f"Unknown model '{name_or_path}'. "
        f"Available: {list(MODEL_REGISTRY.keys())} or provide a JSON file path."
    )


# Rate limiter (same pattern as external_sources._RateLimiter)

class _RateLimiter:
    def __init__(self, delay_seconds: float) -> None:
        self.delay_seconds = max(0.0, delay_seconds)
        self._lock = threading.Lock()
        self._last = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last
            if elapsed < self.delay_seconds:
                time.sleep(self.delay_seconds - elapsed)
            self._last = time.monotonic()


# LLM Client

class LLMClient:
    """OpenAI-compatible chat completion client.

    Satisfies the ``GenerationHook`` protocol from ``builder.py``.
    """

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self._session = requests.Session()
        self._rate_limiter = _RateLimiter(config.rate_limit_seconds)
        api_key = os.environ.get(config.api_key_env)
        if not api_key:
            raise EnvironmentError(
                f"Environment variable {config.api_key_env} is required for model {config.name}"
            )
        self._api_key = api_key

    @property
    def model_name(self) -> str:
        return self.config.name

    def chat_completion(self, user_prompt: str) -> dict[str, Any]:
        """Send a chat completion request with retry logic."""
        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.config.model_id,
            "messages": [
                {"role": "system", "content": "You are a precise academic assistant. Do not invent citations."},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "max_tokens": self.config.max_tokens,
        }

        last_err: Exception | None = None
        for attempt in range(1, self.config.retries + 1):
            self._rate_limiter.wait()
            try:
                resp = self._session.post(
                    url, headers=headers, json=payload,
                    timeout=(20, self.config.read_timeout),
                )
                if resp.status_code in {429, 500, 502, 503, 504}:
                    wait = self.config.backoff_seconds * (2 ** (attempt - 1))
                    retry_after = resp.headers.get("Retry-After")
                    if retry_after and retry_after.isdigit():
                        wait = max(wait, float(retry_after))
                    time.sleep(min(wait, 60.0))
                    continue
                resp.raise_for_status()
                return resp.json()
            except requests.exceptions.ReadTimeout as exc:
                last_err = exc
                time.sleep(min(self.config.backoff_seconds * (2 ** (attempt - 1)), 60.0))
            except requests.exceptions.RequestException as exc:
                last_err = exc
                time.sleep(min(self.config.backoff_seconds * (2 ** (attempt - 1)), 60.0))

        raise RuntimeError(
            f"Chat completion for {self.config.name} failed after {self.config.retries} attempts: {last_err}"
        )

    def generate(self, prompt: dict[str, Any]) -> str:
        """Satisfy the ``GenerationHook`` protocol.

        Builds the user prompt from the prompt dict, calls chat_completion,
        and extracts the response text.
        """
        user_prompt = build_user_prompt(prompt)
        data = self.chat_completion(user_prompt)
        return data.get("choices", [{}])[0].get("message", {}).get("content", "")
