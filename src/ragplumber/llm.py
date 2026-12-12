"""A minimal OpenAI-compatible chat client (works with OpenAI, Ollama, vLLM, LM Studio and many hosted APIs)."""

from __future__ import annotations

import os
import time

import httpx


class OpenAICompatibleLLM:
    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key_env: str | None = "OPENAI_API_KEY",
        temperature: float = 0.0,
        max_tokens: int = 512,
        pause: float = 0.0,
        timeout: float = 120.0,
        retries: int = 3,
    ):
        if not model:
            raise ValueError("llm.model is empty")
        self.model = self.model_id = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip(
            "/"
        )
        self.api_key = os.environ.get(api_key_env, "") if api_key_env else ""
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.pause = pause
        self.retries = retries
        self._client = httpx.Client(timeout=timeout)

    def complete(self, system: str, user: str, max_new_tokens: int | None = None) -> str:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": self.temperature,
            "max_tokens": max_new_tokens or self.max_tokens,
        }
        for attempt in range(self.retries):
            try:
                r = self._client.post(f"{self.base_url}/chat/completions", json=body, headers=headers)
                if r.status_code in (429, 500, 502, 503, 504) and attempt < self.retries - 1:
                    time.sleep(2**attempt * 2)
                    continue
                if r.is_error:
                    raise httpx.HTTPStatusError(
                        f"{r.status_code} from {self.base_url} for model {self.model!r}: {r.text[:300]}",
                        request=r.request,
                        response=r,
                    )
                if self.pause:
                    time.sleep(self.pause)
                return r.json()["choices"][0]["message"]["content"] or ""
            except httpx.TransportError:
                if attempt == self.retries - 1:
                    raise
                time.sleep(2**attempt * 2)
        raise RuntimeError("unreachable")
