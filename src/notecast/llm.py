"""Ollama LLM client — stdlib urllib, no SDK dependencies."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any


class OllamaError(Exception):
    """A single request failed (bad response, server error, ...)."""


class OllamaUnavailable(OllamaError):
    """Ollama cannot serve requests at all (unreachable, model not pulled).

    Pipeline stages abort on this instead of marking every remaining note
    as failed.
    """


def _normalise_model(name: str) -> str:
    return name if ":" in name else f"{name}:latest"


class Ollama:
    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        gen_model: str = "llama3.2:3b",
        embed_model: str = "nomic-embed-text",
        *,
        timeout: float = 120.0,
        num_ctx: int | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.gen_model = gen_model
        self.embed_model = embed_model
        self.timeout = timeout
        self.num_ctx = num_ctx

    # ── health ──────────────────────────────────────────────────────

    def _tags(self) -> list[str] | None:
        try:
            req = urllib.request.Request(f"{self.base_url}/api/tags")
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read())
        except (urllib.error.URLError, OSError, ValueError):
            return None
        return [m.get("name", "") for m in data.get("models", []) if isinstance(m, dict)]

    def ping(self) -> bool:
        return self._tags() is not None

    def missing_models(self) -> list[str]:
        """Configured models that are not pulled locally ([] if unreachable)."""
        tags = self._tags()
        if tags is None:
            return []
        have = {_normalise_model(t) for t in tags}
        return [
            m
            for m in dict.fromkeys((self.gen_model, self.embed_model))
            if _normalise_model(m) not in have
        ]

    # ── generate ────────────────────────────────────────────────────

    def generate(
        self,
        prompt: str,
        *,
        system: str = "",
        model: str | None = None,
        json_mode: bool = False,
        schema: dict[str, Any] | None = None,
    ) -> str:
        """One completion. `schema` (a JSON schema) constrains the output to
        it (Ollama structured outputs); `json_mode` only asks for any JSON."""
        body: dict[str, Any] = {
            "model": model or self.gen_model,
            "prompt": prompt,
            "stream": False,
        }
        if system:
            body["system"] = system
        if schema is not None:
            body["format"] = schema
        elif json_mode:
            body["format"] = "json"
        if self.num_ctx:
            body["options"] = {"num_ctx": self.num_ctx}

        data = self._post("/api/generate", body)
        return data["response"]

    def generate_json(
        self,
        prompt: str,
        *,
        system: str = "",
        model: str | None = None,
        schema: dict[str, Any] | None = None,
    ) -> Any:
        raw = self.generate(prompt, system=system, model=model, json_mode=True, schema=schema)
        return json.loads(raw)

    # ── embed ───────────────────────────────────────────────────────

    def embed(self, text: str, *, model: str | None = None) -> list[float]:
        data = self._post(
            "/api/embed",
            {
                "model": model or self.embed_model,
                "input": text,
            },
        )
        return data["embeddings"][0]

    def embed_batch(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        data = self._post(
            "/api/embed",
            {
                "model": model or self.embed_model,
                "input": texts,
            },
        )
        return data["embeddings"]

    # ── internal ────────────────────────────────────────────────────

    def _post(self, path: str, body: dict) -> dict:
        url = f"{self.base_url}{path}"
        payload = json.dumps(body).encode()
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")
            if e.code == 404:
                # Ollama answers 404 when the requested model is not pulled
                raise OllamaUnavailable(f"model '{body.get('model')}' not available: {msg}") from e
            raise OllamaError(f"HTTP {e.code}: {msg}") from e
        except urllib.error.URLError as e:
            raise OllamaUnavailable(
                f"Cannot reach Ollama at {self.base_url} — is it running?"
            ) from e
