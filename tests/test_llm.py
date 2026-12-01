from __future__ import annotations

import io
import json
import urllib.error

import pytest

from notecast.llm import Ollama, OllamaError, OllamaUnavailable


class _FakeResponse:
    def __init__(self, payload: dict):
        self._body = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self._body


def test_ping_true_when_reachable(monkeypatch):
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=5: _FakeResponse({}))
    assert Ollama().ping() is True


def test_ping_false_on_url_error(monkeypatch):
    def raise_error(req, timeout=5):
        raise urllib.error.URLError("no route")

    monkeypatch.setattr("urllib.request.urlopen", raise_error)
    assert Ollama().ping() is False


def test_generate_returns_response_text(monkeypatch):
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=120: _FakeResponse({"response": "hello"}),
    )
    assert Ollama().generate("prompt") == "hello"


def test_generate_json_parses_response(monkeypatch):
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=120: _FakeResponse({"response": '{"a": 1}'}),
    )
    assert Ollama().generate_json("prompt") == {"a": 1}


def test_embed_returns_first_vector(monkeypatch):
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=120: _FakeResponse({"embeddings": [[1.0, 2.0]]}),
    )
    assert Ollama().embed("text") == [1.0, 2.0]


def test_embed_batch_returns_all_vectors(monkeypatch):
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=120: _FakeResponse({"embeddings": [[1.0], [2.0]]}),
    )
    assert Ollama().embed_batch(["a", "b"]) == [[1.0], [2.0]]


def test_post_raises_ollama_error_on_http_error(monkeypatch):
    def raise_http_error(req, timeout=120):
        raise urllib.error.HTTPError("http://x", 500, "boom", {}, io.BytesIO(b"server exploded"))

    monkeypatch.setattr("urllib.request.urlopen", raise_http_error)
    with pytest.raises(OllamaError, match="HTTP 500"):
        Ollama().generate("prompt")


def test_post_raises_ollama_error_on_url_error(monkeypatch):
    def raise_url_error(req, timeout=120):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", raise_url_error)
    with pytest.raises(OllamaError, match="Cannot reach Ollama"):
        Ollama().generate("prompt")


def test_base_url_trailing_slash_is_stripped():
    client = Ollama(base_url="http://localhost:11434/")
    assert client.base_url == "http://localhost:11434"


def test_missing_models_reports_unpulled(monkeypatch):
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=5: _FakeResponse(
            {"models": [{"name": "nomic-embed-text:latest"}, {"name": "other:7b"}]}
        ),
    )
    assert Ollama().missing_models() == ["llama3.2:3b"]


def test_missing_models_empty_when_unreachable(monkeypatch):
    def raise_error(req, timeout=5):
        raise urllib.error.URLError("no route")

    monkeypatch.setattr("urllib.request.urlopen", raise_error)
    assert Ollama().missing_models() == []


def test_url_error_is_unavailable(monkeypatch):
    def raise_url_error(req, timeout=120):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", raise_url_error)
    with pytest.raises(OllamaUnavailable):
        Ollama().generate("prompt")


def test_http_404_is_unavailable_but_500_is_not(monkeypatch):
    def raise_404(req, timeout=120):
        raise urllib.error.HTTPError("http://x", 404, "nf", {}, io.BytesIO(b"model not found"))

    monkeypatch.setattr("urllib.request.urlopen", raise_404)
    with pytest.raises(OllamaUnavailable, match="not available"):
        Ollama().generate("prompt")

    def raise_500(req, timeout=120):
        raise urllib.error.HTTPError("http://x", 500, "x", {}, io.BytesIO(b"boom"))

    monkeypatch.setattr("urllib.request.urlopen", raise_500)
    with pytest.raises(OllamaError) as exc:
        Ollama().generate("prompt")
    assert not isinstance(exc.value, OllamaUnavailable)


def test_generate_sends_num_ctx_and_uses_timeout(monkeypatch):
    seen = {}

    def fake(req, timeout):
        seen["body"] = json.loads(req.data)
        seen["timeout"] = timeout
        return _FakeResponse({"response": "ok"})

    monkeypatch.setattr("urllib.request.urlopen", fake)
    Ollama(num_ctx=8192, timeout=30).generate("p")
    assert seen == {
        "body": {
            "model": "llama3.2:3b",
            "prompt": "p",
            "stream": False,
            "options": {"num_ctx": 8192},
        },
        "timeout": 30,
    }


def test_generate_json_sends_schema_as_format(monkeypatch):
    seen = {}

    def fake(req, timeout):
        seen["body"] = json.loads(req.data)
        return _FakeResponse({"response": "{}"})

    monkeypatch.setattr("urllib.request.urlopen", fake)
    schema = {"type": "object"}
    Ollama().generate_json("p", schema=schema)
    assert seen["body"]["format"] == schema
    Ollama().generate_json("p")
    assert seen["body"]["format"] == "json"
