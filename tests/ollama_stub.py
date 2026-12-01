"""A tiny stand-in for the Ollama HTTP API, served on localhost.

It answers the three prompts notecast sends with deterministic, valid JSON,
so the examples and docs can run end to end without a model:

- summarise → a summary and keywords drawn from the note's words
- classify → each note goes to the theme whose name appears in its text,
  else to the first theme
- organize → the theme's notes split into two subtopics

Embeddings are bag-of-words hashes with `Tags:` weighted heavily, so notes
sharing tags are similar.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, ClassVar, Self

_WORD = re.compile(r"[a-zA-Z]{4,}")
_STOP = {"tags", "title", "note", "that", "this", "with", "from", "every", "then"}
_DIM = 1024


def _words(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP]


_TAGS = re.compile(r"^Tags:(.*)$", re.MULTILINE | re.IGNORECASE)


def _embed(text: str) -> list[float]:
    """Bag of words, with a note's `Tags:` weighted heavily, so that notes
    sharing tags come out close (as with a real embedding model)."""
    vec = [0.0] * _DIM
    weighted = [(w, 1.0) for w in _words(text)]
    for tags in _TAGS.findall(text):
        weighted += [(w, 6.0) for w in _WORD.findall(tags.lower())]
    for word, weight in weighted:
        vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % _DIM] += weight
    return vec


def _json_after(label: str, prompt: str) -> Any:
    """Parse the JSON document that follows `label` in a prompt."""
    start = prompt.index(label) + len(label)
    return json.JSONDecoder().raw_decode(prompt[start:].lstrip())[0]


def _answer(prompt: str) -> dict[str, Any]:
    if "--- NOTE ---" in prompt:
        note = prompt.split("--- NOTE ---", 1)[1].split("--- END ---", 1)[0]
        note = note.split("\n", 1)[1] if note.lstrip().startswith("Title:") else note
        words = list(dict.fromkeys(_words(note)))
        return {"summary": " ".join(words[:12]) + ".", "keywords": words[:5]}

    if "Notes to classify:" in prompt:
        themes = [t["name"] for t in _json_after("Available themes:", prompt)]
        notes = _json_after("Notes to classify:", prompt)
        out = {}
        for n in notes:
            words = set(_words(f"{n['title']} {n['summary']}"))
            out[n["id"]] = [t for t in themes if t.lower() in words][:3] or themes[:1]
        return out

    if '"subtopics"' in prompt:
        theme = re.search(r'Theme "([^"]+)"', prompt).group(1)
        notes = _json_after("notes:", prompt)
        half = (len(notes) + 1) // 2
        return {
            "subtopics": [
                {"name": f"{theme} A", "note_ids": [n["id"] for n in notes[:half]]},
                {"name": f"{theme} B", "note_ids": [n["id"] for n in notes[half:]]},
            ]
        }

    return {}


class _Handler(BaseHTTPRequestHandler):
    models: ClassVar[list[str]] = ["llama3.2:3b", "nomic-embed-text:latest"]

    def log_message(self, *args: Any) -> None:  # keep test output quiet
        pass

    def _send(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/api/tags":
            self._send({"models": [{"name": m} for m in self.models]})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/generate":
            self._send({"response": json.dumps(_answer(body["prompt"]))})
        elif self.path == "/api/embed":
            texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
            self._send({"embeddings": [_embed(t) for t in texts]})
        else:
            self._send({"error": "not found"}, 404)


class OllamaStub:
    def __init__(self) -> None:
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._server.shutdown()
        self._server.server_close()
