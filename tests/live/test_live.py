"""notecast against a real Ollama: every stage, the examples, and the
failure modes. Skipped unless NOTECAST_LIVE_OLLAMA_URL is set; start a
server with `scripts/live/ollama.sh start`, then

    NOTECAST_LIVE_OLLAMA_URL=http://127.0.0.1:11434 uv run pytest tests/live -m live

The models are small, so the assertions check what any working model must
get right (valid structure, obvious answers), not exact wording.
NOTECAST_LIVE_GEN_MODEL / NOTECAST_LIVE_EMBED_MODEL pick other models.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from notecast import db, pipeline
from notecast.llm import Ollama, OllamaUnavailable

URL = os.environ.get("NOTECAST_LIVE_OLLAMA_URL", "")
GEN = os.environ.get("NOTECAST_LIVE_GEN_MODEL", db.DEFAULTS["gen_model"])
EMBED = os.environ.get("NOTECAST_LIVE_EMBED_MODEL", db.DEFAULTS["embed_model"])
ROOT = Path(__file__).resolve().parents[2]
NOTES = ROOT / "examples" / "notes"

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not URL, reason="set NOTECAST_LIVE_OLLAMA_URL to run live tests"),
]


@pytest.fixture(scope="module")
def llm():
    client = Ollama(base_url=URL, gen_model=GEN, embed_model=EMBED, num_ctx=8192)
    assert client.ping(), f"no Ollama at {URL}"
    assert not client.missing_models(), f"pull first: {client.missing_models()}"
    return client


@pytest.fixture(scope="module")
def graph(llm, tmp_path_factory):
    """The sample notes taken through process and classify, once per module."""
    conn = db.connect(str(tmp_path_factory.mktemp("live") / "notecast.db"))
    db.init_db(conn)
    db.add_theme(conn, "Tech", "software, infrastructure, tools", is_base=True)
    db.add_theme(conn, "Work", "planning, process, operations", is_base=True)
    db.add_theme(conn, "Personal", "hobbies, health, home", is_base=True)
    for path in sorted(NOTES.rglob("*.md")):
        if path.name != "README.md":
            title = path.read_text().splitlines()[0].lstrip("# ")
            db.upsert_note_from_source(conn, title, path.read_text(), str(path))
    processed = pipeline.process_notes(conn, llm)
    classified = pipeline.classify_notes(conn, llm)
    return conn, processed, classified


def _themes_of(conn, title: str) -> list[str]:
    note = next(n for n in db.list_notes(conn) if n.title == title)
    return db.note_theme_names(conn, [note.id])[note.id]


def test_process_gives_every_note_a_summary_keywords_and_embedding(graph):
    conn, processed, _ = graph
    assert processed == 8
    for note in db.list_notes(conn, with_vectors=True):
        assert note.summary and len(note.summary) > 20, note.title
        assert 1 <= len(note.topics) <= 12, note.title
        assert len(note.vector) > 100, note.title


def test_classify_answers_in_the_schema_for_every_note(graph):
    conn, _, classified = graph
    assert classified == 8
    assert db.status_counts(conn) == {"scanned": 8}


@pytest.mark.parametrize(
    ("title", "theme", "wrong"),
    [
        ("Kubernetes pods", "Tech", "Personal"),
        ("SQLite full-text search", "Tech", "Personal"),
        ("Sourdough notes", "Personal", "Tech"),
        ("Half-marathon running plan", "Personal", "Tech"),
        ("On-call handbook", "Work", "Personal"),
    ],
)
def test_obvious_notes_land_in_the_obvious_theme(graph, title, theme, wrong):
    conn, _, _ = graph
    themes = _themes_of(conn, title)
    assert theme in themes
    assert wrong not in themes


def test_no_base_theme_is_a_catch_all(graph):
    conn, _, _ = graph
    counts = db.theme_note_counts(conn)
    for theme in db.list_themes(conn):
        assert counts[theme.id] < 8, f"{theme.name} is on every note"


def test_similar_notes_pass_the_threshold_and_unrelated_ones_do_not(graph):
    conn, _, _ = graph
    notes = db.list_notes(conn, with_vectors=True)
    pods = next(n for n in notes if n.title == "Kubernetes pods")
    others = [n for n in notes if n.id != pods.id]
    similar = pipeline.find_similar(
        pods.vector, others, k=5, threshold=float(db.DEFAULTS["similar_threshold"])
    )
    assert [n.title for n in similar] == ["Kubernetes networking"]


def test_organize_returns_valid_subtopics(graph, llm):
    conn, _, _ = graph
    db.set_config(conn, "split_threshold", "3")
    pipeline.organize_themes(conn, llm)
    for theme in db.list_themes(conn):
        if not theme.is_base:
            continue
        notes = db.get_theme_notes(conn, theme.id)
        for child_id in db.theme_children(conn, theme.id):
            child = db.get_theme(conn, child_id)
            assert child.name.strip() and child.name.lower() != theme.name.lower()
        if len(notes) >= 3:  # considered for splitting: no longer "scanned"
            assert {n.status for n in notes} == {"organized"}, theme.name


def test_missing_model_is_unavailable_not_failed(tmp_path):
    conn = db.connect(str(tmp_path / "x.db"))
    db.init_db(conn)
    nid = db.add_note(conn, "T", "content")
    llm = Ollama(base_url=URL, gen_model="notecast-no-such-model:1b", embed_model=EMBED)
    assert llm.missing_models() == ["notecast-no-such-model:1b"]
    with pytest.raises(OllamaUnavailable):
        pipeline.process_notes(conn, llm)
    assert db.get_note(conn, nid).status == "pending"


@pytest.mark.parametrize("script", sorted((ROOT / "examples").glob("*.sh")), ids=lambda p: p.name)
def test_example_runs_against_real_ollama(script, tmp_path):
    env = dict(
        os.environ,
        OLLAMA_URL=URL,
        NOTECAST=f"{sys.executable} -m notecast",
        NOTECAST_DB=str(tmp_path / "notecast.db"),
    )
    if GEN != db.DEFAULTS["gen_model"]:
        subprocess.run(
            [sys.executable, "-m", "notecast", "config", "set", "gen_model", GEN],
            env=env,
            check=True,
            capture_output=True,
        )
    result = subprocess.run(
        ["bash", str(script)], env=env, capture_output=True, text=True, timeout=900, check=False
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    assert "failed       0" in result.stdout
