"""Using notecast from Python: build a knowledge graph and walk it.

    OLLAMA_URL=http://localhost:11434 python examples/library_usage.py

The CLI is a thin layer over three modules: `notecast.db` (SQLite storage),
`notecast.llm` (the Ollama client) and `notecast.pipeline` (the stages).
They are usable directly, but they are not a stable API yet: pin the
version if you build on them.
"""

import os
import sys
import tempfile
from pathlib import Path

from notecast import db, pipeline
from notecast.llm import Ollama, OllamaUnavailable

NOTES = {
    "Kubernetes pods": "Tags: tech. Pods share a network namespace; Deployments replace dead pods.",
    "Kubernetes services": "Tags: tech. Services give pods a stable IP and DNS name.",
    "Sprint retro": "Tags: work. Keep the demo; drop the Friday status meeting.",
    "Sourdough": "Tags: personal. Feed the starter 1:5:5, proof overnight in the fridge.",
}


def outline(conn, theme_id: str, depth: int = 0, seen: frozenset = frozenset()) -> None:
    """Print a theme, its notes and its subthemes as an indented outline."""
    theme = db.get_theme(conn, theme_id)
    notes = db.get_theme_notes(conn, theme_id)
    print(f"{'  ' * depth}- {theme.name} ({len(notes)})")
    for child in sorted(db.theme_children(conn, theme_id)):
        if child not in seen:  # the theme graph is a DAG; guard anyway
            outline(conn, child, depth + 1, seen | {theme_id})


def main() -> int:
    path = os.environ.get("NOTECAST_DB") or str(Path(tempfile.mkdtemp()) / "notecast.db")
    conn = db.connect(path)
    db.init_db(conn)  # creates or migrates the schema
    db.set_config(conn, "split_threshold", "2")

    llm = Ollama(base_url=os.environ.get("OLLAMA_URL", "http://localhost:11434"))
    if not llm.ping() or llm.missing_models():
        print("Ollama is not reachable, or the models are not pulled", file=sys.stderr)
        return 1

    for name in ("Tech", "Work", "Personal"):
        if not db.get_theme_by_name(conn, name):
            db.add_theme(conn, name, is_base=True)
    for title, content in NOTES.items():
        # source_path makes re-running this script idempotent
        db.upsert_note_from_source(conn, title, content, source_path=f"example:{title}")

    try:
        processed = pipeline.process_notes(conn, llm)
        classified = pipeline.classify_notes(conn, llm)
        splits = pipeline.organize_themes(conn, llm)
    except OllamaUnavailable as e:  # stops the stage; notes stay queued
        print(f"stopped: {e}", file=sys.stderr)
        return 1
    print(f"processed {processed}, classified {classified}, new subthemes {splits}")

    roots = [t.id for t in db.list_themes(conn) if not db.theme_parents(conn, t.id)]
    for root in roots:
        outline(conn, root)

    pods = next(n for n in db.list_notes(conn) if n.title == "Kubernetes pods")
    pods = db.get_note(conn, pods.id)  # get_note loads the embedding
    others = [n for n in db.list_notes(conn, with_vectors=True) if n.id != pods.id]
    similar = pipeline.find_similar(pods.vector, others, k=2)
    print("closest to 'Kubernetes pods':", [n.title for n in similar])
    return 0


if __name__ == "__main__":
    sys.exit(main())
