"""Four-stage note pipeline: process → classify → organize → consolidate."""

from __future__ import annotations

import json
import math
import sqlite3
import sys
from typing import Any

from notecast import db
from notecast.llm import Ollama, OllamaError, OllamaUnavailable

# ── vector math (stdlib only) ──────────────────────────────────────


def cosine_sim(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def find_similar(
    target: list[float], notes: list[db.Note], k: int = 10, threshold: float = 0.3
) -> list[db.Note]:
    scored = [(n, cosine_sim(target, n.vector)) for n in notes if n.vector]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [n for n, s in scored[:k] if s >= threshold]


def cluster_notes(notes: list[db.Note], threshold: float = 0.55) -> list[list[db.Note]]:
    """Simple greedy agglomerative clustering by vector similarity."""
    if not notes:
        return []
    remaining = list(notes)
    clusters: list[list[db.Note]] = []
    while remaining:
        seed = remaining.pop(0)
        cluster = [seed]
        still_remaining = []
        for n in remaining:
            if seed.vector and n.vector and cosine_sim(seed.vector, n.vector) >= threshold:
                cluster.append(n)
            else:
                still_remaining.append(n)
        remaining = still_remaining
        clusters.append(cluster)
    return clusters


# ── LLM response validation ─────────────────────────────────────────


class LLMResponseError(ValueError):
    """The model returned JSON of the wrong shape."""


def _expect_dict(result: Any) -> dict[str, Any]:
    if not isinstance(result, dict):
        raise LLMResponseError(f"expected a JSON object, got {type(result).__name__}")
    return result


def _str_list(value: Any, *, allow_scalar: bool = True) -> list[str]:
    """Coerce a model-provided value into a list of non-empty strings."""
    if allow_scalar and isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [str(v).strip() for v in value if isinstance(v, (str, int, float)) and str(v).strip()]


# Errors that affect one note/batch/theme only. OllamaUnavailable is
# deliberately re-raised before this is caught: it aborts the stage.
_RECOVERABLE = (OllamaError, ValueError)  # JSONDecodeError ⊂ ValueError


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n[…truncated]"


def _log(verbose: bool, msg: str) -> None:
    if verbose:
        print(msg, file=sys.stderr)


# ── output schemas (Ollama structured outputs) ──────────────────────
#
# Small models often wrap or reshape JSON (e.g. {"notes": {...}}) even when
# the prompt shows the format. Passing a JSON schema makes Ollama constrain
# decoding to it. The parsers below still accept the common wrapped shapes,
# for servers that ignore the schema.

_SUMMARY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "keywords": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["summary", "keywords"],
}


def _classify_schema(themes: list[db.Theme], notes: list[db.Note]) -> dict[str, Any]:
    theme_list = {
        "type": "array",
        "items": {"type": "string", "enum": [t.name for t in themes]},
        "minItems": 1,
        "maxItems": 3,
    }
    return {
        "type": "object",
        "properties": {n.id: theme_list for n in notes},
        "required": [n.id for n in notes],
    }


def _organize_schema(notes: list[db.Note]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "subtopics": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "note_ids": {
                            "type": "array",
                            "items": {"type": "string", "enum": [n.id for n in notes]},
                        },
                    },
                    "required": ["name", "note_ids"],
                },
                "minItems": 2,
                "maxItems": 4,
            }
        },
        "required": ["subtopics"],
    }


def _classify_mapping(result: Any, note_ids: set[str]) -> dict[str, Any]:
    """Note id → theme name(s), from the expected object or a common variant:
    {"notes": {...}}, or a list of {"id": ..., "theme"/"themes": ...}."""
    if isinstance(result, dict) and not note_ids & result.keys():
        for key in ("notes", "classification", "classifications", "result"):
            if key in result:
                result = result[key]
                break
    if isinstance(result, list):
        mapping: dict[str, Any] = {}
        for item in result:
            if isinstance(item, dict) and isinstance(item.get("id"), str):
                mapping[item["id"]] = item.get("themes", item.get("theme", []))
        if not mapping:
            raise LLMResponseError("expected a JSON object, got a list without note ids")
        return mapping
    return _expect_dict(result)


# ── stage 1: process ───────────────────────────────────────────────


def _summarise_prompt(title: str, content: str, language: str, context: str) -> str:
    ctx = f"\nDomain context: {context}" if context else ""
    return (
        f"Analyse this note and return a JSON object with exactly two keys:\n"
        f'- "summary": a concise 2-3 sentence summary\n'
        f'- "keywords": a list of 3-8 keywords or key phrases\n'
        f"\nLanguage: {language}{ctx}\n"
        f"\n--- NOTE ---\nTitle: {title}\n\n{content}\n--- END ---\n"
        f"\nReturn ONLY valid JSON."
    )


def process_notes(conn: sqlite3.Connection, llm: Ollama, *, verbose: bool = False) -> int:
    """Process all pending notes: summarise + keywords + embed.

    Raises OllamaUnavailable (leaving the remaining notes pending) if Ollama
    goes away or a model is missing.
    """
    pending = db.list_notes(conn, status="pending")
    if not pending:
        return 0

    language = db.get_config(conn, "language")
    context = db.get_config(conn, "context")
    max_chars = db.get_int_config(conn, "max_note_chars")
    processed = 0

    for note in pending:
        _log(verbose, f"  processing: {note.title}")
        content = _truncate(note.content, max_chars)
        try:
            result = _expect_dict(
                llm.generate_json(
                    _summarise_prompt(note.title, content, language, context),
                    system="You are a note analysis assistant. Return only valid JSON.",
                    schema=_SUMMARY_SCHEMA,
                )
            )
            summary = result.get("summary", "")
            if not isinstance(summary, str):
                summary = "" if summary is None else json.dumps(summary)
            keywords = _str_list(result.get("keywords", []), allow_scalar=False)

            embed_text = f"{note.title} {content} {' '.join(keywords)}"
            vector = llm.embed(embed_text)

            db.update_note(
                conn, note.id, summary=summary, topics=keywords, vector=vector, status="processed"
            )
            processed += 1
        except OllamaUnavailable:
            raise
        except (*_RECOVERABLE, KeyError, IndexError, TypeError) as e:
            _log(verbose, f"  FAILED {note.title}: {e}")
            db.update_note(conn, note.id, status="failed")

    return processed


# ── classify ───────────────────────────────────────────────────────


def _classify_prompt(themes: list[db.Theme], notes: list[db.Note]) -> str:
    theme_list = json.dumps(
        [
            {"name": t.name, **({"description": t.description} if t.description else {})}
            for t in themes
        ],
        ensure_ascii=False,
        indent=1,
    )
    note_list = json.dumps(
        [{"id": n.id, "title": n.title, "summary": n.summary or ""} for n in notes],
        ensure_ascii=False,
        indent=1,
    )
    return (
        f"Available themes:\n{theme_list}\n\n"
        f"Notes to classify:\n{note_list}\n\n"
        f"For each note, pick the ONE theme that fits it best. Add a second or "
        f"third theme only if the note is clearly and substantially about that "
        f"theme too; most notes have exactly one. Return a JSON object mapping "
        f"note ids to lists of theme names. Use ONLY the theme names listed above.\n"
        f"Return ONLY valid JSON."
    )


def classify_notes(
    conn: sqlite3.Connection, llm: Ollama, *, batch_size: int = 20, verbose: bool = False
) -> int:
    """Assign processed notes to existing themes → status=scanned.

    Notes the model places in no valid theme become status=unclassified so
    they are not re-sent on every run; adding a theme re-queues them.
    """
    notes = db.list_notes(conn, status="processed")
    themes = db.list_themes(conn)
    if not notes or not themes:
        return 0

    theme_lookup = {t.name.lower(): t for t in themes}
    classified = 0
    for i in range(0, len(notes), batch_size):
        batch = notes[i : i + batch_size]
        _log(verbose, f"  classifying batch of {len(batch)}")

        try:
            result = _classify_mapping(
                llm.generate_json(
                    _classify_prompt(themes, batch),
                    system="You are a note classification assistant. Return only valid JSON.",
                    schema=_classify_schema(themes, batch),
                ),
                {n.id for n in batch},
            )
        except OllamaUnavailable:
            raise
        except _RECOVERABLE as e:
            _log(verbose, f"  classify batch failed: {e}")
            continue

        for note in batch:
            assigned = [
                theme_lookup[name.lower()]
                for name in _str_list(result.get(note.id, []))
                if name.lower() in theme_lookup
            ]
            for theme in assigned:
                db.assign_note_theme(conn, note.id, theme.id, commit=False)
            if assigned:
                db.update_note(conn, note.id, status="scanned", commit=False)
                classified += 1
            else:
                _log(verbose, f"  no valid theme for: {note.title}")
                db.update_note(conn, note.id, status="unclassified", commit=False)
        conn.commit()

    if classified:
        db.increment_counter(conn, "classify_runs")
    return classified


# ── organize ───────────────────────────────────────────────────────


def _organize_prompt(theme: db.Theme, notes: list[db.Note], existing_subtopics: list[str]) -> str:
    note_list = json.dumps(
        [{"id": n.id, "title": n.title, "summary": n.summary or n.content[:200]} for n in notes],
        ensure_ascii=False,
        indent=1,
    )
    reuse = ""
    if existing_subtopics:
        reuse = (
            f"Existing subtopics of this theme: {json.dumps(existing_subtopics)}. "
            f"Reuse these names where they fit; only add new ones for clearly "
            f"distinct sub-areas.\n\n"
        )
    return (
        f'Theme "{theme.name}" has {len(notes)} notes:\n{note_list}\n\n'
        f"{reuse}"
        f"These notes may cover distinct sub-areas. Propose 2-4 subtopic names "
        f"that would meaningfully subdivide this theme. For each subtopic, list "
        f"the ids of the notes that belong to it.\n\n"
        f'Return JSON: {{"subtopics": [{{"name": "...", "note_ids": ["..."]}}]}}\n'
        f"Return ONLY valid JSON."
    )


def _resolve_notes(
    refs: list[str], by_id: dict[str, db.Note], by_title: dict[str, list[db.Note]]
) -> list[db.Note]:
    """Map model references (ids, or unambiguous titles) to notes."""
    out: list[db.Note] = []
    for ref in refs:
        note = by_id.get(ref)
        if note is None:
            same_title = by_title.get(ref.lower(), [])
            note = same_title[0] if len(same_title) == 1 else None
        if note is not None and note not in out:
            out.append(note)
    return out


def organize_themes(conn: sqlite3.Connection, llm: Ollama, *, verbose: bool = False) -> int:
    """Split overloaded themes into subtopics → notes status=organized.

    A theme is (re)considered only when it holds newly classified notes.
    After a valid answer every one of its scanned notes becomes organized —
    including those the model left out of all subtopics — so the same theme
    is not re-split on every run.
    """
    threshold = db.get_int_config(conn, "split_threshold")
    themes = db.list_themes(conn)
    splits = 0

    for theme in themes:
        notes = db.get_theme_notes(conn, theme.id)
        scanned = [n for n in notes if n.status == "scanned"]
        if len(notes) < threshold or not scanned:
            continue

        _log(verbose, f"  organizing: {theme.name} ({len(notes)} notes)")
        children = {
            c.id: c
            for c in (db.get_theme(conn, cid) for cid in db.theme_children(conn, theme.id))
            if c
        }

        try:
            result = _expect_dict(
                llm.generate_json(
                    _organize_prompt(theme, notes, sorted(c.name for c in children.values())),
                    system="You are a knowledge organization assistant. Return only valid JSON.",
                    schema=_organize_schema(notes),
                )
            )
            subtopics = result.get("subtopics", [])
            if not isinstance(subtopics, list):
                raise LLMResponseError("'subtopics' is not a list")
        except OllamaUnavailable:
            raise
        except _RECOVERABLE as e:
            _log(verbose, f"  organize failed for {theme.name}: {e}")
            continue

        valid = [
            st
            for st in subtopics
            if isinstance(st, dict) and isinstance(st.get("name"), str) and st["name"].strip()
        ]
        by_id = {n.id: n for n in notes}
        by_title: dict[str, list[db.Note]] = {}
        for n in notes:
            by_title.setdefault(n.title.lower(), []).append(n)

        if len(valid) >= 2:
            for st in valid:
                st_name = st["name"].strip()
                if st_name.lower() == theme.name.lower():
                    continue
                existing = db.get_theme_by_name(conn, st_name)
                if existing and existing.id not in children:
                    # name taken by an unrelated theme — don't graft it here
                    _log(verbose, f"  skipped subtopic '{st_name}': theme exists elsewhere")
                    continue
                if existing:
                    st_id = existing.id
                else:
                    st_id = db.add_theme(conn, st_name, parent_id=theme.id)
                    children[st_id] = db.Theme(st_id, st_name, None, False)
                    splits += 1
                refs = _str_list(st.get("note_ids", st.get("titles", [])))
                for note in _resolve_notes(refs, by_id, by_title):
                    db.assign_note_theme(conn, note.id, st_id, commit=False)
        else:
            _log(verbose, f"  {theme.name}: no useful split proposed")

        for note in scanned:
            db.update_note(conn, note.id, status="organized", commit=False)
        conn.commit()

    if splits:
        db.increment_counter(conn, "organize_runs")
    return splits


# ── consolidate ────────────────────────────────────────────────────


def consolidate_themes(
    conn: sqlite3.Connection,
    *,
    cooccurrence_threshold: float = 0.5,
    min_notes: int | None = None,
    verbose: bool = False,
) -> dict[str, int]:
    """Structural pass — no LLM needed.

    - Detect co-occurrence: if ≥50% of derived theme A's notes also appear
      in a theme B at least as large, add a parent edge A→B. Base themes
      are never re-parented. A needs at least
      `min_notes` notes (config consolidate_min_notes): with one or two
      notes, a single shared note is "100% overlap" and links unrelated
      themes.
    - Prune empty non-base themes.
    """
    if min_notes is None:
        min_notes = db.get_int_config(conn, "consolidate_min_notes")
    themes = db.list_themes(conn)
    edges_added = 0
    pruned = 0

    # co-occurrence detection
    theme_notes: dict[str, set[str]] = {}
    for t in themes:
        rows = conn.execute("SELECT note_id FROM note_themes WHERE theme_id=?", (t.id,)).fetchall()
        theme_notes[t.id] = {r["note_id"] for r in rows}

    existing_edges = set(db.all_edges(conn))

    for t in themes:
        if t.is_base:  # your anchors: only you decide where they sit
            continue
        my_notes = theme_notes.get(t.id, set())
        if len(my_notes) < max(min_notes, 1):
            continue
        for other in themes:
            if other.id == t.id:
                continue
            other_notes = theme_notes.get(other.id, set())
            if len(other_notes) < len(my_notes):  # a parent is at least as broad
                continue
            overlap = len(my_notes & other_notes) / len(my_notes)
            if overlap >= cooccurrence_threshold:
                edge = (t.id, other.id)
                if edge not in existing_edges and not _would_cycle(
                    conn, child=t.id, parent=other.id
                ):
                    conn.execute(
                        "INSERT OR IGNORE INTO theme_edges(child_id, parent_id) VALUES (?,?)",
                        edge,
                    )
                    existing_edges.add(edge)
                    edges_added += 1
                    if verbose:
                        print(f"  edge: {t.name} → {other.name}", file=sys.stderr)

    # prune empty non-base themes
    for t in themes:
        if t.is_base:
            continue
        count = db.theme_note_count(conn, t.id)
        children = db.theme_children(conn, t.id)
        if count == 0 and not children:
            db.delete_theme(conn, t.id)
            pruned += 1
            if verbose:
                print(f"  pruned: {t.name}", file=sys.stderr)

    conn.commit()
    if edges_added or pruned:
        db.increment_counter(conn, "consolidate_runs")

    return {"edges_added": edges_added, "pruned": pruned}


def _would_cycle(conn: sqlite3.Connection, child: str, parent: str) -> bool:
    """BFS from parent upward — if we reach child, adding this edge cycles."""
    visited: set[str] = set()
    queue = [parent]
    while queue:
        current = queue.pop(0)
        if current == child:
            return True
        if current in visited:
            continue
        visited.add(current)
        queue.extend(db.theme_parents(conn, current))
    return False


# ── auto-scan ──────────────────────────────────────────────────────


def auto_scan(conn: sqlite3.Connection, llm: Ollama, *, verbose: bool = False) -> dict[str, Any]:
    """Run whichever pipeline stages are ready, in order."""
    report: dict[str, Any] = {}

    # always process pending first
    p = process_notes(conn, llm, verbose=verbose)
    report["processed"] = p

    # classify if enough processed notes
    classify_every = db.get_int_config(conn, "classify_every")
    counts = db.status_counts(conn)
    if counts.get("processed", 0) >= classify_every:
        c = classify_notes(conn, llm, verbose=verbose)
        report["classified"] = c
    else:
        report["classified"] = 0

    # organize if enough classify runs
    organize_after = db.get_int_config(conn, "organize_after")
    if db.get_counter(conn, "classify_runs") >= organize_after:
        o = organize_themes(conn, llm, verbose=verbose)
        report["splits"] = o
        db.reset_counter(conn, "classify_runs")
    else:
        report["splits"] = 0

    # consolidate if enough organize runs
    consolidate_after = db.get_int_config(conn, "consolidate_after")
    if db.get_counter(conn, "organize_runs") >= consolidate_after:
        r = consolidate_themes(conn, verbose=verbose)
        report["consolidate"] = r
        db.reset_counter(conn, "organize_runs")
    else:
        report["consolidate"] = {"edges_added": 0, "pruned": 0}

    return report
