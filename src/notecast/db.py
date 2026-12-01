"""SQLite storage — notes, themes (DAG), config, vectors as JSON blobs."""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

DB_PATH_DEFAULT = "./notecast.db"

STATUSES = ("pending", "processed", "unclassified", "scanned", "organized", "failed")


def _db_path() -> str:
    return os.environ.get("NOTECAST_DB", DB_PATH_DEFAULT)


def connect(path: str | None = None) -> sqlite3.Connection:
    p = path or _db_path()
    conn = sqlite3.connect(p)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


# ── schema ──────────────────────────────────────────────────────────

SCHEMA = """
CREATE TABLE IF NOT EXISTS notes (
    id          TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    content     TEXT NOT NULL,
    summary     TEXT,
    topics      TEXT,           -- JSON list[str]
    vector      TEXT,           -- JSON list[float]
    status      TEXT NOT NULL DEFAULT 'pending',
    source_path TEXT,
    created_at  TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS themes (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    description TEXT,
    is_base     INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS theme_edges (
    child_id    TEXT NOT NULL REFERENCES themes(id) ON DELETE CASCADE,
    parent_id   TEXT NOT NULL REFERENCES themes(id) ON DELETE CASCADE,
    PRIMARY KEY (child_id, parent_id)
);

CREATE TABLE IF NOT EXISTS note_themes (
    note_id     TEXT NOT NULL REFERENCES notes(id) ON DELETE CASCADE,
    theme_id    TEXT NOT NULL REFERENCES themes(id) ON DELETE CASCADE,
    PRIMARY KEY (note_id, theme_id)
);

CREATE TABLE IF NOT EXISTS config (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pipeline_counters (
    name  TEXT PRIMARY KEY,
    count INTEGER NOT NULL DEFAULT 0
);
"""

# Migration N brings a database from user_version N-1 to N. Databases created
# before versioning existed report user_version 0 and are upgraded in place.
_MIGRATION_1 = """
-- full-text index now also covers LLM keywords (topics) and is only
-- re-indexed when indexed columns change (not on status/vector updates)
DROP TRIGGER IF EXISTS notes_ai;
DROP TRIGGER IF EXISTS notes_au;
DROP TRIGGER IF EXISTS notes_ad;
DROP TABLE IF EXISTS notes_fts;

CREATE VIRTUAL TABLE notes_fts
USING fts5(title, content, summary, topics, content='notes', content_rowid='rowid');

CREATE TRIGGER notes_ai AFTER INSERT ON notes BEGIN
    INSERT INTO notes_fts(rowid, title, content, summary, topics)
    VALUES (new.rowid, new.title, new.content, new.summary, new.topics);
END;

CREATE TRIGGER notes_au AFTER UPDATE OF title, content, summary, topics ON notes BEGIN
    INSERT INTO notes_fts(notes_fts, rowid, title, content, summary, topics)
    VALUES ('delete', old.rowid, old.title, old.content, old.summary, old.topics);
    INSERT INTO notes_fts(rowid, title, content, summary, topics)
    VALUES (new.rowid, new.title, new.content, new.summary, new.topics);
END;

CREATE TRIGGER notes_ad AFTER DELETE ON notes BEGIN
    INSERT INTO notes_fts(notes_fts, rowid, title, content, summary, topics)
    VALUES ('delete', old.rowid, old.title, old.content, old.summary, old.topics);
END;

INSERT INTO notes_fts(notes_fts) VALUES ('rebuild');

CREATE INDEX IF NOT EXISTS idx_notes_source_path ON notes(source_path);
CREATE INDEX IF NOT EXISTS idx_notes_status ON notes(status);
CREATE INDEX IF NOT EXISTS idx_note_themes_theme ON note_themes(theme_id);
"""

MIGRATIONS: list[str] = [_MIGRATION_1]
SCHEMA_VERSION = len(MIGRATIONS)


def schema_version(conn: sqlite3.Connection) -> int:
    return conn.execute("PRAGMA user_version").fetchone()[0]


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    current = schema_version(conn)
    if current > SCHEMA_VERSION:
        raise RuntimeError(
            f"database schema v{current} is newer than this notecast "
            f"(supports v{SCHEMA_VERSION}) — upgrade notecast"
        )
    for version in range(current + 1, SCHEMA_VERSION + 1):
        conn.executescript(
            "BEGIN;\n" + MIGRATIONS[version - 1] + f"\nPRAGMA user_version = {version};\nCOMMIT;"
        )
    # seed pipeline counters
    for name in ("classify_runs", "organize_runs", "consolidate_runs"):
        conn.execute(
            "INSERT OR IGNORE INTO pipeline_counters(name, count) VALUES (?, 0)",
            (name,),
        )
    conn.commit()


# ── helpers ─────────────────────────────────────────────────────────


def new_id() -> str:
    return uuid.uuid4().hex[:12]


# ── notes ───────────────────────────────────────────────────────────

# Column list without the (large) JSON vector, for queries that don't need it.
_NOTE_COLS = "id, title, content, summary, topics, status, source_path, NULL AS vector"


def _cols(with_vectors: bool, alias: str = "") -> str:
    if with_vectors:
        return f"{alias}*"
    return ", ".join(c if c.startswith("NULL") else f"{alias}{c}" for c in _NOTE_COLS.split(", "))


@dataclass
class Note:
    id: str
    title: str
    content: str
    summary: str | None = None
    topics: list[str] = field(default_factory=list)
    vector: list[float] = field(default_factory=list)
    status: str = "pending"
    source_path: str | None = None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> Note:
        return cls(
            id=row["id"],
            title=row["title"],
            content=row["content"],
            summary=row["summary"],
            topics=json.loads(row["topics"]) if row["topics"] else [],
            vector=json.loads(row["vector"]) if row["vector"] else [],
            status=row["status"],
            source_path=row["source_path"],
        )


def add_note(
    conn: sqlite3.Connection,
    title: str,
    content: str,
    source_path: str | None = None,
    *,
    commit: bool = True,
) -> str:
    nid = new_id()
    conn.execute(
        "INSERT INTO notes(id, title, content, source_path) VALUES (?,?,?,?)",
        (nid, title, content, source_path),
    )
    if commit:
        conn.commit()
    return nid


def get_note(conn: sqlite3.Connection, nid: str) -> Note | None:
    row = conn.execute("SELECT * FROM notes WHERE id=?", (nid,)).fetchone()
    return Note.from_row(row) if row else None


def get_note_by_source(conn: sqlite3.Connection, source_path: str) -> Note | None:
    row = conn.execute(
        f"SELECT {_cols(False)} FROM notes WHERE source_path=? ORDER BY created_at LIMIT 1",
        (source_path,),
    ).fetchone()
    return Note.from_row(row) if row else None


def upsert_note_from_source(
    conn: sqlite3.Connection, title: str, content: str, source_path: str, *, commit: bool = True
) -> tuple[str, str]:
    """Add a note for a file, or refresh the note already imported from it.

    Returns (note_id, action) where action is "added", "updated" or
    "unchanged". An updated note is re-queued (status=pending) with its
    derived data and theme assignments cleared.
    """
    existing = get_note_by_source(conn, source_path)
    if existing is None:
        return add_note(conn, title, content, source_path, commit=commit), "added"
    if existing.content == content and existing.title == title:
        return existing.id, "unchanged"
    update_note(
        conn,
        existing.id,
        title=title,
        content=content,
        summary=None,
        topics=None,
        vector=None,
        status="pending",
        commit=False,
    )
    clear_note_themes(conn, existing.id, commit=False)
    if commit:
        conn.commit()
    return existing.id, "updated"


def _fts_escape(query: str) -> str:
    """Turn free-text input into a literal FTS5 match expression.

    User queries may contain FTS5 operators/syntax (colons, quotes,
    AND/OR/NOT, unbalanced parens) that would otherwise raise a syntax
    error from SQLite. Quoting each token neutralizes all of that.
    """
    tokens = query.split()
    if not tokens:
        return '""'
    return " ".join('"' + t.replace('"', '""') + '"' for t in tokens)


def search_notes(
    conn: sqlite3.Connection, query: str, *, limit: int | None = None, with_vectors: bool = False
) -> list[Note]:
    sql = (
        f"SELECT {_cols(with_vectors, 'n.')} FROM notes n "
        "JOIN notes_fts f ON n.rowid=f.rowid "
        "WHERE notes_fts MATCH ? ORDER BY rank"
    )
    params: list[Any] = [_fts_escape(query)]
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)
    return [Note.from_row(r) for r in conn.execute(sql, params).fetchall()]


def find_notes(conn: sqlite3.Connection, query: str) -> list[Note]:
    """Resolve a user reference to notes: exact id, else title substring."""
    note = get_note(conn, query)
    if note:
        return [note]
    pattern = "%" + query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
    rows = conn.execute(
        f"SELECT {_cols(False)} FROM notes WHERE title LIKE ? ESCAPE '\\' ORDER BY created_at",
        (pattern,),
    ).fetchall()
    return [Note.from_row(r) for r in rows]


def list_notes(
    conn: sqlite3.Connection, status: str | None = None, *, with_vectors: bool = False
) -> list[Note]:
    cols = _cols(with_vectors)
    if status:
        rows = conn.execute(
            f"SELECT {cols} FROM notes WHERE status=? ORDER BY created_at", (status,)
        ).fetchall()
    else:
        rows = conn.execute(f"SELECT {cols} FROM notes ORDER BY created_at").fetchall()
    return [Note.from_row(r) for r in rows]


def update_note(conn: sqlite3.Connection, nid: str, *, commit: bool = True, **fields: Any) -> None:
    allowed = {"summary", "topics", "vector", "status", "title", "content"}
    sets, vals = [], []
    for k, v in fields.items():
        if k not in allowed:
            continue
        if k in ("topics", "vector") and v is not None:
            v = json.dumps(v)
        sets.append(f"{k}=?")
        vals.append(v)
    if not sets:
        return
    sets.append("updated_at=datetime('now')")
    vals.append(nid)
    conn.execute(f"UPDATE notes SET {','.join(sets)} WHERE id=?", vals)
    if commit:
        conn.commit()


def set_status(conn: sqlite3.Connection, from_statuses: tuple[str, ...], to_status: str) -> int:
    """Move every note in one of from_statuses to to_status. Returns count."""
    placeholders = ",".join("?" * len(from_statuses))
    cur = conn.execute(
        f"UPDATE notes SET status=?, updated_at=datetime('now') WHERE status IN ({placeholders})",
        (to_status, *from_statuses),
    )
    conn.commit()
    return cur.rowcount


def delete_note(conn: sqlite3.Connection, nid: str) -> None:
    conn.execute("DELETE FROM notes WHERE id=?", (nid,))
    conn.commit()


def status_counts(conn: sqlite3.Connection) -> dict[str, int]:
    rows = conn.execute("SELECT status, count(*) as cnt FROM notes GROUP BY status").fetchall()
    return {r["status"]: r["cnt"] for r in rows}


# ── themes ──────────────────────────────────────────────────────────


@dataclass
class Theme:
    id: str
    name: str
    description: str | None
    is_base: bool

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> Theme:
        return cls(
            id=row["id"],
            name=row["name"],
            description=row["description"],
            is_base=bool(row["is_base"]),
        )


def add_theme(
    conn: sqlite3.Connection,
    name: str,
    description: str | None = None,
    is_base: bool = False,
    parent_id: str | None = None,
) -> str:
    tid = new_id()
    conn.execute(
        "INSERT INTO themes(id, name, description, is_base) VALUES (?,?,?,?)",
        (tid, name, description, int(is_base)),
    )
    if parent_id:
        conn.execute(
            "INSERT INTO theme_edges(child_id, parent_id) VALUES (?,?)",
            (tid, parent_id),
        )
    conn.commit()
    return tid


def add_edge(conn: sqlite3.Connection, child_id: str, parent_id: str) -> None:
    conn.execute(
        "INSERT OR IGNORE INTO theme_edges(child_id, parent_id) VALUES (?,?)",
        (child_id, parent_id),
    )
    conn.commit()


def list_themes(conn: sqlite3.Connection) -> list[Theme]:
    rows = conn.execute("SELECT * FROM themes ORDER BY name").fetchall()
    return [Theme.from_row(r) for r in rows]


def get_theme_by_name(conn: sqlite3.Connection, name: str) -> Theme | None:
    row = conn.execute("SELECT * FROM themes WHERE lower(name)=lower(?)", (name,)).fetchone()
    return Theme.from_row(row) if row else None


def get_theme(conn: sqlite3.Connection, tid: str) -> Theme | None:
    row = conn.execute("SELECT * FROM themes WHERE id=?", (tid,)).fetchone()
    return Theme.from_row(row) if row else None


def delete_theme(conn: sqlite3.Connection, tid: str) -> None:
    conn.execute("DELETE FROM themes WHERE id=?", (tid,))
    conn.commit()


def theme_note_count(conn: sqlite3.Connection, tid: str) -> int:
    row = conn.execute(
        "SELECT count(*) as cnt FROM note_themes WHERE theme_id=?", (tid,)
    ).fetchone()
    return row["cnt"]


def theme_note_counts(conn: sqlite3.Connection) -> dict[str, int]:
    """Note count per theme id, for every theme (0 included), in one query."""
    rows = conn.execute(
        "SELECT t.id, count(nt.note_id) AS cnt FROM themes t "
        "LEFT JOIN note_themes nt ON nt.theme_id=t.id GROUP BY t.id"
    ).fetchall()
    return {r["id"]: r["cnt"] for r in rows}


def get_theme_notes(
    conn: sqlite3.Connection, tid: str, *, with_vectors: bool = False
) -> list[Note]:
    rows = conn.execute(
        f"SELECT {_cols(with_vectors, 'n.')} FROM notes n "
        "JOIN note_themes nt ON n.id=nt.note_id "
        "WHERE nt.theme_id=? ORDER BY n.created_at",
        (tid,),
    ).fetchall()
    return [Note.from_row(r) for r in rows]


def theme_parents(conn: sqlite3.Connection, tid: str) -> list[str]:
    rows = conn.execute("SELECT parent_id FROM theme_edges WHERE child_id=?", (tid,)).fetchall()
    return [r["parent_id"] for r in rows]


def theme_children(conn: sqlite3.Connection, tid: str) -> list[str]:
    rows = conn.execute("SELECT child_id FROM theme_edges WHERE parent_id=?", (tid,)).fetchall()
    return [r["child_id"] for r in rows]


def all_edges(conn: sqlite3.Connection) -> list[tuple[str, str]]:
    """Return (child_id, parent_id) pairs."""
    rows = conn.execute("SELECT child_id, parent_id FROM theme_edges").fetchall()
    return [(r["child_id"], r["parent_id"]) for r in rows]


# ── note <-> theme ──────────────────────────────────────────────────


def assign_note_theme(
    conn: sqlite3.Connection, note_id: str, theme_id: str, *, commit: bool = True
) -> None:
    conn.execute(
        "INSERT OR IGNORE INTO note_themes(note_id, theme_id) VALUES (?,?)",
        (note_id, theme_id),
    )
    if commit:
        conn.commit()


def unassign_note_theme(conn: sqlite3.Connection, note_id: str, theme_id: str) -> None:
    conn.execute(
        "DELETE FROM note_themes WHERE note_id=? AND theme_id=?",
        (note_id, theme_id),
    )
    conn.commit()


def clear_note_themes(conn: sqlite3.Connection, note_id: str, *, commit: bool = True) -> None:
    conn.execute("DELETE FROM note_themes WHERE note_id=?", (note_id,))
    if commit:
        conn.commit()


def note_theme_ids(conn: sqlite3.Connection, note_id: str) -> list[str]:
    rows = conn.execute("SELECT theme_id FROM note_themes WHERE note_id=?", (note_id,)).fetchall()
    return [r["theme_id"] for r in rows]


def note_theme_names(conn: sqlite3.Connection, note_ids: list[str]) -> dict[str, list[str]]:
    """Theme names per note id, in one query."""
    if not note_ids:
        return {}
    placeholders = ",".join("?" * len(note_ids))
    rows = conn.execute(
        "SELECT nt.note_id, t.name FROM note_themes nt "
        "JOIN themes t ON t.id=nt.theme_id "
        f"WHERE nt.note_id IN ({placeholders}) ORDER BY t.name",
        note_ids,
    ).fetchall()
    out: dict[str, list[str]] = {nid: [] for nid in note_ids}
    for r in rows:
        out[r["note_id"]].append(r["name"])
    return out


# ── config ──────────────────────────────────────────────────────────

DEFAULTS: dict[str, str] = {
    "ollama_url": "http://localhost:11434",
    "gen_model": "llama3.2:3b",
    "embed_model": "nomic-embed-text",
    "ollama_timeout": "120",
    "num_ctx": "8192",
    "max_note_chars": "12000",
    "classify_every": "10",
    "organize_after": "2",
    "consolidate_after": "3",
    "split_threshold": "15",
    "consolidate_min_notes": "3",
    "similar_threshold": "0.7",
    "language": "english",
    "context": "",
}


def _positive_int(value: str) -> None:
    if not value.isdigit() or int(value) < 1:
        raise ValueError("must be a positive integer")


def _non_negative_int(value: str) -> None:
    if not value.isdigit():
        raise ValueError("must be a non-negative integer (0 = Ollama default)")


def _unit_float(value: str) -> None:
    try:
        number = float(value)
    except ValueError:
        raise ValueError("must be a number between 0 and 1") from None
    if not 0.0 <= number <= 1.0:
        raise ValueError("must be a number between 0 and 1")


def _url(value: str) -> None:
    if not value.startswith(("http://", "https://")):
        raise ValueError("must start with http:// or https://")


def _non_empty(value: str) -> None:
    if not value.strip():
        raise ValueError("must not be empty")


def _any(value: str) -> None:
    return None


_VALIDATORS: dict[str, Callable[[str], None]] = {
    "ollama_url": _url,
    "gen_model": _non_empty,
    "embed_model": _non_empty,
    "ollama_timeout": _positive_int,
    "num_ctx": _non_negative_int,
    "max_note_chars": _positive_int,
    "classify_every": _positive_int,
    "organize_after": _positive_int,
    "consolidate_after": _positive_int,
    "split_threshold": _positive_int,
    "consolidate_min_notes": _positive_int,
    "similar_threshold": _unit_float,
    "language": _non_empty,
    "context": _any,
}
assert _VALIDATORS.keys() == DEFAULTS.keys()


class ConfigError(ValueError):
    pass


def validate_config(key: str, value: str) -> str:
    """Return the normalised value, or raise ConfigError."""
    if key not in _VALIDATORS:
        raise ConfigError(f"unknown config key '{key}' — valid keys: {', '.join(sorted(DEFAULTS))}")
    value = value.strip()
    try:
        _VALIDATORS[key](value)
    except ValueError as e:
        raise ConfigError(f"invalid value for {key}: {e}") from e
    return value


def get_config(conn: sqlite3.Connection, key: str) -> str:
    row = conn.execute("SELECT value FROM config WHERE key=?", (key,)).fetchone()
    if row:
        return row["value"]
    return DEFAULTS.get(key, "")


def get_int_config(conn: sqlite3.Connection, key: str) -> int:
    """Integer config value; falls back to the default if the stored value is bad."""
    value = get_config(conn, key)
    try:
        return int(value)
    except ValueError:
        return int(DEFAULTS[key])


def get_float_config(conn: sqlite3.Connection, key: str) -> float:
    """Float config value; falls back to the default if the stored value is bad."""
    try:
        return float(get_config(conn, key))
    except ValueError:
        return float(DEFAULTS[key])


def set_config(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO config(key, value) VALUES (?,?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, value),
    )
    conn.commit()


def all_config(conn: sqlite3.Connection) -> dict[str, str]:
    rows = conn.execute("SELECT key, value FROM config").fetchall()
    merged = dict(DEFAULTS)
    merged.update({r["key"]: r["value"] for r in rows})
    return merged


# ── pipeline counters ───────────────────────────────────────────────


def get_counter(conn: sqlite3.Connection, name: str) -> int:
    row = conn.execute("SELECT count FROM pipeline_counters WHERE name=?", (name,)).fetchone()
    return row["count"] if row else 0


def increment_counter(conn: sqlite3.Connection, name: str) -> int:
    conn.execute("UPDATE pipeline_counters SET count=count+1 WHERE name=?", (name,))
    conn.commit()
    return get_counter(conn, name)


def reset_counter(conn: sqlite3.Connection, name: str) -> None:
    conn.execute("UPDATE pipeline_counters SET count=0 WHERE name=?", (name,))
    conn.commit()
