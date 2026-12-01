from __future__ import annotations

import pytest

from notecast import cli, db


def invoke(runner, *args, **kwargs):
    return runner.invoke(cli.cli, list(args), **kwargs)


@pytest.fixture(autouse=True)
def _models_pulled(monkeypatch):
    """Never hit a real Ollama for the model check in CLI tests."""
    monkeypatch.setattr("notecast.llm.Ollama.missing_models", lambda self: [])


# ── add / add-batch ─────────────────────────────────────────────────


def test_add_note_from_file(runner, cli_env, tmp_path):
    f = tmp_path / "note.md"
    f.write_text("# My Title\n\nbody text")
    result = invoke(runner, "add", str(f))
    assert result.exit_code == 0
    assert "My Title" in result.output


def test_add_rejects_directory_path(runner, cli_env, tmp_path):
    d = tmp_path / "adir"
    d.mkdir()
    result = invoke(runner, "add", str(d))
    assert result.exit_code != 0


def test_add_process_reports_unreachable_ollama(runner, cli_env, tmp_path, monkeypatch):
    f = tmp_path / "note.md"
    f.write_text("content, no heading")
    monkeypatch.setattr("notecast.llm.Ollama.ping", lambda self: False)
    result = invoke(runner, "add", str(f), "--process")
    assert result.exit_code == 1
    assert "cannot reach Ollama" in result.output


def test_add_batch_dry_run_counts_matching_files(runner, cli_env, tmp_path):
    (tmp_path / "a.md").write_text("# A")
    (tmp_path / "b.txt").write_text("b body")
    (tmp_path / "c.png").write_bytes(b"\x89PNG")
    result = invoke(runner, "add-batch", str(tmp_path), "--dry-run")
    assert result.exit_code == 0
    assert "would add 2 note(s)" in result.output


def test_add_batch_handles_whitespace_after_comma_in_ext(runner, cli_env, tmp_path):
    (tmp_path / "a.md").write_text("# A")
    (tmp_path / "b.txt").write_text("b body")
    result = invoke(runner, "add-batch", str(tmp_path), "--ext", ".md, .txt", "--dry-run")
    assert result.exit_code == 0
    assert "would add 2 note(s)" in result.output


def test_add_batch_excludes_glob_patterns(runner, cli_env, tmp_path):
    (tmp_path / "a.md").write_text("# A")
    (tmp_path / "README.md").write_text("# R")
    result = invoke(runner, "add-batch", str(tmp_path), "--dry-run", "-x", "README.md")
    assert result.exit_code == 0
    assert "would add 1 note(s), skipped 1" in result.output


# ── status ──────────────────────────────────────────────────────────


def test_status_shows_zero_notes_initially(runner, cli_env):
    result = invoke(runner, "status")
    assert result.exit_code == 0
    assert "notes: 0" in result.output


def test_version_matches_package_metadata(runner):
    import notecast

    result = invoke(runner, "--version")
    assert result.exit_code == 0
    assert notecast.__version__ in result.output


# ── theme ───────────────────────────────────────────────────────────


def test_theme_add_and_list(runner, cli_env):
    result = invoke(runner, "theme", "add", "Tech", "--base")
    assert result.exit_code == 0
    result = invoke(runner, "theme", "list")
    assert "Tech" in result.output
    assert "[base]" in result.output


def test_theme_add_duplicate_name_fails_gracefully(runner, cli_env):
    invoke(runner, "theme", "add", "Tech")
    result = invoke(runner, "theme", "add", "Tech")
    assert result.exit_code == 1
    assert "already exists" in result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)


def test_theme_add_with_unknown_parent_errors(runner, cli_env):
    result = invoke(runner, "theme", "add", "Child", "--parent", "NoSuchParent")
    assert result.exit_code == 1
    assert "not found" in result.output


def test_theme_remove(runner, cli_env):
    invoke(runner, "theme", "add", "Tech")
    result = invoke(runner, "theme", "remove", "Tech")
    assert result.exit_code == 0
    result = invoke(runner, "theme", "list")
    assert "no themes" in result.output


def test_theme_remove_missing_theme(runner, cli_env):
    result = invoke(runner, "theme", "remove", "Ghost")
    assert "not found" in result.output


def test_theme_list_shows_parent(runner, cli_env):
    invoke(runner, "theme", "add", "Parent", "--base")
    invoke(runner, "theme", "add", "Child", "--parent", "Parent")
    result = invoke(runner, "theme", "list")
    assert "Child" in result.output
    assert "← Parent" in result.output


# ── delete ──────────────────────────────────────────────────────────


def test_delete_no_match(runner, cli_env):
    result = invoke(runner, "delete", "nothing")
    assert "no match" in result.output


def test_delete_multiple_matches_lists_them(runner, cli_env, tmp_path):
    (tmp_path / "a.md").write_text("# Kubernetes A")
    (tmp_path / "b.md").write_text("# Kubernetes B")
    invoke(runner, "add", str(tmp_path / "a.md"))
    invoke(runner, "add", str(tmp_path / "b.md"))
    result = invoke(runner, "delete", "kubernetes")
    assert "multiple matches" in result.output


def test_delete_single_match_confirms_and_deletes(runner, cli_env, tmp_path):
    f = tmp_path / "note.md"
    f.write_text("# Unique Title")
    invoke(runner, "add", str(f))
    result = invoke(runner, "delete", "Unique Title", input="y\n")
    assert "deleted" in result.output
    conn = db.connect(str(cli_env))
    assert db.list_notes(conn) == []


# ── scan ────────────────────────────────────────────────────────────


def test_scan_reports_unreachable_ollama(runner, cli_env, monkeypatch):
    monkeypatch.setattr("notecast.llm.Ollama.ping", lambda self: False)
    result = invoke(runner, "scan", "--stage", "process")
    assert result.exit_code == 1
    assert "cannot reach Ollama" in result.output


def test_scan_process_stage(runner, cli_env, tmp_path, monkeypatch):
    f = tmp_path / "note.md"
    f.write_text("content")
    invoke(runner, "add", str(f))
    monkeypatch.setattr("notecast.llm.Ollama.ping", lambda self: True)
    monkeypatch.setattr(
        "notecast.llm.Ollama.generate_json",
        lambda self, prompt, **kw: {"summary": "s", "keywords": ["k"]},
    )
    monkeypatch.setattr("notecast.llm.Ollama.embed", lambda self, text, **kw: [0.1, 0.2])
    result = invoke(runner, "scan", "--stage", "process")
    assert result.exit_code == 0
    assert "processed 1" in result.output


def test_scan_consolidate_stage_needs_no_ollama(runner, cli_env, monkeypatch):
    # consolidate never calls Ollama — ping should not even be consulted
    monkeypatch.setattr(
        "notecast.llm.Ollama.ping",
        lambda self: (_ for _ in ()).throw(AssertionError("ping should not be called")),
    )
    result = invoke(runner, "scan", "--stage", "consolidate")
    assert result.exit_code == 0


# ── search --similar ────────────────────────────────────────────────


def test_search_similar_shows_related_notes(runner, cli_env, tmp_path):
    (tmp_path / "a.md").write_text("# Target Note")
    (tmp_path / "b.md").write_text("# Other Note")
    invoke(runner, "add", str(tmp_path / "a.md"))
    invoke(runner, "add", str(tmp_path / "b.md"))
    conn = db.connect(str(cli_env))
    notes = db.list_notes(conn)
    for n in notes:
        db.update_note(conn, n.id, vector=[1.0, 0.0], status="processed")
    result = invoke(runner, "search", "Target Note", "--similar")
    assert result.exit_code == 0
    assert "similar to" in result.output


# ── graph ───────────────────────────────────────────────────────────


def test_graph_no_themes(runner, cli_env):
    result = invoke(runner, "graph")
    assert result.exit_code == 0
    assert "no themes to graph" in result.output


def test_graph_missing_dot_executable_reports_friendly_error(
    runner, cli_env, monkeypatch, tmp_path
):
    invoke(runner, "theme", "add", "Tech", "--base")
    monkeypatch.setenv("PATH", "")  # hide the `dot` executable, if present
    with runner.isolated_filesystem(temp_dir=tmp_path):
        result = invoke(runner, "graph")
    assert result.exit_code == 1
    assert "graphviz" in result.output.lower()


# ── search ──────────────────────────────────────────────────────────


def test_search_no_results(runner, cli_env):
    result = invoke(runner, "search", "nothing")
    assert result.exit_code == 0
    assert "no results" in result.output


def test_search_finds_note(runner, cli_env, tmp_path):
    f = tmp_path / "note.md"
    f.write_text("# Kubernetes Basics\n\npods and services")
    invoke(runner, "add", str(f))
    result = invoke(runner, "search", "kubernetes")
    assert result.exit_code == 0
    assert "Kubernetes Basics" in result.output


@pytest.mark.parametrize("query", ["port:8080", 'bad"query', "trailing AND"])
def test_search_does_not_crash_on_special_characters(runner, cli_env, query):
    result = invoke(runner, "search", query)
    assert result.exit_code == 0


# ── config ──────────────────────────────────────────────────────────


def test_config_get_all_defaults(runner, cli_env):
    result = invoke(runner, "config", "get")
    assert result.exit_code == 0
    assert "ollama_url" in result.output


def test_config_set_and_get(runner, cli_env):
    invoke(runner, "config", "set", "gen_model", "mistral:7b")
    result = invoke(runner, "config", "get", "gen_model")
    assert "mistral:7b" in result.output


# ── retry-failed / reset ────────────────────────────────────────────


def test_retry_failed_requeues_notes(runner, cli_env, tmp_path):
    f = tmp_path / "note.md"
    f.write_text("content")
    invoke(runner, "add", str(f))
    conn = db.connect(str(cli_env))
    note_id = db.list_notes(conn)[0].id
    db.update_note(conn, note_id, status="failed")
    result = invoke(runner, "retry-failed")
    assert "re-enqueued 1 note(s)" in result.output
    assert db.get_note(conn, note_id).status == "pending"


def test_reset_full_deletes_everything(runner, cli_env, tmp_path):
    f = tmp_path / "note.md"
    f.write_text("content")
    invoke(runner, "add", str(f))
    invoke(runner, "theme", "add", "Base", "--base")
    result = invoke(runner, "reset", "--full", input="y\n")
    assert result.exit_code == 0
    assert "full reset complete" in result.output
    conn = db.connect(str(cli_env))
    assert db.list_notes(conn) == []


def test_reset_soft_requeues_scanned_notes(runner, cli_env, tmp_path):
    f = tmp_path / "note.md"
    f.write_text("content")
    invoke(runner, "add", str(f))
    conn = db.connect(str(cli_env))
    note_id = db.list_notes(conn)[0].id
    db.update_note(conn, note_id, status="scanned")
    result = invoke(runner, "reset")
    assert "soft reset" in result.output
    assert db.get_note(conn, note_id).status == "processed"


# ── fixes: dedupe, delete by id, config validation, outages ─────────


def test_add_same_file_twice_does_not_duplicate(runner, cli_env, tmp_path):
    f = tmp_path / "note.md"
    f.write_text("# Note\n\nbody")
    invoke(runner, "add", str(f))
    result = invoke(runner, "add", str(f))
    assert "unchanged" in result.output
    conn = db.connect(str(cli_env))
    assert len(db.list_notes(conn)) == 1


def test_add_changed_file_updates_and_requeues(runner, cli_env, tmp_path):
    f = tmp_path / "note.md"
    f.write_text("# Note\n\nv1")
    invoke(runner, "add", str(f))
    conn = db.connect(str(cli_env))
    nid = db.list_notes(conn)[0].id
    tid = db.add_theme(conn, "Tech", is_base=True)
    db.update_note(conn, nid, status="scanned", summary="old", topics=["x"], vector=[1.0])
    db.assign_note_theme(conn, nid, tid)

    f.write_text("# Note\n\nv2")
    result = invoke(runner, "add", str(f))
    assert f"updated {nid}" in result.output
    note = db.get_note(conn, nid)
    assert note.content.endswith("v2")
    assert (note.status, note.summary, note.topics, note.vector) == ("pending", None, [], [])
    assert db.note_theme_ids(conn, nid) == []


def test_add_batch_rerun_is_idempotent(runner, cli_env, tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "a.md").write_text("# A")
    (notes / "b.md").write_text("# B")
    invoke(runner, "add-batch", str(notes))
    result = invoke(runner, "add-batch", str(notes))
    assert "added 0, updated 0, unchanged 2" in result.output
    conn = db.connect(str(cli_env))
    assert len(db.list_notes(conn)) == 2


def test_delete_by_id_when_title_is_ambiguous(runner, cli_env, tmp_path):
    (tmp_path / "a.md").write_text("# Kubernetes")
    (tmp_path / "b.md").write_text("# Kubernetes Advanced")
    invoke(runner, "add", str(tmp_path / "a.md"))
    invoke(runner, "add", str(tmp_path / "b.md"))
    result = invoke(runner, "delete", "kubernetes")
    assert "pass the note id" in result.output
    conn = db.connect(str(cli_env))
    target = next(n for n in db.list_notes(conn) if n.title == "Kubernetes")
    result = invoke(runner, "delete", target.id, "--yes")
    assert "deleted" in result.output
    assert [n.title for n in db.list_notes(conn)] == ["Kubernetes Advanced"]


def test_delete_matches_title_not_body(runner, cli_env, tmp_path):
    (tmp_path / "a.md").write_text("# Alpha\n\nmentions kubernetes")
    invoke(runner, "add", str(tmp_path / "a.md"))
    assert "no match" in invoke(runner, "delete", "kubernetes").output


def test_config_set_rejects_unknown_key(runner, cli_env):
    result = invoke(runner, "config", "set", "gen_modle", "x")
    assert result.exit_code == 1
    assert "unknown config key" in result.output


def test_config_set_rejects_bad_int(runner, cli_env):
    result = invoke(runner, "config", "set", "split_threshold", "abc")
    assert result.exit_code == 1
    assert "positive integer" in result.output


def test_config_get_unknown_key_errors(runner, cli_env):
    assert invoke(runner, "config", "get", "nope").exit_code == 1


def test_scan_reports_missing_models(runner, cli_env, monkeypatch):
    monkeypatch.setattr("notecast.llm.Ollama.ping", lambda self: True)
    monkeypatch.setattr("notecast.llm.Ollama.missing_models", lambda self: ["llama3.2:3b"])
    result = invoke(runner, "scan", "--stage", "process")
    assert result.exit_code == 1
    assert "ollama pull llama3.2:3b" in result.output


def test_scan_aborts_on_outage_and_keeps_notes_pending(runner, cli_env, tmp_path, monkeypatch):
    from notecast.llm import OllamaUnavailable

    (tmp_path / "a.md").write_text("a")
    invoke(runner, "add", str(tmp_path / "a.md"))
    monkeypatch.setattr("notecast.llm.Ollama.ping", lambda self: True)

    def down(self, *a, **kw):
        raise OllamaUnavailable("Cannot reach Ollama")

    monkeypatch.setattr("notecast.llm.Ollama.generate_json", down)
    result = invoke(runner, "scan", "--stage", "process")
    assert result.exit_code == 1
    assert "remaining notes left queued" in result.output
    conn = db.connect(str(cli_env))
    assert db.status_counts(conn) == {"pending": 1}


def test_theme_add_requeues_unclassified(runner, cli_env, tmp_path):
    (tmp_path / "a.md").write_text("a")
    invoke(runner, "add", str(tmp_path / "a.md"))
    conn = db.connect(str(cli_env))
    nid = db.list_notes(conn)[0].id
    db.update_note(conn, nid, status="unclassified")
    result = invoke(runner, "theme", "add", "Hobbies")
    assert "re-queued 1 unclassified" in result.output
    assert db.get_note(conn, nid).status == "processed"


def test_reset_soft_clears_assignments_and_requeues_all_classified(runner, cli_env, tmp_path):
    for name in ("a", "b", "c"):
        (tmp_path / f"{name}.md").write_text(name)
        invoke(runner, "add", str(tmp_path / f"{name}.md"))
    conn = db.connect(str(cli_env))
    tid = db.add_theme(conn, "Tech", is_base=True)
    for note, status in zip(db.list_notes(conn), ("scanned", "organized", "unclassified")):
        db.update_note(conn, note.id, status=status)
        db.assign_note_theme(conn, note.id, tid)
    result = invoke(runner, "reset")
    assert "3 note(s) re-queued" in result.output
    assert db.status_counts(conn) == {"processed": 3}
    assert db.theme_note_count(conn, tid) == 0


def test_reset_full_keeps_base_theme_edges(runner, cli_env):
    invoke(runner, "theme", "add", "Parent", "--base")
    invoke(runner, "theme", "add", "Child", "--base", "--parent", "Parent")
    invoke(runner, "theme", "add", "Derived", "--parent", "Parent")
    invoke(runner, "reset", "--full", input="y\n")
    conn = db.connect(str(cli_env))
    assert sorted(t.name for t in db.list_themes(conn)) == ["Child", "Parent"]
    assert len(db.all_edges(conn)) == 1


def test_search_similar_respects_threshold_config(runner, cli_env, tmp_path):
    (tmp_path / "a.md").write_text("# Target Note")
    (tmp_path / "b.md").write_text("# Other Note")
    invoke(runner, "add", str(tmp_path / "a.md"))
    invoke(runner, "add", str(tmp_path / "b.md"))
    conn = db.connect(str(cli_env))
    target, other = db.list_notes(conn)
    db.update_note(conn, target.id, vector=[1.0, 0.0], status="processed")
    db.update_note(conn, other.id, vector=[0.8, 0.6], status="processed")  # cosine 0.8
    assert "similar to" in invoke(runner, "search", "Target", "--similar").output
    invoke(runner, "config", "set", "similar_threshold", "0.9")
    assert "similar to" not in invoke(runner, "search", "Target", "--similar").output
