from __future__ import annotations

import pytest

from notecast import db, pipeline
from notecast.llm import OllamaError, OllamaUnavailable

# ── vector math ─────────────────────────────────────────────────────


def test_cosine_sim_identical_vectors():
    assert pipeline.cosine_sim([1.0, 0.0], [1.0, 0.0]) == 1.0


def test_cosine_sim_orthogonal_vectors():
    assert pipeline.cosine_sim([1.0, 0.0], [0.0, 1.0]) == 0.0


def test_cosine_sim_handles_empty_or_mismatched():
    assert pipeline.cosine_sim([], [1.0]) == 0.0
    assert pipeline.cosine_sim([1.0, 2.0], [1.0]) == 0.0


def test_cosine_sim_handles_zero_vector():
    assert pipeline.cosine_sim([0.0, 0.0], [1.0, 1.0]) == 0.0


def test_find_similar_filters_by_threshold_and_k():
    target = [1.0, 0.0]
    close = db.Note(id="a", title="a", content="", vector=[0.9, 0.1])
    far = db.Note(id="b", title="b", content="", vector=[0.0, 1.0])
    no_vec = db.Note(id="c", title="c", content="", vector=[])
    result = pipeline.find_similar(target, [close, far, no_vec], k=5, threshold=0.5)
    assert result == [close]


def test_find_similar_respects_k():
    target = [1.0, 0.0]
    notes = [db.Note(id=str(i), title=str(i), content="", vector=[1.0, 0.0]) for i in range(5)]
    result = pipeline.find_similar(target, notes, k=2, threshold=0.0)
    assert len(result) == 2


def test_cluster_notes_empty():
    assert pipeline.cluster_notes([]) == []


def test_cluster_notes_groups_similar_vectors():
    a = db.Note(id="a", title="a", content="", vector=[1.0, 0.0])
    b = db.Note(id="b", title="b", content="", vector=[0.99, 0.01])
    c = db.Note(id="c", title="c", content="", vector=[0.0, 1.0])
    clusters = pipeline.cluster_notes([a, b, c], threshold=0.9)
    ids = [sorted(n.id for n in cluster) for cluster in clusters]
    assert ["a", "b"] in ids
    assert ["c"] in ids


def test_cluster_notes_without_vectors_each_own_cluster():
    a = db.Note(id="a", title="a", content="")
    b = db.Note(id="b", title="b", content="")
    clusters = pipeline.cluster_notes([a, b])
    assert len(clusters) == 2


# ── process ─────────────────────────────────────────────────────────


def test_process_notes_success_updates_note(conn, fake_ollama):
    nid = db.add_note(conn, "T", "content")
    llm = fake_ollama(json_responses=[{"summary": "s", "keywords": ["k1", "k2"]}])
    n = pipeline.process_notes(conn, llm, verbose=False)
    assert n == 1
    note = db.get_note(conn, nid)
    assert note.status == "processed"
    assert note.summary == "s"
    assert note.topics == ["k1", "k2"]
    assert len(note.vector) == llm.embed_dim


def test_process_notes_marks_failed_on_llm_error(conn, fake_ollama):
    nid = db.add_note(conn, "T", "content")
    llm = fake_ollama(json_responses=[OllamaError("boom")])
    n = pipeline.process_notes(conn, llm, verbose=False)
    assert n == 0
    assert db.get_note(conn, nid).status == "failed"


def test_process_notes_no_pending_returns_zero(conn, fake_ollama):
    llm = fake_ollama()
    assert pipeline.process_notes(conn, llm) == 0


def test_process_notes_non_list_keywords_becomes_empty(conn, fake_ollama):
    db.add_note(conn, "T", "content")
    llm = fake_ollama(json_responses=[{"summary": "s", "keywords": "not-a-list"}])
    pipeline.process_notes(conn, llm)
    note = db.list_notes(conn)[0]
    assert note.topics == []


# ── classify ────────────────────────────────────────────────────────


def test_classify_notes_assigns_matching_theme(conn, fake_ollama):
    tid = db.add_theme(conn, "Tech", is_base=True)
    nid = db.add_note(conn, "T", "c")
    db.update_note(conn, nid, status="processed", summary="s")
    llm = fake_ollama(json_responses=[{nid: ["Tech"]}])
    n = pipeline.classify_notes(conn, llm)
    assert n == 1
    note = db.get_note(conn, nid)
    assert note.status == "scanned"
    assert db.note_theme_ids(conn, nid) == [tid]


def test_classify_notes_no_notes_or_themes_returns_zero(conn, fake_ollama):
    llm = fake_ollama()
    assert pipeline.classify_notes(conn, llm) == 0


def test_classify_notes_unmatched_theme_name_marks_unclassified(conn, fake_ollama):
    db.add_theme(conn, "Tech", is_base=True)
    nid = db.add_note(conn, "T", "c")
    db.update_note(conn, nid, status="processed")
    llm = fake_ollama(json_responses=[{nid: ["NoSuchTheme"]}])
    n = pipeline.classify_notes(conn, llm)
    assert n == 0
    assert db.get_note(conn, nid).status == "unclassified"


def test_classify_notes_batch_failure_is_isolated(conn, fake_ollama):
    db.add_theme(conn, "Tech", is_base=True)
    nid = db.add_note(conn, "T", "c")
    db.update_note(conn, nid, status="processed")
    llm = fake_ollama(json_responses=[OllamaError("boom")])
    n = pipeline.classify_notes(conn, llm)
    assert n == 0
    assert db.get_note(conn, nid).status == "processed"


# ── organize ────────────────────────────────────────────────────────


def test_organize_themes_skips_below_threshold(conn, fake_ollama):
    tid = db.add_theme(conn, "Tech", is_base=True)
    nid = db.add_note(conn, "T", "c")
    db.update_note(conn, nid, status="scanned")
    db.assign_note_theme(conn, nid, tid)
    db.set_config(conn, "split_threshold", "5")
    llm = fake_ollama()
    n = pipeline.organize_themes(conn, llm)
    assert n == 0


def test_organize_themes_splits_when_over_threshold(conn, fake_ollama):
    tid = db.add_theme(conn, "Tech", is_base=True)
    db.set_config(conn, "split_threshold", "1")
    titles = []
    for i in range(2):
        nid = db.add_note(conn, f"Note{i}", "content")
        db.update_note(conn, nid, status="scanned")
        db.assign_note_theme(conn, nid, tid)
        titles.append(f"Note{i}")

    llm = fake_ollama(
        json_responses=[
            {
                "subtopics": [
                    {"name": "SubA", "titles": [titles[0]]},
                    {"name": "SubB", "titles": [titles[1]]},
                ]
            }
        ]
    )
    n = pipeline.organize_themes(conn, llm)
    assert n == 2
    names = {t.name for t in db.list_themes(conn)}
    assert {"SubA", "SubB"} <= names


# ── consolidate ─────────────────────────────────────────────────────


def test_would_cycle_detects_direct_and_transitive(conn):
    a = db.add_theme(conn, "A")
    b = db.add_theme(conn, "B", parent_id=a)  # b's parent is a
    c = db.add_theme(conn, "C", parent_id=b)  # c's parent is b (a is c's grandparent)
    d = db.add_theme(conn, "D")  # unrelated root
    # a is already an ancestor of b and c, so making a a *child* of either cycles
    assert pipeline._would_cycle(conn, child=a, parent=b) is True
    assert pipeline._would_cycle(conn, child=a, parent=c) is True
    # d is unrelated to a's ancestry, so this would not cycle
    assert pipeline._would_cycle(conn, child=a, parent=d) is False


def test_consolidate_adds_cooccurrence_edge(conn):
    a = db.add_theme(conn, "A")
    b = db.add_theme(conn, "B", is_base=True)
    nid = db.add_note(conn, "T", "c")
    db.assign_note_theme(conn, nid, a)
    db.assign_note_theme(conn, nid, b)
    result = pipeline.consolidate_themes(conn, min_notes=1)
    assert result["edges_added"] == 1
    assert (a, b) in db.all_edges(conn)


def test_consolidate_prunes_empty_non_base_theme(conn):
    db.add_theme(conn, "Empty")
    result = pipeline.consolidate_themes(conn)
    assert result["pruned"] == 1
    assert db.list_themes(conn) == []


def test_consolidate_never_prunes_base_theme(conn):
    db.add_theme(conn, "Base", is_base=True)
    result = pipeline.consolidate_themes(conn)
    assert result["pruned"] == 0
    assert len(db.list_themes(conn)) == 1


def test_consolidate_does_not_create_cycle(conn):
    a = db.add_theme(conn, "A", is_base=True)
    b = db.add_theme(conn, "B", is_base=True, parent_id=a)
    # give B all of A's notes too, so overlap could suggest A -> B,
    # but B -> A already exists and A -> B would cycle.
    nid = db.add_note(conn, "T", "c")
    db.assign_note_theme(conn, nid, a)
    db.assign_note_theme(conn, nid, b)
    pipeline.consolidate_themes(conn)
    assert (a, b) not in db.all_edges(conn)


# ── auto_scan ───────────────────────────────────────────────────────


def test_auto_scan_processes_pending_notes(conn, fake_ollama):
    db.add_note(conn, "T", "c")
    llm = fake_ollama(json_responses=[{"summary": "s", "keywords": []}])
    report = pipeline.auto_scan(conn, llm)
    assert report["processed"] == 1
    assert report["classified"] == 0


# ── fixes: outages, malformed replies, organize behaviour ───────────


def test_process_notes_aborts_on_outage_leaving_notes_pending(conn, fake_ollama):
    db.add_note(conn, "A", "a")
    db.add_note(conn, "B", "b")
    llm = fake_ollama(json_responses=[OllamaUnavailable("down")])
    with pytest.raises(OllamaUnavailable):
        pipeline.process_notes(conn, llm)
    assert db.status_counts(conn) == {"pending": 2}


@pytest.mark.parametrize("reply", [["a", "list"], "text", 42, None])
def test_process_notes_non_object_reply_fails_note_only(conn, fake_ollama, reply):
    a = db.add_note(conn, "A", "a")
    b = db.add_note(conn, "B", "b")
    llm = fake_ollama(json_responses=[reply, {"summary": "ok", "keywords": ["k"]}])
    assert pipeline.process_notes(conn, llm) == 1
    assert db.get_note(conn, a).status == "failed"
    assert db.get_note(conn, b).status == "processed"


def test_process_notes_coerces_odd_field_types(conn, fake_ollama):
    nid = db.add_note(conn, "A", "a")
    llm = fake_ollama(json_responses=[{"summary": {"x": 1}, "keywords": ["k", 3, None, {}]}])
    pipeline.process_notes(conn, llm)
    note = db.get_note(conn, nid)
    assert note.status == "processed"
    assert note.summary == '{"x": 1}'
    assert note.topics == ["k", "3"]


def test_process_notes_truncates_long_content(conn, fake_ollama):
    db.set_config(conn, "max_note_chars", "50")
    db.add_note(conn, "A", "x" * 10_000)
    llm = fake_ollama(json_responses=[{"summary": "s", "keywords": []}])
    pipeline.process_notes(conn, llm)
    assert "x" * 51 not in llm.calls[0]
    assert "[…truncated]" in llm.calls[0]


def test_classify_non_object_reply_keeps_batch_processed(conn, fake_ollama):
    db.add_theme(conn, "Tech", is_base=True)
    nid = db.add_note(conn, "T", "c")
    db.update_note(conn, nid, status="processed")
    llm = fake_ollama(json_responses=[["Tech"]])
    assert pipeline.classify_notes(conn, llm) == 0
    assert db.get_note(conn, nid).status == "processed"


def test_classify_aborts_on_outage(conn, fake_ollama):
    db.add_theme(conn, "Tech", is_base=True)
    nid = db.add_note(conn, "T", "c")
    db.update_note(conn, nid, status="processed")
    with pytest.raises(OllamaUnavailable):
        pipeline.classify_notes(conn, fake_ollama(json_responses=[OllamaUnavailable("x")]))


def test_classify_prompt_survives_quotes_in_titles(conn):
    note = db.Note(id="n1", title='He said "hi"', content="", summary='a "b"')
    prompt = pipeline._classify_prompt([db.Theme("t", "Tech", None, True)], [note])
    assert '"title": "He said \\"hi\\""' in prompt


def _theme_with_scanned_notes(conn, name, titles, threshold="1"):
    tid = db.add_theme(conn, name, is_base=True)
    db.set_config(conn, "split_threshold", threshold)
    ids = []
    for title in titles:
        nid = db.add_note(conn, title, "content")
        db.update_note(conn, nid, status="scanned")
        db.assign_note_theme(conn, nid, tid)
        ids.append(nid)
    return tid, ids


@pytest.mark.parametrize(
    "reply",
    [
        ["not", "a", "dict"],
        {"subtopics": "nope"},
        {"subtopics": ["str", 1, None, {"name": 5}, {"titles": ["x"]}]},
        {"subtopics": [{"name": "A", "note_ids": [1, None]}, {"name": "B", "note_ids": "zz"}]},
    ],
)
def test_organize_malformed_replies_do_not_crash(conn, fake_ollama, reply):
    _theme_with_scanned_notes(conn, "Tech", ["n1", "n2"])
    pipeline.organize_themes(conn, fake_ollama(json_responses=[reply]))


def test_organize_marks_all_scanned_organized_and_is_not_rerun(conn, fake_ollama):
    _, ids = _theme_with_scanned_notes(conn, "Tech", ["n1", "n2", "n3"])
    llm = fake_ollama(
        json_responses=[
            {
                "subtopics": [
                    {"name": "SubA", "note_ids": [ids[0]]},
                    {"name": "SubB", "note_ids": [ids[1]]},
                ]
            }
        ]
    )
    assert pipeline.organize_themes(conn, llm) == 2
    # ids[2] was in no subtopic but must not keep the theme "dirty"
    assert {db.get_note(conn, i).status for i in ids} == {"organized"}
    # second run: nothing new → no LLM call (FakeOllama would raise)
    assert pipeline.organize_themes(conn, fake_ollama()) == 0


def test_organize_reuses_existing_children_and_lists_them_in_prompt(conn, fake_ollama):
    tid, ids = _theme_with_scanned_notes(conn, "Tech", ["n1", "n2"])
    sub = db.add_theme(conn, "SubA", parent_id=tid)
    llm = fake_ollama(
        json_responses=[
            {
                "subtopics": [
                    {"name": "suba", "note_ids": [ids[0]]},
                    {"name": "SubC", "note_ids": [ids[1]]},
                ]
            }
        ]
    )
    assert pipeline.organize_themes(conn, llm) == 1  # only SubC is new
    assert '["SubA"]' in llm.calls[0]
    assert db.note_theme_ids(conn, ids[0]).count(sub) == 1


def test_organize_skips_self_and_unrelated_existing_theme(conn, fake_ollama):
    _, ids = _theme_with_scanned_notes(conn, "Tech", ["n1", "n2"])
    other = db.add_theme(conn, "Personal", is_base=True)
    llm = fake_ollama(
        json_responses=[
            {
                "subtopics": [
                    {"name": "Tech", "note_ids": ids},
                    {"name": "Personal", "note_ids": ids},
                    {"name": "Infra", "note_ids": ids},
                ]
            }
        ]
    )
    assert pipeline.organize_themes(conn, llm) == 1
    assert db.theme_note_count(conn, other) == 0
    assert db.theme_parents(conn, other) == []


def test_organize_duplicate_titles_resolved_by_id(conn, fake_ollama):
    _, ids = _theme_with_scanned_notes(conn, "Docs", ["index", "index"])
    llm = fake_ollama(
        json_responses=[
            {
                "subtopics": [
                    {"name": "A", "note_ids": [ids[0]]},
                    {"name": "B", "note_ids": [ids[1], "index"]},  # ambiguous title ignored
                ]
            }
        ]
    )
    pipeline.organize_themes(conn, llm)
    a = db.get_theme_by_name(conn, "A").id
    b = db.get_theme_by_name(conn, "B").id
    assert [n.id for n in db.get_theme_notes(conn, a)] == [ids[0]]
    assert [n.id for n in db.get_theme_notes(conn, b)] == [ids[1]]


def test_organize_accepts_titles_as_fallback(conn, fake_ollama):
    _, ids = _theme_with_scanned_notes(conn, "Tech", ["Alpha", "Beta"])
    llm = fake_ollama(
        json_responses=[
            {
                "subtopics": [
                    {"name": "A", "titles": ["alpha"]},
                    {"name": "B", "titles": ["Beta"]},
                ]
            }
        ]
    )
    pipeline.organize_themes(conn, llm)
    assert db.get_theme_notes(conn, db.get_theme_by_name(conn, "A").id)[0].id == ids[0]


def test_organize_aborts_on_outage(conn, fake_ollama):
    _theme_with_scanned_notes(conn, "Tech", ["n1"])
    with pytest.raises(OllamaUnavailable):
        pipeline.organize_themes(conn, fake_ollama(json_responses=[OllamaUnavailable("x")]))


def test_auto_scan_tolerates_bad_stored_int_config(conn, fake_ollama):
    db.set_config(conn, "classify_every", "abc")  # e.g. written by an older version
    report = pipeline.auto_scan(conn, fake_ollama())
    assert report["processed"] == 0


# ── structured outputs (seen from llama3.2:1b against real Ollama) ──


def _processed_notes(conn, n=2):
    db.add_theme(conn, "Tech", is_base=True)
    db.add_theme(conn, "Personal", is_base=True)
    ids = []
    for i in range(n):
        nid = db.add_note(conn, f"N{i}", "c")
        db.update_note(conn, nid, status="processed", summary="s")
        ids.append(nid)
    return ids


@pytest.mark.parametrize(
    "wrap",
    [
        lambda m: {"notes": m},
        lambda m: {"notes": [{"id": k, "theme": v[0]} for k, v in m.items()]},
        lambda m: [{"id": k, "themes": v} for k, v in m.items()],
    ],
    ids=["notes-object", "notes-list-theme", "top-level-list-themes"],
)
def test_classify_accepts_wrapped_replies(conn, fake_ollama, wrap):
    a, b = _processed_notes(conn)
    llm = fake_ollama(json_responses=[wrap({a: ["Tech"], b: ["Personal"]})])
    assert pipeline.classify_notes(conn, llm) == 2


def test_classify_sends_schema_with_note_ids_and_theme_enum(conn, fake_ollama):
    a, b = _processed_notes(conn)
    llm = fake_ollama(json_responses=[{a: ["Tech"], b: ["Tech"]}])
    pipeline.classify_notes(conn, llm)
    schema = llm.schemas[0]
    assert set(schema["required"]) == {a, b}
    assert schema["properties"][a]["items"]["enum"] == ["Personal", "Tech"]


def test_process_and_organize_send_schemas(conn, fake_ollama):
    db.add_note(conn, "T", "c")
    llm = fake_ollama(json_responses=[{"summary": "s", "keywords": []}])
    pipeline.process_notes(conn, llm)
    assert llm.schemas[0]["required"] == ["summary", "keywords"]

    _, ids = _theme_with_scanned_notes(conn, "Tech", ["n1", "n2"])
    llm = fake_ollama(json_responses=[{"subtopics": []}])
    pipeline.organize_themes(conn, llm)
    items = llm.schemas[0]["properties"]["subtopics"]["items"]
    assert set(items["properties"]["note_ids"]["items"]["enum"]) >= set(ids)


def _themes_sharing(conn, sizes: dict[str, int], shared: int):
    """Themes with `sizes[name]` notes each; the first `shared` notes are in all."""
    ids = {name: db.add_theme(conn, name) for name in sizes}
    common = [db.add_note(conn, f"common{i}", "c") for i in range(shared)]
    for name, size in sizes.items():
        for nid in common:
            db.assign_note_theme(conn, nid, ids[name])
        for i in range(size - shared):
            db.assign_note_theme(conn, db.add_note(conn, f"{name}{i}", "c"), ids[name])
    return ids


def test_consolidate_ignores_themes_below_min_notes(conn):
    ids = _themes_sharing(conn, {"Small": 2, "Big": 5}, shared=2)
    assert pipeline.consolidate_themes(conn, min_notes=3)["edges_added"] == 0
    assert pipeline.consolidate_themes(conn, min_notes=2)["edges_added"] == 1
    assert (ids["Small"], ids["Big"]) in db.all_edges(conn)


def test_consolidate_min_notes_from_config(conn):
    _themes_sharing(conn, {"Small": 2, "Big": 5}, shared=2)
    db.set_config(conn, "consolidate_min_notes", "2")
    assert pipeline.consolidate_themes(conn)["edges_added"] == 1


def test_consolidate_parent_is_never_smaller(conn):
    # all of Big's 3 shared notes are 60% of Big, inside Small (3 notes):
    # Small may become Big's child, never the other way round
    ids = _themes_sharing(conn, {"Small": 3, "Big": 5}, shared=3)
    pipeline.consolidate_themes(conn, min_notes=1)
    assert db.all_edges(conn) == [(ids["Small"], ids["Big"])]


def test_consolidate_never_reparents_base_themes(conn):
    # a catch-all base theme holding every note must not swallow the others
    ids = _themes_sharing(conn, {"Tech": 4, "Work": 8}, shared=4)
    work = ids["Work"]
    conn.execute("UPDATE themes SET is_base=1")
    conn.commit()
    assert pipeline.consolidate_themes(conn, min_notes=1)["edges_added"] == 0
    assert db.theme_parents(conn, ids["Tech"]) == []
    assert db.theme_parents(conn, work) == []


def test_classify_prompt_asks_for_one_best_theme(conn):
    note = db.Note(id="n1", title="t", content="", summary="s")
    prompt = pipeline._classify_prompt([db.Theme("t", "Tech", None, True)], [note])
    assert "ONE theme that fits it best" in prompt
