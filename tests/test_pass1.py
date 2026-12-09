"""Regression tests for the issues found in audit pass 1 (0.3.0 working tree)."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

from ragdial_mcp.chunking.boundary_audit import audit_boundaries
from ragdial_mcp.chunking.strategies import ChunkConfig, chunk_document
from ragdial_mcp.http_transport import BearerAuth, security_settings
from ragdial_mcp.ingestion.parser import load_folder, parse_markdown
from ragdial_mcp.lab import Lab, LabError
from ragdial_mcp.retrieval.embedders import HashEmbedder
from ragdial_mcp.storage.db import CorpusChanged


# ------------------------------------------------------------ lab / storage
def test_replace_guard_counts_all_runs_not_just_newest_200(lab, monkeypatch):
    lab.ingest_corpus("@sample", "victim")
    lab.run_chunking_ablation("victim", ["fixed"], [128], [0], "hash")
    real = lab.db.list_runs
    monkeypatch.setattr(lab.db, "list_runs", lambda limit=200: [])  # as if 200 newer runs pushed it out
    with pytest.raises(LabError, match="replace=true"):
        lab.ingest_corpus("@sample", "victim")
    monkeypatch.setattr(lab.db, "list_runs", real)
    assert lab.db.count_runs("victim") == 1


def test_run_from_an_older_ingest_is_not_saved_after_reingest(lab, monkeypatch):
    lab.ingest_corpus("@sample")
    import ragdial_mcp.lab as lab_mod

    real_chunk = lab_mod.chunk_corpus

    def chunk_then_reingest(*a, **k):
        out = real_chunk(*a, **k)
        lab.ingest_corpus("@sample", replace=True)  # someone re-ingests mid-run
        monkeypatch.setattr(lab_mod, "chunk_corpus", real_chunk)
        return out
    monkeypatch.setattr(lab_mod, "chunk_corpus", chunk_then_reingest)
    with pytest.raises(LabError, match="changed while chunking"):
        lab.run_chunking_ablation("sample", ["fixed"], [128], [0], "hash")
    assert lab.db.list_runs() == []


def test_db_refuses_stale_generation(lab):
    lab.ingest_corpus("@sample")
    with pytest.raises(CorpusChanged):
        lab.db.save_chunking_run("chk-x", "sample", {}, {}, [], expected_generation="old")


def test_same_stem_different_extensions_get_distinct_doc_ids(tmp_path):
    (tmp_path / "a.md").write_text("# A\n\n| h | v |\n|---|---|\n| 1 | 2 |\n", encoding="utf-8")
    (tmp_path / "a.txt").write_text("completely different beta content\n", encoding="utf-8")
    (tmp_path / "b.md").write_text("# B\n\ntext\n", encoding="utf-8")
    docs, _ = load_folder(tmp_path)
    assert sorted(d.doc_id for d in docs) == ["a_md", "a_txt", "b"]


def test_diff_refuses_runs_on_different_datasets(lab, tmp_path):
    lab.ingest_corpus("@sample")
    run = lab.run_chunking_ablation("sample", ["fixed"], [128], [0], "hash")
    g1, g2 = tmp_path / "g1.jsonl", tmp_path / "g2.jsonl"
    g1.write_text(json.dumps({"question": "segment size", "evidence": "512MiB"}) + "\n", encoding="utf-8")
    g2.write_text(json.dumps({"question": "audit log retention", "evidence": "7 years"}) + "\n", encoding="utf-8")
    b1 = lab.benchmark_retrieval(run.run_id, str(g1), ["bm25"])
    b2 = lab.benchmark_retrieval(run.run_id, str(g2), ["bm25"])
    with pytest.raises(LabError, match="different golden datasets"):
        lab.diff_experiment_runs(b1.run_id, b2.run_id)


def test_single_question_diff_is_not_significant(lab, tmp_path):
    lab.ingest_corpus("@sample")
    run = lab.run_chunking_ablation("sample", ["fixed", "markdown"], [128], [0], "hash")
    g = tmp_path / "g.jsonl"
    g.write_text(json.dumps({"id": "q", "question": "How long are audit logs retained on the Enterprise plan?",
                             "evidence": "| Audit log retention | none | 7 days | 30 days | 1 year | 7 years |"})
                 + "\n", encoding="utf-8")
    b = lab.benchmark_retrieval(run.run_id, str(g), ["bm25"])
    d = lab.diff_experiment_runs(b.run_id, b.run_id, "fixed-128-o0|bm25|none", "markdown-128-o0|bm25|none")
    assert not d.significant and d.p_value == 1.0


def test_deeply_nested_golden_json_gives_lab_error(lab, tmp_path):
    lab.ingest_corpus("@sample")
    run = lab.run_chunking_ablation("sample", ["fixed"], [128], [0], "hash")
    g = tmp_path / "deep.jsonl"
    g.write_text("[" * 100_000 + "]" * 100_000 + "\n", encoding="utf-8")
    # Python < 3.14 (and 3.14 on some platforms) hits the recursion limit while parsing ("invalid JSON");
    # 3.14 on Linux parses it and it is rejected as a non-object. Either way: a clean LabError, no crash.
    with pytest.raises(LabError, match="invalid JSON|expected a JSON object"):
        lab.benchmark_retrieval(run.run_id, str(g), ["bm25"])


def test_dataset_probe_outside_allowed_roots_looks_like_not_found(tmp_path):
    inside, outside = tmp_path / "in", tmp_path / "out"
    inside.mkdir()
    outside.mkdir()
    (inside / "d.md").write_text("# D\n\ntext\n", encoding="utf-8")
    secret = outside / "secret.jsonl"
    secret.write_text("{}\n", encoding="utf-8")
    lab = Lab(tmp_path / "home", allowed_roots=[inside.resolve()])
    try:
        lab.ingest_corpus(str(inside / ""), "c")
        run = lab.run_chunking_ablation("c", ["fixed"], [64], [0], "hash")
        msgs = []
        for path in (str(secret), str(outside / "missing.jsonl")):
            with pytest.raises(LabError) as e:
                lab.benchmark_retrieval(run.run_id, path, ["bm25"])
            msgs.append(str(e.value).replace(path, "<p>"))
        assert msgs[0] == msgs[1] and str(secret) not in msgs[0]
    finally:
        lab.db.close()


def test_folders_containing_home_and_network_shares_are_refused(lab):
    with pytest.raises(LabError, match="containing it"):
        lab.ingest_corpus(str(Path.home().parent))
    if sys.platform == "win32":
        with pytest.raises(LabError, match="network share"):
            lab._check_path(Path(r"\\localhost\C$\nonexistent-share-folder"), "folder")


def test_corpus_id_needs_a_letter_or_digit(lab):
    with pytest.raises(LabError, match="letter or digit"):
        lab.ingest_corpus("@sample", "!!!")


# ------------------------------------------------------------ HTTP
def _status(headers):
    sent: list[dict] = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(msg):
        sent.append(msg)

    async def ok(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    asyncio.run(BearerAuth(ok, "tok")({"type": "http", "path": "/mcp", "headers": headers}, receive, send))
    return sent[0]["status"]


def test_duplicate_or_odd_authorization_headers():
    assert _status([(b"authorization", b"Bearer bad"), (b"authorization", b"Bearer tok")]) == 401
    assert _status([(b"authorization", b"Bearer tok"), (b"authorization", b"Bearer bad")]) == 401
    assert _status([(b"authorization", b"bearer tok")]) == 200   # scheme is case-insensitive
    assert _status([(b"Authorization", b"Bearer  tok ")]) == 200
    assert _status([(b"authorization", b"Basic tok")]) == 401


def test_websocket_scope_requires_auth():
    sent: list[dict] = []

    async def send(msg):
        sent.append(msg)

    async def app(scope, receive, send):  # pragma: no cover - must not be reached
        raise AssertionError("reached the app without a token")

    asyncio.run(BearerAuth(app, "tok")({"type": "websocket", "path": "/mcp", "headers": []}, None, send))
    assert sent == [{"type": "websocket.close", "code": 1008}]


def test_bare_ipv6_loopback_host_is_allowed():
    assert "[::1]" in security_settings().allowed_hosts


# ------------------------------------------------------------ engine
@pytest.mark.parametrize("pad", ["   ", "\t\t"])
def test_split_table_with_padded_header_is_not_lost(pad):
    text = f"| h1 | h2 |{pad}\n|---|---|\n" + "".join(f"| r{i} a | b{i} |\n" for i in range(60))
    doc = parse_markdown(text, "d")
    for size in (32, 40, 64):
        chunks = chunk_document(doc, ChunkConfig(strategy="markdown", size=size, overlap=0))
        audit = audit_boundaries([doc], chunks, size)
        assert audit.lost == 0 and audit.mitigated == 1, size


def test_bom_does_not_hide_the_first_heading():
    doc = parse_markdown("\ufeff# Title\n\nbody text", "d")
    assert doc.title == "Title" and doc.blocks[0].kind == "header"


def test_section_lookup_is_logarithmic_and_correct():
    """Deterministic replacement for a wall-clock test (timings on shared CI runners are too noisy).

    The old lookup scanned every section for every chunk (quadratic); the index must touch only the
    sections a span overlaps, however many sections the document has.
    """
    import random

    from ragdial_mcp.chunking.strategies import _SectionIndex

    class CountingList(list):
        """Counts every element touched: indexing, slicing (copies) and iteration."""

        reads = 0

        def __getitem__(self, i):
            out = super().__getitem__(i)
            CountingList.reads += len(out) if isinstance(i, slice) else 1
            return out

        def __iter__(self):
            for item in super().__iter__():
                CountingList.reads += 1
                yield item

    doc = parse_markdown("".join(f"## S{i}\n\nword{i} text here.\n\n" for i in range(8000)), "d")
    index = _SectionIndex(doc)
    index.sections = CountingList(index.sections)
    rng = random.Random(0)
    spans = [(s, s + rng.randint(1, 80)) for s in (rng.randrange(len(doc.text)) for _ in range(2000))]
    for start, end in spans:
        expected = [s.section_id for s in doc.sections if s.start < end and s.end > start]
        assert index.ids(start, end) == (expected or [doc.sections[0].section_id])
    # each span overlaps at most ~3 sections here; a linear scan would read 8000 per span
    assert CountingList.reads < 10 * len(spans)


def test_cached_embeddings_cannot_be_mutated():
    e = HashEmbedder(64)
    v = e.embed_query("hello world")
    with pytest.raises(ValueError):
        v *= 0
    assert abs(float((e.embed_query("hello world") ** 2).sum()) - 1.0) < 1e-5


# ------------------------------------------------------------ demo
def test_demo_can_run_twice_with_the_same_home(tmp_path, monkeypatch, capsys):
    from ragdial_mcp.demo import main
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("RAGDIAL_TRANSPORT", "http")  # leaked from a server: @sample must still work
    home = str(tmp_path / "runs")
    main(["--home", home])
    main(["--home", home])
    assert capsys.readouterr().out.count("Verdict") == 2


def test_demo_rejects_bad_top_k():
    r = subprocess.run([sys.executable, "-m", "ragdial_mcp.demo", "--top-k", "0"], capture_output=True, text=True)
    assert r.returncode == 2 and "--top-k must be between 1 and 100" in r.stderr


# ------------------------------------------------------------ audit pass 2
def test_stale_token_indexes_are_not_reused_after_a_racing_reingest(tmp_path, monkeypatch):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    (old / "a.md").write_text("# A\n\n" + "\n\n".join(f"Old paragraph {i} with words." for i in range(400)),
                              encoding="utf-8")
    (new / "a.md").write_text("# A\n\nShort new text.\n", encoding="utf-8")
    lab = Lab(tmp_path / "home")
    try:
        lab.ingest_corpus(str(old), "c")
        import ragdial_mcp.lab as lab_mod

        real = lab_mod.get_embedder

        def reingest_while_loading(name="auto"):
            lab.ingest_corpus(str(new), "c", replace=True)  # lands while the old run is in flight
            monkeypatch.setattr(lab_mod, "get_embedder", real)
            return real("hash")
        monkeypatch.setattr(lab_mod, "get_embedder", reingest_while_loading)
        with pytest.raises(LabError, match="changed while chunking"):
            lab.run_chunking_ablation("c", ["semantic"], [64], [0], "hash")
        fresh = lab.run_chunking_ablation("c", ["fixed"], [64], [0], "hash")
        stored = lab.db.get_chunk_set(fresh.run_id, "fixed-64-o0")
        assert stored is not None
        chunks = stored[0]
        assert "".join(c["text"] for c in chunks).strip().endswith("Short new text.")
        # stale token indexes from the old text would mis-count (and mis-place) every window
        from ragdial_mcp.tokens import get_tokenizer
        assert all(c["tokens"] == get_tokenizer().count(c["text"]) for c in chunks)
        assert all(c["end"] <= len("# A\n\nShort new text.\n") for c in chunks)
    finally:
        lab.db.close()


def test_embedding_cache_is_thread_safe(monkeypatch):
    import threading

    monkeypatch.setenv("RAGDIAL_EMBED_CACHE", "4")
    e = HashEmbedder(64)
    errors: list[BaseException] = []

    def hammer(seed: int) -> None:
        try:
            for i in range(3000):
                e.embed_query(f"t{(i * seed) % 7}")
        except BaseException as exc:  # pragma: no cover - only on failure
            errors.append(exc)

    threads = [threading.Thread(target=hammer, args=(s,)) for s in (1, 2, 3, 5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and len(e._cache) <= 4


def test_randomization_test_scales_and_is_never_exactly_zero():
    import tracemalloc

    from ragdial_mcp.retrieval.stats import randomization_test_p

    assert 0 < randomization_test_p([1.0] * 40) < 0.001
    tracemalloc.start()
    p = randomization_test_p([0.01 * ((i % 7) - 3) for i in range(5000)])
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert 0 < p <= 1 and peak < 200_000_000  # was ~1.6 GB at this size


def test_replace_guard_is_rechecked_atomically_on_save(lab, monkeypatch):
    lab.ingest_corpus("@sample", "c")  # no runs yet, so the fast check passes
    import ragdial_mcp.lab as lab_mod

    real_load = lab_mod.load_folder

    def slow_load(*a, **k):  # a run is saved while the folder is being parsed
        out = real_load(*a, **k)
        monkeypatch.setattr(lab_mod, "load_folder", real_load)
        lab.run_chunking_ablation("c", ["fixed"], [128], [0], "hash")
        return out
    monkeypatch.setattr(lab_mod, "load_folder", slow_load)
    with pytest.raises(LabError, match="replace=true"):
        lab.ingest_corpus(str(lab_mod.sample_corpus()), "c")
    assert lab.db.count_runs("c") == 1  # the run survived


def test_token_whitespace_and_blank_tokens():
    from ragdial_mcp.http_transport import HttpConfigError, build_http_app
    from ragdial_mcp.server import build_server

    assert _status_with(BearerAuth, "tok\n", [(b"authorization", b"Bearer tok")]) == 200
    with pytest.raises(HttpConfigError):
        build_http_app(build_server(), "0.0.0.0", token="   ")
    build_http_app(build_server(), "[::1]", token=None)  # IPv6 loopback needs no token


def _status_with(cls, token, headers):
    sent: list[dict] = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(msg):
        sent.append(msg)

    async def ok(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    asyncio.run(cls(ok, token)({"type": "http", "path": "/mcp", "headers": headers}, receive, send))
    return sent[0]["status"]


def test_bad_path_and_non_utf8_dataset_give_lab_errors(lab, tmp_path):
    with pytest.raises(LabError, match="Invalid folder path"):
        lab.ingest_corpus("bad\x00path")
    lab.ingest_corpus("@sample")
    run = lab.run_chunking_ablation("sample", ["fixed"], [128], [0], "hash")
    g = tmp_path / "latin1.jsonl"
    g.write_bytes('{"question": "caf\xe9", "evidence": "x"}\n'.encode("latin-1"))
    with pytest.raises(LabError, match="not UTF-8"):
        lab.benchmark_retrieval(run.run_id, str(g), ["bm25"])


# ------------------------------------------------------------ audit pass 3
def test_heavily_padded_table_header_does_not_explode_into_tiny_chunks():
    from ragdial_mcp.tokens import get_tokenizer

    text = "| a | b | c |" + " \t" * 80 + "\n|---|---|---|\n" + "".join(f"| r{i} | x | y |\n" for i in range(200))
    doc = parse_markdown(text, "d")
    chunks = chunk_document(doc, ChunkConfig(strategy="markdown", size=64, overlap=0))
    assert len(chunks) < 400  # was ~1800 one-token pieces
    assert max(get_tokenizer().count(c.text) for c in chunks) <= 66
    assert audit_boundaries([doc], chunks, 64).lost == 0


def test_stray_transaction_does_not_block_saves(lab):
    lab.ingest_corpus("@sample")
    lab.db._conn.execute("UPDATE corpora SET folder = folder")  # leaves an implicit transaction open
    assert lab.db._conn.in_transaction
    assert lab.run_chunking_ablation("sample", ["fixed"], [128], [0], "hash").run_id


def test_huge_integer_in_golden_file_is_a_clean_error(lab, tmp_path):
    lab.ingest_corpus("@sample")
    run = lab.run_chunking_ablation("sample", ["fixed"], [128], [0], "hash")
    g = tmp_path / "big.jsonl"
    g.write_text('{"question": "q", "evidence": "x", "n": ' + "9" * 5000 + "}\n", encoding="utf-8")
    with pytest.raises(LabError, match="invalid JSON"):
        lab.benchmark_retrieval(run.run_id, str(g), ["bm25"])
