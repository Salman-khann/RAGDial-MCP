"""Security controls: path policy, corpus limits, explicit replace, HTTP auth and host checks."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

from ragdial_mcp.http_transport import BearerAuth, HttpConfigError, build_http_app
from ragdial_mcp.lab import Lab, LabError
from ragdial_mcp.server import build_server

from .conftest import CORPUS


def _corpus(tmp_path: Path, name: str = "docs", n: int = 2) -> Path:
    d = tmp_path / name
    d.mkdir()
    for i in range(n):
        (d / f"doc{i}.md").write_text(f"# Doc {i}\n\nSome text {i}.\n", encoding="utf-8")
    return d


# ------------------------------------------------------------ path policy
def test_allowed_roots_restrict_ingest_and_datasets(tmp_path):
    inside, outside = tmp_path / "in", tmp_path / "out"
    inside.mkdir()
    outside.mkdir()
    docs_in, docs_out = _corpus(inside), _corpus(outside)
    lab = Lab(tmp_path / "home", allowed_roots=[inside.resolve()])
    try:
        assert lab.ingest_corpus(str(docs_in), "ok").file_count == 2
        with pytest.raises(LabError, match="outside the allowed folders"):
            lab.ingest_corpus(str(docs_out), "nope")
        assert lab.ingest_corpus("@sample").file_count == 13  # the bundled pack is always allowed
        run = lab.run_chunking_ablation("sample", ["fixed"], [128], [0], "hash")
        golden = outside / "g.jsonl"
        golden.write_text('{"id": "a", "question": "q", "evidence": "x"}\n', encoding="utf-8")
        with pytest.raises(LabError, match="Dataset not found"):  # indistinguishable from a missing file
            lab.benchmark_retrieval(run.run_id, str(golden), ["bm25"])
    finally:
        lab.db.close()


def test_filesystem_root_and_home_are_refused(lab):
    for p in (Path.home(), Path(Path.cwd().anchor)):
        with pytest.raises(LabError, match="filesystem root, your home folder"):
            lab.ingest_corpus(str(p))


def test_http_transport_defaults_allowed_roots_to_cwd(tmp_path, monkeypatch):
    monkeypatch.setenv("RAGDIAL_TRANSPORT", "http")
    monkeypatch.delenv("RAGDIAL_ALLOWED_ROOTS", raising=False)
    monkeypatch.chdir(tmp_path)
    lab = Lab(tmp_path / "home")
    try:
        assert lab.allowed_roots == [tmp_path.resolve()]
        with pytest.raises(LabError, match="outside the allowed folders"):
            lab.ingest_corpus(str(CORPUS))
    finally:
        lab.db.close()


def test_corpus_size_limits(tmp_path, monkeypatch):
    docs = _corpus(tmp_path, n=5)
    monkeypatch.setenv("RAGDIAL_MAX_FILES", "3")
    lab = Lab(tmp_path / "home")
    try:
        with pytest.raises(LabError, match="more than 3 supported files"):
            lab.ingest_corpus(str(docs))
    finally:
        lab.db.close()
    monkeypatch.setenv("RAGDIAL_MAX_FILES", "100")
    monkeypatch.setenv("RAGDIAL_MAX_BYTES", "10")
    lab = Lab(tmp_path / "home2")
    try:
        with pytest.raises(LabError, match="RAGDIAL_MAX_BYTES"):
            lab.ingest_corpus(str(docs))
    finally:
        lab.db.close()


@pytest.mark.skipif(os.name == "nt", reason="creating symlinks needs extra privileges on Windows")
def test_symlinks_out_of_the_corpus_are_skipped(tmp_path):
    docs = _corpus(tmp_path)
    secret = tmp_path / "secret.md"
    secret.write_text("# Secret\n\ntop secret\n", encoding="utf-8")
    (docs / "link.md").symlink_to(secret)
    lab = Lab(tmp_path / "home")
    try:
        res = lab.ingest_corpus(str(docs))
        assert res.file_count == 2 and any("links outside" in w for w in res.warnings)
    finally:
        lab.db.close()


def test_reingest_with_runs_needs_explicit_replace(lab):
    lab.ingest_corpus("@sample")
    lab.run_chunking_ablation("sample", ["fixed"], [128], [0], "hash")
    with pytest.raises(LabError, match="replace=true"):
        lab.ingest_corpus("@sample")
    lab.ingest_corpus("@sample", replace=True)
    assert lab.db.list_runs() == []  # replacing deletes the old runs, as documented


# ------------------------------------------------------------ HTTP transport
def test_http_refuses_public_bind_without_token():
    server = build_server()
    with pytest.raises(HttpConfigError, match="RAGDIAL_AUTH_TOKEN"):
        build_http_app(server, "0.0.0.0", token=None)
    build_http_app(server, "0.0.0.0", token=None, allow_unauthenticated=True)  # explicit opt-out
    build_http_app(server, "127.0.0.1", token=None)  # localhost is fine


def _call(app, path="/mcp", headers=None):
    sent: list[dict] = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(msg):
        sent.append(msg)

    async def downstream(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    scope = {"type": "http", "path": path, "headers": [(k.encode(), v.encode()) for k, v in (headers or {}).items()]}
    asyncio.run(BearerAuth(downstream, "s3cret")(scope, receive, send) if app is None else app(scope, receive, send))
    return sent[0]["status"]


def test_bearer_auth_middleware():
    assert _call(None) == 401
    assert _call(None, headers={"authorization": "Bearer wrong"}) == 401
    assert _call(None, headers={"authorization": "Bearer s3cret"}) == 200
    assert _call(None, path="/health") == 200  # health checks need no token


def test_dns_rebinding_protection_is_on_with_extra_hosts(monkeypatch):
    from ragdial_mcp.http_transport import security_settings
    monkeypatch.setenv("RAGDIAL_ALLOWED_HOSTS", "ragdial.internal:*")
    s = security_settings()
    assert s.enable_dns_rebinding_protection
    assert "localhost:*" in s.allowed_hosts and "ragdial.internal:*" in s.allowed_hosts
    assert "http://ragdial.internal:*" in s.allowed_origins
