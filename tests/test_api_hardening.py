"""Regression tests for API-boundary defects (rate limit, XFF, delete 404)."""
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from ai_congress.api.security import RateLimiter


def _req(peer, xff=None):
    headers = {"x-forwarded-for": xff} if xff else {}
    return SimpleNamespace(client=SimpleNamespace(host=peer), headers=headers)


class TestRateLimiterSpoofing:
    def test_remote_peer_cannot_spoof_loopback_via_xff(self):
        limiter = RateLimiter(limit=1, window_s=60)
        req = _req("203.0.113.5", xff="127.0.0.1")
        assert limiter.is_allowed(req)[0] is True
        assert limiter.is_allowed(req)[0] is False

    def test_remote_peer_cannot_rotate_fake_ips(self):
        limiter = RateLimiter(limit=1, window_s=60)
        assert limiter.is_allowed(_req("203.0.113.5", xff="1.1.1.1"))[0] is True
        assert limiter.is_allowed(_req("203.0.113.5", xff="2.2.2.2"))[0] is False

    def test_idle_entries_pruned(self):
        limiter = RateLimiter(limit=5, window_s=0.0)
        limiter.MAX_TRACKED_IPS = 3
        for i in range(10):
            limiter.is_allowed(_req(f"198.51.100.{i}"))
        assert len(limiter._hits) <= 4


@pytest.fixture
def client():
    from ai_congress.api.main import app

    app.router.on_startup.clear()
    app.router.on_shutdown.clear()
    return TestClient(app, raise_server_exceptions=False)


def test_rate_limit_returns_429_not_500(client, monkeypatch):
    from ai_congress.api.state import security_ctx

    limiter = RateLimiter(limit=1, window_s=60, limit_loopback=True)
    monkeypatch.setattr(security_ctx, "rate_limiter", limiter)
    assert client.get("/api/personality-lists").status_code == 200
    resp = client.get("/api/personality-lists")
    assert resp.status_code == 429
    assert "Rate limit" in resp.json()["detail"]


def test_delete_missing_document_is_404(client, monkeypatch):
    from ai_congress.api.routes import documents

    class _Rag:
        async def delete_document(self, document_id):
            return False

    monkeypatch.setattr(documents, "rag_engine", _Rag())
    resp = client.delete("/api/documents/nope")
    assert resp.status_code == 404


def test_request_log_redacts_credentials(client, caplog):
    import logging

    with caplog.at_level(logging.DEBUG, logger="ai_congress.api.main"):
        client.get(
            "/api/personality-lists",
            headers={"X-API-Key": "s3cret-key", "Authorization": "Bearer tok123", "Cookie": "sid=abc999"},
        )
    text = caplog.text
    assert "Headers" in text
    for secret in ("s3cret-key", "tok123", "abc999"):
        assert secret not in text


def test_chat_rag_top_k_never_zero(client, monkeypatch):
    from ai_congress.api.routes import chat as chat_routes

    seen = []

    class _Rag:
        async def retrieve_context(self, query, top_k=None, document_id=None):
            seen.append(top_k)
            return []

    monkeypatch.setattr(chat_routes, "rag_engine", _Rag())
    monkeypatch.setattr(chat_routes.config.rag, "top_k", 2)
    monkeypatch.setattr(chat_routes.event_logger, "log", lambda *a, **k: None)

    async def _noop(*a, **k):
        return None

    monkeypatch.setattr(chat_routes.event_logger, "log_session", _noop)

    async def _swarm(**kw):
        return {"final_answer": "x", "confidence": 1.0}

    monkeypatch.setattr(chat_routes.swarm, "multi_model_swarm", _swarm)
    resp = client.post("/api/chat", json={
        "prompt": "q", "models": ["m"], "mode": "multi_model",
        "document_ids": ["a", "b", "c", "d", "e"],
    })
    assert resp.status_code == 200, resp.text
    assert seen == [1] * 5


def test_xff_uses_rightmost_hop_from_loopback_proxy():
    # nginx appends the real client last; the client-supplied prefix is untrusted.
    limiter = RateLimiter(limit=1, window_s=60)
    spoofed = _req("127.0.0.1", xff="127.0.0.1, 203.0.113.9")
    assert limiter.is_allowed(spoofed)[0] is True
    assert limiter.is_allowed(spoofed)[0] is False
    assert list(limiter._hits) == ["203.0.113.9"]


def test_request_log_redacts_query_credentials(client, caplog):
    import logging

    with caplog.at_level(logging.DEBUG, logger="ai_congress.api.main"):
        client.get("/api/personality-lists?api_key=qk-777&token=tk-888&page=2")
    assert "qk-777" not in caplog.text and "tk-888" not in caplog.text
    assert "page" in caplog.text


def test_model_pull_requires_api_key_when_enabled(monkeypatch):
    # The shared-key dependency is bound when the route module is imported, so
    # re-import it with the enforcing variant to prove the pull route carries it.
    import importlib

    from fastapi import FastAPI

    from ai_congress.api import state
    from ai_congress.api.routes import models as models_routes
    from ai_congress.api.security import create_require_api_key

    pulled = []

    async def _pull(name):
        pulled.append(name)
        return True

    try:
        monkeypatch.setattr(state.security_ctx, "require_api_key", create_require_api_key(True, "k-123"))
        importlib.reload(models_routes)
        monkeypatch.setattr(models_routes.model_registry, "pull_model", _pull)
        app = FastAPI()
        app.include_router(models_routes.router)
        c = TestClient(app)
        assert c.post("/api/models/pull/m").status_code == 401
        assert pulled == []
        assert c.post("/api/models/pull/m", headers={"X-API-Key": "k-123"}).status_code == 200
        assert pulled == ["m"]
    finally:
        monkeypatch.undo()
        importlib.reload(models_routes)


def _stub_ws_swarm(monkeypatch):
    from ai_congress.api import main as api_main

    calls = []

    async def _swarm(models=None, prompt=None, **kw):
        calls.append(list(models))
        return {"final_answer": "ok", "confidence": 1.0, "responses": []}

    async def _noop(*a, **k):
        return None

    monkeypatch.setattr(api_main.swarm, "multi_model_swarm", _swarm)
    monkeypatch.setattr(api_main.event_logger, "log", lambda *a, **k: None)
    monkeypatch.setattr(api_main.event_logger, "log_session", _noop)
    return calls


def _ws_drain(ws):
    types = []
    while True:
        msg = ws.receive_json()
        types.append(msg["type"])
        if msg["type"] in ("end", "error"):
            return types, msg


def _client_from(app, host):
    """TestClient whose requests carry ``host`` as peer address (the pinned Starlette has no ``client=``)."""

    async def with_peer(scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            scope["client"] = (host, 5000)
        await app(scope, receive, send)

    return TestClient(with_peer)


def test_ws_chat_is_rate_limited_like_http(monkeypatch):
    from ai_congress.api.main import app
    from ai_congress.api.state import security_ctx

    monkeypatch.setattr(security_ctx, "high_rate_limiter", RateLimiter(limit=2, window_s=60))
    calls = _stub_ws_swarm(monkeypatch)
    remote = _client_from(app, "203.0.113.9")
    with remote.websocket_connect("/ws/chat") as ws:
        for _ in range(2):
            ws.send_json({"prompt": "p", "models": ["m"], "mode": "multi_model"})
            assert _ws_drain(ws)[0][-1] == "end"
        ws.send_json({"prompt": "p", "models": ["m"], "mode": "multi_model"})
        types, msg = _ws_drain(ws)
    assert types == ["error"] and "Rate limit" in msg["message"]
    assert len(calls) == 2


def test_ws_simulation_is_rate_limited_like_http(monkeypatch):
    import ai_congress.core.simulation as sim_mod
    from ai_congress.api.main import app
    from ai_congress.api.state import security_ctx

    ran = []

    class _Sim:
        def __init__(self, **kw):
            ran.append(kw)

        async def run(self):
            yield {"type": "simulation_end"}

    monkeypatch.setattr(sim_mod, "CongressSimulation", _Sim)
    monkeypatch.setattr(security_ctx, "high_rate_limiter", RateLimiter(limit=1, window_s=60))
    remote = _client_from(app, "203.0.113.9")
    with remote.websocket_connect("/ws/simulation") as ws:
        ws.send_json({"topic": "t"})
        assert ws.receive_json()["type"] == "simulation_end"
    with remote.websocket_connect("/ws/simulation") as ws:
        ws.send_json({"topic": "t"})
        assert ws.receive_json()["type"] == "error"
    assert len(ran) == 1


def test_ws_loopback_client_stays_exempt(monkeypatch):
    from ai_congress.api.main import app
    from ai_congress.api.state import security_ctx

    monkeypatch.setattr(security_ctx, "high_rate_limiter", RateLimiter(limit=1, window_s=60))
    calls = _stub_ws_swarm(monkeypatch)
    local = _client_from(app, "127.0.0.1")
    with local.websocket_connect("/ws/chat") as ws:
        for _ in range(3):
            ws.send_json({"prompt": "p", "models": ["m"], "mode": "multi_model"})
            assert _ws_drain(ws)[0][-1] == "end"
    assert len(calls) == 3


def test_ws_simulation_clamps_tick_count(monkeypatch):
    import ai_congress.core.simulation as sim_mod
    from ai_congress.api.main import MAX_WS_SIM_TICKS, app

    seen = []

    class _Sim:
        def __init__(self, **kw):
            seen.append(kw)

        async def run(self):
            yield {"type": "simulation_end"}

    monkeypatch.setattr(sim_mod, "CongressSimulation", _Sim)
    client = _client_from(app, "127.0.0.1")
    for requested, expected in ((1_000_000_000, MAX_WS_SIM_TICKS), (-5, 1), (30, 30)):
        with client.websocket_connect("/ws/simulation") as ws:
            ws.send_json({"topic": "t", "num_agents": 999, "num_ticks": requested})
            assert ws.receive_json()["type"] == "simulation_end"
        assert seen[-1]["num_ticks"] == expected
        assert seen[-1]["num_agents"] == 10


def test_ws_chat_rejects_oversized_or_malformed_model_list(monkeypatch):
    from ai_congress.api.main import MAX_WS_MODELS, app

    calls = _stub_ws_swarm(monkeypatch)
    client = _client_from(app, "127.0.0.1")
    with client.websocket_connect("/ws/chat") as ws:
        for bad in ([f"m{i}" for i in range(MAX_WS_MODELS + 1)], "not-a-list", [1, 2]):
            ws.send_json({"prompt": "p", "models": bad, "mode": "multi_model"})
            types, _ = _ws_drain(ws)
            assert types == ["error"]
        # The socket survives a refusal and still serves a well-formed request.
        ws.send_json({"prompt": "p", "models": ["m"] * MAX_WS_MODELS, "mode": "multi_model"})
        assert _ws_drain(ws)[0][-1] == "end"
    assert calls == [["m"] * MAX_WS_MODELS]


def test_transcribe_removes_temp_upload_on_every_exit_path(client, monkeypatch):
    import os

    from ai_congress.api.routes import voice as voice_routes

    paths = []

    class _Boom:
        def __init__(self, exc):
            self.exc = exc

        def transcribe_file(self, path):
            paths.append(path)
            raise self.exc

    class _Ok:
        def transcribe_file(self, path):
            paths.append(path)
            return {"text": "t", "language": "en", "segments": []}

    for transcriber, status in (
        (_Boom(RuntimeError("no whisper")), 501),
        (_Boom(ValueError("bad audio")), 500),
        (_Ok(), 200),
    ):
        monkeypatch.setattr(voice_routes, "voice_transcriber", transcriber)
        resp = client.post("/api/audio/transcribe", files={"file": ("a.wav", b"x" * 64, "audio/wav")})
        assert resp.status_code == status
        assert not os.path.exists(paths[-1])


def test_transcribe_rejects_oversized_upload_without_buffering_it(client, monkeypatch):
    import os

    from ai_congress.api.routes import voice as voice_routes

    seen = []

    class _T:
        def transcribe_file(self, path):
            seen.append(os.path.getsize(path))
            return {"text": "t", "language": "en", "segments": []}

    monkeypatch.setattr(voice_routes, "voice_transcriber", _T())
    monkeypatch.setattr(voice_routes, "MAX_AUDIO_BYTES", 1024)
    monkeypatch.setattr(voice_routes, "_CHUNK_BYTES", 256)

    # Within the cap: accepted and transcribed in full.
    ok = client.post("/api/audio/transcribe", files={"file": ("a.wav", b"x" * 1024, "audio/wav")})
    assert ok.status_code == 200 and seen == [1024]

    # Over the cap but inside the multipart slack: the streaming check refuses it.
    over = client.post("/api/audio/transcribe", files={"file": ("a.wav", b"x" * 1025, "audio/wav")})
    assert over.status_code == 413 and seen == [1024]

    # Declared length far over the cap: refused by the middleware before the handler runs.
    huge = client.post("/api/audio/transcribe", files={"file": ("a.wav", b"x" * (200 * 1024), "audio/wav")})
    assert huge.status_code == 413 and seen == [1024]


def test_image_generation_rejects_unbounded_size_and_steps(client, monkeypatch):
    from ai_congress.api.routes import images as image_routes

    calls = []

    class _Gen:
        async def generate_image(self, **kw):
            calls.append(kw)
            return {"success": True}

    monkeypatch.setattr(image_routes, "image_generator", _Gen())
    for bad in ({"width": 100_000}, {"height": 8192}, {"steps": 100_000}, {"width": 0}, {"steps": -1}):
        resp = client.post("/api/images/generate", json={"prompt": "p", **bad})
        assert resp.status_code == 422, bad
    assert calls == []
    ok = client.post("/api/images/generate", json={"prompt": "p", "width": 1024, "height": 1024, "steps": 50})
    assert ok.status_code == 200 and len(calls) == 1
