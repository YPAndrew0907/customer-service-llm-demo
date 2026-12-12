"""LLMDEMO_LOCAL_GENERATOR: POST /api/generate and POST /api/step_trace exist only when it is 1.

conftest.py turns the flag on for the module-level app that the generator tests use; every test here builds its own
app through server.create_app() and never loads the local reply model.
"""
from __future__ import annotations

import threading

import pytest
from fastapi.testclient import TestClient

from llmdemo import generate, server

GENERATOR_PATHS = ["/api/generate", "/api/step_trace"]
LOADER = server.get_local_generator  # the lru-cached loader, kept before any test replaces it


@pytest.fixture
def no_generator(monkeypatch):
    """Any attempt to load the local reply model fails the test."""
    def load(*args, **kwargs):
        pytest.fail("the local generator must not be loaded")

    monkeypatch.setattr(server, "get_local_generator", load)
    monkeypatch.setattr(server, "_local_generator", load)
    monkeypatch.setattr(generate, "get_local_generator", load)


def _middleware(app) -> server._RequestLimits:
    TestClient(app).get("/api/fixtures")  # builds the middleware stack
    node = app.middleware_stack
    while not isinstance(node, server._RequestLimits):
        node = node.app
    return node


def test_the_flag_is_off_by_default(monkeypatch):
    monkeypatch.delenv("LLMDEMO_LOCAL_GENERATOR", raising=False)
    assert server.local_generator_enabled() is False
    for value in ("0", "", "true", "yes"):
        monkeypatch.setenv("LLMDEMO_LOCAL_GENERATOR", value)
        assert server.local_generator_enabled() is False
    monkeypatch.setenv("LLMDEMO_LOCAL_GENERATOR", "1")
    assert server.local_generator_enabled() is True


@pytest.mark.parametrize("path", GENERATOR_PATHS)
@pytest.mark.parametrize("unset", [True, False])
def test_flag_off_both_paths_answer_404_and_load_nothing(monkeypatch, no_generator, path, unset):
    if unset:
        monkeypatch.delenv("LLMDEMO_LOCAL_GENERATOR", raising=False)
    else:
        monkeypatch.setenv("LLMDEMO_LOCAL_GENERATOR", "0")
    loaded_before = LOADER.cache_info().currsize
    app = server.create_app()
    client = TestClient(app)
    valid = {"text": "Where is my refund?", "max_new_tokens": 1}
    for response in (client.post(path, json=valid), client.post(path, json={}), client.post(path, content=b"not json"),
                     client.get(path)):
        assert response.status_code == 404, (path, response.status_code)
        assert response.json() == {"detail": server.LOCAL_GENERATOR_OFF}
    assert not any(getattr(route, "endpoint", None) in (server.generate, server.step_trace) for route in app.routes)
    assert LOADER.cache_info().currsize == loaded_before  # 0 unless a generator test earlier in the session loaded it


def test_flag_off_the_paths_take_no_model_slot(monkeypatch, no_generator):
    """In the lite runtime the generator slot is the encoder slot: with the flag off a POST must neither wait for it
    nor take it, so a flood of these requests cannot hold up traces."""
    app = server.create_app(local_generator=False)
    limits = _middleware(app)
    assert limits.local_generator is False
    assert limits.encoder_slot.acquire(blocking=False)
    try:
        for path in GENERATOR_PATHS:
            assert TestClient(app).post(path, json={"text": "hi"}).status_code == 404
        assert limits.generator_slot.acquire(blocking=False) is (limits.generator_slot is not limits.encoder_slot)
        if limits.generator_slot is not limits.encoder_slot:
            limits.generator_slot.release()
    finally:
        limits.encoder_slot.release()


def test_flag_off_the_start_ignores_the_preload_and_require_flags(monkeypatch, no_generator, capsys):
    monkeypatch.setenv("LLMDEMO_PRELOAD_GENERATOR", "1")
    monkeypatch.setenv("LLMDEMO_REQUIRE_GENERATOR", "1")
    monkeypatch.setattr(server, "get_encoder", lambda: None)
    monkeypatch.setattr(server, "get_bank", lambda: None)
    server._warm(local_generator=False)
    assert "ignored" in capsys.readouterr().out
    monkeypatch.setenv("LLMDEMO_LOCAL_GENERATOR", "0")
    server._warm()
    assert server._require_generator() is False


def test_flag_off_health_passes_and_says_so(monkeypatch, no_generator):
    monkeypatch.delenv("LLMDEMO_LOCAL_GENERATOR", raising=False)
    monkeypatch.setenv("LLMDEMO_REQUIRE_GENERATOR", "1")  # a leftover dashboard value changes nothing
    response = TestClient(server.create_app()).get("/api/health")
    assert response.status_code == 200
    assert response.json()["generator"]["enabled"] is False and response.json()["generator"]["loaded"] is False


def test_flag_off_the_page_endpoints_still_work(monkeypatch, no_generator):
    """The page's endpoints never touch the generator; validation answers before any model work."""
    monkeypatch.setattr(server, "build_trace", lambda *a, **k: {"version": 1})
    client = TestClient(server.create_app(local_generator=False))
    assert client.post("/api/trace", json={"text": "hi"}).json() == {"version": 1}
    assert client.post("/api/reply", json={"text": " "}).status_code == 422
    assert client.get("/api/fixtures").status_code == 200


def test_flag_on_registers_both_paths(monkeypatch, no_generator):
    """With the flag on the paths exist: an invalid body reaches validation (422), so nothing loads."""
    client = TestClient(server.create_app(local_generator=True))
    for path in GENERATOR_PATHS:
        response = client.post(path, json={})
        assert response.status_code == 422 and "empty" in response.json()["detail"]
    assert server.app.state.local_generator is True  # conftest.py turns it on for the generator tests


def test_flag_on_generation_still_holds_its_slot(monkeypatch):
    """The admission rule of the generator endpoints is unchanged when they are registered."""
    entered, release = threading.Event(), threading.Event()

    class SlowGenerator:
        def stream(self, *args, **kwargs):
            yield {"event": "prompt", "data": {}}
            entered.set()
            assert release.wait(10)
            yield {"event": "done", "data": {"text": "hello"}}

    monkeypatch.setattr(server, "get_local_generator", SlowGenerator)
    app = server.create_app(local_generator=True)
    client = TestClient(app)
    worker = threading.Thread(target=client.post, args=("/api/generate",), kwargs={"json": {"text": "hi"}})
    worker.start()
    try:
        assert entered.wait(10)
        busy = TestClient(app).post("/api/step_trace", json={"text": "hi"})
        assert busy.status_code == 503 and "busy" in busy.json()["detail"]
    finally:
        release.set()
        worker.join(10)
