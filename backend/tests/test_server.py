"""FastAPI endpoints through TestClient. The startup hook runs with the generator preload disabled."""
from __future__ import annotations

import json
import os

os.environ["LLMDEMO_PRELOAD_GENERATOR"] = "0"  # before importing the server: never preload the 1 GB generator

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from llmdemo import server  # noqa: E402
from llmdemo.encoder import MAX_TOKENS  # noqa: E402
from llmdemo.generate import build_prompt  # noqa: E402
from llmdemo.trace import ENCODER_NAME  # noqa: E402


@pytest.fixture(scope="module")
def client(encoder):
    with TestClient(server.app) as c:  # entering the context runs the startup hook (_warm)
        yield c


def _generator_not_loaded():
    raise RuntimeError("the fast tests do not load the local generator")


def _parse_sse(body: str) -> list[tuple[str, dict]]:
    events = []
    for block in body.split("\n\n"):
        if not block.strip():
            continue
        name, data = "message", []
        for line in block.split("\n"):
            if line.startswith("event:"):
                name = line[len("event:"):].strip()
            elif line.startswith("data:"):
                data.append(line[len("data:"):].strip())
        events.append((name, json.loads("\n".join(data))))
    return events


def test_health(client, monkeypatch):
    # health() calls get_local_generator(), which would load the 1 GB model just to report on it
    monkeypatch.setattr(server, "get_local_generator", _generator_not_loaded)
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["encoder"]["name"] == ENCODER_NAME
    assert body["encoder"]["max_tokens"] == MAX_TOKENS and body["encoder"]["labels"] == 28
    assert body["references"] == len(server.get_bank().items) > 0


@pytest.mark.skipif(bool(os.environ.get("LLMDEMO_ALLOWED_ORIGINS", "").strip()),
                    reason="this shell lists allowed origins; the test checks the default")
@pytest.mark.parametrize("origin", ["https://elsewhere.example", "http://127.0.0.1:5173", "http://localhost:5173"])
def test_cross_origin_callers_are_refused_by_default(client, origin):
    """With no LLMDEMO_ALLOWED_ORIGINS the server allows no other origin, whatever the generator flags say
    (production now runs with both at 0; the default used to depend on the require flag)."""
    preflight = client.options("/api/trace", headers={"Origin": origin, "Access-Control-Request-Method": "POST",
                                                      "Access-Control-Request-Headers": "content-type"})
    assert preflight.status_code == 400 and "access-control-allow-origin" not in preflight.headers
    r = client.get("/api/fixtures", headers={"Origin": origin})
    assert r.status_code == 200 and "access-control-allow-origin" not in r.headers


def test_trace_returns_version_one_and_six_tokens(client):
    r = client.post("/api/trace", json={"text": "I am afraid."})
    assert r.status_code == 200
    body = r.json()
    assert body["version"] == 1
    assert len(body["tokens"]) == 6
    assert [t["id"] for t in body["tokens"]] == [0, 100, 524, 6023, 4, 2]


def test_trace_rejects_empty_text(client):
    assert client.post("/api/trace", json={"text": ""}).status_code == 422


def test_fixtures_are_listed_and_served(client):
    r = client.get("/api/fixtures")
    assert r.status_code == 200
    assert "struggling" in r.json()["fixtures"]
    r = client.get("/api/fixtures/struggling")
    assert r.status_code == 200 and r.json()["version"] == 1


def test_unknown_fixture_is_404(client):
    assert client.get("/api/fixtures/nope").status_code == 404


def test_references(client):
    r = client.get("/api/references")
    assert r.status_code == 200
    body = r.json()
    refs, n = body["references"], len(server.get_bank().items)
    assert body["n_total"] == n > 0 and body["offset"] == 0 and len(refs) == min(n, server.MAX_REFERENCES_PAGE)
    assert all(set(ref) == {"id", "text", "group", "answer"} for ref in refs)
    assert refs[0]["id"] == "refund-1" and refs[0]["text"] == "Where is my refund?"
    assert all(isinstance(ref["answer"], str) and ref["answer"] for ref in refs)
    # pages: the entries in file order, from any offset; a page is at most MAX_REFERENCES_PAGE entries
    page = client.get("/api/references", params={"offset": 1, "limit": 2}).json()
    assert [x["id"] for x in page["references"]] == [x["id"] for x in server.get_bank().public()[1:3]]
    assert client.get("/api/references", params={"limit": server.MAX_REFERENCES_PAGE + 1}).status_code == 422
    assert client.get("/api/references", params={"offset": n}).json()["references"] == []


def test_trace_similarity_has_the_match_line(client):
    sim = client.post("/api/trace", json={"text": "Where is my refund?", "include_attention": False}).json()["similarity"]
    assert sim["best"].startswith("refund-") and sim["matched"] is True
    assert 0 < sim["threshold"] < 1
    assert set(sim["references"][0]) == {"id", "text", "group", "answer", "first", "norm", "dot", "cos", "terms"}


@pytest.mark.slow
def test_generate_streams_prompt_steps_and_done(client, generator):
    req = {"text": "Tell me a joke.", "seed": 3, "max_new_tokens": 4,
           "emotions": [{"label": "amusement", "p": 0.42}],
           "reference": {"id": "refund-1", "text": "Where is my refund?", "cos": 0.8,
                         "answer": "Refunds take 5 to 7 business days on the Returns page."}}
    r = client.post("/api/generate", json=req)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(r.text)
    kinds = [name for name, _ in events]
    assert kinds[0] == "prompt" and kinds[-1] == "done", kinds
    assert set(kinds[1:-1]) == {"step", "step_trace"} and kinds[1] == "step_trace"
    prompt, done = events[0][1], events[-1][1]
    expected = build_prompt(req["emotions"], req["reference"])
    system = expected["system_prompt"]
    assert prompt["system_prompt"] == system  # added by the server
    assert prompt["prompt_parts"] == expected["parts"]  # added by the server, consistent with the prompt
    parts = prompt["prompt_parts"]
    assert parts["facts"]["text"] == req["reference"]["answer"] and parts["tone"]["rule"] == "happy"
    for part in parts.values():
        assert part is None or part["text"] in system
    assert prompt["messages"][0] == {"role": "system", "content": system}
    assert prompt["messages"][-1] == {"role": "user", "content": req["text"]}
    assert done["steps"] == kinds.count("step") <= req["max_new_tokens"]
    assert client.get("/api/health").json()["generator"]["available"] is True


@pytest.mark.slow
def test_generate_without_a_match_sends_null_facts(client, generator):
    req = {"text": "I love ice cream", "seed": 7, "max_new_tokens": 1,
           "emotions": [{"label": "love", "p": 0.9}], "reference": None}
    events = _parse_sse(client.post("/api/generate", json=req).text)
    assert events[0][0] == "prompt" and events[-1][0] == "done"
    prompt = events[0][1]
    parts = prompt["prompt_parts"]
    assert parts["facts"] is None and parts["emotion"]["text"] == "love (probability 0.900)"
    assert prompt["system_prompt"] == build_prompt(req["emotions"], None)["system_prompt"]
    assert all(part is None or part["text"] in prompt["system_prompt"] for part in parts.values())
