"""POST /api/reply (server-sent events) with the provider call mocked: no test reaches OpenAI."""
from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock

os.environ["LLMDEMO_PRELOAD_GENERATOR"] = "0"  # before importing the server: never preload the generator

import anyio  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from llmdemo import hosted_reply as hosted  # noqa: E402
from llmdemo import server  # noqa: E402
from llmdemo.trace import REFERENCE_GATE, ROOT, build_trace  # noqa: E402

FIXTURES = ROOT / "fixtures"
RECORDINGS = ["keyboard-refund", "refund-calm", "refund-upset", "refund-zh", "refund-zh-error"]
TEXT = "Where's the refund of my keyboard?"


def faq(group, cosine, phrasing=1):
    return {"id": f"{group}-{phrasing}", "group": group, "text": f"Question {phrasing} about {group}",
            "answer": f"Policy for {group}", "cos": cosine}


RANKED = [faq("keyboard-price", 0.7726), faq("keyboard-price", 0.7710, 2), faq("refund", 0.7505)]
FOUND = {"ranked": RANKED, "n_references": 1000, "label": "curiosity", "p": 0.8149}


def completion(used_faq, reply="Check the Returns page.", finish="stop"):
    return {"model": hosted.MODEL,
            "choices": [{"finish_reason": finish,
                         "message": {"content": json.dumps({"used_faq": used_faq, "reply": reply})}}]}


def parse_sse(body: str) -> list[tuple[str, dict]]:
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


def post_reply(text=TEXT) -> list[tuple[str, dict]]:
    response = TestClient(server.app).post("/api/reply", json={"text": text})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["connection"] == "close"  # no reply stream leaves an idle connection behind
    return parse_sse(response.text)


def encoder_slot() -> threading.BoundedSemaphore:
    """The middleware's encoder slot, shared with /api/trace."""
    TestClient(server.app).get("/api/fixtures")  # builds the middleware stack
    node = server.app.middleware_stack
    while not isinstance(node, server._RequestLimits):
        node = node.app
    return node.encoder_slot


def slot_is_free(slot) -> bool:
    if not slot.acquire(blocking=False):
        return False
    slot.release()
    return True


def provider(monkeypatch, status=200, body=None, error=None, delay=0.0) -> MagicMock:
    """Replace the HTTPS connection with a mock that answers `body` (or raises `error`)."""
    connect = MagicMock()
    conn = connect.return_value
    response = conn.getresponse.return_value.__enter__.return_value
    response.status = status
    response.read.return_value = json.dumps(completion(2) if body is None else body).encode()

    def request(*args, **kwargs):
        if delay:
            time.sleep(delay)
        if error is not None:
            raise error

    conn.request.side_effect = request
    monkeypatch.setattr(hosted.http.client, "HTTPSConnection", connect)
    return connect


def sent_payload(connect: MagicMock) -> dict:
    method, path, body, headers = connect.return_value.request.call_args.args
    assert (method, path) == ("POST", "/v1/chat/completions")
    assert headers["Authorization"] == "Bearer unit-test-placeholder"
    return json.loads(body)


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    """No real connection, a fresh call budget, no key unless a test sets one; every test must leave every hosted-call
    permit free and nobody in the waiting room."""
    def no_network(*args, **kwargs):
        pytest.fail("a test tried to open a real connection to the provider")

    monkeypatch.setattr(hosted.http.client, "HTTPSConnection", no_network)
    monkeypatch.setattr(hosted, "_call_times", deque())
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLMDEMO_HOSTED_DAILY_LIMIT", raising=False)
    monkeypatch.delenv("LLMDEMO_HOSTED_CONCURRENCY", raising=False)
    assert hosted._permits.in_use == 0 and hosted.waiting.count == 0
    yield
    assert hosted._permits.in_use == 0, "a hosted-call permit was left held"
    assert hosted.waiting.count == 0, "a request was left in the waiting room"


def take_all_permits() -> int:
    """Hold every hosted-call permit, as calls in flight would; returns how many were taken."""
    taken = 0
    while hosted._permits.acquire(blocking=False):
        taken += 1
    return taken


def free_permits(n: int) -> None:
    for _ in range(n):
        hosted._permits.release()


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "unit-test-placeholder")
    monkeypatch.setattr(hosted, "retrieve", lambda text: FOUND)


# ---------------------------------------------------------------- the prompt
def test_shortlist_gate_uses_best_score_and_keeps_first_phrasing_per_topic():
    delivery, refund = faq("delivery", 0.50), faq("refund", 0.42)
    ranked = [delivery, faq("delivery", 0.49, phrasing=2), refund]
    assert hosted.choose_candidates(ranked) == [{"n": 1, **delivery}, {"n": 2, **refund}]
    assert hosted.choose_candidates([faq("refund", 0.4999)]) == []
    assert hosted.REFERENCE_GATE == REFERENCE_GATE == 0.5


def test_every_number_in_the_prompt_has_three_digits_as_the_page_prints_it():
    ranked = [faq("keyboard-price", 0.77264), faq("refund", 0.7505), faq("returns", 0.7)]
    prompt = hosted.build_prompt(TEXT, ranked, 1000, "curiosity", 0.81487)
    assert [c["cos"] for c in prompt["candidates"]] == [0.773, 0.75, 0.7]
    assert prompt["best_cosine"] == 0.773 and prompt["tone"]["p"] == 0.815
    entries = [line for line in prompt["user"].split("\n") if line.startswith("[")]
    assert [line.split(") Q:")[0] for line in entries] == ["[1] (cosine 0.773", "[2] (cosine 0.750", "[3] (cosine 0.700"]
    assert hosted.user_message("Hi", [{"n": 1, "text": "Q", "answer": "A", "cos": 1.0}]).count("(cosine 1.000)") == 1


def test_gate_reads_the_unrounded_cosine_as_stage_three_does():
    prompt = hosted.build_prompt(TEXT, [faq("refund", 0.4996)], 1000, "neutral", 0.9)
    assert prompt["candidates"] == [] and prompt["best_cosine"] == 0.5 and prompt["gate"] == 0.5
    assert prompt["user"].endswith("No FAQ entry is provided for this message.")


@pytest.mark.parametrize("name", RECORDINGS)
def test_prompt_rebuilt_from_the_recorded_trace_equals_the_recorded_prompt(name):
    trace = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    recorded = json.loads((FIXTURES / f"reply-{name}.json").read_text(encoding="utf-8"))["events"][0]
    assert recorded["event"] == "prompt"
    sim, top = trace["similarity"], trace["emotion"]["top"][0]
    built = hosted.build_prompt(trace["input"]["text"], sim["references"], sim["n_references"], top["label"], top["p"])
    assert built == recorded["data"]
    assert list(built) == list(recorded["data"])
    assert all(list(a) == list(b) for a, b in zip(built["candidates"], recorded["data"]["candidates"]))
    assert built["tone"]["text"] in built["system"]
    if sim.get("n_topics") is not None:
        assert len(built["candidates"]) == (sim["n_topics"] if sim["references"][0]["cos"] >= REFERENCE_GATE else 0)


@pytest.mark.parametrize("name, used_id", [("keyboard-refund", "refund-1"), ("refund-calm", "refund-1"),
                                           ("refund-upset", "refund-2"), ("refund-zh", None)])
def test_recorded_reply_names_the_entry_it_used(name, used_id):
    prompt, done = (e["data"] for e in json.loads((FIXTURES / f"reply-{name}.json").read_text(encoding="utf-8"))["events"])
    assert (prompt["candidates"][done["used_faq"] - 1]["id"] if done["used_faq"] else None) == used_id


def test_retrieval_matches_the_trace_of_the_same_message(encoder, bank):
    found = hosted.retrieve(TEXT)
    trace = build_trace(TEXT, enc=encoder, bank=bank, include_attention=False)
    sim = trace["similarity"]
    assert found["ranked"] == sim["references"] and found["n_references"] == sim["n_references"]
    assert (found["label"], found["p"]) == (trace["emotion"]["top"][0]["label"], trace["emotion"]["top"][0]["p"])
    prompt = hosted.build_prompt(TEXT, found["ranked"], found["n_references"], found["label"], found["p"])
    assert prompt["gate"] == sim["reference_gate"] and prompt["n_phrasings"] == len(sim["references"])
    assert len(prompt["candidates"]) == (sim["n_topics"] if prompt["best_cosine"] >= prompt["gate"] else 0)


@pytest.mark.parametrize("n, allowed", [(2, [1, 2, None]), (1, [1, None]), (0, [None])])
def test_schema_allows_only_listed_entry_numbers_or_null(n, allowed):
    prompt = hosted.build_prompt(TEXT, RANKED, 1000, "curiosity", 0.8149)
    prompt["candidates"] = prompt["candidates"][:n]
    fmt = hosted.request_body(prompt)["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True
    schema = fmt["json_schema"]["schema"]
    assert schema["additionalProperties"] is False and schema["required"] == ["used_faq", "reply"]
    assert schema["properties"]["used_faq"]["enum"] == allowed


@pytest.mark.parametrize("index", [1, 2, None])
def test_selected_entry_is_one_based_or_null(index):
    assert hosted.parse_result(completion(index), 2) == (index, "Check the Returns page.")


@pytest.mark.parametrize("result", [completion(0), completion(3), completion(True), completion(1, reply=" "),
                                    completion(1, finish="length"), {"choices": []}])
def test_invalid_selection_or_incomplete_reply_is_a_provider_error(result):
    with pytest.raises(hosted.ReplyError) as caught:
        hosted.parse_result(result, 2)
    assert caught.value.kind == "provider"


# ---------------------------------------------------------------- the endpoint
def test_prompt_event_carries_exactly_what_is_sent_then_done(monkeypatch, configured):
    connect = provider(monkeypatch, body=completion(2, reply="  Refunds take 5 to 7 business days.  "))
    events = post_reply()
    assert [name for name, _ in events] == ["prompt", "done"]
    prompt, done = events[0][1], events[1][1]
    assert prompt == hosted.build_prompt(TEXT, RANKED, 1000, "curiosity", 0.8149)
    assert [c["n"] for c in prompt["candidates"]] == [1, 2] and prompt["candidates"][1]["group"] == "refund"
    assert prompt["tone"] == {"label": "curiosity", "p": 0.815, "rule": "neutral",
                              "text": "State the helpful facts directly and briefly, and skip apologies or extra small talk."}
    assert (prompt["best_cosine"], prompt["gate"], prompt["n_phrasings"], prompt["n_references"]) == (0.773, 0.5, 3, 1000)

    request = sent_payload(connect)
    assert request["messages"] == [{"role": "system", "content": prompt["system"]},
                                   {"role": "user", "content": prompt["user"]}]
    assert request["model"] == prompt["model"] == hosted.MODEL
    assert request["reasoning_effort"] == "medium" and request["store"] is False and "temperature" not in request
    assert request["response_format"]["json_schema"]["schema"]["properties"]["used_faq"]["enum"] == [1, 2, None]
    assert "[2] (cosine 0.750) Q: Question 1 about refund\n    A: Policy for refund" in prompt["user"]
    assert prompt["tone"]["text"] in prompt["system"]
    assert connect.call_args.args == ("api.openai.com",) and 0 < connect.call_args.kwargs["timeout"] <= 120

    assert set(done) == {"model", "text", "used_faq", "elapsed_ms"}
    assert done["text"] == "Refunds take 5 to 7 business days." and done["used_faq"] == 2
    assert done["model"] == hosted.MODEL and isinstance(done["elapsed_ms"], int) and done["elapsed_ms"] >= 0
    assert len(hosted._call_times) == 1


def test_under_the_gate_no_entries_are_sent_and_only_null_is_allowed(monkeypatch, configured):
    monkeypatch.setattr(hosted, "retrieve", lambda text: {**FOUND, "ranked": [faq("refund", 0.3602)]})
    connect = provider(monkeypatch, body=completion(None, reply="I do not have that on file."))
    events = post_reply()
    prompt, done = events[0][1], events[1][1]
    assert prompt["candidates"] == [] and prompt["user"].endswith("No FAQ entry is provided for this message.")
    assert sent_payload(connect)["response_format"]["json_schema"]["schema"]["properties"]["used_faq"]["enum"] == [None]
    assert done["used_faq"] is None


def test_missing_key_sends_the_prompt_then_not_configured(monkeypatch):
    monkeypatch.setattr(hosted, "retrieve", lambda text: FOUND)
    events = post_reply()
    assert [name for name, _ in events] == ["prompt", "error"]
    assert events[1][1] == {"message": "The reply model is not set up on this server.", "kind": "not_configured"}
    assert len(hosted._call_times) == 0


@pytest.mark.parametrize("status, kind", [(429, "limit"), (401, "not_configured"), (403, "not_configured"),
                                          (404, "not_configured"), (500, "provider"), (503, "provider")])
def test_provider_status_maps_to_one_plain_sentence(monkeypatch, configured, status, kind):
    provider(monkeypatch, status=status)
    events = post_reply()
    assert [name for name, _ in events] == ["prompt", "error"]
    error = events[1][1]
    assert error["kind"] == kind and set(error) == {"message", "kind"}
    assert not any(ch.isdigit() for ch in error["message"]) and error["message"].endswith(".")
    assert len(hosted._call_times) == 1  # the attempt was billable, so it counts


@pytest.mark.parametrize("error, kind", [(TimeoutError("timed out"), "timeout"),
                                         (ConnectionRefusedError("refused"), "provider")])
def test_transport_failures_map_to_timeout_or_provider(monkeypatch, configured, error, kind):
    provider(monkeypatch, error=error)
    events = post_reply()
    assert events[-1] == ("error", {"message": hosted.MESSAGES[kind], "kind": kind})


def test_unusable_answer_is_a_provider_error(monkeypatch, configured):
    provider(monkeypatch, body=completion(7))  # entry 7 does not exist
    events = post_reply()
    assert events[-1][0] == "error" and events[-1][1]["kind"] == "provider"


def test_retrieval_failure_is_one_error_and_frees_the_slot(monkeypatch):
    def broken(text):
        raise RuntimeError("encoder failed")

    monkeypatch.setattr(hosted, "retrieve", broken)
    events = post_reply()
    assert [name for name, _ in events] == ["error"] and events[0][1]["kind"] == "provider"
    assert slot_is_free(encoder_slot())


def test_old_route_is_gone():
    assert TestClient(server.app).post("/api/hosted-reply", json={"text": TEXT}).status_code != 200
    assert not hasattr(hosted, "hosted_reply")


# ---------------------------------------------------------------- the daily limit
def test_daily_limit_comes_from_the_environment(monkeypatch, configured):
    monkeypatch.setenv("LLMDEMO_HOSTED_DAILY_LIMIT", "2")
    connect = provider(monkeypatch)
    assert [post_reply()[-1][0] for _ in range(2)] == ["done", "done"]
    events = post_reply()
    assert [name for name, _ in events] == ["prompt", "error"]
    assert events[1][1] == {"message": "The reply model has reached today's limit for this demo.", "kind": "limit"}
    assert connect.return_value.request.call_count == 2 and len(hosted._call_times) == 2
    assert server.health()["hosted"]["daily_limit"] == 2


def test_default_limit_is_two_hundred_and_zero_turns_calls_off(monkeypatch, configured):
    assert hosted.daily_limit() == hosted.DEFAULT_DAILY_LIMIT == 200
    monkeypatch.setenv("LLMDEMO_HOSTED_DAILY_LIMIT", "0")
    provider(monkeypatch)
    assert post_reply()[-1][1]["kind"] == "limit"
    assert len(hosted._call_times) == 0


@pytest.mark.parametrize("bad", ["-1", "many", "2.5"])
def test_malformed_limit_stops_the_start(monkeypatch, bad):
    monkeypatch.setenv("LLMDEMO_HOSTED_DAILY_LIMIT", bad)
    monkeypatch.setattr(server, "get_encoder", lambda: pytest.fail("the limit is checked before the models load"))
    with pytest.raises(ValueError, match="LLMDEMO_HOSTED_DAILY_LIMIT"):
        server._warm()


@pytest.mark.parametrize("bad", ["0", "-1", "17", "six", "2.5"])
def test_malformed_concurrency_stops_the_start(monkeypatch, bad):
    monkeypatch.setenv("LLMDEMO_HOSTED_CONCURRENCY", bad)
    monkeypatch.setattr(server, "get_encoder", lambda: pytest.fail("the setting is checked before the models load"))
    with pytest.raises(ValueError, match="LLMDEMO_HOSTED_CONCURRENCY must be a whole number from 1 to 16"):
        server._warm()


def test_expired_attempt_frees_one_place_in_the_rolling_budget(monkeypatch):
    call_times = deque([float("-inf")])
    monkeypatch.setattr(hosted, "_call_times", call_times)
    for _ in range(hosted.DEFAULT_DAILY_LIMIT):
        hosted._reserve_call()
    assert len(call_times) == hosted.DEFAULT_DAILY_LIMIT and all(t >= 0 for t in call_times)
    with pytest.raises(hosted.ReplyError) as caught:
        hosted._reserve_call()
    assert caught.value.kind == "limit"


# ---------------------------------------------------------------- waiting instead of failing
def test_a_visitor_waits_while_every_permit_is_in_use(monkeypatch, configured):
    provider(monkeypatch)
    held = take_all_permits()
    assert held == hosted.DEFAULT_CONCURRENCY == 6
    threading.Timer(0.4, hosted._permits.release).start()  # one call in flight ends
    started = time.monotonic()
    try:
        events = post_reply()
    finally:
        free_permits(held - 1)
    assert [name for name, _ in events] == ["prompt", "done"]
    assert time.monotonic() - started >= 0.35


def test_call_in_flight_too_long_is_busy_without_charging(monkeypatch, configured):
    monkeypatch.setattr(hosted, "CALL_WAIT_S", 0.3)
    provider(monkeypatch)
    held = take_all_permits()
    try:
        events = post_reply()
    finally:
        free_permits(held)
    assert [name for name, _ in events] == ["prompt", "error"]
    assert events[1][1] == {"message": "The reply model is busy. Press Run to try again in a moment.", "kind": "busy"}
    assert len(hosted._call_times) == 0


def test_reply_waits_for_the_encoder_slot(monkeypatch, configured):
    provider(monkeypatch)
    slot = encoder_slot()
    assert slot.acquire(blocking=False)
    threading.Timer(0.4, slot.release).start()
    assert [name for name, _ in post_reply()] == ["prompt", "done"]
    assert slot_is_free(slot)


def test_encoder_slot_held_too_long_is_busy_before_any_prompt(monkeypatch, configured):
    monkeypatch.setattr(hosted, "SLOT_WAIT_S", 0.3)
    slot = encoder_slot()
    assert slot.acquire(blocking=False)
    try:
        events = post_reply()
    finally:
        slot.release()
    assert events == [("error", {"message": hosted.MESSAGES["busy"], "kind": "busy"})]
    assert slot_is_free(slot)


# ---------------------------------------------------------------- a client that leaves
async def _post_then_leave(path: str, payload: dict, leave_after: float) -> tuple[str, float]:
    """Drive the ASGI app as uvicorn does (spec 2.3): the body, then http.disconnect after `leave_after` seconds."""
    body = json.dumps(payload).encode()
    chunks: list[bytes] = []
    delivered = False
    started = time.monotonic()

    async def receive():
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": body, "more_body": False}
        await anyio.sleep(max(0.0, started + leave_after - time.monotonic()))
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
             "method": "POST", "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": b"",
             "root_path": "", "client": ("127.0.0.1", 50000), "server": ("testserver", 80), "state": {},
             "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]}
    with anyio.fail_after(10):
        await server.app(scope, receive, send)
    return b"".join(chunks).decode(), time.monotonic() - started


def test_leaving_while_waiting_for_the_call_holds_nothing(monkeypatch, configured):
    monkeypatch.setattr(hosted, "CALL_WAIT_S", 30.0)
    connect = provider(monkeypatch)
    held = take_all_permits()
    try:
        body, took = anyio.run(_post_then_leave, "/api/reply", {"text": TEXT}, 0.3)
        assert hosted.waiting.count == 0  # it left the waiting room when its client left
    finally:
        free_permits(held)
    assert took < 5
    assert "event: prompt" in body and "event: done" not in body and "event: error" not in body
    assert connect.return_value.request.call_count == 0 and len(hosted._call_times) == 0
    assert slot_is_free(encoder_slot())


def test_leaving_while_waiting_for_the_encoder_holds_nothing(monkeypatch, configured):
    monkeypatch.setattr(hosted, "SLOT_WAIT_S", 30.0)
    slot = encoder_slot()
    assert slot.acquire(blocking=False)
    try:
        body, took = anyio.run(_post_then_leave, "/api/reply", {"text": TEXT}, 0.3)
    finally:
        slot.release()
    assert took < 5 and "event:" not in body
    assert slot_is_free(slot)
    assert slot_is_free(slot)  # exactly one place: a leaked release would have raised in the bounded semaphore


def test_leaving_during_the_call_frees_the_permit_when_the_call_ends(monkeypatch, configured):
    connect = provider(monkeypatch, delay=0.6)
    body, took = anyio.run(_post_then_leave, "/api/reply", {"text": TEXT}, 0.2)
    assert connect.return_value.request.call_count == 1 and len(hosted._call_times) == 1
    assert took >= 0.5  # the request cannot be taken back; the permit is held until it returns
    assert "event: prompt" in body  # a done event written after the disconnect goes nowhere and does no harm
    assert hosted._permits.in_use == 0 and hosted.waiting.count == 0 and slot_is_free(encoder_slot())


# ---------------------------------------------------------------- several calls at once
CALL_DELAY_S = 2.0  # each mocked call takes 2 s


def timed_provider(monkeypatch, delay: float, body=None) -> list[tuple[float, float]]:
    """A mocked provider whose calls take `delay` seconds; returns the list that receives each call's (start, end)."""
    calls: list[tuple[float, float]] = []
    lock = threading.Lock()
    connect = provider(monkeypatch, body=body)

    def request(*args, **kwargs):
        start = time.monotonic()
        time.sleep(delay)
        with lock:
            calls.append((start, time.monotonic()))

    connect.return_value.request.side_effect = request
    return calls


def peak_overlap(calls: list[tuple[float, float]]) -> int:
    edges = sorted([(start, 1) for start, _ in calls] + [(end, -1) for _, end in calls], key=lambda e: (e[0], e[1]))
    peak = now = 0
    for _, step in edges:
        now += step
        peak = max(peak, now)
    return peak


def test_six_calls_overlap_and_a_seventh_waits_for_a_permit(monkeypatch, configured, capsys):
    calls = timed_provider(monkeypatch, CALL_DELAY_S)
    started = time.monotonic()
    with ThreadPoolExecutor(7) as pool:
        results = list(pool.map(lambda _: post_reply(), range(7)))
    took = time.monotonic() - started
    assert all([name for name, _ in events] == ["prompt", "done"] for events in results)
    assert len(calls) == 7 and len(hosted._call_times) == 7
    calls.sort()
    first_six, seventh = calls[:6], calls[6]
    assert peak_overlap(calls) == 6
    assert max(start for start, _ in first_six) - min(start for start, _ in first_six) < CALL_DELAY_S / 2
    assert seventh[0] >= min(end for _, end in first_six) - 0.01  # it started only after one of the six ended
    assert 2 * CALL_DELAY_S <= took < 3 * CALL_DELAY_S
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("hosted call:")]
    assert len(lines) == 7
    print(f"\n7 calls of {CALL_DELAY_S} s: starts at", [round(start - started, 2) for start, _ in calls],
          "ends at", [round(end - started, 2) for _, end in calls], f"peak overlap {peak_overlap(calls)}, total {took:.2f} s")


def test_concurrency_comes_from_the_environment(monkeypatch, configured):
    monkeypatch.setenv("LLMDEMO_HOSTED_CONCURRENCY", "2")
    calls = timed_provider(monkeypatch, 0.4)
    with ThreadPoolExecutor(5) as pool:
        results = list(pool.map(lambda _: post_reply()[-1][0], range(5)))
    assert results == ["done"] * 5 and peak_overlap(calls) == 2
    assert hosted.hosted_concurrency() == 2


def test_concurrent_callers_never_pass_the_daily_limit(monkeypatch, configured):
    monkeypatch.setenv("LLMDEMO_HOSTED_DAILY_LIMIT", "3")
    calls = timed_provider(monkeypatch, 0.3)
    with ThreadPoolExecutor(10) as pool:
        outcomes = list(pool.map(lambda _: post_reply()[-1], range(10)))
    assert len(calls) == 3 and len(hosted._call_times) == 3  # exactly three billable calls, each counted once
    assert sorted(name for name, _ in outcomes) == ["done"] * 3 + ["error"] * 7
    assert all(data["kind"] == "limit" for name, data in outcomes if name == "error")


# ---------------------------------------------------------------- the waiting room
def test_a_full_waiting_room_answers_busy_at_once(monkeypatch, configured):
    """One request may wait (MAX_WAITING = 1 here); the next one would wait beside it and is refused at once."""
    monkeypatch.setattr(hosted, "MAX_WAITING", 1)
    monkeypatch.setattr(hosted, "CALL_WAIT_S", 30.0)
    calls = timed_provider(monkeypatch, 0.0)
    held = take_all_permits()
    with ThreadPoolExecutor(1) as pool:
        try:
            first = pool.submit(post_reply)
            deadline = time.monotonic() + 5
            while hosted.waiting.count < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert hosted.waiting.count == 1
            started = time.monotonic()
            events = post_reply()
            assert time.monotonic() - started < 1.0  # not 30 s
            assert events[0][0] == "prompt" and events[1] == ("error", {"message": hosted.MESSAGES["busy"],
                                                                        "kind": "busy"})
        finally:
            free_permits(held)
        assert [name for name, _ in first.result(timeout=10)] == ["prompt", "done"]
    assert len(calls) == 1 and len(hosted._call_times) == 1  # the refused request was never charged


def test_a_full_waiting_room_refuses_traces_and_replies_before_the_encoder(monkeypatch, configured):
    monkeypatch.setattr(hosted, "MAX_WAITING", 0)
    monkeypatch.setattr(hosted, "SLOT_WAIT_S", 30.0)
    monkeypatch.setattr(server, "TRACE_WAIT_S", 30.0)
    monkeypatch.setattr(server, "build_trace", lambda *a, **k: pytest.fail("a refused trace must not reach the encoder"))
    slot = encoder_slot()
    assert slot.acquire(blocking=False)
    try:
        started = time.monotonic()
        trace = TestClient(server.app).post("/api/trace", json={"text": TEXT})
        events = post_reply()
        assert time.monotonic() - started < 1.0
    finally:
        slot.release()
    assert trace.status_code == 503 and trace.json() == {"detail": server.TRACE_BUSY}
    assert trace.headers["retry-after"] == "2" and trace.headers["connection"] == "close"
    assert events == [("error", {"message": hosted.MESSAGES["busy"], "kind": "busy"})]
    assert slot_is_free(slot)


def test_waiting_room_size_leaves_connections_for_health_probes():
    """deploy/start.sh lets uvicorn hold 64 connections: the waiting room, the encoder holder and the most calls in
    flight must leave room for health probes, page loads and keep-alives."""
    start = (ROOT / "deploy" / "start.sh").read_text(encoding="utf-8")
    assert "--limit-concurrency 64" in start
    assert hosted.MAX_WAITING == 40 and hosted.MAX_CONCURRENCY == 16
    assert 64 - hosted.MAX_WAITING - 1 - hosted.MAX_CONCURRENCY >= 7
    assert 64 - hosted.MAX_WAITING - 1 - hosted.DEFAULT_CONCURRENCY == 17


# ---------------------------------------------------------------- the log line
USAGE = {"prompt_tokens": 1834, "completion_tokens": 412, "total_tokens": 2246,
         "completion_tokens_details": {"reasoning_tokens": 320}}


def test_each_call_logs_token_counts_and_time_but_no_text(monkeypatch, configured, capsys):
    reply = "Refunds take 5 to 7 business days."
    provider(monkeypatch, body={**completion(2, reply=reply), "usage": USAGE})
    events = post_reply()
    assert events[-1][0] == "done"
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("hosted call:")]
    assert len(lines) == 1
    line = lines[0]
    assert ("outcome=done http=200 prompt_tokens=1834 completion_tokens=412 reasoning_tokens=320 elapsed_ms="
            in line) and line.endswith("in_flight=1")
    prompt = events[0][1]
    for secret in (TEXT, reply, "unit-test-placeholder", prompt["system"][:40], "keyboard", "Refund", "Policy"):
        assert secret not in line


@pytest.mark.parametrize("status, body, expected", [
    (429, None, "outcome=limit http=429 prompt_tokens=- completion_tokens=- reasoning_tokens=-"),
    (200, {**completion(9), "usage": USAGE}, "outcome=provider http=200 prompt_tokens=1834"),
    (200, {**completion(1), "usage": {"prompt_tokens": "1834", "completion_tokens": None}},
     "outcome=done http=200 prompt_tokens=- completion_tokens=- reasoning_tokens=-"),
])
def test_failed_or_odd_calls_still_log_one_line(monkeypatch, configured, capsys, status, body, expected):
    provider(monkeypatch, status=status, body=body)
    post_reply()
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("hosted call:")]
    assert len(lines) == 1 and expected in lines[0]


def test_a_transport_failure_logs_without_a_status(monkeypatch, configured, capsys):
    provider(monkeypatch, error=TimeoutError("timed out"))
    post_reply()
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("hosted call:")]
    assert len(lines) == 1 and "outcome=timeout http=- prompt_tokens=-" in lines[0]


def test_no_call_no_log_line(monkeypatch, capsys):
    monkeypatch.setattr(hosted, "retrieve", lambda text: FOUND)
    post_reply()  # no key: prompt, then not_configured, and no billable call
    assert "hosted call:" not in capsys.readouterr().out
