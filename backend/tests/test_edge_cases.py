"""Edge cases the live app meets: odd input text, truncation, concurrency, the reply model's prompt
budget, seeds, locks, and every failure ending in one readable error. Fast: no model weights are
loaded (the reply model is a stand-in with fixed logits and the real Qwen tokenizer)."""
from __future__ import annotations

import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

os.environ["LLMDEMO_PRELOAD_GENERATOR"] = "0"  # before importing the server: never preload the 1 GB generator

import pytest  # noqa: E402
import torch  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from llmdemo import generate, server  # noqa: E402
from llmdemo.encoder import MAX_TOKENS  # noqa: E402
from llmdemo.generate import (LOCAL_MODEL_DIR, MAX_PROMPT_TOKENS, GeneratorBusy, LocalGenerator,  # noqa: E402
                              build_messages, build_system_prompt)
from llmdemo.trace import build_trace  # noqa: E402

SYSTEM = build_system_prompt([{"label": "joy", "p": 0.9}], {"id": "refund-1", "text": "Where is my refund?",
                                                           "cos": 0.8, "answer": "Refunds take 5 to 7 days."})
RAMBLE = ("so I was thinking about how the weather keeps changing every single day and honestly I do not "
          "know what to wear tomorrow because it was warm this morning and then it rained all afternoon and "
          "now it is cold again and my friends keep saying it will be sunny but the forecast says otherwise "
          "and I am tired of carrying an umbrella around everywhere I go just in case")  # 70 words


# ---------------------------------------------------------------- helpers
@pytest.fixture(scope="module")
def client(encoder):
    with TestClient(server.app) as c:
        yield c


def _sse(body: str) -> list[tuple[str, dict]]:
    out = []
    for block in body.split("\n\n"):
        if block.strip():
            lines = block.split("\n")
            name = next(ln[6:].strip() for ln in lines if ln.startswith("event:"))
            data = "\n".join(ln[5:].strip() for ln in lines if ln.startswith("data:"))
            out.append((name, json.loads(data)))
    return out


@pytest.fixture(scope="module")
def qwen_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(LOCAL_MODEL_DIR)


class _Out:
    def __init__(self, logits):
        self.logits, self.past_key_values = logits, None


class _FixedLogits:
    def __init__(self, logits):
        self.logits = logits.reshape(1, 1, -1)

    def __call__(self, **_):
        return _Out(self.logits)


def _stand_in(tokenizer, logits: torch.Tensor) -> LocalGenerator:
    gen = LocalGenerator.__new__(LocalGenerator)  # skip __init__: no weights
    gen.tok, gen.model, gen.arch = tokenizer, _FixedLogits(logits), {}
    eos = json.loads((LOCAL_MODEL_DIR / "generation_config.json").read_text())["eos_token_id"]
    gen.eos_ids = set(eos if isinstance(eos, list) else [eos])
    gen.vocab_size = int(logits.numel())
    gen.lock = threading.Lock()
    return gen


@pytest.fixture(scope="module")
def uniform_gen(qwen_tokenizer):
    vocab = int(json.loads((LOCAL_MODEL_DIR / "config.json").read_text())["vocab_size"])
    logits = torch.full((vocab,), -1e4)
    logits[1000:6000] = 0.0  # uniform over 5000 ordinary tokens: every draw depends on the seed
    return _stand_in(qwen_tokenizer, logits)


def _ids(events) -> list[int]:
    return [e["data"]["chosen"]["id"] for e in events if e["event"] == "step"]


# ---------------------------------------------------------------- request validation (422, one sentence)
@pytest.mark.parametrize("path", ["/api/trace", "/api/generate", "/api/step_trace"])
@pytest.mark.parametrize("text, says", [("", "the message is empty"), ("   \n\t", "the message is only whitespace"),
                                        ("x" * 2001, "the message is too long: 2,001 characters, the limit is 2,000")],
                         ids=["empty", "whitespace", "too-long"])
def test_bad_text_is_a_422_with_one_readable_sentence(client, monkeypatch, path, text, says):
    monkeypatch.setattr(server, "get_local_generator", lambda: pytest.fail("validation must not load the model"))
    r = client.post(path, json={"text": text})
    assert r.status_code == 422
    assert r.json()["detail"].startswith(says) and isinstance(r.json()["errors"], list)


def test_lone_surrogate_is_a_422_not_a_crash(client):
    r = client.post("/api/trace", content=b'{"text": "hi \\ud800 there"}', headers={"Content-Type": "application/json"})
    assert r.status_code == 422 and r.json()["detail"] == "the message contains a broken character"


def test_invalid_json_and_bad_numbers_read_plainly(client):
    r = client.post("/api/trace", content=b"{nope", headers={"Content-Type": "application/json"})
    assert r.status_code == 422 and r.json()["detail"] == "the request is not valid JSON"
    r = client.post("/api/generate", json={"text": "hi", "seed": -1, "temperature": 9})
    detail = r.json()["detail"]
    assert r.status_code == 422 and "seed:" in detail and "temperature:" in detail


def test_text_is_traced_unstripped(client):
    r = client.post("/api/trace", json={"text": "  ok  ", "include_attention": False})
    assert r.status_code == 200 and r.json()["input"]["text"] == "  ok  "


@pytest.mark.parametrize("path", ["/api/generate", "/api/step_trace"])
@pytest.mark.parametrize("context, field", [
    ({"history": [{"role": "user", "content": "ok"}] * 65}, "history"),
    ({"history": [{"role": "user", "content": "x" * 4001}]}, "history.content"),
    ({"emotions": [{"label": "joy", "p": 0.5}] * 29}, "emotions"),
    ({"emotions": [{"label": "x" * 41, "p": 0.5}]}, "emotions.label"),
    ({"reference": {"answer": "x" * 4001}}, "reference.answer"),
    ({"reference": {"text": "x" * 2001}}, "reference.text"),
    ({"reference": {"id": "x" * 129}}, "reference.id"),
])
def test_context_has_bounds_before_model_work(client, monkeypatch, path, context, field):
    monkeypatch.setattr(server, "get_local_generator", lambda: pytest.fail("validation must not load the model"))
    r = client.post(path, json={"text": "hi", **context})
    assert r.status_code == 422 and field in r.json()["detail"]


def test_large_declared_body_is_rejected_before_inference(client, monkeypatch):
    monkeypatch.setattr(server, "build_trace", lambda *a, **kw: pytest.fail("body limit must precede inference"))
    r = client.post("/api/trace", content=b"x" * (server.MAX_REQUEST_BYTES + 1))
    assert r.status_code == 413 and "128 KiB" in r.json()["detail"]


@pytest.mark.parametrize("length_header", [[], [(b"content-length", b"1")]])
def test_chunked_or_understated_body_size_is_counted(monkeypatch, length_header):
    """No Content-Length (chunked transport) and an incorrect small one obey the same byte cap."""
    import anyio
    monkeypatch.setattr(server, "build_trace", lambda *a, **kw: pytest.fail("body limit must precede inference"))
    chunk = b"x" * (server.MAX_REQUEST_BYTES // 2)
    chunks = iter([b'{"text":"', chunk, chunk, b'"}'])
    sent = []

    async def receive():
        return {"type": "http.request", "body": next(chunks), "more_body": True}

    async def send(message):
        sent.append(message)

    async def serve():
        await server.app({"type": "http", "method": "POST", "path": "/api/trace", "query_string": b"",
                          "headers": [(b"content-type", b"application/json"), *length_header]}, receive, send)

    anyio.run(serve)
    assert sent[0]["status"] == 413
    assert "128 KiB" in json.loads(sent[1]["body"])["detail"]


def _encoder_slot():
    """The middleware's encoder slot, shared by /api/trace and /api/reply."""
    TestClient(server.app).get("/api/fixtures")  # builds the middleware stack
    node = server.app.middleware_stack
    while not isinstance(node, server._RequestLimits):
        node = node.app
    return node.encoder_slot


def _slot_is_free(slot) -> bool:
    if not slot.acquire(blocking=False):
        return False
    slot.release()
    return True


def test_a_second_trace_waits_for_the_first_without_blocking_health(client, monkeypatch):
    """A class presses Run within the same second: the second trace waits for the slot instead of a 503."""
    entered, release = threading.Event(), threading.Event()
    calls = []

    def slow_trace(text, **kwargs):
        calls.append(text)
        if text == "first":
            entered.set()
            assert release.wait(10)
        return {"text": text}

    monkeypatch.setattr(server, "build_trace", slow_trace)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(client.post, "/api/trace", json={"text": "first"})
        assert entered.wait(10)
        second = pool.submit(client.post, "/api/trace", json={"text": "second"})
        try:
            time.sleep(0.4)
            assert not second.done() and calls == ["first"]  # waiting, not refused, and not yet inside the encoder
            assert client.get("/api/health").status_code == 200  # the wait holds no worker thread
        finally:
            release.set()
        assert first.result(timeout=10).json() == {"text": "first"}
        r = second.result(timeout=10)
        assert r.status_code == 200 and r.json() == {"text": "second"}
    assert calls == ["first", "second"]
    assert _slot_is_free(_encoder_slot())


def test_a_trace_that_waits_too_long_is_a_plain_503(client, monkeypatch):
    monkeypatch.setattr(server, "TRACE_WAIT_S", 0.3)
    monkeypatch.setattr(server, "build_trace", lambda *a, **kw: pytest.fail("a refused trace must not reach the encoder"))
    slot = _encoder_slot()
    assert slot.acquire(blocking=False)  # another visitor's trace or reply retrieval
    try:
        started = time.monotonic()
        busy = client.post("/api/trace", json={"text": "hi"})
        took = time.monotonic() - started
        assert client.get("/api/health").status_code == 200
    finally:
        slot.release()
    assert busy.status_code == 503 and busy.json() == {"detail": server.TRACE_BUSY}
    assert busy.headers["retry-after"] == "2"
    assert 0.3 <= took < 5
    assert _slot_is_free(slot)
    assert _slot_is_free(slot)  # exactly one place: a stray release would have raised in the bounded semaphore


def test_an_invalid_trace_is_refused_without_waiting(client, monkeypatch):
    monkeypatch.setattr(server, "TRACE_WAIT_S", 30.0)
    slot = _encoder_slot()
    assert slot.acquire(blocking=False)
    try:
        started = time.monotonic()
        assert client.post("/api/trace", json={"text": "   "}).status_code == 422
        assert time.monotonic() - started < 5
    finally:
        slot.release()


def test_leaving_while_a_trace_waits_holds_nothing(client, monkeypatch):
    import anyio
    monkeypatch.setattr(server, "TRACE_WAIT_S", 30.0)
    monkeypatch.setattr(server, "build_trace", lambda *a, **kw: pytest.fail("a client that left must not reach the encoder"))
    body = b'{"text": "hi"}'
    delivered = False
    leaves_at = time.monotonic() + 0.3

    async def receive():
        """As uvicorn (spec 2.3): the body, then http.disconnect once the visitor has left. Like uvicorn, a known
        disconnect is returned without suspending, so Request.is_disconnected (which polls under a cancelled
        scope) sees it."""
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": body, "more_body": False}
        if time.monotonic() < leaves_at:
            await anyio.sleep(leaves_at - time.monotonic())
        return {"type": "http.disconnect"}

    async def send(message):
        pass

    async def serve():
        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
                 "method": "POST", "scheme": "http", "path": "/api/trace", "raw_path": b"/api/trace",
                 "query_string": b"", "root_path": "", "client": ("127.0.0.1", 50000), "server": ("testserver", 80),
                 "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]}
        with anyio.fail_after(10):
            await server.app(scope, receive, send)

    slot = _encoder_slot()
    assert slot.acquire(blocking=False)
    try:
        started = time.monotonic()
        anyio.run(serve)
        assert time.monotonic() - started < 5  # gave up when the client left, long before TRACE_WAIT_S
    finally:
        slot.release()
    assert _slot_is_free(slot)
    assert _slot_is_free(slot)


def test_a_failed_trace_frees_the_slot(client, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("encoder failed")

    monkeypatch.setattr(server, "build_trace", broken)
    r = TestClient(server.app, raise_server_exceptions=False).post("/api/trace", json={"text": "hi"})
    assert r.status_code == 500 and r.json()["detail"] == "encoder failed"
    assert _slot_is_free(_encoder_slot())


def test_generation_admission_covers_the_stream_and_step_trace(client, monkeypatch):
    entered, release = threading.Event(), threading.Event()

    class SlowGenerator:
        def stream(self, *args, **kwargs):
            yield {"event": "prompt", "data": {}}
            entered.set()
            assert release.wait(10)
            yield {"event": "done", "data": {"text": "hello"}}

    monkeypatch.setattr(server, "get_local_generator", SlowGenerator)
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(client.post, "/api/generate", json={"text": "hi"})
        try:
            assert entered.wait(10)
            for path in ("/api/generate", "/api/step_trace"):
                busy = client.post(path, json={"text": "hi"})
                assert busy.status_code == 503 and "busy" in busy.json()["detail"]
            assert client.get("/api/health").status_code == 200
        finally:
            release.set()
        assert _sse(first.result(timeout=10).text)[-1][0] == "done"
    assert _sse(client.post("/api/generate", json={"text": "hi"}).text)[-1][0] == "done"


# ---------------------------------------------------------------- trace edge cases
def test_truncation_is_reported_truthfully(encoder, bank):
    tr = build_trace(RAMBLE, enc=encoder, bank=bank, include_attention=False)
    full = len(encoder.tok(RAMBLE, verbose=False)["input_ids"])
    assert full > MAX_TOKENS
    assert tr["input"] == {"text": RAMBLE, "truncated": True, "max_tokens": MAX_TOKENS, "n_tokens_full": full}
    toks = tr["tokens"]
    assert len(toks) == MAX_TOKENS and toks[0]["piece"] == "<s>" and toks[-1]["piece"] == "</s>"
    assert len(tr["layers"][0]["out"]) == MAX_TOKENS
    short = build_trace("I love ice cream", enc=encoder, bank=bank, include_attention=False)["input"]
    assert short["truncated"] is False and short["n_tokens_full"] == 6


@pytest.mark.parametrize("text", ["</s>", "<s>", "<pad>", "<mask>", "<unk>", "<s></s><pad><mask><unk>", "</s></s>"])
def test_special_token_only_input_builds_a_finite_trace(encoder, bank, text):
    tr = build_trace(text, enc=encoder, bank=bank, include_attention=False)
    json.dumps(tr, allow_nan=False)
    inner = tr["tokens"][1:-1]
    assert inner and all(t["is_special"] for t in inner)
    assert tr["sentence"]["mean_static"]["pooled_token_indices"]  # falls back to every token


@pytest.mark.parametrize("text", ["我今天很开心", "😀😀😀", "Hi!!!", "ok", "\x00\x01", "naïve café — ok?", "😀" * 2000],
                         ids=["chinese", "emoji", "punctuation", "one-word", "control", "accents", "emoji-2000"])
def test_non_latin_and_emoji_build_finite_traces(encoder, bank, text):
    tr = build_trace(text, enc=encoder, bank=bank, include_attention=False)
    json.dumps(tr, allow_nan=False, ensure_ascii=False)
    pieces = [t["piece"] for t in tr["tokens"] if not t["is_special"]]
    assert encoder.tok.convert_tokens_to_string(pieces).strip() == text.strip() or tr["input"]["truncated"]


def test_byte_pieces_decode_to_replacement_characters(encoder, bank):
    toks = build_trace("😀", enc=encoder, bank=bank, include_attention=False)["tokens"][1:-1]
    assert len(toks) > 1 and all("�" in t["text"] for t in toks)  # one emoji, several byte pieces


def test_concurrent_traces_do_not_collide(encoder, bank):
    """The fast tokenizer raised 'Already borrowed' when two requests tokenized at once."""
    texts = ["I love ice cream " * (i % 9 + 1) for i in range(32)]
    ids = lambda t: [tok["id"] for tok in build_trace(t, enc=encoder, bank=bank, include_attention=False)["tokens"]]
    with ThreadPoolExecutor(8) as ex:
        together = list(ex.map(ids, texts))
    assert together == [ids(t) for t in texts]


def test_health_never_loads_the_reply_model(client, monkeypatch):
    calls = []
    monkeypatch.setattr(server, "get_local_generator", lambda: calls.append(1))
    body = client.get("/api/health").json()
    assert calls == [] and body["generator"]["loaded"] is False


def test_production_health_requires_loaded_models_without_loading_them(client, monkeypatch):
    monkeypatch.setenv("LLMDEMO_REQUIRE_GENERATOR", "1")
    monkeypatch.setattr(server, "get_local_generator", lambda: pytest.fail("health must not load the generator"))
    r = client.get("/api/health")
    assert r.status_code == 503 and "not ready" in r.json()["detail"]


@pytest.mark.parametrize("missing", ["get_encoder", "get_bank"])
def test_health_fails_without_the_encoder_or_the_bank_when_the_generator_is_not_required(client, monkeypatch, missing):
    """Production runs with both generator flags 0; a broken encoder or FAQ bank must still fail the health check."""
    monkeypatch.setenv("LLMDEMO_REQUIRE_GENERATOR", "0")
    monkeypatch.setattr(server, "get_local_generator", lambda: pytest.fail("health must not load the generator"))

    def failed_load():
        raise OSError("model files are missing")

    monkeypatch.setattr(server, missing, failed_load)
    r = client.get("/api/health")
    assert r.status_code == 503
    assert r.json()["detail"] == "the encoder or the FAQ bank could not be loaded (OSError: model files are missing)"


def test_health_passes_with_both_generator_flags_off(client, monkeypatch):
    monkeypatch.setenv("LLMDEMO_REQUIRE_GENERATOR", "0")
    monkeypatch.setenv("LLMDEMO_PRELOAD_GENERATOR", "0")
    monkeypatch.setattr(server, "get_local_generator", lambda: pytest.fail("health must not load the generator"))
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["generator"]["loaded"] is False


def test_start_without_generator_flags_never_loads_the_generator(monkeypatch):
    monkeypatch.delenv("LLMDEMO_REQUIRE_GENERATOR", raising=False)
    monkeypatch.delenv("LLMDEMO_PRELOAD_GENERATOR", raising=False)
    monkeypatch.setattr(server, "get_encoder", lambda: None)
    monkeypatch.setattr(server, "get_bank", lambda: None)
    monkeypatch.setattr(server, "get_local_generator", lambda: pytest.fail("the start must not load the generator"))
    server._warm()
    monkeypatch.setenv("LLMDEMO_REQUIRE_GENERATOR", "0")
    monkeypatch.setenv("LLMDEMO_PRELOAD_GENERATOR", "0")
    server._warm()


def test_required_generator_load_failure_prevents_startup(monkeypatch):
    monkeypatch.setenv("LLMDEMO_REQUIRE_GENERATOR", "1")
    monkeypatch.setenv("LLMDEMO_PRELOAD_GENERATOR", "0")
    monkeypatch.setattr(server, "get_encoder", lambda: None)
    monkeypatch.setattr(server, "get_bank", lambda: None)

    def unavailable():
        raise OSError("weights are missing")

    monkeypatch.setattr(server, "get_local_generator", unavailable)
    with pytest.raises(RuntimeError, match="must load"):
        server._warm()


# ---------------------------------------------------------------- reply model: prompt budget, seed, locks
def test_short_prompts_are_left_alone(uniform_gen):
    msgs = build_messages(SYSTEM, [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}], "ok")
    fitted, info = uniform_gen.fit_messages(msgs)
    assert fitted == msgs and info == {"max_prompt_tokens": MAX_PROMPT_TOKENS, "history_dropped": 0, "user_truncated": False}


def test_long_history_loses_its_oldest_turns_first(uniform_gen):
    history = []
    for i in range(6):
        history += [{"role": "user", "content": f"question {i} " + "word " * 150},
                    {"role": "assistant", "content": f"answer {i} " + "word " * 150}]
    msgs = build_messages(SYSTEM, history, "and now?")
    fitted, info = uniform_gen.fit_messages(msgs)
    assert len(uniform_gen._prefix_ids(fitted)[1]) <= MAX_PROMPT_TOKENS
    assert info["history_dropped"] > 0 and info["user_truncated"] is False
    assert fitted[0] == msgs[0] and fitted[-1] == msgs[-1] and fitted[1:-1] == msgs[1 + info["history_dropped"]:-1]
    assert fitted[1]["role"] == "user"  # never opens on an orphaned reply


@pytest.mark.parametrize("user", ["😀" * 2000, "我今天很开心" * 333, "word " * 1500], ids=["emoji", "chinese", "words"])
def test_an_overlong_message_is_cut_to_the_budget_and_reported(uniform_gen, user):
    msgs = build_messages(SYSTEM, [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "yes"}], user)
    fitted, info = uniform_gen.fit_messages(msgs)
    n = len(uniform_gen._prefix_ids(fitted)[1])
    assert n <= MAX_PROMPT_TOKENS and n > MAX_PROMPT_TOKENS - 64  # cut, but not much more than needed
    assert info["user_truncated"] is True and info["history_dropped"] == 2
    assert user.startswith(fitted[-1]["content"]) and "�" not in fitted[-1]["content"]


def test_the_prompt_event_reports_the_fit_and_the_seed(uniform_gen):
    msgs = build_messages(SYSTEM, [], "😀" * 2000)
    ev = list(uniform_gen.stream(msgs, trace=False, max_new_tokens=1))
    data = ev[0]["data"]
    assert data["user_truncated"] is True and data["n_prompt_tokens"] <= MAX_PROMPT_TOKENS
    assert data["messages"][-1]["content"] != msgs[-1]["content"]  # the event shows what the model read
    assert isinstance(data["seed"], int) and 0 <= data["seed"] < 2**32


def test_an_unseeded_run_can_be_repeated_from_its_reported_seed(uniform_gen):
    msgs = build_messages(SYSTEM, [], "hi")
    kw = dict(trace=False, temperature=1.0, top_k=5, top_p=1.0, max_new_tokens=4)
    first = list(uniform_gen.stream(msgs, seed=None, **kw))
    again = list(uniform_gen.stream(msgs, seed=first[0]["data"]["seed"], **kw))
    assert _ids(first) == _ids(again)
    assert again[0]["data"]["seed"] == first[0]["data"]["seed"]


# ---------------------------------------------------------------- flat refusals are redrawn (avoid_refusals)
REFUSAL = "I'm sorry, but I can't assist with that."
ANSWER_TEXT = "Refunds take 5 to 7 business days after the item reaches the warehouse."


class _Scripted:
    """Stand-in whose replies follow scripts, one per attempt: every prefill (no past) starts the next script."""

    def __init__(self, tokenizer, eos_id: int, scripts: list[str]):
        self.vocab = int(json.loads((LOCAL_MODEL_DIR / "config.json").read_text())["vocab_size"])
        self.scripts = [tokenizer(s, add_special_tokens=False).input_ids + [eos_id] for s in scripts]
        self.attempt, self.pos = -1, 0

    def __call__(self, input_ids=None, past_key_values=None, **_):
        if past_key_values is None:
            self.attempt, self.pos = self.attempt + 1, 0
        script = self.scripts[min(self.attempt, len(self.scripts) - 1)]
        logits = torch.full((self.vocab,), -1e4)
        logits[script[min(self.pos, len(script) - 1)]] = 0.0  # one token holds all the probability
        self.pos += 1
        out = _Out(logits.reshape(1, 1, -1))
        out.past_key_values = ("past", self.attempt)
        out.hidden_states = out.attentions = ()  # present, so the first step of every attempt makes a step_trace
        return out


def _scripted_gen(tokenizer, scripts: list[str]) -> tuple[LocalGenerator, _Scripted]:
    gen = _stand_in(tokenizer, torch.zeros(1))
    model = _Scripted(tokenizer, min(gen.eos_ids), scripts)
    gen.model, gen.vocab_size = model, model.vocab
    # the stand-in has no layers: the step_trace records which attempt's first forward pass made it
    gen._step_trace = lambda ids, out, logits, probs, order, next_id, rank, *a: {
        "attempt": model.attempt, "output": {"chosen": {"id": next_id, "rank": rank}}}
    return gen, model


def _check_one_clean_attempt(events: list[dict], text: str) -> None:
    kinds = [e["event"] for e in events]
    assert kinds[0] == "prompt" and kinds[1] == "step_trace" and kinds[-1] == "done"
    assert set(kinds[2:-1]) == {"step"} and kinds.count("prompt") == kinds.count("step_trace") == kinds.count("done") == 1
    steps = [e["data"] for e in events if e["event"] == "step"]
    assert [s["i"] for s in steps] == list(range(len(steps)))  # one attempt's steps, none from an abandoned one
    assert events[1]["data"]["output"]["chosen"]["id"] == steps[0]["chosen"]["id"]
    assert events[-1]["data"]["text"] == steps[-1]["text_so_far"] == text


def test_a_flat_refusal_is_redrawn_and_never_reaches_the_client(qwen_tokenizer):
    gen, model = _scripted_gen(qwen_tokenizer, [REFUSAL, ANSWER_TEXT])
    events = list(gen.stream(build_messages(SYSTEM, [], "Tell me about your shop."), seed=7, max_new_tokens=40))
    _check_one_clean_attempt(events, ANSWER_TEXT)
    prompt = events[0]["data"]
    assert prompt["redraws"] == 1 and prompt["seed"] == 7 + 1000  # the seed the kept attempt drew from
    assert events[1]["data"]["attempt"] == 1 == model.attempt  # the step_trace is the kept attempt's own
    assert not any("sorry" in e["data"].get("text_so_far", "") for e in events if e["event"] == "step")


def test_redraws_stop_after_the_last_attempt_and_keep_it(qwen_tokenizer):
    gen, model = _scripted_gen(qwen_tokenizer, [REFUSAL])
    events = list(gen.stream(build_messages(SYSTEM, [], "asdfgh"), seed=2**32 - 500, max_new_tokens=40))
    _check_one_clean_attempt(events, REFUSAL)
    last = generate.REFUSAL_ATTEMPTS - 1
    assert generate.REFUSAL_ATTEMPTS == 6
    assert events[0]["data"]["redraws"] == last and model.attempt == last  # REFUSAL_ATTEMPTS prefills in all
    assert events[0]["data"]["seed"] == (2**32 - 500 + 1000 * last) % 2**32 == 4500  # still a 32-bit seed


def test_an_ordinary_reply_is_not_redrawn_and_the_guard_can_be_off(qwen_tokenizer):
    gen, model = _scripted_gen(qwen_tokenizer, [ANSWER_TEXT, REFUSAL])
    events = list(gen.stream(build_messages(SYSTEM, [], "Where is my refund?"), seed=7, max_new_tokens=40))
    _check_one_clean_attempt(events, ANSWER_TEXT)
    assert events[0]["data"]["redraws"] == 0 and events[0]["data"]["seed"] == 7 and model.attempt == 0
    gen, model = _scripted_gen(qwen_tokenizer, [REFUSAL, ANSWER_TEXT])
    events = list(gen.stream(build_messages(SYSTEM, [], "asdfgh"), seed=7, max_new_tokens=40, avoid_refusals=False))
    _check_one_clean_attempt(events, REFUSAL)
    assert events[0]["data"]["redraws"] == 0 and model.attempt == 0


def test_a_reply_shorter_than_the_judged_prefix_is_judged_at_its_end(qwen_tokenizer):
    gen, model = _scripted_gen(qwen_tokenizer, ["Sorry, I can't help.", "Hello!"])
    events = list(gen.stream(build_messages(SYSTEM, [], "hi"), seed=3, max_new_tokens=40))
    _check_one_clean_attempt(events, "Hello!")
    assert events[0]["data"]["redraws"] == 1
    assert generate.is_flat_refusal(REFUSAL) and generate.is_flat_refusal("Sorry, I can't help.")
    assert not generate.is_flat_refusal("I don't have access to real-time weather, but a weather app will know.")


def test_temperature_zero_is_greedy_and_its_numbers_agree(qwen_tokenizer):
    vocab = int(json.loads((LOCAL_MODEL_DIR / "config.json").read_text())["vocab_size"])
    logits = torch.zeros(vocab)
    logits[[1000, 1001, 1002]] = torch.tensor([3.0, 2.5, 1.0])
    gen = _stand_in(qwen_tokenizer, logits)
    steps = [e["data"] for e in gen.stream(build_messages(SYSTEM, [], "hi"), trace=False, temperature=0.0,
                                           max_new_tokens=2) if e["event"] == "step"]
    for s in steps:
        assert s["chosen"]["id"] == 1000 and s["chosen"]["rank"] == 1 and s["chosen"]["prob"] == 1.0
        assert s["stats"]["nucleus_size"] == 1 and s["stats"]["nucleus_mass"] == 1.0
        assert sum(t["prob"] for t in s["top"]) == pytest.approx(1.0)


def test_an_abandoned_stream_releases_the_model(uniform_gen):
    it = uniform_gen.stream(build_messages(SYSTEM, [], "hi"), trace=False, max_new_tokens=50)
    next(it), next(it)
    assert uniform_gen.lock.locked()
    it.close()  # what the server does when the client goes away
    assert not uniform_gen.lock.locked()


def test_a_busy_model_gives_up_with_a_sentence(uniform_gen, monkeypatch):
    monkeypatch.setattr(generate, "LOCK_WAIT_S", 0.05)
    uniform_gen.lock.acquire()
    try:
        with pytest.raises(GeneratorBusy, match="busy"):
            list(uniform_gen.stream(build_messages(SYSTEM, [], "hi"), trace=False, max_new_tokens=1))
        with pytest.raises(GeneratorBusy):
            uniform_gen.trace_position(build_messages(SYSTEM, [], "hi"), [])
    finally:
        uniform_gen.lock.release()


@pytest.mark.parametrize("emotions, reference", [
    ([{"label": "joy"}], None), ([{"p": 0.3}], {}), (["joy"], {"answer": None}),
    ([{"label": "joy", "p": "high"}], {"answer": "x" * 5000}), ([{"label": "joy", "p": float("nan")}], "hint"),
    ([{"label": None, "p": 0.5}], {"id": None, "text": None, "answer": 7}), ({"label": "joy"}, ["refund-1"]),
])
def test_malformed_emotions_and_references_still_give_a_prompt(emotions, reference):
    s = build_system_prompt(emotions, reference)
    # the fixed sentences (at most ~450 characters) plus an answer cut at MAX_ANSWER_CHARS
    assert s.startswith(generate.PROMPT_OPEN) and "probability" not in s
    assert len(s) < 450 + generate.MAX_ANSWER_CHARS


def test_lone_surrogates_in_history_do_not_reach_the_tokenizer(uniform_gen):
    msgs = build_messages(SYSTEM, [{"role": "user", "content": "a\ud800b"}], "c\udfffd")
    assert all(m["content"].encode("utf-8") for m in msgs)
    uniform_gen.fit_messages(msgs)


# ---------------------------------------------------------------- the generate endpoint: one error, never a hang
def test_generate_with_no_local_model_sends_one_readable_error(client, monkeypatch):
    def boom():
        raise OSError("Incorrect path_or_model_id: '/nowhere'")
    monkeypatch.setattr(server, "get_local_generator", boom)
    events = _sse(client.post("/api/generate", json={"text": "hi"}).text)
    assert [n for n, _ in events] == ["error"]
    assert events[0][1]["message"].startswith("the local reply model could not be loaded (OSError: Incorrect path")


def test_generate_when_the_model_is_busy_sends_one_error(client, monkeypatch, uniform_gen):
    monkeypatch.setattr(generate, "LOCK_WAIT_S", 0.05)
    monkeypatch.setattr(server, "get_local_generator", lambda: uniform_gen)
    uniform_gen.lock.acquire()
    try:
        events = _sse(client.post("/api/generate", json={"text": "hi"}).text)
    finally:
        uniform_gen.lock.release()
    assert [n for n, _ in events] == ["error"] and "busy" in events[0][1]["message"]


def test_generate_through_the_stand_in_ends_with_done(client, monkeypatch, uniform_gen):
    monkeypatch.setattr(server, "get_local_generator", lambda: uniform_gen)
    events = _sse(client.post("/api/generate", json={"text": "😀😀😀", "max_new_tokens": 3, "seed": 7}).text)
    kinds = [n for n, _ in events]
    assert kinds[0] == "prompt" and kinds[-1] == "done" and kinds.count("step") == 3
    assert events[0][1]["seed"] == 7 and events[0][1]["system_prompt"]
    assert not uniform_gen.lock.locked()


# ---------------------------------------------------------------- the step-trace endpoint
@pytest.mark.parametrize("body, says", [
    ({"prefix_ids": [999_999]}, "token id 999999 is outside"),
    ({"prefix_ids": [-1]}, "prefix_ids.0"),
    ({"prefix_ids": [1] * 401}, "prefix_ids"),
    ({"chosen_id": 10**9}, "token id 1000000000 is outside"),
])
def test_step_trace_rejects_impossible_token_ids_without_loading_the_model(client, monkeypatch, body, says):
    monkeypatch.setattr(server, "get_local_generator", lambda: pytest.fail("validation must not load the model"))
    r = client.post("/api/step_trace", json={"text": "hi", **body})
    assert r.status_code == 422 and says in r.json()["detail"]


def test_step_trace_reports_an_unavailable_or_busy_model_as_503(client, monkeypatch, uniform_gen):
    def boom():
        raise OSError("no weights")
    monkeypatch.setattr(server, "get_local_generator", boom)
    r = client.post("/api/step_trace", json={"text": "hi"})
    assert r.status_code == 503 and r.json()["detail"].startswith("the local reply model could not be loaded")
    monkeypatch.setattr(generate, "LOCK_WAIT_S", 0.05)
    monkeypatch.setattr(server, "get_local_generator", lambda: uniform_gen)
    uniform_gen.lock.acquire()
    try:
        r = client.post("/api/step_trace", json={"text": "hi"})
    finally:
        uniform_gen.lock.release()
    assert r.status_code == 503 and "busy" in r.json()["detail"]


def test_unknown_fixture_names_itself(client):
    r = client.get("/api/fixtures/nope")
    assert r.status_code == 404 and r.json()["detail"] == "there is no fixture called 'nope'"


@pytest.mark.parametrize("spec", ["2.3", "2.4"])
@pytest.mark.parametrize("through_app", [False, True], ids=["response", "with-admission"])
def test_a_client_that_leaves_mid_reply_releases_the_model(monkeypatch, uniform_gen, spec, through_app):
    """Replay, a new message or a refresh drops the connection. Starlette left the event generator
    suspended, holding the model lock, and every later reply waited on it for good."""
    import anyio
    from starlette.requests import ClientDisconnect
    monkeypatch.setattr(server, "get_local_generator", lambda: uniform_gen)
    resp = server.app if through_app else server.generate(server.GenerateRequest(text="hi", max_new_tokens=400))
    sent = []
    received_request = False

    async def receive():  # uvicorn (spec 2.3): the disconnect arrives on receive()
        nonlocal received_request
        if through_app and not received_request:
            received_request = True
            return {"type": "http.request", "body": b'{"text":"hi","max_new_tokens":400}', "more_body": False}
        while len(sent) < 5:
            await anyio.sleep(0.002)
        return {"type": "http.disconnect"}

    async def send(message):  # spec 2.4: writing to the closed socket fails
        if spec == "2.4" and len(sent) >= 5:
            raise OSError("client went away")
        sent.append(message)

    async def serve():  # checked inside the loop: shutting the loop down would close the generator anyway
        try:
            await resp({"type": "http", "asgi": {"spec_version": spec}, "method": "POST",
                        "path": "/api/generate", "query_string": b"",
                        "headers": [(b"content-type", b"application/json")]}, receive, send)
        except ClientDisconnect:
            assert spec == "2.4"
        await anyio.sleep(0.05)
        return uniform_gen.lock.locked()

    assert anyio.run(serve) is False
    assert 5 <= len(sent) < 50
    if through_app:
        r = TestClient(server.app).post("/api/generate", json={"text": "hi", "max_new_tokens": 1})
        assert r.status_code == 200 and _sse(r.text)[-1][0] == "done"  # the admission slot was released too
