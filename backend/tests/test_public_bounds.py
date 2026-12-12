"""Public inference bounds, checked with the real tokenizer before any model forward."""
from __future__ import annotations

import threading

import pytest
from fastapi.testclient import TestClient
from transformers import AutoTokenizer

from llmdemo import generate, server
from llmdemo.generate import (LOCAL_MODEL_DIR, MAX_PROMPT_TOKENS, MAX_REPLY_TOKENS,
                              MAX_TRACE_TOKENS, LocalGenerator, build_messages, build_system_prompt)


@pytest.mark.parametrize("name", ["LLMDEMO_NUM_THREADS", "OMP_NUM_THREADS"])
@pytest.mark.parametrize("count", [1, 2, 8])
def test_explicit_threads_follow_the_cpu_allocation(monkeypatch, name, count):
    monkeypatch.delenv("LLMDEMO_NUM_THREADS", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setattr(generate.os, "cpu_count", lambda: 64)
    monkeypatch.setenv(name, str(count))
    assert generate._torch_threads() == count


def test_application_thread_setting_takes_precedence(monkeypatch):
    monkeypatch.setenv("LLMDEMO_NUM_THREADS", "2")
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    assert generate._torch_threads() == 2


@pytest.mark.parametrize("bad", ["0", "-1", "9", "", "many", "2.5", "2,4"])
@pytest.mark.parametrize("name", ["LLMDEMO_NUM_THREADS", "OMP_NUM_THREADS"])
def test_bad_thread_allocation_is_a_clear_startup_error(monkeypatch, name, bad):
    monkeypatch.delenv("LLMDEMO_NUM_THREADS", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setenv(name, bad)
    with pytest.raises(ValueError, match=f"{name} must be an integer between 1 and 8"):
        generate._torch_threads()


@pytest.mark.parametrize("cpus, expected", [(None, 4), (1, 2), (4, 4), (64, 8)])
def test_local_thread_default_is_preserved(monkeypatch, cpus, expected):
    monkeypatch.delenv("LLMDEMO_NUM_THREADS", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setattr(generate.os, "cpu_count", lambda: cpus)
    assert generate._torch_threads() == expected


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(LOCAL_MODEL_DIR, local_files_only=True)


@pytest.fixture
def bounded_generator(tokenizer):
    gen = LocalGenerator.__new__(LocalGenerator)
    gen.tok = tokenizer
    gen.lock = threading.Lock()
    gen.model = lambda **_: pytest.fail("oversized input must fail before the model forward")
    return gen


@pytest.mark.parametrize("char", ["🫠", "\U0010ffff"])
@pytest.mark.parametrize("endpoint", ["/api/generate", "/api/step_trace"])
def test_unicode_facts_cannot_bypass_the_prompt_cap(monkeypatch, bounded_generator, char, endpoint):
    # A valid 400-character answer can exceed 1,024 tokens before the user text is added.
    monkeypatch.setattr(server, "get_local_generator", lambda: bounded_generator)
    payload = {"text": "hi", "reference": {"answer": char * 400}}
    response = TestClient(server.app).post(endpoint, json=payload)
    if endpoint == "/api/step_trace":
        assert response.status_code == 422
        assert "1,024 prompt tokens" in response.json()["detail"]
    else:
        assert response.status_code == 200
        assert response.text.count("event: error") == 1
        assert "1,024 prompt tokens" in response.text
        assert "event: prompt" not in response.text
    assert not bounded_generator.lock.locked()


@pytest.mark.parametrize("endpoint", ["/api/trace", "/api/reply"])
def test_text_endpoints_share_the_public_bounds(monkeypatch, endpoint):
    from llmdemo import hosted_reply

    monkeypatch.setattr(hosted_reply, "retrieve", lambda text: pytest.fail("an invalid request must not reach the encoder"))
    monkeypatch.setattr(server, "build_trace", lambda *a, **k: pytest.fail("an invalid request must not reach the encoder"))
    client = TestClient(server.app)
    too_long = client.post(endpoint, json={"text": "a" * (server.MAX_TEXT_CHARS + 1)})
    assert too_long.status_code == 422 and "too long" in too_long.json()["detail"]
    assert client.post(endpoint, json={"text": "   "}).status_code == 422
    assert client.post(endpoint, json={}).status_code == 422
    oversized = client.post(endpoint, content=b'{"text": "' + b"a" * server.MAX_REQUEST_BYTES + b'"}',
                            headers={"content-type": "application/json"})
    assert oversized.status_code == 413 and "too large" in oversized.json()["detail"]


def test_direct_step_trace_cannot_bypass_prefix_limit(bounded_generator):
    messages = build_messages(build_system_prompt([], None), [], "hi")
    with pytest.raises(ValueError, match="reply prefix has too many tokens"):
        bounded_generator.trace_position(messages, [1] * (MAX_REPLY_TOKENS + 1))
    assert not bounded_generator.lock.locked()


def test_valid_maximum_prompt_plus_reply_still_reaches_forward(bounded_generator):
    messages = build_messages(build_system_prompt([], None), [], "word " * 2000)
    fitted, _ = bounded_generator.fit_messages(messages)
    prompt_length = len(bounded_generator._prefix_ids(fitted)[1])
    assert prompt_length == MAX_PROMPT_TOKENS
    seen = []

    class ForwardReached(Exception):
        pass

    def forward(**kwargs):
        seen.append(kwargs["input_ids"].shape[-1])
        raise ForwardReached

    bounded_generator.model = forward
    with pytest.raises(ForwardReached):
        bounded_generator.trace_position(messages, [1] * MAX_REPLY_TOKENS)
    assert seen == [MAX_TRACE_TOKENS]
    assert not bounded_generator.lock.locked()


@pytest.mark.parametrize("tokens", [0, MAX_REPLY_TOKENS + 1])
def test_direct_generation_cannot_bypass_reply_limit(bounded_generator, tokens):
    messages = build_messages(build_system_prompt([], None), [], "hi")
    with pytest.raises(ValueError, match="reply length must be between"):
        list(bounded_generator.stream(messages, max_new_tokens=tokens))
    assert not bounded_generator.lock.locked()
