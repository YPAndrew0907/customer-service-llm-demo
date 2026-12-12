"""Local generator (Qwen2.5-0.5B-Instruct on MPS): the event stream the decode scene animates.

Always drain LocalGenerator.stream() completely (list(...)): the generator body holds a lock
while suspended between yields, so an abandoned iterator would block the next generation.
"""
from __future__ import annotations

import math

import pytest

from llmdemo.generate import build_messages, build_system_prompt
from llmdemo.trace import build_trace

pytestmark = pytest.mark.slow

USER = "Tell me a joke."
SEED = 3
MAX_NEW_TOKENS = 12
TEMPERATURE, TOP_K, TOP_P = 0.7, 10, 0.9  # the server's and stream()'s defaults, passed explicitly


@pytest.fixture(scope="module")
def joke_messages(encoder, bank):
    # same path as the client and scripts/dump_generation.py: top-3 emotions + the closest FAQ entry
    # when it clears the match line, else no reference
    tr = build_trace(USER, enc=encoder, bank=bank, include_attention=False)
    sim = tr["similarity"]
    ref = {k: sim["references"][0][k] for k in ("id", "text", "cos", "answer")} if sim["matched"] else None
    system = build_system_prompt(tr["emotion"]["top"][:3], ref)
    return build_messages(system, [], USER)


def _run(generator, messages):
    return list(generator.stream(messages, temperature=TEMPERATURE, top_k=TOP_K, top_p=TOP_P,
                                 max_new_tokens=MAX_NEW_TOKENS, seed=SEED))


@pytest.fixture(scope="module")
def joke_events(generator, joke_messages):
    return _run(generator, joke_messages)


def _steps(events):
    return [e["data"] for e in events if e["event"] == "step"]


def test_first_event_is_the_prompt(joke_events, joke_messages):
    first = joke_events[0]
    assert first["event"] == "prompt"
    data = first["data"]
    assert data["n_prompt_tokens"] > 0
    assert data["n_prompt_tokens"] == len(data["prompt_tokens"])
    assert "system_prompt" not in data  # the server adds it, the generator does not
    assert data["messages"] == joke_messages
    assert joke_messages[0]["content"] in data["rendered"]
    assert (data["temperature"], data["top_k"], data["top_p"]) == (TEMPERATURE, TOP_K, TOP_P)
    assert data["max_new_tokens"] == MAX_NEW_TOKENS


def test_every_step_is_internally_consistent(joke_events):
    steps = _steps(joke_events)
    assert steps
    for n, s in enumerate(steps):
        assert s["i"] == n
        top, chosen = s["top"], s["chosen"]
        assert len(top) == TOP_K
        probs = [t["prob"] for t in top]
        assert probs == sorted(probs, reverse=True), n
        # probs are rounded to 6 d.p., so the tail of a peaked step can print as exactly 0.0
        assert all(0.0 <= p <= 1.0 for p in probs), n
        assert 0.0 < probs[0] <= 1.0 and 0.0 < chosen["prob"] <= 1.0, n
        assert chosen["rank"] >= 1
        if chosen["rank"] <= TOP_K:
            assert chosen["id"] in {t["id"] for t in top}, (n, chosen)
        # p_i = exp(z_i / T - logsumexp_j(z_j / T)): the numbers the decode scene shows agree
        lse = s["stats"]["logsumexp"]
        for t in top:
            assert t["prob"] == pytest.approx(math.exp(t["logit"] / TEMPERATURE - lse), rel=1e-3, abs=1e-6)


def test_text_so_far_never_shrinks(joke_events):
    steps = _steps(joke_events)
    for n in range(1, len(steps)):
        if n == len(steps) - 1 and steps[n]["chosen"]["is_eos"]:
            continue
        assert len(steps[n]["text_so_far"]) >= len(steps[n - 1]["text_so_far"]), n


def test_last_event_is_done(joke_events):
    last = joke_events[-1]
    assert last["event"] == "done"
    steps = _steps(joke_events)
    assert [e["event"] for e in joke_events[1:-1]] == ["step_trace"] + ["step"] * len(steps)  # the first token also carries its full trace
    data = last["data"]
    assert data["steps"] == len(steps)
    assert data["finish_reason"] in {"eos", "length"}
    if data["finish_reason"] == "length":
        assert len(steps) == MAX_NEW_TOKENS
    assert data["text"] == steps[-1]["text_so_far"]


def test_same_seed_gives_the_same_tokens(generator, joke_messages, joke_events):
    again = _run(generator, joke_messages)
    first_ids = [s["chosen"]["id"] for s in _steps(joke_events)]
    again_ids = [s["chosen"]["id"] for s in _steps(again)]
    assert first_ids == again_ids
