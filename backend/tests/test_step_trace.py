"""The step trace: the whole calculation behind the first reply token, from the same forward pass that sampled it."""
import math

import pytest

from llmdemo.generate import build_messages, build_system_prompt

pytestmark = pytest.mark.slow

MSGS = build_messages(build_system_prompt([{"label": "fear", "p": 0.886}], None), [], "I am afraid.")


@pytest.fixture(scope="module")
def run(generator):
    return list(generator.stream(MSGS, seed=3, max_new_tokens=12))


def _trace(run):
    return next(e["data"] for e in run if e["event"] == "step_trace")


def test_event_order(run):
    kinds = [e["event"] for e in run]
    assert kinds[:3] == ["prompt", "step_trace", "step"] and kinds[-1] == "done"
    assert kinds.count("step_trace") == 1


def test_trace_matches_step_zero(run):
    tr, s0 = _trace(run), next(e["data"] for e in run if e["event"] == "step")
    assert tr["output"]["chosen"]["id"] == s0["chosen"]["id"]
    assert tr["output"]["chosen"]["rank"] == s0["chosen"]["rank"]
    assert [c["id"] for c in tr["output"]["candidates"]] == [t["id"] for t in s0["top"]]
    for c, t in zip(tr["output"]["candidates"], s0["top"]):
        assert c["logit"] == t["logit"] and c["prob"] == t["prob"]


def test_logits_reconstruct_from_shown_terms(run):
    for c in _trace(run)["output"]["candidates"]:
        assert abs(sum(t[2] for t in c["terms"]) + c["rest"] - c["logit"]) < 1e-3   # the shown chain adds up
        for w, h, wh in c["terms"]:
            assert abs(round(w * h, 4) - wh) < 1e-9                                   # shown factors give the shown product


def test_probabilities_follow_softmax_identity(run):
    out = _trace(run)["output"]
    T = out["temperature"]
    for c in out["candidates"]:
        assert abs(c["scaled"] - c["logit"] / T) < 2e-3
        assert abs(math.exp(c["scaled"] - out["logsumexp"]) - c["prob"]) < 1e-4


def test_nucleus_flags_and_mass(run):
    out = _trace(run)["output"]
    size = out["nucleus"]["size"]
    assert out["nucleus"]["mass"] >= out["top_p"] - 1e-6 and size >= 1
    for c in out["candidates"]:
        assert c["in_nucleus"] == (c["rank"] <= size)
    assert out["chosen"]["rank"] <= size


def test_layers_and_attention_rows(run, generator):
    tr = _trace(run)
    arch = tr["arch"]
    assert len(tr["layers"]) == arch["layers"] == generator.arch["layers"]
    T = tr["n_tokens"]
    for layer in tr["layers"]:
        assert len(layer["attention_last"]) == arch["heads"]
        for row in layer["attention_last"]:
            assert len(row) == T
            assert abs(sum(row) - 1.0) <= T * 5e-4 + 1e-3
            assert all(0.0 <= w <= 1.0 for w in row)
        assert 0 <= layer["spread_head"] < arch["heads"]
        assert len(layer["last"]["first"]) == tr["dims_shown"]
    assert len(tr["embedding"]["rows"]) == T
    assert tr["position"]["kind"] == "rope" and tr["position"]["ids"] == list(range(T))


def test_final_norm_and_output_rows(run, generator):
    tr = _trace(run)
    h = tr["final_norm"]["h"]
    assert len(h["full"]) == tr["arch"]["hidden"]
    assert abs(math.sqrt(sum(x * x for x in h["full"])) - h["norm"]) < 0.05
    assert tr["final_norm"]["pre"]["first"] != h["first"]  # the final RMSNorm changes the vector
    fn = tr["final_norm"]
    for j in range(tr["dims_shown"]):  # h_j = gamma_j * pre_j / rms, from the shown numbers
        assert abs(fn["gamma_first"][j] * fn["pre"]["first"][j] / fn["rms"] - h["first"][j]) < 2e-2
    assert tr["output"]["tied"] is True
    # tied weights: a candidate's output row is its embedding row
    c = tr["output"]["candidates"][0]
    E_row = generator.model.get_input_embeddings().weight[c["id"]].detach().float()
    assert all(abs(float(E_row[j]) - c["row_first"][j]) < 1e-3 for j in range(tr["dims_shown"]))


def test_trace_position_reproduces_the_stream_trace(run, generator):
    tr = _trace(run)
    again = generator.trace_position(MSGS, [], chosen_id=tr["output"]["chosen"]["id"])
    assert again["output"]["chosen"]["id"] == tr["output"]["chosen"]["id"]
    assert [c["logit"] for c in again["output"]["candidates"]] == [c["logit"] for c in tr["output"]["candidates"]]
    assert again["final_norm"]["h"]["first"] == tr["final_norm"]["h"]["first"]
    assert again["position"]["prefix_len"] == 0


def test_seed_determinism_on_cpu(generator):
    a = [e["data"]["chosen"]["id"] for e in generator.stream(MSGS, seed=5, max_new_tokens=8, trace=False) if e["event"] == "step"]
    b = [e["data"]["chosen"]["id"] for e in generator.stream(MSGS, seed=5, max_new_tokens=8, trace=False) if e["event"] == "step"]
    assert a == b and len(a) >= 1


def test_trace_can_be_switched_off(generator):
    kinds = [e["event"] for e in generator.stream(MSGS, seed=1, max_new_tokens=3, trace=False)]
    assert "step_trace" not in kinds


def test_an_overlong_prompt_is_fitted_before_the_attention_pass(generator):
    """2,000 emoji render to about 2,060 tokens; the full attention pass would take about 5.7 GB."""
    from llmdemo.generate import MAX_PROMPT_TOKENS
    msgs = build_messages(build_system_prompt([], None), [], "😀" * 2000)
    events = list(generator.stream(msgs, seed=1, max_new_tokens=1))
    prompt, tr = events[0]["data"], _trace(events)
    assert prompt["user_truncated"] is True and prompt["n_prompt_tokens"] <= MAX_PROMPT_TOKENS
    assert tr["n_tokens"] == prompt["n_prompt_tokens"] == len(tr["layers"][0]["attention_last"][0])


def test_trace_position_past_the_end_of_the_reply(run, generator):
    """prefix_ids may run past the reply's end-of-text token: the position is still computed."""
    reply = [e["data"]["chosen"]["id"] for e in run if e["event"] == "step"]
    eos = next(iter(generator.eos_ids))
    prefix = reply + [eos, 9707, 0]
    tr = generator.trace_position(MSGS, prefix)
    assert tr["position"]["prefix_len"] == len(prefix)
    assert tr["n_tokens"] == len(generator._prefix_ids(MSGS)[1]) + len(prefix)
    assert 1 <= tr["output"]["chosen"]["rank"] <= tr["output"]["nucleus"]["size"]
