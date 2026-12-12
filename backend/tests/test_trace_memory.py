"""Last-position capture must save storage without changing the displayed calculation."""
from __future__ import annotations

import pytest
import torch

from llmdemo.generate import LocalGenerator, build_messages, build_system_prompt


def _hook_counts(model):
    return [len(module._forward_hooks) for module in model.modules()]


@pytest.fixture
def tiny_generator():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    config = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         attention_dropout=0.0)
    config._attn_implementation = "eager"
    gen = LocalGenerator.__new__(LocalGenerator)
    gen.model = Qwen2ForCausalLM(config).eval()
    gen.arch = {"layers": config.num_hidden_layers}
    return gen


def test_capture_copies_only_needed_storage_and_removes_hooks(tiny_generator):
    gen = tiny_generator
    before = _hook_counts(gen.model)
    with torch.no_grad():
        out = gen._forward(trace=True, input_ids=torch.arange(31).reshape(1, -1), logits_to_keep=1)
    captured = out.last_position_trace
    assert out.attentions is None and out.hidden_states is None
    assert len(captured.attention_rows) == len(captured.hidden_rows) == 2
    for row in captured.attention_rows:
        assert row.shape == (4, 31)
        assert row.untyped_storage().nbytes() == row.numel() * row.element_size()
    for row in [*captured.hidden_rows, captured.final_hidden]:
        assert row.shape == (32,)
        assert row.untyped_storage().nbytes() == row.numel() * row.element_size()
    assert _hook_counts(gen.model) == before
    with torch.no_grad():
        plain = gen._forward(trace=False, input_ids=torch.tensor([[3]]), logits_to_keep=1)
    assert not hasattr(plain, "last_position_trace")
    assert _hook_counts(gen.model) == before


def test_capture_removes_hooks_after_forward_failure(tiny_generator, monkeypatch):
    gen = tiny_generator
    before = _hook_counts(gen.model)

    def fail(*args, **kwargs):
        raise RuntimeError("forward failed")

    monkeypatch.setattr(gen.model.model.layers[1].mlp, "forward", fail)
    with torch.no_grad(), pytest.raises(RuntimeError, match="forward failed"):
        gen._forward(trace=True, input_ids=torch.tensor([[1, 2, 3]]), logits_to_keep=1)
    assert _hook_counts(gen.model) == before


@pytest.mark.slow
@pytest.mark.parametrize("prefix", ["", "Your refund should"])
def test_real_model_compact_capture_matches_full_trace_exactly(generator, prefix):
    gen = generator
    messages = build_messages(build_system_prompt([{"label": "fear", "p": 0.886}], None), [], "I am afraid.")
    _, ids = gen._prefix_ids(messages)
    ids += gen.tok(prefix, add_special_tokens=False).input_ids
    inputs = torch.tensor([ids])

    def trace(out):
        logits = out.logits[0, -1].float()
        rng = torch.Generator(device="cpu").manual_seed(73)
        probs, next_id, nucleus = gen._sample(logits, 0.7, 0.9, rng)
        order = torch.argsort(probs, descending=True, stable=True)
        rank = int((order == next_id).nonzero(as_tuple=True)[0][0]) + 1
        return gen._step_trace(ids, out, logits, probs, order, next_id, rank, 0.7, 0.9, 10, nucleus)

    before = _hook_counts(gen.model)
    with gen._model_lock(), torch.no_grad():
        full = gen.model(input_ids=inputs, output_hidden_states=True, output_attentions=True,
                         use_cache=True, logits_to_keep=1)
        full_trace = trace(full)
        compact = gen._forward(trace=True, input_ids=inputs, use_cache=True, logits_to_keep=1)
        compact_trace = trace(compact)
        assert torch.equal(full.logits, compact.logits)
        assert compact_trace == full_trace  # all serialized UI numbers, labels, and chosen token
        captured = compact.last_position_trace
        for index, row in enumerate(captured.attention_rows):
            assert torch.equal(row, full.attentions[index][0, :, -1, :])
        for index, row in enumerate(captured.hidden_rows[:-1]):
            assert torch.equal(row, full.hidden_states[index + 1][0, -1, :])
        assert torch.equal(captured.final_hidden, full.hidden_states[-1][0, -1, :])
        next_input = torch.tensor([[full_trace["output"]["chosen"]["id"]]])
        next_full = gen.model(input_ids=next_input, past_key_values=full.past_key_values,
                              use_cache=True, logits_to_keep=1)
        next_compact = gen.model(input_ids=next_input, past_key_values=compact.past_key_values,
                                 use_cache=True, logits_to_keep=1)
        assert torch.equal(next_full.logits, next_compact.logits)
    assert _hook_counts(gen.model) == before


@pytest.mark.slow
def test_real_seeded_stream_matches_full_trace_capture(generator, monkeypatch):
    gen = generator
    messages = build_messages(build_system_prompt([], None), [], "Hello.")
    kwargs = {"seed": 21, "max_new_tokens": 8, "avoid_refusals": False}
    compact_events = list(gen.stream(messages, **kwargs))

    def full_forward(*, trace, **inputs):
        return gen.model(output_hidden_states=trace, output_attentions=trace, **inputs)

    monkeypatch.setattr(gen, "_forward", full_forward)
    full_events = list(gen.stream(messages, **kwargs))
    for events in (compact_events, full_events):
        events[-1]["data"].pop("elapsed_ms")
    assert compact_events == full_events
