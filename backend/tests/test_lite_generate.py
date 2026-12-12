"""Independent decoder parity checks against Transformers' Llama implementation.

Only tests import Torch. Both implementations read the same dequantized int8
weights, so this isolates decoder math from the intentional quantization loss.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np
import pytest

from llmdemo.lite_generate import (LocalGenerator, MAX_PROMPT_TOKENS, MAX_REPLY_TOKENS,
                                   MAX_TRACE_TOKENS, PROMPT_CLOSE, PROMPT_NO_FACTS,
                                   _softmax, build_messages, build_prompt)
from llmdemo.lite_tokenizer import TokenizerAdapter
from llmdemo.lite_weights import QuantizedMatrix


@pytest.fixture(scope="module")
def paired_decoders():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.set_num_threads(1)
    torch.manual_seed(173)
    cfg = transformers.LlamaConfig(
        vocab_size=64, hidden_size=24, intermediate_size=48, num_hidden_layers=3,
        num_attention_heads=6, num_key_value_heads=2, max_position_embeddings=512,
        rms_norm_eps=1e-5, rope_theta=100000, tie_word_embeddings=True,
        attention_dropout=0.0, attention_bias=False, mlp_bias=False,
    )
    cfg._attn_implementation = "eager"
    reference = transformers.LlamaForCausalLM(cfg).eval()
    weights = {}
    with torch.no_grad():
        for name, parameter in reference.named_parameters():
            arr = parameter.detach().numpy().copy()
            if arr.ndim == 2:
                scales = np.max(np.abs(arr), axis=1) / np.float32(127)
                scales[scales == 0] = 1
                quantized = np.clip(np.rint(arr / scales[:, None]), -127, 127).astype(np.int8)
                weights[name] = QuantizedMatrix(quantized, scales)
                parameter.copy_(torch.from_numpy(weights[name][:]))
            else:
                weights[name] = arr
    model = LocalGenerator.__new__(LocalGenerator)
    model.weights = weights
    model.model_name = "test-llama"
    model.quantization = "int8"
    model.quantization_group_size = None
    model.arch = {
        "hidden": 24, "layers": 3, "heads": 6, "kv_heads": 2, "head_dim": 4,
        "intermediate": 48, "vocab": 64, "tied_weights": True,
        "norm": "rmsnorm", "norm_eps": 1e-5, "positions": "rope", "rope_theta": 100000,
        "activation": "silu", "mlp": "swiglu",
    }
    model.E = model.W_out = weights["model.embed_tokens.weight"]
    model.norm = weights["model.norm.weight"]
    model.vocab_size = 64
    model._inv_freq = np.reciprocal(np.float32(100000) ** (np.arange(0, 4, 2, dtype=np.float32) / 4))
    model.lock = threading.Lock()
    model._tok_info = lambda token_id: {"id": int(token_id), "piece": str(token_id), "token": str(token_id)}
    return model, reference


def test_prefill_and_trace_match_independent_llama(paired_decoders):
    import torch

    model, reference = paired_decoders
    ids = [1, 12, 17, 5, 4, 32, 17, 2]
    hidden_rows = []
    handles = [layer.register_forward_hook(lambda _m, _i, output: hidden_rows.append(output[0, -1].detach().numpy().copy()))
               for layer in reference.model.layers]
    try:
        with torch.no_grad():
            expected = reference(torch.tensor([ids]), output_attentions=True, output_hidden_states=True)
    finally:
        for handle in handles:
            handle.remove()
    actual = model._forward(input_ids=ids, trace=True, use_cache=True)
    np.testing.assert_allclose(actual.logits, expected.logits[0, -1].numpy(), atol=2e-6, rtol=2e-5)
    for layer in range(3):
        np.testing.assert_allclose(actual.hidden_rows[layer], hidden_rows[layer], atol=1e-6, rtol=2e-5)
        np.testing.assert_allclose(actual.attention_rows[layer], expected.attentions[layer][0, :, -1].numpy(), atol=1e-6, rtol=2e-5)
        assert actual.past_key_values[layer][0].shape == (2, len(ids), 4)
    np.testing.assert_allclose(actual.final_hidden, expected.hidden_states[-1][0, -1].numpy(), atol=2e-6, rtol=2e-5)


def test_cached_decode_matches_full_prefix_and_reference(paired_decoders):
    import torch

    model, reference = paired_decoders
    ids = [1, 8, 12, 33]
    past = model._forward(input_ids=ids, use_cache=True).past_key_values
    for token in (9, 17, 3):
        ids.append(token)
        actual = model._forward(input_ids=[token], past_key_values=past, use_cache=True, trace=True)
        full = model._forward(input_ids=ids, trace=True)
        with torch.no_grad():
            expected = reference(torch.tensor([ids])).logits[0, -1].numpy()
        np.testing.assert_allclose(actual.logits, expected, atol=2e-6, rtol=2e-5)
        np.testing.assert_allclose(actual.logits, full.logits, atol=2e-6, rtol=2e-5)
        for cached, uncached in zip(actual.attention_rows, full.attention_rows):
            np.testing.assert_allclose(cached, uncached, atol=1e-6, rtol=2e-5)
        past = actual.past_key_values


def test_shown_dot_products_rebuild_actual_logits(paired_decoders):
    model, _ = paired_decoders
    ids = [1, 8, 12, 33]
    out = model._forward(input_ids=ids, trace=True)
    probs, chosen, nucleus = model._sample(out.logits, .7, .9, np.random.default_rng(4))
    order = np.argsort(-probs, kind="stable")
    rank = int(np.flatnonzero(order == chosen)[0]) + 1
    trace = model._step_trace(ids, out, out.logits, probs, order, chosen, rank, .7, .9, 10, nucleus)
    assert trace["quantization"] == "int8"
    assert trace["output"]["chosen"]["id"] == chosen
    for candidate in trace["output"]["candidates"]:
        assert sum(term[2] for term in candidate["terms"]) + candidate["rest"] == pytest.approx(candidate["logit"], abs=1e-9)
        assert float(model.W_out[candidate["id"]] @ out.final_hidden) == pytest.approx(candidate["logit"], abs=5.1e-5)
    assert len(trace["layers"]) == 3
    assert trace["embedding"]["E_shape"] == [64, 24]


def test_nucleus_is_sampled_and_reproducible(paired_decoders):
    model, _ = paired_decoders
    logits = np.asarray([3, 2, 1, 0, -1], dtype=np.float32)
    a = model._sample(logits, .7, .9, np.random.default_rng(4))
    b = model._sample(logits, .7, .9, np.random.default_rng(4))
    assert a[1:] == b[1:]
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_allclose(a[0], _softmax(logits / np.float32(.7)))
    order = np.argsort(-a[0], kind="stable")
    assert a[1] in order[:a[2]["size"]]
    assert np.sum(a[0][order[:a[2]["size"]]]) >= .9
    greedy = model._sample(logits, 0, .9, np.random.default_rng(4))
    assert greedy[1] == 0


def test_bounds_reject_before_forward_and_release_lock(paired_decoders):
    model, _ = paired_decoders
    with pytest.raises(ValueError, match="too many tokens"):
        model.trace_position([], [1] * (MAX_REPLY_TOKENS + 1))
    for invalid in (0, MAX_REPLY_TOKENS + 1):
        with pytest.raises(ValueError, match="reply length"):
            list(model.stream([], max_new_tokens=invalid))
        assert not model.lock.locked()
    with pytest.raises(ValueError, match="invalid token"):
        model._forward(input_ids=[-1])
    with pytest.raises(ValueError, match="invalid token"):
        model._forward(input_ids=[model.vocab_size])
    with pytest.raises(ValueError, match="too long"):
        model._forward(input_ids=[1] * (MAX_TRACE_TOKENS + 1))


@pytest.mark.parametrize("temperature", [1e-8, 1e-50])
def test_small_positive_temperature_matches_shown_floor(paired_decoders, temperature):
    model, _ = paired_decoders
    logits = np.asarray([0, 1e-7], dtype=np.float32)
    probs, _, _ = model._sample(logits, temperature, .9, np.random.default_rng(4))
    np.testing.assert_allclose(probs, _softmax(logits / np.float32(1e-6)))
    assert np.isfinite(probs).all()


@pytest.mark.parametrize("temperature", [0, 1e-8])
def test_trace_uses_same_float32_scaled_logits_as_sampling(paired_decoders, temperature):
    model, _ = paired_decoders
    out = model._forward(input_ids=[1, 8, 12, 33], trace=True)
    # Real trained checkpoints have large enough logits to expose a float32
    # versus Python float64 division difference at the minimum temperature.
    logits = out.logits * np.float32(1000)
    probs, chosen, nucleus = model._sample(logits, temperature, .9, np.random.default_rng(4))
    order = np.argsort(-probs, kind="stable")
    rank = int(np.flatnonzero(order == chosen)[0]) + 1
    trace = model._step_trace([1, 8, 12, 33], out, logits, probs, order, chosen, rank, temperature, .9, 10, nucleus)
    candidate = trace["output"]["candidates"][0]
    assert candidate["scaled"] == trace["output"]["logsumexp"]
    assert candidate["prob"] == 1


def test_near_zero_temperature_preserves_actual_logit_ranking(paired_decoders, monkeypatch):
    model, _ = paired_decoders
    ids = [1, 8, 12, 33]
    out = model._forward(input_ids=ids, trace=True)
    monkeypatch.setattr(model, "fit_messages", lambda messages: (messages, {}))
    monkeypatch.setattr(model, "_prefix_ids", lambda messages: ("", ids.copy()))
    trace = model.trace_position([], [], temperature=1e-6)
    candidates = trace["output"]["candidates"]
    assert [candidate["id"] for candidate in candidates] == np.argsort(-out.logits, kind="stable")[:10].tolist()
    assert candidates[0]["prob"] == 1
    assert all(candidate["prob"] == 0 for candidate in candidates[1:])


def test_context_prompt_preserves_sources_and_customer_message():
    user = "I am still waiting. Where is my refund?"
    facts = "Refunds reach your original payment method within 5–10 business days after approval."
    prompt = build_prompt([{"label": "disappointment", "p": .8}],
                          {"id": "refund-1", "text": user, "answer": facts})
    messages = build_messages(prompt["system_prompt"], [], user, prompt_parts=prompt["parts"])
    assert messages[0] == {"role": "system", "content": prompt["system_prompt"]}
    assert user in messages[-1]["content"]
    assert facts in messages[-1]["content"]
    assert prompt["parts"]["emotion"] is None
    for part in prompt["parts"].values():
        if part:
            role_message = next(message for message in messages if message["role"] == part["role"])
            assert part["text"] in role_message["content"]
    assert messages[-1]["content"] == (f"The customer asks: {user}\nYour reply must say: {facts}\n{PROMPT_CLOSE}")


def test_no_match_prompt_does_not_supply_invented_facts():
    user = "Where is my order?"
    prompt = build_prompt(None, None)
    messages = build_messages(prompt["system_prompt"], [], user, prompt_parts=prompt["parts"])
    assert user in messages[-1]["content"]
    assert PROMPT_NO_FACTS in messages[-1]["content"]
    assert prompt["parts"]["facts"] is None


@pytest.fixture(scope="module")
def fitting_generator():
    models = Path(__file__).resolve().parents[2] / "models"
    directories = [models / "lite-smollm360", models / "lite-smollm"]
    model_dir = next((path for path in directories if (path / "tokenizer.json").is_file()), None)
    if model_dir is None:
        pytest.skip("one compact model tokenizer is required for context-fitting checks")
    model = LocalGenerator.__new__(LocalGenerator)
    model.tok = TokenizerAdapter(model_dir)
    return model


def test_default_facts_and_question_fit_context_without_loss(fitting_generator):
    user = "I am still waiting. Where is my refund?"
    answer = "Refunds reach your original payment method within 5–10 business days after approval."
    prompt = build_prompt([{"label": "annoyance", "p": .8}], {"answer": answer})
    messages = build_messages(prompt["system_prompt"], [], user, prompt_parts=prompt["parts"])
    fitted, info = fitting_generator.fit_messages(messages)
    assert not info["user_truncated"]
    assert user in fitted[-1]["content"] and answer in fitted[-1]["content"]
    assert len(fitting_generator._prefix_ids(fitted)[1]) <= MAX_PROMPT_TOKENS


def test_long_unicode_customer_truncates_only_customer_text(fitting_generator):
    user = "😀你好" * 1000
    answer = "Refunds reach your original payment method within 5–10 business days after approval."
    prompt = build_prompt(None, {"answer": answer})
    messages = build_messages(prompt["system_prompt"], [], user, prompt_parts=prompt["parts"])
    fitted, info = fitting_generator.fit_messages(messages)
    assert info["user_truncated"]
    assert answer in fitted[-1]["content"]
    assert fitted[-1]["content"].endswith(PROMPT_CLOSE)
    assert "\ufffd" not in fitted[-1]["content"]
    assert len(fitting_generator._prefix_ids(fitted)[1]) <= MAX_PROMPT_TOKENS
    assert all(set(message) == {"role", "content"} for message in fitted)
    assert messages[-1]["content"].startswith("The customer asks: " + user)


def test_unicode_facts_that_cannot_fit_are_rejected(fitting_generator):
    answer = "😀你好" * 200
    prompt = build_prompt(None, {"answer": answer})
    messages = build_messages(prompt["system_prompt"], [], "hi", prompt_parts=prompt["parts"])
    with pytest.raises(ValueError, match="too long to fit"):
        fitting_generator.fit_messages(messages)


@pytest.mark.skipif(os.environ.get("LLMDEMO_TEST_LITE_CHECKPOINT") != "1",
                    reason="set LLMDEMO_TEST_LITE_CHECKPOINT=1 to check the installed trained checkpoint")
def test_actual_smollm_checkpoint_matches_transformers():
    """The selected trained checkpoint, not only the small architecture fixture."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.set_num_threads(1)
    model = LocalGenerator()
    config = transformers.LlamaConfig.from_dict(model.weights.config)
    config._attn_implementation = "eager"
    reference = transformers.LlamaForCausalLM(config).eval()
    with torch.no_grad():
        for name, parameter in reference.named_parameters():
            values = model.weights[name]
            parameter.copy_(torch.from_numpy(values[:] if len(values.shape) == 2 else np.array(values)))
    messages = [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "What is the capital of France?"}]
    _, ids = model._prefix_ids(messages)
    hidden_rows = []
    handles = [layer.register_forward_hook(lambda _m, _i, output: hidden_rows.append(output[0, -1].detach().numpy().copy()))
               for layer in reference.model.layers]
    try:
        with torch.no_grad():
            expected = reference(torch.tensor([ids]), output_attentions=True, output_hidden_states=True)
    finally:
        for handle in handles:
            handle.remove()
    actual = model._forward(input_ids=ids, trace=True, use_cache=True)
    # BLAS reduction order differs slightly across NumPy and Torch backends.
    np.testing.assert_allclose(actual.logits, expected.logits[0, -1].numpy(), atol=1e-4, rtol=2e-5)
    np.testing.assert_allclose(actual.final_hidden, expected.hidden_states[-1][0, -1].numpy(), atol=1e-4, rtol=2e-5)
    for layer in range(model.arch["layers"]):
        # Residual vectors before the last RMSNorm grow to magnitudes in the
        # hundreds; float32 BLAS-order drift accumulates across 30 layers.
        np.testing.assert_allclose(actual.hidden_rows[layer], hidden_rows[layer], atol=5e-4, rtol=2e-5)
        np.testing.assert_allclose(actual.attention_rows[layer], expected.attentions[layer][0, :, -1].numpy(), atol=1e-5, rtol=2e-5)
    token = int(np.argmax(actual.logits))
    cached = model._forward(input_ids=[token], past_key_values=actual.past_key_values)
    with torch.no_grad():
        expected_next = reference(torch.tensor([ids + [token]])).logits[0, -1].numpy()
    np.testing.assert_allclose(cached.logits, expected_next, atol=1e-4, rtol=2e-5)
    assert int(np.argmax(cached.logits)) == int(np.argmax(expected_next))
