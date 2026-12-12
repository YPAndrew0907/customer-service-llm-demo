"""Validate the lightweight encoder against the independent HF implementation.

HF receives the same dequantized weights, so this checks the numerical runtime
and every displayed intermediate rather than conflating them with int8 error.
PyTorch is used only by these optional local verification tests.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from llmdemo.lite_encoder import Encoder, MAX_TOKENS, _gelu, cosine_pieces
from llmdemo.lite_weights import QuantizedMatrix

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "lite-minilm"


@pytest.fixture(scope="module")
def lite_encoder():
    if not (MODEL_DIR / "manifest.json").exists():
        pytest.skip("prepare_lite_models.py has not exported the optional lightweight checkpoint")
    return Encoder(MODEL_DIR)


@pytest.fixture(scope="module")
def hf_quantized_encoder(lite_encoder):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config = transformers.RobertaConfig.from_dict(lite_encoder.config)
    config._attn_implementation = "eager"
    model = transformers.RobertaForSequenceClassification(config).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            stored = lite_encoder.weights[name]
            array = stored[:] if isinstance(stored, QuantizedMatrix) else stored
            parameter.copy_(torch.from_numpy(np.array(array, copy=True)))
    return model


@pytest.mark.parametrize("text", [
    "I love dessert", "I am not afraid.", "My package is late and I am angry.",
    "Café 😭 — where is my order?", "<pad> I love it", " ".join(["long"] * 100),
])
def test_all_intermediates_match_independent_hf_forward(lite_encoder, hf_quantized_encoder, text):
    import torch

    trace = lite_encoder.forward(text)
    with torch.no_grad():
        output = hf_quantized_encoder(
            input_ids=torch.tensor([trace.ids]),
            attention_mask=torch.ones((1, len(trace.ids)), dtype=torch.long),
            output_hidden_states=True, output_attentions=True,
        )
    # Float32 BLAS and reduction order differ; compare every layer, not merely
    # top labels. A systematic architecture error exceeds these tolerances.
    expected_hidden = np.stack([value[0].numpy() for value in output.hidden_states])
    expected_attention = np.stack([value[0].numpy() for value in output.attentions])
    np.testing.assert_allclose(trace.hidden_states, expected_hidden, rtol=2e-5, atol=3e-5)
    np.testing.assert_allclose(trace.attentions, expected_attention, rtol=2e-5, atol=3e-6)
    np.testing.assert_allclose(trace.z, output.logits[0].numpy(), rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(trace.p, torch.sigmoid(output.logits[0]).numpy(), rtol=2e-5, atol=2e-6)


def test_exact_gelu_matches_torch_across_activation_range():
    torch = pytest.importorskip("torch")
    values = np.linspace(-12, 12, 4097, dtype=np.float32).reshape(1, -1)
    expected = torch.nn.functional.gelu(torch.from_numpy(values), approximate="none").numpy()
    np.testing.assert_allclose(_gelu(values), expected, rtol=2e-5, atol=1e-6)


def test_trace_arithmetic_and_attention_are_the_forward_values(lite_encoder):
    enc = lite_encoder
    trace = enc.forward("I love dessert")
    assert trace.hidden_states.shape == (7, 5, 384)
    assert trace.attentions.shape == (6, 12, 5, 5)
    np.testing.assert_array_equal(trace.word_emb, enc.E[trace.ids])
    np.testing.assert_array_equal(trace.pos_emb, enc.P[enc.position_ids(trace.ids)])
    np.testing.assert_array_equal(trace.emb_sum, trace.word_emb + trace.pos_emb + trace.type_emb)
    np.testing.assert_array_equal(enc.layer_norm(trace.emb_sum), trace.emb_out)
    np.testing.assert_array_equal(trace.hidden_states[0], trace.emb_out)
    np.testing.assert_array_equal(trace.cls, trace.hidden_states[-1, 0])
    np.testing.assert_allclose(trace.attentions.sum(axis=-1), 1, rtol=0, atol=4e-7)
    assert np.all(trace.attentions >= 0)
    reconstructed = enc.W_out @ np.tanh(enc.W_dense @ trace.cls + enc.b_dense) + enc.b_out
    np.testing.assert_array_equal(trace.z, reconstructed)
    np.testing.assert_allclose(trace.p, 1 / (1 + np.exp(-trace.z)), rtol=0, atol=0)
    assert abs(float(trace.p.sum()) - 1) > 0.01  # Independent sigmoids, not softmax.


def test_tokenization_positions_truncation_and_pooling(lite_encoder):
    enc = lite_encoder
    ids = enc.encode_ids("I love dessert")
    assert ids == [0, 100, 657, 17927, 2]
    assert enc.position_ids(ids) == [2, 3, 4, 5, 6]
    assert enc.position_ids([0, 1, 100, 2]) == [2, 1, 3, 4]
    tokens = enc.tokens(ids)
    assert [token.piece for token in tokens] == ["<s>", "I", "Ġlove", "Ġdessert", "</s>"]
    assert [token.leading_space for token in tokens] == [False, False, True, True, False]
    assert [token.is_special for token in tokens] == [True, False, False, False, True]
    long = " ".join(["dessert"] * 100)
    assert enc.count_tokens(long) > MAX_TOKENS
    assert len(enc.encode_ids(long)) == MAX_TOKENS
    assert enc.encode_ids(long)[-1] == enc.tok.eos_token_id
    vector, pooled = enc.mean_pool_static("I love dessert")
    assert [token.id for token in pooled] == ids[1:-1]
    np.testing.assert_array_equal(vector, enc.E[ids[1:-1]].mean(axis=0))
    empty_vector, empty_tokens = enc.mean_pool_static("")
    assert len(empty_tokens) == 2
    assert np.isfinite(empty_vector).all()
    assert cosine_pieces(vector, vector)["cos"] == pytest.approx(1.0, abs=2e-7)


def test_trained_checkpoint_detects_basic_emotions(lite_encoder):
    for text, label in (("I love dessert", "love"), ("I am afraid.", "fear"),
                        ("My package is late and I am angry.", "anger")):
        trace = lite_encoder.forward(text)
        top = int(np.argmax(trace.p))
        assert lite_encoder.labels[top] == label
        assert trace.p[top] > 0.8


def test_vocab_remains_quantized_and_model_has_cache_identity(lite_encoder):
    enc = lite_encoder
    assert isinstance(enc.E, QuantizedMatrix)
    assert enc.E.quantized.dtype == np.int8
    assert enc.E.shape == (50265, 384)
    assert enc.quantization == "int8"
    assert enc.metadata["revision"] in enc.cache_fingerprint
    assert enc.metadata["quantization"] in enc.cache_fingerprint


def test_import_and_live_forward_do_not_load_heavy_runtime(lite_encoder):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "backend"),
           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    result = subprocess.run(
        [sys.executable, "-c",
         "import sys; from llmdemo.lite_encoder import Encoder; "
         "Encoder().forward('I love dessert'); "
         "assert 'torch' not in sys.modules; assert 'transformers' not in sys.modules"],
        cwd=ROOT, env=env, text=True, capture_output=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
