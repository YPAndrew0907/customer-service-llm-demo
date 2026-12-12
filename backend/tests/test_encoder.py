"""Encoder: tokenizer, emotion head, embedding LayerNorm, and the capstone slide numbers."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from llmdemo.encoder import MAX_TOKENS, cosine_pieces
from llmdemo.trace import build_trace

HEAD_SENTENCES = ["I love dessert", "I am afraid.", "I am not afraid."]
PANGRAM = "the quick brown fox jumps over the lazy dog".split()
LONG_TEXT = " ".join((PANGRAM * 23)[:200])  # 200 words, about 200 BPE tokens: well past MAX_TOKENS


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ---------------------------------------------------------------- tokenizer
def test_encode_ids_match_known_ids(encoder):
    assert encoder.encode_ids("I love dessert") == [0, 100, 657, 17927, 2]
    assert encoder.encode_ids("I am afraid.") == [0, 100, 524, 6023, 4, 2]


def test_position_ids_start_at_two_and_increase_by_one(encoder):
    ids = encoder.encode_ids("I am not afraid.")
    expected = list(range(2, 2 + len(ids)))
    assert encoder.position_ids(ids) == expected
    assert [t.position_id for t in encoder.tokens(ids)] == expected


def test_leading_space_and_special_flags(encoder):
    toks = encoder.tokens(encoder.encode_ids("I love dessert"))
    assert [t.piece for t in toks] == ["<s>", "I", "Ġlove", "Ġdessert", "</s>"]
    by_piece = {t.piece: t for t in toks}
    assert by_piece["Ġlove"].leading_space is True
    assert by_piece["Ġlove"].text == "love"
    assert by_piece["I"].leading_space is False
    for piece, tid in (("<s>", 0), ("</s>", 2)):
        tok = by_piece[piece]
        assert tok.id == tid
        assert tok.is_special is True
        assert tok.leading_space is False
    assert [t.is_special for t in toks] == [True, False, False, False, True]


def test_long_input_is_truncated_to_max_tokens(encoder, bank):
    assert len(LONG_TEXT.split()) == 200
    assert MAX_TOKENS == 64
    ids = encoder.encode_ids(LONG_TEXT)
    assert len(ids) == MAX_TOKENS
    assert ids[0] == 0 and ids[-1] == 2  # truncation keeps <s> ... </s>
    trace = build_trace(LONG_TEXT, enc=encoder, bank=bank, include_attention=False)
    assert trace["input"]["truncated"] is True
    assert trace["input"]["max_tokens"] == MAX_TOKENS
    assert len(trace["tokens"]) == MAX_TOKENS
    short = build_trace("I love dessert", enc=encoder, bank=bank, include_attention=False)
    assert short["input"]["truncated"] is False


# ---------------------------------------------------------------- emotion head
@pytest.mark.parametrize("text", HEAD_SENTENCES)
def test_head_reconstruction_matches_model_logits(encoder, text):
    tr = encoder.forward(text)
    z = encoder.W_out @ np.tanh(encoder.W_dense @ tr.cls + encoder.b_dense) + encoder.b_out
    with torch.no_grad():
        batch = encoder.tok(text, return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
        logits = encoder.model(**batch).logits[0].float().numpy()
    assert z.shape == logits.shape == (28,)
    np.testing.assert_allclose(z, logits, rtol=0, atol=1e-4)
    np.testing.assert_allclose(tr.z, logits, rtol=0, atol=1e-4)
    np.testing.assert_allclose(tr.p, _sigmoid(tr.z), rtol=0, atol=1e-7)
    np.testing.assert_allclose(tr.p, _sigmoid(logits.astype(np.float64)), rtol=0, atol=1e-4)


def test_probabilities_are_independent_sigmoids_not_a_softmax(encoder):
    sums = {text: float(encoder.forward(text).p.sum()) for text in HEAD_SENTENCES}
    assert any(abs(s - 1.0) > 1e-3 for s in sums.values()), sums


# ---------------------------------------------------------------- embeddings
@pytest.mark.parametrize("text", HEAD_SENTENCES)
def test_layer_norm_of_embedding_sum_is_hidden_state_zero(encoder, text):
    tr = encoder.forward(text)
    np.testing.assert_allclose(encoder.layer_norm(tr.emb_sum), tr.emb_out, rtol=0, atol=1e-3)


# ---------------------------------------------------------------- slide numbers (scripts/slide_numbers.py)
def test_slide_mean_pool_first_components(encoder):
    vec, toks = encoder.mean_pool_static("I love dessert")
    assert [t.piece for t in toks] == ["I", "Ġlove", "Ġdessert"]  # <s> and </s> are not pooled
    assert [round(float(x), 3) for x in vec[:4]] == [0.024, 0.007, -0.015, -0.036]


def test_slide_cosine_dessert_vs_cake(encoder):
    a, _ = encoder.mean_pool_static("I love dessert")
    b, _ = encoder.mean_pool_static("I love cake")
    cp = cosine_pieces(a, b)
    assert cp["cos"] == pytest.approx(0.761, abs=1e-3)
    assert round(cp["dot"], 3) == 2.294
    assert round(cp["norm_a"], 3) == 1.721
    assert round(cp["norm_b"], 3) == 1.752
    assert round(cp["norm_a_sq"], 3) == 2.960
    assert round(cp["norm_b_sq"], 3) == 3.069


def test_cosine_pieces_matches_numpy_on_random_vectors():
    rng = np.random.default_rng(4025)
    for k in (1, 4, 8):
        a = rng.standard_normal(768).astype(np.float32)
        b = rng.standard_normal(768).astype(np.float32)
        cp = cosine_pieces(a, b, k=k)
        a64, b64 = a.astype(np.float64), b.astype(np.float64)
        dot, na, nb = float(a64 @ b64), float(np.linalg.norm(a64)), float(np.linalg.norm(b64))
        assert cp["dot"] == pytest.approx(dot, rel=1e-5, abs=1e-5)
        assert cp["norm_a"] == pytest.approx(na, rel=1e-6)
        assert cp["norm_b"] == pytest.approx(nb, rel=1e-6)
        assert cp["norm_a_sq"] == pytest.approx(na * na, rel=1e-6)
        assert cp["norm_b_sq"] == pytest.approx(nb * nb, rel=1e-6)
        assert cp["cos"] == pytest.approx(dot / (na * nb), abs=1e-6)
        assert len(cp["terms"]) == k
        for i, (ai, bi, abi) in enumerate(cp["terms"]):
            assert ai == float(a[i]) and bi == float(b[i])
            assert abi == pytest.approx(a64[i] * b64[i], rel=1e-6, abs=1e-12)


def test_cosine_pieces_edge_cases():
    a, b = np.array([1.0, 2.0, 2.0]), np.array([2.0, 0.0, 1.0])
    cp = cosine_pieces(a, b)  # default k=4 is clipped to the vector length
    assert cp["terms"] == [[1.0, 2.0, 2.0], [2.0, 0.0, 0.0], [2.0, 1.0, 2.0]]
    assert cp["cos"] == pytest.approx(4.0 / (3.0 * np.sqrt(5.0)))
    assert cosine_pieces(np.zeros(3), b)["cos"] == 0.0
