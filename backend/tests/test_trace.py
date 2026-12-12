"""Invariants of the Trace JSON (docs/TRACE_SCHEMA.md) on real build_trace output."""
from __future__ import annotations

import json

import numpy as np
import pytest

from llmdemo.encoder import cosine_pieces
from llmdemo.trace import DIMS_SHOWN, MAX_REFERENCES, REFERENCE_GATE, REFERENCES_PATH, ReferenceBank, build_trace

SENTENCES = ["I am afraid.", "I am not afraid."]
LONG_SENTENCE = "I'm really struggling with my calculus homework and the exam is tomorrow."  # 16 tokens
HIDDEN = 768
N_LABELS = 28
# Attention is rounded to 3 decimals, so a row sum lands on a multiple of 0.001. The 1e-6 only
# absorbs representation noise: the values arrive as float32 approximations of 3-decimal numbers
# (pinned in test_pinned_bugs.py), which is far below the 1e-3 step between possible sums.
FLOAT_SLACK = 1e-6
ATTN_TOL = 2e-3 + FLOAT_SLACK


@pytest.fixture(scope="module", params=SENTENCES)
def trace(request, encoder, bank):
    return build_trace(request.param, enc=encoder, bank=bank)


def _values_under(node, key):
    """Every value stored under `key`, anywhere in the nested dict/list."""
    if isinstance(node, dict):
        for k, v in node.items():
            if k == key:
                yield v
            yield from _values_under(v, key)
    elif isinstance(node, list):
        for v in node:
            yield from _values_under(v, key)


def _attention(trace) -> np.ndarray:
    return np.array([layer["attention"] for layer in trace["layers"]], dtype=np.float64)


def test_attention_rows_sum_to_one(trace):
    dev = np.abs(_attention(trace).sum(-1) - 1.0)
    worst = np.unravel_index(int(dev.argmax()), dev.shape)
    assert dev.max() <= ATTN_TOL, f"layer/head/query {worst}: |row sum - 1| = {dev.max():.6f}"


def test_twelve_layers_of_twelve_heads_of_t_by_t(trace):
    T = len(trace["tokens"])
    assert len(trace["layers"]) == 12
    assert [layer["index"] for layer in trace["layers"]] == list(range(12))
    for layer in trace["layers"]:
        assert np.array(layer["attention"]).shape == (12, T, T)
    assert trace["model"]["layers"] == 12 and trace["model"]["heads"] == 12


def test_partial_sums_reassemble_z(trace):
    partial = trace["emotion"]["partial_sums"]
    assert [p["label"] for p in partial] == [t["label"] for t in trace["emotion"]["top"][:5]]
    for entry in partial:
        assert len(entry["terms"]) == DIMS_SHOWN
        total = sum(term[2] for term in entry["terms"]) + entry["rest"] + entry["bias"]
        assert total == pytest.approx(entry["z"], abs=2e-3), entry["label"]


def test_emotion_top_is_sorted_and_p_has_28_entries(trace):
    emotion = trace["emotion"]
    assert len(emotion["p"]) == N_LABELS
    assert len(emotion["z"]) == N_LABELS
    assert len(emotion["labels"]) == N_LABELS
    ps = [t["p"] for t in emotion["top"]]
    assert ps == sorted(ps, reverse=True)
    assert sorted(t["label"] for t in emotion["top"]) == sorted(emotion["labels"])


def test_similarity_references_sorted_and_best_first(trace, bank):
    sim = trace["similarity"]
    refs = sim["references"]
    assert len(refs) == min(MAX_REFERENCES, len(bank.items)) and sim["n_references"] == len(bank.items)
    cos = [r["cos"] for r in refs]
    assert cos == sorted(cos, reverse=True)
    assert sim["best"] == refs[0]["id"]
    assert all(set(r) == {"id", "text", "group", "answer", "first", "norm", "dot", "cos", "terms"} for r in refs)


def test_similarity_carries_the_48_closest_entries_and_draws_only_those(encoder, tmp_path):
    """A bank larger than 48 entries: the trace keeps the 48 closest (in cosine order, ties in file order), counts
    them all in n_references, and both projections place exactly the kept entries; a smaller bank keeps all."""
    qvec = encoder.mean_pool_static("I'm frustrated, where is my refund?")[0]
    for n_topics in (40, 7):  # 120 entries, then 21
        folder = tmp_path / str(n_topics)
        folder.mkdir()
        bank = ReferenceBank(encoder, _bank_file(folder, n_topics))
        sim = bank.similarity(qvec)
        order = sorted(range(len(bank.items)), key=lambda i: -round(cosine_pieces(qvec, bank.vec(i))["cos"], 4))
        n_keep = min(MAX_REFERENCES, len(bank.items))
        assert [r["id"] for r in sim["references"]] == [bank.items[i]["id"] for i in order[:n_keep]]
        assert sim["n_references"] == len(bank.items) == 3 * n_topics and sim["best"] == sim["references"][0]["id"]
        kept = {r["id"] for r in sim["references"]}
        for proj in (sim["projection"], sim["projection_ab"]):
            assert [r["id"] for r in proj["refs"]] == [it["id"] for it in bank.items if it["id"] in kept]  # file order


def test_similarity_matched_is_the_best_cos_against_the_match_line(trace, bank):
    sim = trace["similarity"]
    assert sim["threshold"] == pytest.approx(bank.threshold)
    assert isinstance(sim["matched"], bool)
    assert sim["matched"] == (sim["references"][0]["cos"] >= sim["threshold"])


def test_similarity_reports_the_reference_gate_and_the_topics_listed(trace):
    sim = trace["similarity"]
    assert sim["reference_gate"] == REFERENCE_GATE == 0.5
    assert sim["n_topics"] == len({r["group"] for r in sim["references"]}) >= 1


# ---------------------------------------------------------------- the FAQ bank (data/references.json)
def test_bank_flattens_its_topics_into_entries_in_file_order(bank):
    """Structure only: the bank may hold any number of topics (the shop's FAQ grows in batches)."""
    data = json.loads(REFERENCES_PATH.read_text())
    assert data["topics"] and 0 < bank.threshold < 1 and bank.threshold == data["match_threshold"]
    expected = [(f"{t['id']}-{k}", t["id"], q, t["answer"])
                for t in data["topics"] for k, q in enumerate(t["questions"], start=1)]
    assert [(it["id"], it["group"], it["text"], it["answer"]) for it in bank.items] == expected
    assert all(t["questions"] and all(isinstance(q, str) and q.strip() for q in t["questions"]) for t in data["topics"])
    assert len({t["id"] for t in data["topics"]}) == len(data["topics"]) and len({it["id"] for it in bank.items}) == len(bank.items)
    assert all(isinstance(t["answer"], str) and t["answer"].strip() for t in data["topics"])
    assert all(set(e) == {"id", "text", "group", "answer"} for e in bank.public(0, 50))
    assert bank.unit.shape == (len(bank.items), HIDDEN) and bank.unit.dtype == np.float16  # the cached ranking matrix


def _bank_file(tmp_path, n_topics: int):
    """A bank file built from the shop's own topics, repeated under new ids until it has n_topics."""
    data = json.loads(REFERENCES_PATH.read_text())
    base = data["topics"]
    data["topics"] = [{**base[i % len(base)], "id": f"{base[i % len(base)]['id']}-r{i}",
                       "questions": [f"{q} ({i})" for q in base[i % len(base)]["questions"][:3]]} for i in range(n_topics)]
    path = tmp_path / "references.json"
    path.write_text(json.dumps(data))
    return path


def test_the_phrasing_vectors_are_cached_next_to_the_bank_and_rebuilt_when_it_changes(encoder, tmp_path, monkeypatch):
    path = _bank_file(tmp_path, 5)
    first = ReferenceBank(encoder, path)
    cached = sorted(f.name for f in (tmp_path / ".cache").glob("references-*"))
    assert len(cached) == 2 and cached[0].endswith(".json") and cached[1].endswith(".npy")
    calls = []
    real = encoder.mean_pool_static
    monkeypatch.setattr(encoder, "mean_pool_static", lambda text, **kw: calls.append(text) or real(text, **kw))
    again = ReferenceBank(encoder, path)  # the same file: nothing is encoded again
    assert calls == [] and np.array_equal(again.unit, first.unit)
    exact = np.stack([real(t)[0] for t in again.texts])
    assert np.allclose(again.unit.astype(np.float32), exact / np.linalg.norm(exact, axis=1, keepdims=True), atol=1e-3)
    assert all(np.array_equal(again.vec(i), exact[i]) for i in range(len(again.texts)))  # shown rows: exact float32
    calls.clear()
    data = json.loads(path.read_text())
    data["topics"][0]["questions"][0] = "Where is my refund, please?"
    path.write_text(json.dumps(data))
    changed = ReferenceBank(encoder, path)  # a changed file is encoded again and its old cache removed
    assert len(calls) == len(changed.items)
    assert sorted(f.name for f in (tmp_path / ".cache").glob("references-*")) != cached
    assert len(list((tmp_path / ".cache").glob("references-*"))) == 2


@pytest.mark.parametrize("text, refund", [
    ("Where is my refund?", True),
    ("I'm frustrated, where is my refund?", True),
    ("I love ice cream", False),
])
def test_retrieval_finds_the_refund_entry_and_rejects_small_talk(encoder, bank, text, refund):
    sim = build_trace(text, enc=encoder, bank=bank, include_attention=False)["similarity"]
    if refund:
        assert sim["matched"] is True and sim["best"].startswith("refund-"), (sim["best"], sim["references"][0]["cos"])
    else:
        assert sim["matched"] is False, (sim["best"], sim["references"][0]["cos"])


def test_projection_has_one_point_per_reference(trace):
    sim = trace["similarity"]
    proj = sim["projection"]
    # refs are in bank order while references are sorted by cos: compare as sets, not positionally
    assert len(proj["refs"]) == len(sim["references"])
    assert {r["id"] for r in proj["refs"]} == {r["id"] for r in sim["references"]}
    assert all(len(r["xy"]) == 2 for r in proj["refs"])
    assert len(proj["query"]) == 2
    assert all(isinstance(x, float) for x in proj["query"])


def test_first_and_full_arrays_have_the_documented_lengths(trace):
    dims = trace["embedding"]["dims_shown"]
    assert dims == DIMS_SHOWN
    firsts = list(_values_under(trace, "first"))
    fulls = list(_values_under(trace, "full"))
    assert len(firsts) > 0 and len(fulls) >= 4
    assert {len(f) for f in firsts} == {dims}
    assert {len(f) for f in fulls} == {HIDDEN}


def test_embedding_sum_is_word_plus_position_plus_type(trace):
    emb = trace["embedding"]
    type_first = np.array(emb["type"]["first"])
    for i, s in enumerate(emb["sum"]):
        expected = np.array(emb["word"][i]["first"]) + np.array(emb["position"][i]["first"]) + type_first
        np.testing.assert_allclose(s["first"], expected, rtol=0, atol=1e-3, err_msg=f"token {i}")


def test_token_count_is_consistent_everywhere(trace):
    T = len(trace["tokens"])
    emb = trace["embedding"]
    assert T == len(emb["word"]) == len(trace["layers"][0]["out"])
    assert T == len(emb["position"]) == len(emb["sum"]) == len(emb["out"])
    for layer in trace["layers"]:
        assert len(layer["out"]) == T and len(layer["cos_to_input"]) == T
    assert [t["index"] for t in trace["tokens"]] == list(range(T))


def test_cos_to_input_lies_in_unit_interval(trace):
    values = [c for layer in trace["layers"] for c in layer["cos_to_input"]]
    assert values and all(-1.0 <= c <= 1.0 for c in values)


def test_trace_is_strict_json(trace):
    # the server's JSON response refuses NaN/inf, so the trace must not contain any
    json.dumps(trace, allow_nan=False)


def test_include_attention_false_drops_every_attention_tensor(encoder, bank):
    tr = build_trace(SENTENCES[0], enc=encoder, bank=bank, include_attention=False)
    assert len(tr["layers"]) == 12
    assert all(layer["attention"] is None for layer in tr["layers"])
    assert all(len(layer["out"]) == len(tr["tokens"]) for layer in tr["layers"])


@pytest.mark.parametrize("text", SENTENCES + [LONG_SENTENCE])
def test_model_attention_rows_sum_to_one_before_rounding(encoder, text):
    att = encoder.forward(text).attentions  # (12 layers, 12 heads, T, T)
    np.testing.assert_allclose(att.sum(-1), 1.0, rtol=0, atol=1e-5)


def test_rounded_attention_rows_stay_within_the_rounding_bound(encoder, bank):
    # Each of T entries is rounded to 3 d.p. (error <= 5e-4), so a rounded row can drift by up to
    # T * 5e-4. For this 16-token sentence that exceeds 2e-3 (rows off by 0.004 are present).
    tr = build_trace(LONG_SENTENCE, enc=encoder, bank=bank)
    T = len(tr["tokens"])
    assert T == 16
    dev = np.abs(_attention(tr).sum(-1) - 1.0)
    assert dev.max() <= T * 5e-4 + FLOAT_SLACK
