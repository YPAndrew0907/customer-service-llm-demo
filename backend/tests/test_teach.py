"""POST /api/teach (LLMDEMO_TEACH=1): a visitor's question and answer join the FAQ bank in memory.

Every test here uses the session's real bank, which the other test files share, so an autouse fixture calls
forget_learned() after each test. Apps are built through server.create_app(): the module-level app was built at import
with the flag off. No test calls the provider.
"""
from __future__ import annotations

import json
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from llmdemo import hosted_reply, server
from llmdemo.trace import build_trace

QUESTION = "Can I pay for my order with seashells?"
ANSWER = "We take card payments only, so seashells cannot pay for an order."
PAIR = {"question": QUESTION, "answer": ANSWER}


@pytest.fixture(autouse=True)
def forget(bank, monkeypatch):
    monkeypatch.delenv("LLMDEMO_TEACH", raising=False)
    monkeypatch.delenv("LLMDEMO_TEACH_MAX", raising=False)
    assert bank.n_learned == 0
    yield
    bank.forget_learned()
    assert hosted_reply.waiting.count == 0


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("LLMDEMO_TEACH", "1")  # create_app() and /api/health both read it
    return TestClient(server.create_app())


def _middleware(app) -> server._RequestLimits:
    TestClient(app).get("/api/fixtures")  # builds the middleware stack
    node = app.middleware_stack
    while not isinstance(node, server._RequestLimits):
        node = node.app
    return node


def words(n: int) -> str:
    return " ".join(["word"] * n)


# ---------------------------------------------------------------- on and off
def test_the_flag_is_off_by_default(monkeypatch):
    assert server.teach_enabled() is False
    for value in ("0", "", "true", "yes"):
        monkeypatch.setenv("LLMDEMO_TEACH", value)
        assert server.teach_enabled() is False
    monkeypatch.setenv("LLMDEMO_TEACH", "1")
    assert server.teach_enabled() is True


@pytest.mark.parametrize("unset", [True, False])
def test_off_the_path_answers_404_for_post_and_get(monkeypatch, bank, unset):
    if not unset:
        monkeypatch.setenv("LLMDEMO_TEACH", "0")
    monkeypatch.setattr(server, "_learn", lambda *a: pytest.fail("the bank must not change with the flag off"))
    app = server.create_app()
    client = TestClient(app)
    for response in (client.post("/api/teach", json=PAIR), client.post("/api/teach", json={}),
                     client.post("/api/teach", content=b"not json"), client.get("/api/teach")):
        assert response.status_code == 404
        assert response.json() == {"detail": "this server does not take new FAQ entries"}
    assert "/api/teach" not in _middleware(app).encoder_paths  # off, the path takes no encoder slot
    assert bank.n_learned == 0
    assert client.get("/api/health").json()["teach"] == {"enabled": False, "learned": 0, "max": 100}


def test_on_the_middleware_hands_the_path_the_encoder_slot(monkeypatch):
    monkeypatch.setenv("LLMDEMO_TEACH", "1")
    app = server.create_app()
    assert app.state.teach is True and "/api/teach" in _middleware(app).encoder_paths


# ---------------------------------------------------------------- validation
QUESTION_SENTENCE = {"detail": "the question needs 2 to 25 words"}
ANSWER_SENTENCE = {"detail": "the answer needs 2 to 60 words"}


@pytest.mark.parametrize("question, answer, expected", [
    ("Refund?", ANSWER, QUESTION_SENTENCE),
    ("   ", ANSWER, QUESTION_SENTENCE),
    (words(26), ANSWER, QUESTION_SENTENCE),
    ("a" * 100 + " " + "b" * 100, ANSWER, QUESTION_SENTENCE),  # 201 characters in 2 words
    (QUESTION, "Yes.", ANSWER_SENTENCE),
    (QUESTION, words(61), ANSWER_SENTENCE),
    (QUESTION, "a" * 200 + " " + "b" * 200, ANSWER_SENTENCE),  # 401 characters
    ("Refund?", "Yes.", QUESTION_SENTENCE),  # the question is checked first
])
def test_an_invalid_pair_is_refused_with_one_sentence_before_any_wait(client, monkeypatch, bank, question, answer,
                                                                      expected):
    monkeypatch.setattr(server, "_learn", lambda *a: pytest.fail("an invalid pair must not reach the bank"))
    response = client.post("/api/teach", json={"question": question, "answer": answer})
    assert response.status_code == 422
    assert response.json()["detail"] == expected["detail"]
    assert bank.n_learned == 0


def test_both_texts_are_trimmed_and_collapsed_and_the_bounds_are_inclusive(client, monkeypatch):
    seen = []
    monkeypatch.setattr(server, "_learn", lambda q, a: seen.append((q, a)) or {"ok": True})
    assert client.post("/api/teach", json={"question": "  Can I\n pay   with\tseashells? ",
                                           "answer": " Card   only,\n please. "}).status_code == 200
    longest_q, longest_a = " ".join(["w" * 7] * 25), " ".join(["w" * 5] * 59) + " " + "w" * 46
    assert (len(longest_q.split()), len(longest_a.split()), len(longest_a)) == (25, 60, 400)
    assert client.post("/api/teach", json={"question": longest_q, "answer": longest_a}).status_code == 200
    assert client.post("/api/teach", json={"question": "a" * 100 + " " + "b" * 99, "answer": "Two words."}).status_code == 200
    assert seen[0] == ("Can I pay with seashells?", "Card only, please.")


# ---------------------------------------------------------------- added, then found
def test_a_taught_entry_is_added_then_found_first_at_cosine_one(client, bank):
    n_file = bank.n_file
    response = client.post("/api/teach", json=PAIR)
    assert response.status_code == 200
    assert response.json() == {"id": "learned-1", "question": QUESTION, "answer": ANSWER, "replaced": False,
                               "n_learned": 1, "n_references": n_file + 1}
    assert bank.entry(n_file) == {"id": "learned-1-1", "group": "learned-1", "text": QUESTION, "answer": ANSWER}

    trace = client.post("/api/trace", json={"text": QUESTION, "include_attention": False}).json()
    sim = trace["similarity"]
    first = sim["references"][0]
    assert (first["id"], first["text"], first["answer"], first["cos"], first["learned"]) == (
        "learned-1-1", QUESTION, ANSWER, 1.0, True)
    assert sim["best"] == "learned-1-1" and sim["n_references"] == n_file + 1
    assert all("learned" not in row for row in sim["references"][1:])
    assert any(ref["id"] == "learned-1-1" for ref in sim["projection_ab"]["refs"])

    top = trace["emotion"]["top"][0]
    prompt = hosted_reply.build_prompt(QUESTION, sim["references"], sim["n_references"], top["label"], top["p"])
    assert prompt["candidates"][0] == {"n": 1, "id": "learned-1-1", "group": "learned-1", "text": QUESTION,
                                       "answer": ANSWER, "cos": 1.0, "learned": True}
    assert all("learned" not in c for c in prompt["candidates"][1:])
    assert f"[1] (cosine 1.000) Q: {QUESTION}\n    A: {ANSWER}\n" in prompt["user"]
    assert prompt["n_references"] == n_file + 1

    found = hosted_reply.retrieve(QUESTION)  # the reply's own retrieval sees the same row first
    assert found["ranked"] == sim["references"] and found["n_references"] == n_file + 1


def test_a_taught_entry_wins_a_tie_with_the_same_bank_phrasing(client, bank):
    text = "Where is my refund?"
    in_file = bank.texts.index(text)
    assert in_file < bank.n_file
    assert client.post("/api/teach", json={"question": text, "answer": "Taught answer about refunds."}).status_code == 200
    rows = client.post("/api/trace", json={"text": text, "include_attention": False}).json()["similarity"]["references"]
    assert [(r["id"], r["cos"], r.get("learned")) for r in rows[:2]] == [
        ("learned-1-1", 1.0, True), (bank.entry(in_file)["id"], 1.0, None)]


def test_the_same_question_again_replaces_the_answer_without_a_new_row(client, bank):
    n_file = bank.n_file
    first = client.post("/api/teach", json=PAIR).json()
    again = client.post("/api/teach", json={"question": "  can I PAY for my   order with SEASHELLS? ",
                                            "answer": "Seashells are welcome at the counter."})
    assert again.status_code == 200
    assert again.json() == {"id": first["id"], "question": QUESTION, "answer": "Seashells are welcome at the counter.",
                            "replaced": True, "n_learned": 1, "n_references": n_file + 1}
    assert len(bank.texts) == n_file + 1 and len(bank.learned_unit) == 1
    rows = client.post("/api/trace", json={"text": QUESTION, "include_attention": False}).json()["similarity"]["references"]
    assert rows[0]["answer"] == "Seashells are welcome at the counter." and rows[0]["learned"] is True


def test_counts_in_health_and_n_references(client, bank):
    n_file = bank.n_file
    assert client.get("/api/health").json()["teach"] == {"enabled": True, "learned": 0, "max": 100}
    for n, question in enumerate([QUESTION, "Do you ship parcels to the moon?", "Can my dog order for me?"], start=1):
        body = client.post("/api/teach", json={"question": question, "answer": "Not at this shop."}).json()
        assert (body["id"], body["n_learned"], body["n_references"]) == (f"learned-{n}", n, n_file + n)
    health = client.get("/api/health").json()
    assert health["teach"] == {"enabled": True, "learned": 3, "max": 100}
    assert health["references"] == n_file + 3
    assert client.get("/api/references", params={"offset": n_file}).json()["references"] == [
        {"id": f"learned-{n}-1", "group": f"learned-{n}", "text": q, "answer": "Not at this shop."}
        for n, q in enumerate([QUESTION, "Do you ship parcels to the moon?", "Can my dog order for me?"], start=1)]


def test_a_teach_call_does_not_count_against_the_hosted_daily_limit(client, monkeypatch):
    calls = []
    monkeypatch.setattr(hosted_reply, "_reserve_call", lambda: calls.append(1))
    before = len(hosted_reply._call_times)
    assert client.post("/api/teach", json=PAIR).status_code == 200
    assert calls == [] and len(hosted_reply._call_times) == before


# ---------------------------------------------------------------- the cap
def test_the_cap_refuses_a_new_entry_with_409_but_still_takes_a_repeat(client, monkeypatch, bank):
    monkeypatch.setenv("LLMDEMO_TEACH_MAX", "2")
    assert client.post("/api/teach", json=PAIR).status_code == 200
    assert client.post("/api/teach", json={"question": "Do you ship to the moon?", "answer": "Not yet."}).status_code == 200
    full = client.post("/api/teach", json={"question": "Can my dog order for me?", "answer": "Not at this shop."})
    assert full.status_code == 409
    assert full.json() == {"detail": "the FAQ cannot take more new entries until the server restarts"}
    assert bank.n_learned == 2
    repeat = client.post("/api/teach", json={"question": QUESTION.upper(), "answer": "A new answer."})
    assert repeat.status_code == 200 and repeat.json()["replaced"] is True and bank.n_learned == 2
    assert client.get("/api/health").json()["teach"] == {"enabled": True, "learned": 2, "max": 2}


@pytest.mark.parametrize("bad", ["0", "101", "ten", "-1", "2.5"])
def test_a_malformed_cap_stops_the_start(monkeypatch, bad):
    monkeypatch.setenv("LLMDEMO_TEACH_MAX", bad)
    with pytest.raises(ValueError, match="LLMDEMO_TEACH_MAX must be a whole number from 1 to 100"):
        server.teach_max()
    monkeypatch.setattr(server, "get_encoder", lambda: pytest.fail("the start must stop before loading the encoder"))
    with pytest.raises(ValueError, match="LLMDEMO_TEACH_MAX"):
        server._warm(local_generator=False)


# ---------------------------------------------------------------- waiting and locking
def test_teach_waits_for_the_encoder_slot_and_gives_up_as_a_trace_does(client, monkeypatch, bank):
    slot = _middleware(client.app).encoder_slot
    monkeypatch.setattr(server, "TRACE_WAIT_S", 0.3)
    assert slot.acquire(blocking=False)
    try:
        busy = client.post("/api/teach", json=PAIR)
    finally:
        slot.release()
    assert busy.status_code == 503 and busy.json() == {"detail": server.TRACE_BUSY}
    assert busy.headers["retry-after"] == "2" and busy.headers["connection"] == "close"
    assert bank.n_learned == 0

    assert slot.acquire(blocking=False)
    threading.Timer(0.15, slot.release).start()
    assert client.post("/api/teach", json=PAIR).status_code == 200
    assert slot.acquire(blocking=False)  # released after the mutation
    slot.release()


def test_the_mutation_waits_for_the_encoder_lock(encoder, bank):
    """A trace or a reply retrieval holds the encoder lock while it ranks; learn() takes the same lock."""
    holding, release, done = threading.Event(), threading.Event(), []

    def hold():
        with encoder.lock:
            holding.set()
            release.wait(10)

    holder = threading.Thread(target=hold)
    holder.start()
    assert holding.wait(10)
    worker = threading.Thread(target=lambda: done.append(bank.learn(QUESTION, ANSWER)))
    worker.start()
    time.sleep(0.2)
    assert done == [] and bank.n_learned == 0
    release.set()
    worker.join(10)
    holder.join(10)
    assert done and done[0]["n_learned"] == 1


# ---------------------------------------------------------------- the bank itself
def test_forget_learned_restores_a_byte_identical_trace(encoder, bank):
    text = "Where is my refund?"

    def snapshot() -> bytes:
        trace = build_trace(text, enc=encoder, bank=bank)
        trace.pop("timing")  # wall-clock milliseconds of this call; every other byte must match
        return json.dumps(trace, ensure_ascii=False).encode()

    sizes = (len(bank.texts), len(bank.topic_ids), len(bank.answers), bank.topic_of.copy(), bank.k_of.copy())
    before = snapshot()
    bank.learn(text, "A taught answer about refunds.")
    bank.learn(QUESTION, ANSWER)
    assert snapshot() != before
    bank.forget_learned()
    assert snapshot() == before
    assert (len(bank.texts), len(bank.topic_ids), len(bank.answers)) == sizes[:3]
    assert np.array_equal(bank.topic_of, sizes[3]) and np.array_equal(bank.k_of, sizes[4])
    assert bank.learned_unit.shape == (0, encoder.hidden) and bank.n_learned == 0
    assert bank.learn(QUESTION, ANSWER)["id"] == "learned-1"  # numbering starts again


def test_a_taught_row_survives_the_chunked_scores(bank, monkeypatch):
    """scores() takes the memory-mapped rows in chunks exactly as before (the lite runtime's 512 rows, releasing
    cache pages every 16 chunks there) and then the taught rows. 118,884 is not a multiple of 512, so the taught
    columns follow a partial chunk."""
    monkeypatch.setattr(type(bank), "CHUNK_ROWS", 512)  # on the class, so the undo leaves the instance untouched
    released = []
    original = type(bank)._release_cache_pages
    monkeypatch.setattr(type(bank), "_release_cache_pages", lambda self: released.append(1) or original(self))
    vec = bank.enc.mean_pool_static(QUESTION)[0]
    unit = vec / np.linalg.norm(vec)
    before = bank.scores(unit)
    calls_before = len(released)
    assert before.shape == (1, bank.n_file) and bank.n_file % 512 != 0

    bank.learn(QUESTION, ANSWER)
    bank.learn("Do you ship parcels to the moon?", "Not at this shop.")
    released.clear()
    after = bank.scores(unit)
    assert len(released) == calls_before  # the release loop covers the memory-mapped rows only
    assert after.shape == (1, bank.n_file + 2)
    assert np.array_equal(after[:, :bank.n_file], before)
    assert abs(after[0, bank.n_file] - 1.0) < 1e-3  # a float16 unit row moves a cosine by at most 2^-11
    other = bank.enc.mean_pool_static("Do you ship parcels to the moon?")[0]
    assert abs(after[0, -1] - float(unit @ (other / np.linalg.norm(other)))) < 1e-3
    assert bank.learned_unit.dtype == np.float16 and bank.learned_unit.shape == (2, bank.enc.hidden)
    assert bank.similarity(vec)["references"][0]["id"] == "learned-1-1"



@pytest.mark.parametrize("text, words", [
    ("Can I pay with seashells?", 5),
    ("退款多久到账？", 6),                    # six characters; the full-width question mark is not a word
    ("退货到仓后 5 到 7 个工作日退款。", 14),   # 12 characters and the two digits
    ("USB-C 充电器保修多久", 8),               # one Latin piece and seven characters
    ("好 ？", 1),                              # one character; a piece without a letter or digit is not a word
])
def test_one_cjk_character_counts_as_one_word(text, words):
    assert server.teach_words(text) == words


def test_a_question_written_without_spaces_is_taught_and_found(client, bank):
    pair = {"question": "退款多久到账？", "answer": "退货到仓后 5 到 7 个工作日退款。"}
    r = client.post("/api/teach", json=pair)
    assert r.status_code == 200, r.text
    assert r.json()["question"] == pair["question"]
    top = build_trace(pair["question"])["similarity"]["references"][0]
    assert top["group"] == r.json()["id"] and top["learned"] is True and round(top["cos"], 3) == 1.0
    assert client.post("/api/teach", json={"question": "好", "answer": pair["answer"]}).status_code == 422
