"""backend/scripts/merge_faq.py: batch topics are merged with their ids made unique and duplicate questions dropped."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import merge_faq  # noqa: E402

BANK = {"match_threshold": 0.7, "topics": [
    {"id": "refund", "title": "Refunds", "answer": "Refunds take 5 to 7 business days.", "questions": ["Where is my refund?", "Refunds", "Refund status"]},
]}


def test_ids_are_renamed_duplicate_questions_dropped_and_the_rest_kept(tmp_path):
    long_answer = " ".join(["word"] * 40)
    (tmp_path / "a.json").write_text(json.dumps({"category": "pay", "topics": [
        {"id": "refund", "title": "Refund timing", "answer": "Up to 7 days.", "questions": ["How long do refunds take?", "where is my  REFUND?", "Refund speed"]},
        {"id": "Gift Cards!", "title": "Gift cards", "answer": long_answer, "questions": ["Do you sell gift cards?", "Gift cards", "Gift card balance"]},
        {"id": "copy", "title": "Copy", "answer": "x", "questions": ["Refunds", "Refund status"]},
        {"id": "broken", "title": "No answer", "questions": ["Anything?"]},
    ]}))
    (tmp_path / "b.json").write_text(json.dumps({"category": "ship", "topics": [
        {"id": "refund", "title": "Again", "answer": "y", "questions": ["Another refund question?", "Do you sell gift cards?"]},
    ]}))
    merged, notes, added = merge_faq.merge(BANK, sorted(tmp_path.glob("*.json")))
    topics = {t["id"]: t for t in merged["topics"]}
    assert added == 3 and list(topics) == ["refund", "refund-2", "gift-cards", "refund-3"]
    assert topics["refund-2"]["questions"] == ["How long do refunds take?", "Refund speed"]  # the bank's question dropped
    assert topics["gift-cards"]["answer"] == long_answer and topics["gift-cards"]["category"] == "pay"  # kept and listed
    assert topics["refund-3"]["questions"] == ["Another refund question?"] and topics["refund-3"]["category"] == "ship"
    assert merged["topics"][0] == BANK["topics"][0] and merged["match_threshold"] == 0.7
    questions = [merge_faq.norm(q) for t in merged["topics"] for q in t["questions"]]
    assert len(questions) == len(set(questions))
    text = "\n".join(notes)
    assert "dropped a.json:'copy'" in text and "skipped a.json:'broken'" in text and "40 words" in text
    assert "renamed a.json:'refund' to 'refund-2'" in text and "renamed a.json:'Gift Cards!' to 'gift-cards'" in text


def test_variants_are_appended_and_unknown_duplicate_long_or_crowding_ones_skipped(tmp_path):
    (tmp_path / "v1.json").write_text(json.dumps({
        "refund": ["When does my refund arrive?", "WHERE is my  refund?", " ".join(["word"] * 26) + "?", "Crowding phrase", "Refund timing please"],
        "nope": ["Who knows?", "Anyone?"],
    }))
    (tmp_path / "v2.json").write_text(json.dumps({"refund": ["when does my refund arrive?", "Refund ETA"]}))
    too_close = lambda q: "close to the slide pair" if q == "Crowding phrase" else None
    merged, counts, notes = merge_faq.add_variants(BANK, sorted(tmp_path.glob("*.json")), too_close)
    assert merged["topics"][0]["questions"] == BANK["topics"][0]["questions"] + [
        "When does my refund arrive?", "Refund timing please", "Refund ETA"]
    assert counts == {"added": 3, "unknown topic": 2, "duplicate": 2, "over 25 words": 1, "not text": 0, "crowds the slide pair": 1}
    assert len(notes) == 1 and "Crowding phrase" in notes[0]
    assert BANK["topics"][0]["questions"] == ["Where is my refund?", "Refunds", "Refund status"]  # the input is not changed
