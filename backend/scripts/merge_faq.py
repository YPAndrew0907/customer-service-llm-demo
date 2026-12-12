"""Merge FAQ batch files into the bank (data/references.json), validate them, and check the match line.

Usage: merge_faq.py [BATCH ...] [--variants VARIANTS ...] [--bank PATH] [--write] [--set-line]
  BATCH       a JSON file {"category", "topics": [{id, title, answer, questions}]}, or a folder of them (name order)
  --variants  JSON files {topic_id: [phrasing, ...]} (or folders of them): more phrasings for topics of the bank
  --bank      the bank to merge into (default: data/references.json)
  --write     write the merged bank; without it, a dry run (the check runs on a temporary copy)
  --set-line  also write the line the check chooses
Every batch topic is kept, with three repairs, each listed: an id already in the bank (or not lowercase letters, digits
and dashes) is renamed (slugged, then -2, -3, ...); a question that already is a question of the bank or of an earlier
topic (case and spacing aside) is dropped, and a topic left with no question is dropped; an answer over 35 words is
kept and listed. Kept topics keep their batch's category. A topic without an answer or questions cannot be used and
is listed as skipped. Variant phrasings are appended to their topic (batch topics first); a phrasing is skipped, and
counted, when its topic id is unknown, when it duplicates a question already in the bank, or when it has more than
MAX_VARIANT_WORDS words. The slide pair must keep refund-1 as its closest entry by at least PAIR_MARGIN: a question or
variant whose cosine to either slide message comes within PAIR_MARGIN of refund-1's is dropped and listed.

The check (backend/scripts/match_sets.py): every labelled message's closest entry, at the bank's line and at the line
the brief's rule chooses (the lowest 0.01 line no should-not message reaches). "right" means one of the topic ids
the message lists; a match to a topic the labels do not know (a batch topic) is listed as "other" for review."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from llmdemo.encoder import get_encoder  # noqa: E402
from llmdemo.trace import REFERENCES_PATH, ReferenceBank  # noqa: E402
import match_sets as M  # noqa: E402

ID_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
MAX_ANSWER_WORDS = 35
PAIR_MARGIN = 0.05  # Both slide messages match refund-1 by at least this much.
MAX_VARIANT_WORDS = 25


def norm(q: str) -> str:
    return " ".join(q.lower().split())


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "topic"


def pair_guard(enc, bank: dict):
    """A test for a new question: does it come within PAIR_MARGIN of refund-1 for either slide message?"""
    import numpy as np
    unit = lambda v: v / (np.linalg.norm(v) or 1.0)
    refund1 = next(t for t in bank["topics"] if t["id"] == "refund")["questions"][0]
    pair = [unit(enc.mean_pool_static(m)[0]) for m in M.PAIR]
    floor = [float(p @ unit(enc.mean_pool_static(refund1)[0])) - PAIR_MARGIN for p in pair]

    def too_close(q: str) -> str | None:
        v = unit(enc.mean_pool_static(q)[0])
        for msg, p, f in zip(M.PAIR, pair, floor):
            if float(p @ v) >= f:
                return f"{float(p @ v):.4f} to {msg!r}, refund-1 is {f + PAIR_MARGIN:.4f}"
        return None
    return too_close


def merge(bank: dict, batch_files: list[Path], too_close=None) -> tuple[dict, list[str], int]:
    """The bank with every usable batch topic appended (repaired as the module says), the notes, and the count added.
    `too_close(question)`, when given, names why a question would crowd the slide pair (it is then dropped)."""
    topics = list(bank["topics"])
    ids = {t["id"] for t in topics}
    seen = {norm(q) for t in topics for q in t["questions"]}
    notes, added = [], 0
    for f in batch_files:
        batch = json.loads(f.read_text())
        for t in batch.get("topics", []):
            where = f"{f.name}:{t.get('id')!r}"
            answer, questions = t.get("answer"), t.get("questions")
            if not (isinstance(answer, str) and answer.strip() and isinstance(questions, list)):
                notes.append(f"skipped {where}: no answer or no questions")
                continue
            tid = t["id"] if isinstance(t.get("id"), str) and ID_RE.match(t["id"]) else slug(str(t.get("id") or t.get("title") or ""))
            base, n = tid, 1
            while tid in ids:
                n += 1
                tid = f"{base}-{n}"
            if tid != t.get("id"):
                notes.append(f"renamed {where} to {tid!r}")
            kept_q = []
            for q in questions:
                if not (isinstance(q, str) and q.strip()):
                    continue
                if norm(q) in seen:
                    notes.append(f"dropped from {where}: {q!r} (already a question in the bank)")
                    continue
                why = too_close(q) if too_close else None
                if why:
                    notes.append(f"dropped from {where}: {q!r} (crowds the slide pair: {why})")
                    continue
                seen.add(norm(q))
                kept_q.append(q.strip())
            if not kept_q:
                notes.append(f"dropped {where}: none of its questions is new")
                continue
            if len(answer.split()) > MAX_ANSWER_WORDS:
                notes.append(f"kept {where}: its answer has {len(answer.split())} words (over {MAX_ANSWER_WORDS})")
            topics.append({"id": tid, "title": str(t.get("title", tid)), "answer": answer.strip(), "questions": kept_q,
                           "category": str(batch.get("category", ""))})
            ids.add(tid)
            added += 1
    return {**bank, "topics": topics}, notes, added


def add_variants(bank: dict, variant_files: list[Path], too_close=None) -> tuple[dict, dict, list[str]]:
    """The bank with each file's {topic_id: [phrasing, ...]} appended to the topics (in file and list order), the counts
    of what was added or skipped, and a note for every phrasing dropped for crowding the slide pair."""
    topics = [{**t, "questions": list(t["questions"])} for t in bank["topics"]]
    by_id = {t["id"]: t for t in topics}
    seen = {norm(q) for t in topics for q in t["questions"]}
    counts = {"added": 0, "unknown topic": 0, "duplicate": 0, f"over {MAX_VARIANT_WORDS} words": 0, "not text": 0,
              "crowds the slide pair": 0}
    notes = []
    for f in variant_files:
        for tid, phrasings in json.loads(f.read_text()).items():
            phrasings = phrasings if isinstance(phrasings, list) else [phrasings]
            topic = by_id.get(tid)
            if topic is None:
                counts["unknown topic"] += len(phrasings)
                continue
            for q in phrasings:
                if not (isinstance(q, str) and q.strip()):
                    counts["not text"] += 1
                elif len(q.split()) > MAX_VARIANT_WORDS:
                    counts[f"over {MAX_VARIANT_WORDS} words"] += 1
                elif norm(q) in seen:
                    counts["duplicate"] += 1
                elif too_close and (why := too_close(q)):
                    counts["crowds the slide pair"] += 1
                    notes.append(f"dropped variant of {tid!r} from {f.name}: {q!r} ({why})")
                else:
                    topic["questions"].append(q.strip())
                    seen.add(norm(q))
                    counts["added"] += 1
    return {**bank, "topics": topics}, counts, notes


def check(path: Path, line: float | None = None) -> float:
    """Print the match-line check for the bank at `path`; returns the line the rule chooses."""
    enc = get_encoder()
    bank = ReferenceBank(enc, path)
    known = {"refund", "return", "cancel", "address", "shipping", "track", "damaged", "wrong-item", "missing", "discount",
             "login", "payment", "invoice", "warranty", "exchange", "human", "gift-card", "payment-methods", "international",
             "contact-hours", "price-match", "stock", "change-order", "delivered-missing", "duplicate-charge",
             "delete-account", "store-pickup", "catalog"}
    titles = {}
    for t in json.loads(path.read_text())["topics"]:
        titles[t["id"]] = t.get("title", t["id"])

    texts = list(dict.fromkeys([t for v in M.SHOULD_MATCH.values() for t, _ in v] + [t for v in M.SHOULD_NOT.values() for t in v]
                               + [t for t, _ in M.HELDOUT_MATCH] + M.HELDOUT_NO + M.CALIBRATION))
    best = dict(zip(texts, bank.best_many([enc.mean_pool_static(t)[0] for t in texts])))

    def top(text: str) -> dict:
        return best[text]

    match = {k: [(t, want, top(t)) for t, want in v] for k, v in M.SHOULD_MATCH.items()}
    no = [(t, top(t)) for v in M.SHOULD_NOT.values() for t in v]
    worst = max(no, key=lambda x: x[1]["cos"])
    chosen = round(math.floor(worst[1]["cos"] * 100 + 1e-9) / 100 + 0.01, 2)
    print(f"bank {path}: {len(titles)} topics, {len(bank.items)} entries, line {bank.threshold}")
    print(f"closest should-not message: {worst[0]!r} -> {worst[1]['id']} {worst[1]['cos']:.4f}; the rule's line: {chosen:.2f}")
    for thr in dict.fromkeys([bank.threshold if line is None else line, chosen]):
        right = wrong = other = n = 0
        print(f"\n== at line {thr:.2f}")
        for k, rows in match.items():
            r_k = sum(1 for _, w, r in rows if r["cos"] >= thr and r["group"] in w)
            w_k = [(t, r) for t, w, r in rows if r["cos"] >= thr and r["group"] not in w and r["group"] in known]
            o_k = [(t, r) for t, w, r in rows if r["cos"] >= thr and r["group"] not in w and r["group"] not in known]
            right, wrong, other, n = right + r_k, wrong + len(w_k), other + len(o_k), n + len(rows)
            print(f"  {k}: right {r_k}/{len(rows)}, wrong topic {len(w_k)}, a batch topic {len(o_k)}"
                  + "".join(f"\n      wrong: {t!r} -> {r['id']} {r['cos']:.4f}" for t, r in w_k)
                  + "".join(f"\n      batch: {t!r} -> {r['id']} ({titles.get(r['group'])}) {r['cos']:.4f}" for t, r in o_k))
        false = [(t, r) for t, r in no if r["cos"] >= thr]
        denom = right + wrong + other + len(false)
        print(f"  should-not: {len(false)}/{len(no)} over the line" + "".join(f"\n      false: {t!r} -> {r['id']} {r['cos']:.4f}" for t, r in false))
        print(f"  precision {right / denom if denom else float('nan'):.3f} (batch-topic matches counted as wrong), "
              f"{(right + other) / denom if denom else float('nan'):.3f} (counted as right); recall {right / n:.3f} "
              f"({right} right of {n})")
        missed = sorted(((t, r) for rows in match.values() for t, w, r in rows if r["cos"] < thr), key=lambda x: -x[1]["cos"])[:5]
        near_no = sorted(((t, r) for t, r in no if r["cos"] < thr), key=lambda x: -x[1]["cos"])[:5]
        print("  nearest misses, should match: " + "; ".join(f"{t!r} {r['cos']:.4f} ({r['id']})" for t, r in missed))
        print("  nearest misses, should not:   " + "; ".join(f"{t!r} {r['cos']:.4f} ({r['id']})" for t, r in near_no))
        hm = [(t, w, top(t)) for t, w in M.HELDOUT_MATCH]
        print(f"  held out: right {sum(1 for _, w, r in hm if r['cos'] >= thr and r['group'] in w)}/{len(hm)}, "
              f"other topic {sum(1 for _, w, r in hm if r['cos'] >= thr and r['group'] not in w)}, "
              f"should-not over the line {sum(1 for t in M.HELDOUT_NO if top(t)['cos'] >= thr)}/{len(M.HELDOUT_NO)}, "
              f"calibration over the line {sum(1 for t in M.CALIBRATION if top(t)['cos'] >= thr)}/{len(M.CALIBRATION)}")
    for text in M.PAIR:
        sim = bank.similarity(enc.mean_pool_static(text)[0])["references"]
        br = next(r for r in sim if r["group"] == "refund")
        nr = next(r for r in sim if r["group"] != "refund")
        print(f"pair {text!r}: best {sim[0]['id']} {sim[0]['cos']:.4f}; refund {br['id']} {br['cos']:.4f}, best other "
              f"{nr['id']} {nr['cos']:.4f}, margin {br['cos'] - nr['cos']:.4f}")
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batches", nargs="*", type=Path)
    ap.add_argument("--variants", nargs="+", type=Path, default=[])
    ap.add_argument("--bank", type=Path, default=REFERENCES_PATH)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--set-line", action="store_true")
    a = ap.parse_args()
    files = [f for b in a.batches for f in (sorted(b.glob("*.json")) if b.is_dir() else [b])]
    variant_files = [f for b in a.variants for f in (sorted(b.glob("*.json")) if b.is_dir() else [b])]
    bank = json.loads(a.bank.read_text())
    guard = pair_guard(get_encoder(), bank)
    merged, notes, added = merge(bank, files, guard)
    print(f"{len(files)} batch files: {added} topics added, {len(bank['topics'])} -> {len(merged['topics'])} topics, "
          f"{sum(len(t['questions']) for t in merged['topics'])} phrasings")
    kinds = {}
    for n in notes:
        kinds.setdefault(n.split(" ", 1)[0], []).append(n)
    for kind, ns in kinds.items():
        print(f"  {kind}: {len(ns)}" + "".join(f"\n    {n}" for n in ns[:12]) + (f"\n    ... and {len(ns) - 12} more" if len(ns) > 12 else ""))
    if variant_files:
        before = sum(len(t["questions"]) for t in merged["topics"])
        merged, counts, vnotes = add_variants(merged, variant_files, guard)
        print(f"{len(variant_files)} variant files: {before} -> {sum(len(t['questions']) for t in merged['topics'])} phrasings; "
              + ", ".join(f"{k} {v}" for k, v in counts.items()))
        for n in vnotes[:12]:
            print(f"    {n}")
        if len(vnotes) > 12:
            print(f"    ... and {len(vnotes) - 12} more")
    out = a.bank if a.write else Path(tempfile.mkdtemp()) / a.bank.name
    out.write_text(json.dumps(merged, indent=2, ensure_ascii=False))
    chosen = check(out)
    if a.set_line:
        merged["match_threshold"] = chosen
        out.write_text(json.dumps(merged, indent=2, ensure_ascii=False))
        print(f"\nwrote match_threshold {chosen} to {out}")
    print(f"\n{'wrote' if a.write else 'dry run, not written:'} {a.bank}")


if __name__ == "__main__":
    main()
