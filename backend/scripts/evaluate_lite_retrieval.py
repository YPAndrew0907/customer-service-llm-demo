"""Evaluate a small encoder's static FAQ vectors without loading a transformer.

The match sets in match_sets.py are legacy regression data, not a new benchmark.
The legacy threshold rule uses only labelled should-not prompts; its result is
reported separately from the deployment threshold selected after reviewing the
tradeoff and stale labels. The full bank is unchanged; outputs and the isolated
evaluation cache live in --output. See docs/LITE_RETRIEVAL.md for that decision.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from llmdemo.lite_tokenizer import TokenizerAdapter
from llmdemo.lite_weights import WeightStore
import match_sets as M

# Fixed before the first run. These were not used in corpus construction and do
# not participate in choosing the threshold. They probe ordinary shop questions
# and clearly unrelated topics, not adversarially optimized cases.
INDEPENDENT_MATCH = [
    ("Could you help me track a package I ordered?", ("track",)),
    ("I'd like an update on the money from my return.", ("refund",)),
    ("The glass arrived in pieces. How can you help?", ("damaged",)),
    ("I purchased the wrong size and need to exchange it.", ("exchange",)),
    ("Please help me cancel the purchase I just made.", ("cancel",)),
    ("I typed the wrong delivery address at checkout.", ("address",)),
    ("How do I request a copy of my invoice?", ("invoice",)),
    ("I forgot the password for my account.", ("login",)),
    ("My discount code was rejected at checkout.", ("discount",)),
    ("Could a customer service representative assist me?", ("human",)),
    ("I received a different item from the one I bought.", ("wrong-item",)),
    ("The card payment will not go through.", ("payment",)),
    ("Can I order a gift card for a friend?", ("gift-card",)),
    ("Would you deliver an order to Germany?", ("international",)),
    ("There are two identical charges for this purchase.", ("duplicate-charge",)),
    ("Please tell me how to permanently close my account.", ("delete-account",)),
]
INDEPENDENT_NO = [
    "My sister is visiting this weekend and I'm excited.",
    "What is the derivative of sine x?",
    "Who wrote Pride and Prejudice?",
    "I had a wonderful walk in the park today.",
    "My puppy learned to sit on command.",
    "Please explain why the moon has phases.",
    "I feel anxious about speaking in public.",
    "Can you suggest a recipe for lentil soup?",
    "The train was late and I missed the lecture.",
    "I need help understanding recursion in Python.",
    "My friend and I argued last night.",
    "Which planets have rings?",
    "I'm thrilled that our basketball team won.",
    "Do you know a good way to practice the piano?",
    "Please translate good evening into Italian.",
    "We saw a rainbow after the storm.",
    "I haven't slept well because of my exams.",
    "How many sides does a hexagon have?",
    "I am grateful for the people who support me.",
    "Tell me a bedtime story about a dragon.",
]


class StaticEncoder:
    """Exactly the production mean_static calculation, using only E and BPE."""

    def __init__(self, model_dir: Path):
        self.store = WeightStore(model_dir)
        self.tok = TokenizerAdapter(model_dir)
        self.E = self.store["roberta.embeddings.word_embeddings.weight"]
        self.special = set(self.tok.all_special_ids)

    def vector(self, text: str) -> np.ndarray:
        all_ids = self.tok.encode(text, truncation=True, max_length=64)
        ids = [i for i in all_ids if i not in self.special] or all_ids
        return self.E[ids].mean(axis=0)


def cases() -> list[dict]:
    out = []
    for group, rows in M.SHOULD_MATCH.items():
        out += [{"split": "training_match", "group": group, "text": t, "want": list(w)} for t, w in rows]
    for group, rows in M.SHOULD_NOT.items():
        out += [{"split": "training_no", "group": group, "text": t, "want": []} for t in rows]
    out += [{"split": "heldout_match", "text": t, "want": list(w)} for t, w in M.HELDOUT_MATCH]
    out += [{"split": "heldout_no", "text": t, "want": []} for t in M.HELDOUT_NO]
    out += [{"split": "calibration_no", "text": t, "want": []} for t in M.CALIBRATION]
    out += [{"split": "independent_match", "text": t, "want": list(w)} for t, w in INDEPENDENT_MATCH]
    out += [{"split": "independent_no", "text": t, "want": []} for t in INDEPENDENT_NO]
    out += [{"split": "slide_pair", "text": t, "want": ["refund"]} for t in M.PAIR]
    return out


def summarize(rows: list[dict], threshold: float) -> dict:
    result = {}
    for split in dict.fromkeys(r["split"] for r in rows):
        part = [r for r in rows if r["split"] == split]
        accepted = [r for r in part if r["best"]["cos"] >= threshold]
        result[split] = {
            "total": len(part), "accepted": len(accepted),
            "correct_topic": sum(r["best"]["topic"] in r["want"] for r in accepted),
            "other_topic": sum(bool(r["want"]) and r["best"]["topic"] not in r["want"] for r in accepted),
            "false_accept": sum(not r["want"] for r in accepted),
            "rejected": len(part) - len(accepted),
        }
    return result


def evaluate(args):
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    bank_bytes = args.bank.read_bytes()
    bank = json.loads(bank_bytes)
    topics = bank["topics"]
    texts, topic_of, k_of = [], [], []
    for t, topic in enumerate(topics):
        for k, question in enumerate(topic["questions"], 1):
            texts.append(question)
            topic_of.append(t)
            k_of.append(k)
    enc = StaticEncoder(args.model_dir)
    manifest_bytes = (args.model_dir / "manifest.json").read_bytes()
    fingerprint = hashlib.sha256(bank_bytes + manifest_bytes + b"mean_static-unit-float16-v2").hexdigest()
    cache_path = args.output / f"vectors-{fingerprint}.npy"
    shape = (len(texts), enc.E.shape[1])
    if not cache_path.exists():
        temporary = cache_path.with_suffix(f".{os.getpid()}.tmp")
        out = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float16, shape=shape)
        for start in range(0, len(texts), args.chunk_rows):
            block = np.stack([enc.vector(t) for t in texts[start:start + args.chunk_rows]])
            lengths = np.linalg.norm(block, axis=1, keepdims=True)
            out[start:start + len(block)] = block / np.where(lengths > 0, lengths, 1)
            if start % (args.chunk_rows * 10) == 0:
                print(f"cache {start}/{len(texts)}", flush=True)
        out.flush()
        del out
        os.replace(temporary, cache_path)
    matrix = np.load(cache_path, mmap_mode="r")
    if matrix.shape != shape or matrix.dtype != np.float16:
        raise ValueError("unexpected evaluation cache shape or dtype")
    rows = cases()
    query_vectors = [enc.vector(row["text"]) for row in rows]
    for start in range(0, len(rows), args.batch_size):
        part = query_vectors[start:start + args.batch_size]
        unit = np.stack([v / (np.linalg.norm(v) or 1) for v in part])
        scores = np.empty((len(part), len(texts)), dtype=np.float32)
        for bank_start in range(0, len(texts), args.chunk_rows):
            block = matrix[bank_start:bank_start + args.chunk_rows].astype(np.float32)
            scores[:, bank_start:bank_start + len(block)] = unit @ block.T
        for query, fast, row in zip(part, scores, rows[start:]):
            # Matches ReferenceBank's float16 candidate search followed by exact
            # float32 recomputation and stable ordering at printed precision.
            cut = -np.partition(-fast, 4)[4]
            exact = []
            for j in np.flatnonzero(fast >= cut - 1e-3):
                j = int(j)
                reference = enc.vector(texts[j])
                cosine = float(query @ reference) / (float(np.linalg.norm(query)) * float(np.linalg.norm(reference)))
                topic = topics[topic_of[j]]
                exact.append({"row": j, "id": f"{topic['id']}-{k_of[j]}", "topic": topic["id"],
                              "text": texts[j], "answer": topic["answer"], "cos": round(cosine, 4)})
            exact.sort(key=lambda entry: -entry["cos"])
            row["best"] = exact[0]
            row["top_five"] = exact[:5]
        print(f"queries {min(start + args.batch_size, len(rows))}/{len(rows)}", flush=True)
    worst = max((r for r in rows if r["split"] == "training_no"), key=lambda r: r["best"]["cos"])
    chosen = round(math.floor(worst["best"]["cos"] * 100 + 1e-9) / 100 + 0.01, 2)
    thresholds = sorted(set([bank["match_threshold"], chosen] + [i / 100 for i in range(60, 101)]))
    result = {
        "model": enc.store.metadata, "bank_sha256": hashlib.sha256(bank_bytes).hexdigest(),
        "topic_count": len(topics), "phrasing_count": len(texts), "cache_bytes": cache_path.stat().st_size,
        "legacy_threshold_method": "lowest 0.01 threshold above every training_no maximum; other splits do not choose it",
        "existing_threshold": bank["match_threshold"], "legacy_rule_threshold": chosen,
        "reviewed_deployment_threshold": 0.85,
        "decision_document": "docs/LITE_RETRIEVAL.md",
        "largest_training_no": worst,
        "summaries": {str(t): summarize(rows, t) for t in thresholds},
        "elapsed_seconds": round(time.perf_counter() - started, 3), "cases": rows,
        "limitations": [
            "Legacy topic labels predate expansion to 22,954 topics; other_topic requires answer-level manual review.",
            "The original corpus was constructed using some legacy prompts, so training metrics are optimistic.",
            "The threshold changes acceptance, not the nearest topic; it cannot repair wrong nearest neighbors.",
            "Independent prompts are a small fixed smoke set, not a representative production benchmark.",
        ],
    }
    (args.output / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("cases", "summaries", "model")}, indent=2))
    print(json.dumps(result["summaries"]["0.85"], indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, default=ROOT / "models" / "lite-minilm")
    ap.add_argument("--bank", type=Path, default=ROOT / "data" / "references.json")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--chunk-rows", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    if args.chunk_rows < 1 or args.batch_size < 1:
        ap.error("chunk and batch sizes must be positive")
    evaluate(args)


if __name__ == "__main__":
    main()
