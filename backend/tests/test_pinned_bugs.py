"""Failing tests that pin module bugs found while writing this suite.

Each test fails until the module is fixed; they are deliberately not xfail. Deselect them with
-m "not regression". The two sampling pins drive LocalGenerator.stream() with a stand-in model
that returns fixed next-token logits, so they need only the Qwen tokenizer (no weights, no GPU).
"""
from __future__ import annotations

import json
import threading

import numpy as np
import pytest
import torch

from llmdemo.generate import LOCAL_MODEL_DIR, LocalGenerator
from llmdemo.trace import build_trace

pytestmark = pytest.mark.regression

MESSAGES = [{"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "Say something."}]


@pytest.fixture(scope="module")
def qwen_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(LOCAL_MODEL_DIR)


@pytest.fixture(scope="module")
def qwen_vocab() -> int:
    return int(json.loads((LOCAL_MODEL_DIR / "config.json").read_text())["vocab_size"])


class _Output:
    def __init__(self, logits):
        self.logits = logits
        self.past_key_values = None


class _FixedLogitsModel:
    """Stands in for the causal LM: every step returns the same next-token logits."""

    def __init__(self, logits: torch.Tensor):
        self.logits = logits.reshape(1, 1, -1)

    def __call__(self, input_ids=None, past_key_values=None, use_cache=True, **kwargs):
        return _Output(self.logits)


def _fake_generator(tokenizer, logits: torch.Tensor) -> LocalGenerator:
    gen = LocalGenerator.__new__(LocalGenerator)  # skip __init__: no weights, no GPU
    gen.model_dir = LOCAL_MODEL_DIR
    gen.device = torch.device("cpu")
    gen.tok = tokenizer
    gen.model = _FixedLogitsModel(logits)
    eos = json.loads((LOCAL_MODEL_DIR / "generation_config.json").read_text())["eos_token_id"]
    gen.eos_ids = set(eos if isinstance(eos, list) else [eos])
    gen.vocab_size = int(logits.numel())
    gen.lock = threading.Lock()
    gen.arch = {}  # the stand-in has no architecture; the prompt event reports it
    return gen


def _chosen_ids(events) -> list[int]:
    return [e["data"]["chosen"]["id"] for e in events if e["event"] == "step"]


def test_chosen_token_is_in_top_whenever_its_rank_is_within_top_k(qwen_tokenizer, qwen_vocab):
    """generate.py: rank counts only strictly larger probs, so tied tokens share a rank, but
    torch.topk keeps an arbitrary one of them. bf16 logits on MPS tie often: in
    fixtures/gen-struggling.json step 50 the chosen 'ĠI' has rank 10 (top_k 10) and logit 13.3125,
    tied with 'ĠStay', which took the tenth slot, so the chosen token is missing from `top`."""
    top_k = 1
    logits = torch.full((qwen_vocab,), -20.0)
    logits[[40, 358]] = 10.0  # 'I' and 'ĠI' tie exactly for first place
    gen = _fake_generator(qwen_tokenizer, logits)
    events = list(gen.stream(MESSAGES, trace=False, temperature=1.0, top_k=top_k, top_p=1.0, max_new_tokens=8, seed=0))
    steps = [e["data"] for e in events if e["event"] == "step"]
    assert len(steps) == 8
    missing = [(s["i"], s["chosen"]["id"], s["chosen"]["rank"], [t["id"] for t in s["top"]])
               for s in steps
               if s["chosen"]["rank"] <= top_k and s["chosen"]["id"] not in {t["id"] for t in s["top"]}]
    assert missing == [], "(step, chosen id, chosen rank, top ids) with rank <= top_k but chosen not in top"


def test_unseeded_generation_is_not_a_fixed_sequence(qwen_tokenizer, qwen_vocab):
    """generate.py: with seed=None the sampler is a fresh torch.Generator, which always starts from
    torch's fixed default seed (67280421310721), so every unseeded request draws the same random
    numbers: the same prompt and settings give the same reply every time. The front end never sends
    a seed. (Possibly intended; the `if seed is not None` guard suggests it is not.)"""
    logits = torch.full((qwen_vocab,), -1e4)
    logits[1000:6000] = 0.0  # uniform over 5000 ordinary tokens
    gen = _fake_generator(qwen_tokenizer, logits)
    runs = [_chosen_ids(list(gen.stream(MESSAGES, trace=False, temperature=1.0, top_k=5, top_p=1.0,
                                        max_new_tokens=4, seed=None)))
            for _ in range(2)]
    # a real random draw repeats 4 uniform picks from 5000 tokens with probability 1.6e-15
    assert runs[0] != runs[1], f"two unseeded runs drew the identical sequence {runs[0]}"


def test_special_token_only_text_builds_a_finite_trace(encoder, bank):
    """encoder.py/trace.py: for text the tokenizer reads as specials only ('</s>', '<s>', '<mask>',
    '<pad>'), mean_pool_static averages zero rows -> NaN mean_static -> the PCA SVD in
    ReferenceBank.similarity raises LinAlgError, and POST /api/trace answers 500."""
    error, trace = None, None
    try:
        trace = build_trace("</s>", enc=encoder, bank=bank, include_attention=False)
    except Exception as e:  # noqa: BLE001 - the failure is the point
        error = e
    assert error is None, f"build_trace('</s>') raised {type(error).__name__}: {error}"
    json.dumps(trace, allow_nan=False)


def test_attention_values_are_rounded_to_three_decimals(encoder, bank):
    """trace.py: np.round(tr.attentions[l], 3) rounds in float32, so .tolist() emits the float32
    neighbours of the 3-decimal values (0.9279999732971191 instead of 0.928). The schema promises
    3 decimals, and the long reprs triple the attention payload: 665 KB of the 730 KB
    fixtures/struggling.json, about 212 KB when printed at 3 decimals."""
    tr = build_trace("I am afraid.", enc=encoder, bank=bank)
    values = [v for layer in tr["layers"] for head in layer["attention"] for row in head for v in row]
    off = [v for v in values if v != round(v, 3)]
    assert off == [], f"{len(off)} of {len(values)} attention values are not 3-decimal numbers, e.g. {off[:3]}"
