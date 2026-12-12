"""Inspectable NumPy inference for the pinned compact SmolLM2 checkpoint.

Weights are stored as symmetric rowwise int8 and expanded a block at a time.
Every displayed value comes from the same float32 calculation that samples the
reply; quantization is explicitly reported in the trace and prompt events.
"""
from __future__ import annotations

import json
import math
import os
import re
import secrets
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import numpy as np

from .lite_tokenizer import TokenizerAdapter
from .lite_weights import WeightStore

ROOT = Path(__file__).resolve().parents[2]
LOCAL_MODEL_DIR = Path(os.environ.get("LLMDEMO_GENERATOR_DIR", ROOT / "models" / "lite-smollm360"))
LOCAL_MODEL_NAME = "HuggingFaceTB/SmolLM2-360M-Instruct"
if (LOCAL_MODEL_DIR / "manifest.json").is_file():
    LOCAL_MODEL_NAME = json.loads((LOCAL_MODEL_DIR / "manifest.json").read_text()).get("model_id", LOCAL_MODEL_NAME)
MAX_HISTORY_TURNS = 6
# A strict context bound limits KV-cache size and CPU work on the 512 MB service.
MAX_PROMPT_TOKENS = 256
MAX_REPLY_TOKENS = 64
MAX_TRACE_TOKENS = MAX_PROMPT_TOKENS + MAX_REPLY_TOKENS
LOCK_WAIT_S = 30.0          # a request waits this long for another reply to finish, then gives up


class GeneratorBusy(RuntimeError):
    """Another reply holds the local model longer than LOCK_WAIT_S."""


def clean_text(s) -> str:
    """str(s) with lone UTF-16 surrogates (valid JSON escapes, not text) replaced: the tokenizers reject them."""
    return str(s).encode("utf-8", "replace").decode("utf-8")


# ---------------------------------------------------------------- prompt
TONES_PATH = Path(os.environ.get("LLMDEMO_TONES", ROOT / "data" / "tones.json"))


def _load_tones(path: Path) -> tuple[dict[str, dict], dict]:
    """label -> {"name", "tone"} for every label a rule lists, plus the default rule."""
    data = json.loads(Path(path).read_text())
    by_label = {}
    for rule in data["rules"]:
        for label in rule["emotions"]:
            by_label.setdefault(label, {"name": rule["name"], "tone": rule["tone"]})
    default = next(r for r in data["rules"] if r["name"] == data["default"])
    return by_label, {"name": default["name"], "tone": default["tone"]}


_TONES_BY_LABEL, _DEFAULT_TONE = _load_tones(TONES_PATH)

# The small model follows a short role instruction and an explicit answer in
# the user context more reliably. Tone comes from the selected emotion, but its
# label/probability are not written into the model's prompt.
PROMPT_OPEN = "You are a helpful shop support assistant."
PROMPT_NO_FACTS = "I can help with shop questions. What do you need help with?"
PROMPT_CLOSE = "Write a short reply with exactly this information."
MAX_ANSWER_CHARS = 400

# Retained for the shared prompt-evaluation tooling. The compact runtime does
# not redraw refusals: all actual decoding steps are immediately visible.
FLAT_REFUSAL = re.compile(r"(can['\u2019]?t|cannot|unable to|not able to) (assist|help|do that)"
                          r"|^(I['\u2019]m )?sorry,? but I (can['\u2019]?t|cannot|am (not|unable))", re.I)
REFUSAL_PREFIX_TOKENS = 12  # the reply is judged on its first 12 tokens: a flat refusal says so at once
REFUSAL_ATTEMPTS = 1


def is_flat_refusal(text: str) -> bool:
    return bool(FLAT_REFUSAL.search(text.strip()))


def tone_rule(label) -> dict:
    """The authored emotion grouping, with a compact instruction for this model."""
    rule = _TONES_BY_LABEL.get(label) if isinstance(label, str) else None
    chosen = dict(rule or _DEFAULT_TONE)
    chosen["tone"] = ("Be calm and sympathetic." if chosen["name"] in {"upset", "worried", "let down"}
                      else "Be direct and brief.")
    return chosen


def _emotion_part(emotions) -> dict | None:
    """The top emotion as the client sent it, or None when it is missing or malformed (left out, not an error)."""
    top = emotions[0] if isinstance(emotions, (list, tuple)) and emotions and isinstance(emotions[0], dict) else {}
    label = clean_text(top.get("label") or "").strip()[:40]
    try:
        p = float(top.get("p"))
    except (TypeError, ValueError):
        p = math.nan
    if not (label and math.isfinite(p)):
        return None
    # 3 decimals: the same digits the emotion stage shows; `p` is stored at the precision the prompt prints
    return {"label": label, "p": round(p, 3), "text": f"{label} (probability {p:.3f})"}


def _facts_part(reference) -> dict | None:
    """The matched FAQ entry's answer, or None when there is no reference or it carries no answer."""
    if not isinstance(reference, dict):
        return None
    answer = reference.get("answer")
    if not isinstance(answer, str):
        return None
    answer = clean_text(answer).strip()[:MAX_ANSWER_CHARS].rstrip()
    if not answer:
        return None
    rid = clean_text(reference.get("id") or "").strip()
    group = reference.get("group")
    group = clean_text(group).strip() if isinstance(group, str) and group.strip() else rid.rsplit("-", 1)[0]
    return {"id": rid, "group": group, "question": clean_text(reference.get("text") or "").strip(), "text": answer}


def build_prompt(emotions: list[dict] | None, reference: dict | None) -> dict:
    """Return the actual system message and role-tagged provenance spans.

    The selected tone is literal system text; retrieved facts are literal user
    context. Emotion selects the tone but is not falsely shown as prompt text.
    """
    emotion = _emotion_part(emotions)
    rule = tone_rule(emotion["label"] if emotion else None)
    facts = _facts_part(reference)
    if facts:
        facts["role"] = "user"
    return {
        "system_prompt": f"{PROMPT_OPEN} {rule['tone']}",
        "parts": {"emotion": None, "tone": {"rule": rule["name"], "text": rule["tone"], "role": "system"}, "facts": facts},
    }


def build_system_prompt(emotions: list[dict] | None, reference: dict | None) -> str:
    return build_prompt(emotions, reference)["system_prompt"]


class _ContextMessage(dict):
    """A normal message with fitting hints that are not serialized into JSON."""

    def __init__(self, user: str, answer: str):
        self.user_text = user
        self.context_prefix = "The customer asks: "
        self.context_suffix = f"\nYour reply must say: {answer}\n{PROMPT_CLOSE}"
        super().__init__(role="user", content=self.context_prefix + user + self.context_suffix)


def build_messages(system: str, history: list[dict] | None, user: str,
                   *, prompt_parts: dict | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": system}]
    for m in (history or [])[-2 * MAX_HISTORY_TURNS:]:
        if m.get("role") in ("user", "assistant") and m.get("content"):
            msgs.append({"role": m["role"], "content": clean_text(m["content"])})
    content = clean_text(user)
    if prompt_parts is not None:
        facts = prompt_parts.get("facts")
        answer = clean_text(facts["text"]) if isinstance(facts, dict) and facts.get("text") else PROMPT_NO_FACTS
        msgs.append(_ContextMessage(content, answer))
    else:
        msgs.append({"role": "user", "content": content})
    return msgs


def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    return x * np.reciprocal(np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(eps))) * weight


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    ex = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return ex / np.sum(ex, axis=axis, keepdims=True)


def _logsumexp(x: np.ndarray) -> float:
    maximum = float(np.max(x))
    return maximum + float(np.log(np.sum(np.exp(x - maximum))))


def _rotate_half(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate((-x[..., half:], x[..., :half]), axis=-1)


@dataclass
class _ForwardResult:
    logits: np.ndarray
    past_key_values: list[tuple[np.ndarray, np.ndarray]] | None
    attention_rows: list[np.ndarray] = field(default_factory=list)
    hidden_rows: list[np.ndarray] = field(default_factory=list)
    final_hidden: np.ndarray | None = None


class LocalGenerator:
    """A genuine compact Llama decoder, with no Torch runtime overhead."""

    name = "local"
    DIMS_SHOWN = 8

    def __init__(self, model_dir: Path | str = LOCAL_MODEL_DIR):
        self.model_dir = Path(model_dir)
        self.weights = WeightStore(self.model_dir)
        self.tok = TokenizerAdapter(self.model_dir)
        self.model_name = self.weights.metadata["model_id"]
        quantization = self.weights.metadata["quantization"]
        self.quantization = "int4" if "int4" in quantization else "int8"
        self.quantization_group_size = self.weights.metadata.get("group_size")
        cfg = self.weights.config
        if cfg.get("model_type") != "llama" or cfg.get("hidden_act") != "silu":
            raise ValueError("the compact decoder requires the pinned Llama/SwiGLU architecture")
        if cfg.get("attention_bias", False) or cfg.get("mlp_bias", False) or cfg.get("rope_scaling"):
            raise ValueError("the compact decoder does not support projection bias or scaled RoPE")
        self.arch = {
            "hidden": int(cfg["hidden_size"]), "layers": int(cfg["num_hidden_layers"]),
            "heads": int(cfg["num_attention_heads"]), "kv_heads": int(cfg["num_key_value_heads"]),
            "head_dim": int(cfg["hidden_size"] // cfg["num_attention_heads"]),
            "intermediate": int(cfg["intermediate_size"]), "vocab": int(cfg["vocab_size"]),
            "tied_weights": bool(cfg["tie_word_embeddings"]), "norm": "rmsnorm",
            "norm_eps": float(cfg["rms_norm_eps"]), "positions": "rope",
            "rope_theta": float(cfg["rope_theta"]), "activation": "silu", "mlp": "swiglu",
        }
        if self.arch["heads"] % self.arch["kv_heads"]:
            raise ValueError("query heads must be divisible by key/value heads")
        eos = cfg.get("eos_token_id")
        generation_config = self.model_dir / "generation_config.json"
        if generation_config.is_file():
            eos = json.loads(generation_config.read_text()).get("eos_token_id", eos)
        self.eos_ids = set(eos if isinstance(eos, list) else [eos]) - {None}
        if self.tok.eos_token_id is not None:
            self.eos_ids.add(self.tok.eos_token_id)
        self.E = self.weights["model.embed_tokens.weight"]
        self.W_out = self.E if self.arch["tied_weights"] else self.weights["lm_head.weight"]
        self.vocab_size = int(self.W_out.shape[0])
        self.norm = self.weights["model.norm.weight"]
        dim = self.arch["head_dim"]
        self._inv_freq = np.reciprocal(np.float32(self.arch["rope_theta"]) ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
        self.lock = threading.Lock()

    @contextmanager
    def _model_lock(self):
        if not self.lock.acquire(timeout=LOCK_WAIT_S):
            raise GeneratorBusy("the reply model is still busy with another message; try again in a moment")
        try:
            yield
        finally:
            self.lock.release()

    def _forward(self, *, input_ids, past_key_values=None, use_cache: bool = False,
                 trace: bool = False, logits_to_keep: int = 1) -> _ForwardResult:
        """Compute one causal pass, retaining only each layer's final trace row.

        KV tensors contain only the distinct key/value heads. Attention is
        evaluated one query head at a time, bounding temporary prefill storage.
        The model is single-request/single-sequence by design on this tier.
        """
        ids = np.asarray(input_ids, dtype=np.int64).reshape(-1)
        if not len(ids) or np.any(ids < 0) or np.any(ids >= self.vocab_size):
            raise ValueError("the decoder input contains an invalid token id")
        previous = 0 if past_key_values is None else past_key_values[0][0].shape[1]
        if len(ids) + previous > MAX_TRACE_TOKENS:
            raise ValueError(f"the traced reply context is too long; the limit is {MAX_TRACE_TOKENS:,} tokens")
        if past_key_values is not None and len(past_key_values) != self.arch["layers"]:
            raise ValueError("the decoder cache has the wrong number of layers")
        x = self.E[ids]
        positions = np.arange(previous, previous + len(ids), dtype=np.float32)
        freq = positions[:, None] * self._inv_freq[None, :]
        angles = np.concatenate((freq, freq), axis=-1)
        cos, sin = np.cos(angles)[None, :, :], np.sin(angles)[None, :, :]
        query_heads, kv_heads, dim = self.arch["heads"], self.arch["kv_heads"], self.arch["head_dim"]
        groups = query_heads // kv_heads
        causal = np.arange(previous + len(ids))[None, :] > np.arange(previous, previous + len(ids))[:, None]
        scale = np.float32(dim ** -0.5)
        caches, attention_rows, hidden_rows = [], [], []
        for layer in range(self.arch["layers"]):
            prefix = f"model.layers.{layer}."
            residual = x
            y = _rms_norm(x, self.weights[prefix + "input_layernorm.weight"], self.arch["norm_eps"])
            q = self.weights[prefix + "self_attn.q_proj.weight"].matmul(y).reshape(len(ids), query_heads, dim).transpose(1, 0, 2)
            k = self.weights[prefix + "self_attn.k_proj.weight"].matmul(y).reshape(len(ids), kv_heads, dim).transpose(1, 0, 2)
            v = self.weights[prefix + "self_attn.v_proj.weight"].matmul(y).reshape(len(ids), kv_heads, dim).transpose(1, 0, 2)
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
            if past_key_values is not None:
                k = np.concatenate((past_key_values[layer][0], k), axis=1)
                v = np.concatenate((past_key_values[layer][1], v), axis=1)
            if use_cache:
                caches.append((k, v))
            attended = np.empty((len(ids), query_heads, dim), dtype=np.float32)
            last_rows = np.empty((query_heads, k.shape[1]), dtype=np.float32) if trace else None
            for head in range(query_heads):
                scores = (q[head] @ k[head // groups].T) * scale
                scores[causal] = np.finfo(np.float32).min
                probs = _softmax(scores)
                attended[:, head] = probs @ v[head // groups]
                if trace:
                    last_rows[head] = probs[-1]
            x = residual + self.weights[prefix + "self_attn.o_proj.weight"].matmul(attended.reshape(len(ids), -1))
            residual = x
            y = _rms_norm(x, self.weights[prefix + "post_attention_layernorm.weight"], self.arch["norm_eps"])
            gate = self.weights[prefix + "mlp.gate_proj.weight"].matmul(y)
            # SiLU(x) = x * sigmoid(x), clipped only inside exp to avoid an
            # irrelevant overflow for extremely negative inputs.
            gate *= np.reciprocal(np.float32(1.0) + np.exp(np.clip(-gate, -80.0, 80.0)))
            gate *= self.weights[prefix + "mlp.up_proj.weight"].matmul(y)
            x = residual + self.weights[prefix + "mlp.down_proj.weight"].matmul(gate)
            if trace:
                attention_rows.append(last_rows)
                hidden_rows.append(x[-1].copy())
        h = _rms_norm(x[-1], self.norm, self.arch["norm_eps"])
        logits = self.W_out.matmul(h)
        return _ForwardResult(logits, caches if use_cache else None, attention_rows, hidden_rows,
                              h.copy() if trace else None)

    def _tok_info(self, tid: int) -> dict:
        return {"id": int(tid), "piece": self.tok.convert_ids_to_tokens(int(tid)),
                "token": self.tok.decode([int(tid)])}

    @staticmethod
    def _prev(v: np.ndarray, k: int) -> dict:
        return {"first": [round(float(x), 4) for x in v[:k]], "norm": round(float(np.linalg.norm(v)), 4)}

    @staticmethod
    def _spread_head(rows: np.ndarray) -> int:
        valid = np.max(rows, axis=-1) < 0.9
        entropy = -np.sum(rows * np.log(np.maximum(rows, np.finfo(np.float32).tiny)), axis=-1)
        return int(np.argmax(np.where(valid, entropy, -np.inf))) if np.any(valid) else int(np.argmin(np.max(rows, axis=-1)))

    def _sample(self, logits: np.ndarray, temperature: float, top_p: float, gen: np.random.Generator):
        if temperature <= 0:
            probs = _softmax(logits / np.float32(1e-6))
            return probs, int(np.argmax(logits)), {"size": 1, "mass": round(float(np.max(probs)), 6)}
        # The same floor is shown in the logit/temperature trace and the SSE
        # logsumexp. It also prevents tiny positive values underflowing to zero.
        probs = _softmax(logits / np.float32(max(temperature, 1e-6)))
        # Softmax is monotonic, but tiny temperatures can underflow every
        # nonwinning probability to zero. Preserve the real logit ranking.
        order = np.argsort(-logits, kind="stable")
        sorted_probs = probs[order]
        keep = (np.cumsum(sorted_probs, dtype=np.float64) - sorted_probs) < top_p
        filtered = sorted_probs * keep
        # NumPy requires sum(p) very close to one; normalize the sampling copy
        # in float64 while retaining the actual float32 softmax in the trace.
        weights = filtered.astype(np.float64)
        weights /= np.sum(weights)
        chosen = int(gen.choice(len(order), p=weights))
        return probs, int(order[chosen]), {"size": int(np.sum(keep)), "mass": round(float(np.sum(sorted_probs[keep])), 6)}

    def _step_trace(self, ids: list[int], out: _ForwardResult, logits: np.ndarray, probs: np.ndarray,
                    order: np.ndarray, next_id: int, rank: int, temperature: float, top_p: float,
                    top_k: int, nucleus: dict) -> dict:
        K, T = self.DIMS_SHOWN, len(ids)
        layers = [{
            "index": i, "last": self._prev(out.hidden_rows[i], K),
            "attention_last": [[round(float(w), 3) for w in row] for row in rows],
            "spread_head": self._spread_head(rows),
        } for i, rows in enumerate(out.attention_rows)]
        pre_norm, h = out.hidden_rows[-1], out.final_hidden
        effective_temperature = max(temperature, 1e-6)
        scaled_logits = logits / np.float32(effective_temperature)
        candidates = []
        for r, token_id in enumerate(order[:min(top_k, len(probs))]):
            token_id = int(token_id)
            w = self.W_out[token_id]
            terms = []
            for j in range(K):
                w_r, h_r = round(float(w[j]), 4), round(float(h[j]), 4)
                terms.append([w_r, h_r, round(w_r * h_r, 4)])
            logit = round(float(logits[token_id]), 4)
            candidates.append({
                **self._tok_info(token_id), "rank": r + 1,
                "row_first": [round(float(x), 4) for x in w[:K]], "terms": terms,
                "rest": round(logit - sum(term[2] for term in terms), 4), "logit": logit,
                "scaled": round(float(scaled_logits[token_id]), 4),
                "prob": round(float(probs[token_id]), 6), "in_nucleus": r < nucleus["size"],
            })
        return {
            "model": self.model_name, "quantization": self.quantization, "arch": self.arch,
            **({"quantization_group_size": self.quantization_group_size} if self.quantization_group_size else {}),
            "n_tokens": T, "dims_shown": K,
            "embedding": {"E_shape": [self.vocab_size, self.arch["hidden"]], "rows": [self._prev(self.E[i], K) for i in ids]},
            "position": {"kind": "rope", "theta": self.arch["rope_theta"], "ids": list(range(T)),
                         "note": "no position table: positions enter as rotations of the query and key vectors inside attention"},
            "layers": layers,
            "final_norm": {"kind": "rmsnorm", "eps": self.arch["norm_eps"], "pre": self._prev(pre_norm, K),
                           "rms": round(float(np.sqrt(np.mean(pre_norm * pre_norm) + self.arch["norm_eps"])), 6),
                           "gamma_first": [round(float(g), 4) for g in self.norm[:K]],
                           "h": {**self._prev(h, K), "full": [round(float(x), 4) for x in h]}},
            "output": {"W_shape": [self.vocab_size, self.arch["hidden"]], "tied": self.arch["tied_weights"],
                       "temperature": temperature, "top_p": top_p, "top_k": top_k,
                       "logsumexp": round(_logsumexp(scaled_logits), 4),
                       "vocab": self.vocab_size, "nucleus": nucleus, "candidates": candidates,
                       "chosen": {**self._tok_info(next_id), "rank": rank, "prob": round(float(probs[next_id]), 6)}},
        }

    def _prefix_ids(self, messages: list[dict]) -> tuple[str, list[int]]:
        rendered = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return rendered, self.tok.encode(rendered, add_special_tokens=False)

    def fit_messages(self, messages: list[dict], budget: int = MAX_PROMPT_TOKENS) -> tuple[list[dict], dict]:
        context_message = messages[-1] if messages and isinstance(messages[-1], _ContextMessage) else None
        msgs = [dict(message) for message in messages]
        if not msgs or msgs[-1].get("role") != "user":
            raise ValueError("the reply context must end with the user's message")
        n = len(self._prefix_ids(msgs)[1])
        dropped = 0
        while n > budget and len(msgs) > 2:
            del msgs[1]
            dropped += 1
            if len(msgs) > 2 and msgs[1]["role"] == "assistant":
                del msgs[1]
                dropped += 1
            n = len(self._prefix_ids(msgs)[1])
        truncated = False
        if n > budget:
            raw_user = context_message.user_text if context_message is not None else msgs[-1]["content"]
            ids = self.tok.encode(raw_user, add_special_tokens=False)
            keep = len(ids)
            while n > budget and keep > 1:
                keep = max(1, keep - (n - budget))
                content = self.tok.decode(ids[:keep]).rstrip("\ufffd")
                msgs[-1]["content"] = (context_message.context_prefix + content + context_message.context_suffix
                                       if context_message is not None else content)
                n = len(self._prefix_ids(msgs)[1])
            truncated = True
        if n > budget:
            raise ValueError(f"the reply context is too long to fit within {budget:,} prompt tokens")
        return msgs, {"max_prompt_tokens": budget, "history_dropped": dropped, "user_truncated": truncated}

    def trace_position(self, messages: list[dict], prefix_ids: list[int], temperature: float = 1e-6,
                       top_p: float = 0.9, top_k: int = 10, chosen_id: int | None = None) -> dict:
        if len(prefix_ids) > MAX_REPLY_TOKENS:
            raise ValueError(f"the reply prefix has too many tokens; the limit is {MAX_REPLY_TOKENS}")
        if chosen_id is not None and not 0 <= chosen_id < self.vocab_size:
            raise ValueError("the chosen token id is outside the model vocabulary")
        with self._model_lock():
            messages, _ = self.fit_messages(messages)
            _, ids = self._prefix_ids(messages)
            ids += [int(i) for i in prefix_ids]
            out = self._forward(input_ids=ids, trace=True)
            logits = out.logits
            probs, sampled, nucleus = self._sample(logits, temperature, top_p, np.random.default_rng(0))
            order = np.argsort(-logits, kind="stable")
            next_id = int(chosen_id) if chosen_id is not None else sampled
            rank = int(np.flatnonzero(order == next_id)[0]) + 1
            result = self._step_trace(ids, out, logits, probs, order, next_id, rank, temperature, top_p, top_k, nucleus)
            result["position"]["prefix_len"] = len(prefix_ids)
            return result

    def stream(self, messages: list[dict], temperature: float = 1e-6, top_k: int = 10, top_p: float = 0.9,
               max_new_tokens: int = MAX_REPLY_TOKENS, seed: int | None = None, trace: bool = True,
               avoid_refusals: bool = True) -> Iterator[dict]:
        """Yield genuine model events immediately, without expensive hidden redraws."""
        with self._model_lock():
            if not 1 <= max_new_tokens <= MAX_REPLY_TOKENS:
                raise ValueError(f"the reply length must be between 1 and {MAX_REPLY_TOKENS} tokens")
            messages, fit = self.fit_messages(messages)
            rendered, id_list = self._prefix_ids(messages)
            seed = int(seed) % 2**32 if seed is not None else secrets.randbits(32)
            prompt_tokens = [self._tok_info(token_id) for token_id in id_list]
            yield {"event": "prompt", "data": {
                "model": self.model_name, "quantization": self.quantization, "messages": messages, "rendered": rendered,
                **({"quantization_group_size": self.quantization_group_size} if self.quantization_group_size else {}),
                "assembled_prompt": messages[-1]["content"], "assembled_prompt_role": "user",
                "prompt_tokens": prompt_tokens, "n_prompt_tokens": len(prompt_tokens), **fit,
                "temperature": temperature, "top_k": top_k, "top_p": top_p, "max_new_tokens": max_new_tokens,
                "seed": seed, "redraws": 0, "vocab": self.vocab_size, "arch": self.arch,
            }}
            yield from self._decode(id_list, temperature, top_k, top_p, max_new_tokens, seed, trace)

    def _decode(self, id_list: list[int], temperature: float, top_k: int, top_p: float,
                max_new_tokens: int, seed: int, trace: bool) -> Iterator[dict]:
        gen = np.random.default_rng(seed)
        past, current, out_ids, text = None, id_list, [], ""
        started = time.perf_counter()
        for i in range(max_new_tokens):
            out = self._forward(input_ids=current, past_key_values=past, use_cache=True, trace=trace and i == 0)
            past = out.past_key_values
            logits = out.logits
            probs, next_id, nucleus = self._sample(logits, temperature, top_p, gen)
            order = np.argsort(-logits, kind="stable")
            rank = int(np.flatnonzero(order == next_id)[0]) + 1
            if trace and i == 0:
                yield {"event": "step_trace", "data": self._step_trace(
                    id_list, out, logits, probs, order, next_id, rank, temperature, top_p, top_k, nucleus)}
            out_ids.append(next_id)
            text = self.tok.decode(out_ids, skip_special_tokens=True)
            yield {"event": "step", "data": {
                "i": i,
                "top": [{**self._tok_info(int(t)), "logit": round(float(logits[t]), 4), "prob": round(float(probs[t]), 6)}
                        for t in order[:min(top_k, len(probs))]],
                "chosen": {**self._tok_info(next_id), "logit": round(float(logits[next_id]), 4),
                           "prob": round(float(probs[next_id]), 6), "rank": rank, "is_eos": next_id in self.eos_ids},
                "stats": {"logsumexp": round(_logsumexp(logits / np.float32(max(temperature, 1e-6))), 4),
                          "max_logit": round(float(np.max(logits)), 4), "min_logit": round(float(np.min(logits)), 4),
                          "vocab": len(logits), "temperature": temperature,
                          "nucleus_size": nucleus["size"], "nucleus_mass": nucleus["mass"]},
                "text_so_far": text,
            }}
            if next_id in self.eos_ids:
                break
            current = [next_id]
        yield {"event": "done", "data": {
            "model": self.model_name, "text": text, "steps": len(out_ids),
            "finish_reason": "eos" if out_ids and out_ids[-1] in self.eos_ids else "length",
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
        }}


@lru_cache(maxsize=1)
def get_local_generator() -> LocalGenerator:
    return LocalGenerator()
