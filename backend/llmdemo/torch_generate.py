"""Reply generation.

LocalGenerator: Qwen2.5-0.5B-Instruct run step by step so every decoding step exposes the
real logits -> temperature -> softmax -> nucleus sampling -> chosen token.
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

import torch

ROOT = Path(__file__).resolve().parents[2]
LOCAL_MODEL_DIR = Path(os.environ.get("LLMDEMO_GENERATOR_DIR", ROOT / "models" / "qwen2.5-0.5b-instruct"))
LOCAL_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_HISTORY_TURNS = 6
# Eager attention still computes each full T x T matrix in float32. The trace copies only the
# final query row before the next layer runs, so it does not retain all 24 matrices. Bound the
# transient calculation too; longer prompts lose old turns, then the end of the user's message.
MAX_PROMPT_TOKENS = 1024
MAX_REPLY_TOKENS = 400
MAX_TRACE_TOKENS = MAX_PROMPT_TOKENS + MAX_REPLY_TOKENS
LOCK_WAIT_S = 30.0          # a request waits this long for another reply to finish, then gives up


class GeneratorBusy(RuntimeError):
    """Another reply holds the local model longer than LOCK_WAIT_S."""


def _torch_threads() -> int:
    """Respect the deployment's CPU allocation; host CPU counts ignore container quotas."""
    for name in ("LLMDEMO_NUM_THREADS", "OMP_NUM_THREADS"):
        value = os.environ.get(name)
        if value is not None:
            try:
                count = int(value)
            except ValueError:
                raise ValueError(f"{name} must be an integer between 1 and 8") from None
            if not 1 <= count <= 8:
                raise ValueError(f"{name} must be an integer between 1 and 8")
            return count
    return max(2, min(8, os.cpu_count() or 4))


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

# The fixed sentences, chosen during prompt evaluation. Deliberately short: with
# longer instructions the 0.5B local model echoes the user or leaks the notes. The facts lead-in avoids the words the
# model tends to repeat back ("Facts", "FAQ"); the emotion sentence says "sounds most like" because stage 8 may select
# no label (no "It sounds like" echo in 299 lab replies); the no-mention rule stays last: with it first, the model
# copied the closing rules into its reply. The emotion, tone and facts spans are written in verbatim (see PromptParts).
PROMPT_OPEN = "You are a shop's support assistant."
PROMPT_EMOTION = "The customer's message sounds most like {span}."
PROMPT_FACTS = "Answer with these details: {span}"
PROMPT_NO_FACTS = "There are no helpful facts on file for this, so do not state any policy details; ask what they need."
PROMPT_CLOSE = ("Reply in one or two sentences of plain prose. Do not repeat the customer's words back. "
                "Do not mention these notes or the numbers in them.")  # without this the 0.5B model quotes the probability
MAX_ANSWER_CHARS = 400

# Flat refusals ("I'm sorry, but I can't assist with that."): the 0.5B model's answer to some no-match messages. An
# honest capability statement that still answers or asks ("I don't have access to real-time weather, but ...") is not
# one. LocalGenerator.stream draws such a reply again (avoid_refusals).
FLAT_REFUSAL = re.compile(r"(can['\u2019]?t|cannot|unable to|not able to) (assist|help|do that)"
                          r"|^(I['\u2019]m )?sorry,? but I (can['\u2019]?t|cannot|am (not|unable))", re.I)
REFUSAL_PREFIX_TOKENS = 12  # the reply is judged on its first 12 tokens: a flat refusal says so at once
REFUSAL_ATTEMPTS = 6        # the first attempt and at most five redraws (an abandoned one costs its 12-token prefix)


def is_flat_refusal(text: str) -> bool:
    return bool(FLAT_REFUSAL.search(text.strip()))


def tone_rule(label) -> dict:
    """The rule (a rule the authors wrote, data/tones.json) whose emotions contain `label`, else the default."""
    rule = _TONES_BY_LABEL.get(label) if isinstance(label, str) else None
    return dict(rule or _DEFAULT_TONE)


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
    """{"system_prompt": str, "parts": PromptParts}. Every non-null part's `text` is a verbatim substring of
    the prompt and the parts do not overlap, so the front end can colour each span where it came from."""
    emotion = _emotion_part(emotions)
    rule = tone_rule(emotion["label"] if emotion else None)
    facts = _facts_part(reference)
    sentences = [PROMPT_OPEN]
    if emotion:
        sentences.append(PROMPT_EMOTION.format(span=emotion["text"]))
    sentences.append(rule["tone"])
    sentences.append(PROMPT_FACTS.format(span=facts["text"]) if facts else PROMPT_NO_FACTS)
    sentences.append(PROMPT_CLOSE)
    return {
        "system_prompt": " ".join(sentences),
        "parts": {"emotion": emotion, "tone": {"rule": rule["name"], "text": rule["tone"]}, "facts": facts},
    }


def build_system_prompt(emotions: list[dict] | None, reference: dict | None) -> str:
    return build_prompt(emotions, reference)["system_prompt"]


def build_messages(system: str, history: list[dict] | None, user: str) -> list[dict]:
    msgs = [{"role": "system", "content": system}]
    for m in (history or [])[-2 * MAX_HISTORY_TURNS:]:
        if m.get("role") in ("user", "assistant") and m.get("content"):
            msgs.append({"role": m["role"], "content": clean_text(m["content"])})
    msgs.append({"role": "user", "content": clean_text(user)})
    return msgs


# ---------------------------------------------------------------- local
@dataclass
class _LastPositionTrace:
    """Copies of the values the UI shows, taken from the actual eager forward pass."""

    attention_rows: list[torch.Tensor] = field(default_factory=list)
    hidden_rows: list[torch.Tensor] = field(default_factory=list)
    final_hidden: torch.Tensor | None = None


class LocalGenerator:
    """Qwen2.5-0.5B-Instruct on the CPU in float32 with eager attention: one model, exact numbers,
    attention weights available. 36 ms per token on an M3 Max, as fast as the bf16 GPU path was."""

    name = "local"
    DIMS_SHOWN = 8

    def __init__(self, model_dir: Path | str = LOCAL_MODEL_DIR):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_dir = Path(model_dir)
        self.device = torch.device("cpu")
        torch.set_num_threads(_torch_threads())
        self.tok = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_dir, dtype=torch.float32, attn_implementation="eager"
        ).to(self.device).eval()
        cfg = self.model.config
        self.arch = {
            "hidden": int(cfg.hidden_size), "layers": int(cfg.num_hidden_layers), "heads": int(cfg.num_attention_heads),
            "kv_heads": int(cfg.num_key_value_heads), "head_dim": int(cfg.hidden_size // cfg.num_attention_heads),
            "intermediate": int(cfg.intermediate_size), "vocab": int(cfg.vocab_size), "tied_weights": bool(cfg.tie_word_embeddings),
            "norm": "rmsnorm", "norm_eps": float(cfg.rms_norm_eps), "positions": "rope", "rope_theta": float(cfg.rope_theta),
            "activation": str(cfg.hidden_act), "mlp": "swiglu",
        }
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos])
        if self.tok.eos_token_id is not None:
            self.eos_ids.add(self.tok.eos_token_id)
        self.W_out = self.model.get_output_embeddings().weight  # (vocab, hidden); the embedding table itself when tied
        self.vocab_size = int(self.W_out.shape[0])
        # the output of the last decoder layer, before the final RMSNorm (hidden_states[-1] is after it)
        self._last_layer_out: torch.Tensor | None = None
        self.model.model.layers[-1].register_forward_hook(self._capture_last_layer)
        # a plain Lock, not an RLock: it is taken in next() on a worker thread and released by close()
        # on the event loop when a client goes away, and an RLock may only be released by its owner
        self.lock = threading.Lock()

    @contextmanager
    def _model_lock(self):
        """One reply at a time; a second request waits LOCK_WAIT_S at most instead of hanging."""
        if not self.lock.acquire(timeout=LOCK_WAIT_S):
            raise GeneratorBusy("the reply model is still busy with another message; try again in a moment")
        try:
            yield
        finally:
            self.lock.release()

    def _capture_last_layer(self, _module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        # A view would keep the whole prompt's storage alive between decoding steps.
        self._last_layer_out = hidden[:, -1:, :].detach().clone()

    def _forward(self, *, trace: bool, **kwargs):
        """Run unchanged eager math, retaining only the last position when tracing Qwen.

        In transformers 4.57.1, Qwen2Attention returns its eager attention matrix even with
        output_attentions=False; Qwen2DecoderLayer immediately discards that matrix. Hooks
        copy the needed row before it is discarded, without changing any model outputs.
        Models without the Qwen module structure keep the usual Transformers trace API.
        """
        backbone = getattr(self.model, "model", None)
        if not trace or getattr(backbone, "layers", None) is None:
            return self.model(output_hidden_states=trace, output_attentions=trace, **kwargs)

        captured = _LastPositionTrace()
        handles = []

        def attention(_module, _inputs, output):
            weights = output[1]
            # clone is essential: detach alone would retain the entire T x T allocation.
            captured.attention_rows.append(weights[0, :, -1, :].detach().clone())

        def hidden(_module, _inputs, output):
            values = output[0] if isinstance(output, tuple) else output
            captured.hidden_rows.append(values[0, -1, :].detach().clone())

        def final_norm(_module, _inputs, output):
            captured.final_hidden = output[0, -1, :].detach().clone()

        try:
            for layer in backbone.layers:
                handles.append(layer.self_attn.register_forward_hook(attention))
                handles.append(layer.register_forward_hook(hidden))
            handles.append(backbone.norm.register_forward_hook(final_norm))
            out = self.model(output_hidden_states=False, output_attentions=False, **kwargs)
        finally:
            for handle in handles:
                handle.remove()
        if (len(captured.attention_rows) != self.arch["layers"]
                or len(captured.hidden_rows) != self.arch["layers"]
                or captured.final_hidden is None):
            raise RuntimeError("the reply model did not expose every layer needed for its trace")
        out.last_position_trace = captured
        return out

    def _tok_info(self, tid: int) -> dict:
        return {"id": int(tid), "piece": self.tok.convert_ids_to_tokens(int(tid)),
                "token": self.tok.decode([int(tid)])}

    @staticmethod
    def _prev(v: torch.Tensor, k: int) -> dict:
        v = v.detach().float()
        return {"first": [round(float(x), 4) for x in v[:k]], "norm": round(float(v.norm()), 4)}

    @staticmethod
    def _spread_head(rows: torch.Tensor) -> int:
        """Index of the attention head whose row is most spread out (highest entropy) among rows with max < 0.9."""
        best, best_h = -1, -1.0
        for h in range(rows.shape[0]):
            r = rows[h]
            if float(r.max()) >= 0.9:
                continue
            ent = float(-(r[r > 0] * torch.log(r[r > 0])).sum())
            if ent > best_h:
                best, best_h = h, ent
        if best < 0:
            best = int(torch.argmin(rows.max(dim=-1).values))
        return best

    def _sample(self, logits: torch.Tensor, temperature: float, top_p: float, gen: torch.Generator):
        """softmax(logits / T) -> nucleus (keep the most likely rows until their mass reaches top_p) -> one draw."""
        if temperature <= 0:
            # the T -> 0 limit: all mass on the argmax, the same 1e-6 floor the shown logsumexp and `scaled` use
            probs = torch.softmax(logits / 1e-6, -1)
            return probs, int(torch.argmax(logits)), {"size": 1, "mass": round(float(probs.max()), 6)}
        probs = torch.softmax(logits / temperature, -1)
        sp, si = torch.sort(probs, descending=True)
        keep = (torch.cumsum(sp, 0) - sp) < top_p
        filt = sp * keep
        j = int(torch.multinomial(filt / filt.sum(), 1, generator=gen))
        return probs, int(si[j]), {"size": int(keep.sum()), "mass": round(float(sp[keep].sum()), 6)}

    def _step_trace(self, ids: list[int], out, logits: torch.Tensor, probs: torch.Tensor, order: torch.Tensor,
                    next_id: int, rank: int, temperature: float, top_p: float, top_k: int, nucleus: dict) -> dict:
        """Everything the prefill forward pass computed for the last position, i.e. the whole calculation
        behind the first reply token. Same tensors that produced the step-0 sample."""
        K = self.DIMS_SHOWN
        T = len(ids)
        E = self.model.get_input_embeddings().weight
        captured = getattr(out, "last_position_trace", None)
        hs = out.hidden_states                     # fallback: full Transformers trace
        atts = out.attentions
        layers = []
        for l in range(self.arch["layers"]):
            rows = (captured.attention_rows[l] if captured is not None else atts[l][0, :, -1, :]).detach().float()
            vec = (captured.hidden_rows[l] if captured is not None else
                   self._last_layer_out[0, -1] if l == self.arch["layers"] - 1 else hs[l + 1][0, -1])
            layers.append({
                "index": l,
                "last": self._prev(vec, K),
                "attention_last": [[round(float(w), 3) for w in rows[h]] for h in range(rows.shape[0])],
                "spread_head": self._spread_head(rows),
            })
        pre_norm = (captured.hidden_rows[-1] if captured is not None else self._last_layer_out[0, -1]).detach().float()
        h = (captured.final_hidden if captured is not None else hs[-1][0, -1]).detach().float()
        T_eff = max(temperature, 1e-6)
        lse = float(torch.logsumexp(logits / T_eff, 0))
        sp, _ = torch.sort(probs, descending=True)
        cut_rank = int(nucleus["size"])
        cands = []
        for r, t in enumerate(order[: min(top_k, probs.numel())].tolist()):
            w = self.W_out[t].detach().float()
            # the shown chain must add up digit by digit: products of the ROUNDED factors, and the
            # remainder absorbs every rounding difference, so logit == sum(shown products) + rest exactly
            terms = []
            for j in range(K):
                w_r, h_r = round(float(w[j]), 4), round(float(h[j]), 4)
                terms.append([w_r, h_r, round(w_r * h_r, 4)])
            logit_r = round(float(logits[t]), 4)
            rest = round(logit_r - sum(tm[2] for tm in terms), 4)
            cands.append({
                **self._tok_info(t), "rank": r + 1, "row_first": [round(float(x), 4) for x in w[:K]], "terms": terms,
                "rest": rest, "logit": logit_r, "scaled": round(float(logits[t]) / T_eff, 4),
                "prob": round(float(probs[t]), 6), "in_nucleus": r < cut_rank,
            })
        return {
            "model": LOCAL_MODEL_NAME, "arch": self.arch, "n_tokens": T, "dims_shown": K,
            "embedding": {"E_shape": [self.vocab_size, self.arch["hidden"]], "rows": [self._prev(E[i], K) for i in ids]},
            "position": {"kind": "rope", "theta": self.arch["rope_theta"], "ids": list(range(T)),
                         "note": "no position table: positions enter as rotations of the query and key vectors inside attention"},
            "layers": layers,
            "final_norm": {
                "kind": "rmsnorm", "eps": self.arch["norm_eps"], "pre": self._prev(pre_norm, K),
                # RMSNorm: h_j = gamma_j * x_j / rms(x), rms(x) = sqrt(mean(x^2) + eps); shown so h can be rebuilt by hand
                "rms": round(float(torch.sqrt((pre_norm * pre_norm).mean() + self.arch["norm_eps"])), 6),  # 6 decimals so gamma * pre / rms reproduces h at 4
                "gamma_first": [round(float(g), 4) for g in self.model.model.norm.weight[:K]],
                "h": {**self._prev(h, K), "full": [round(float(x), 4) for x in h]},
            },
            "output": {
                "W_shape": [self.vocab_size, self.arch["hidden"]], "tied": self.arch["tied_weights"],
                "temperature": temperature, "top_p": top_p, "top_k": top_k, "logsumexp": round(lse, 4), "vocab": self.vocab_size,
                "nucleus": {"size": cut_rank, "mass": nucleus["mass"]},
                "candidates": cands, "chosen": {**self._tok_info(next_id), "rank": rank, "prob": round(float(probs[next_id]), 6)},
            },
        }

    def _prefix_ids(self, messages: list[dict]) -> tuple[str, list[int]]:
        rendered = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return rendered, self.tok(rendered).input_ids

    def fit_messages(self, messages: list[dict], budget: int = MAX_PROMPT_TOKENS) -> tuple[list[dict], dict]:
        """Keep the rendered prompt within `budget` tokens: drop the oldest history turns (a user turn
        with the reply after it), then cut the end of the user's message. Returns the messages the
        model reads and what was removed."""
        msgs = [dict(m) for m in messages]
        n = len(self._prefix_ids(msgs)[1])
        dropped = 0
        while n > budget and len(msgs) > 2:   # [system, *history, user]
            del msgs[1]
            dropped += 1
            if len(msgs) > 2 and msgs[1]["role"] == "assistant":  # never open on an orphaned reply
                del msgs[1]
                dropped += 1
            n = len(self._prefix_ids(msgs)[1])
        cut = False
        if n > budget:
            ids = self.tok(msgs[-1]["content"], add_special_tokens=False).input_ids
            keep = len(ids)
            while n > budget and keep > 1:
                keep = max(1, keep - (n - budget))
                # a cut inside a multi-byte character leaves U+FFFD at the end: drop it
                msgs[-1]["content"] = self.tok.decode(ids[:keep]).rstrip("\ufffd")
                n = len(self._prefix_ids(msgs)[1])
            cut = True
        if n > budget:
            # Facts and emotion labels are client-provided. A character limit does not bound
            # token count, and silently dropping system facts would misrepresent the shown prompt.
            raise ValueError(f"the reply context is too long to fit within {budget:,} prompt tokens")
        return msgs, {"max_prompt_tokens": budget, "history_dropped": dropped, "user_truncated": cut}

    @torch.no_grad()
    def trace_position(self, messages: list[dict], prefix_ids: list[int], temperature: float = 0.7,
                       top_p: float = 0.9, top_k: int = 10, chosen_id: int | None = None) -> dict:
        """The whole calculation for the next position after `prefix_ids` (generated so far), on demand."""
        if len(prefix_ids) > MAX_REPLY_TOKENS:
            raise ValueError(f"the reply prefix has too many tokens; the limit is {MAX_REPLY_TOKENS}")
        with self._model_lock():
            messages, _ = self.fit_messages(messages)  # the same prompt the stream read
            _, ids = self._prefix_ids(messages)
            ids = ids + [int(i) for i in prefix_ids]
            if len(ids) > MAX_TRACE_TOKENS:
                raise ValueError(f"the traced reply context is too long; the limit is {MAX_TRACE_TOKENS:,} tokens")
            out = self._forward(trace=True, input_ids=torch.tensor([ids]), logits_to_keep=1)
            logits = out.logits[0, -1].float()
            gen = torch.Generator(device="cpu"); gen.manual_seed(0)
            probs, sampled, nucleus = self._sample(logits, temperature, top_p, gen)
            order = torch.argsort(probs, descending=True, stable=True)
            next_id = int(chosen_id) if chosen_id is not None else sampled
            rank = int((order == next_id).nonzero(as_tuple=True)[0][0]) + 1
            tr = self._step_trace(ids, out, logits, probs, order, next_id, rank, temperature, top_p, top_k, nucleus)
            tr["position"]["prefix_len"] = len(prefix_ids)
            return tr

    @torch.no_grad()
    def stream(self, messages: list[dict], temperature: float = 0.7, top_k: int = 10, top_p: float = 0.9,
               max_new_tokens: int = 120, seed: int | None = None, trace: bool = True,
               avoid_refusals: bool = True) -> Iterator[dict]:
        """prompt, step_trace (when `trace`), one step per token, done. With `avoid_refusals`, a reply whose first
        REFUSAL_PREFIX_TOKENS tokens read as a flat refusal is abandoned and drawn again from seed + 1000 * attempt, up
        to REFUSAL_ATTEMPTS attempts (the last is kept whatever it says). Every event of an attempt is held back until
        its prefix is accepted, so the client never sees an abandoned attempt; the prompt event reports the seed the
        kept attempt used and `redraws` (attempts abandoned, 0 to REFUSAL_ATTEMPTS - 1), and the step_trace comes
        from the kept attempt's own first forward pass."""
        with self._model_lock():
            if not 1 <= max_new_tokens <= MAX_REPLY_TOKENS:
                raise ValueError(f"the reply length must be between 1 and {MAX_REPLY_TOKENS} tokens")
            messages, fit = self.fit_messages(messages)
            rendered, id_list = self._prefix_ids(messages)
            prompt_tokens = [self._tok_info(i) for i in id_list]
            # unseeded runs draw a fresh seed (torch's default one would make every run identical) and
            # report it, so any run can be repeated; 32 bits so it survives a JavaScript number
            seed = int(seed) if seed is not None else secrets.randbits(32)
            prompt = {
                "model": LOCAL_MODEL_NAME, "messages": messages, "rendered": rendered,
                "prompt_tokens": prompt_tokens, "n_prompt_tokens": len(prompt_tokens), **fit,
                "temperature": temperature, "top_k": top_k, "top_p": top_p, "max_new_tokens": max_new_tokens,
                "seed": seed, "redraws": 0, "vocab": self.vocab_size, "arch": self.arch,
            }
            attempts = REFUSAL_ATTEMPTS if avoid_refusals else 1
            for attempt in range(attempts):
                held = [{"event": "prompt", "data": {**prompt, "seed": (seed + 1000 * attempt) % 2**32, "redraws": attempt}}]
                kept = attempt == attempts - 1  # the last attempt is kept whatever it says
                if kept:
                    yield from held
                it = self._decode(id_list, temperature, top_k, top_p, max_new_tokens, held[0]["data"]["seed"], trace)
                try:
                    for ev in it:
                        if kept:
                            yield ev
                            continue
                        held.append(ev)
                        if ev["event"] != "step":
                            continue
                        d = ev["data"]
                        if d["i"] + 1 < min(REFUSAL_PREFIX_TOKENS, max_new_tokens) and not d["chosen"]["is_eos"]:
                            continue
                        if is_flat_refusal(d["text_so_far"]):
                            break  # abandoned: nothing of this attempt was sent
                        kept = True
                        yield from held
                    else:
                        if not kept:  # the attempt ended before any step could be judged: keep it
                            kept = True
                            yield from held
                finally:
                    it.close()
                if kept:
                    return

    def _decode(self, id_list: list[int], temperature: float, top_k: int, top_p: float, max_new_tokens: int,
                seed: int, trace: bool) -> Iterator[dict]:
        """One attempt from the prompt: step_trace (when `trace`), the steps, done."""
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        past, cur, out_ids, text, t0 = None, torch.tensor([id_list]), [], "", time.perf_counter()
        for i in range(max_new_tokens):
            first = i == 0
            out = self._forward(trace=first and trace, input_ids=cur, past_key_values=past,
                                use_cache=True, logits_to_keep=1)
            past = out.past_key_values
            logits = out.logits[0, -1].float()
            probs, next_id, nucleus = self._sample(logits, temperature, top_p, gen)
            # one stable ordering decides both the top-k list and the chosen token's rank,
            # so ties at the boundary cannot put a rank <= top_k token outside `top`
            order = torch.argsort(probs, descending=True, stable=True)
            topi = order[: min(top_k, probs.numel())]
            rank = int((order == next_id).nonzero(as_tuple=True)[0][0]) + 1
            if first and trace and (getattr(out, "last_position_trace", None) is not None or
                                    (getattr(out, "hidden_states", None) is not None and getattr(out, "attentions", None) is not None)):
                # the whole calculation behind the first token, from the same forward pass that sampled it
                yield {"event": "step_trace", "data": self._step_trace(
                    id_list, out, logits, probs, order, next_id, rank, temperature, top_p, top_k, nucleus)}
            out_ids.append(next_id)
            text = self.tok.decode(out_ids, skip_special_tokens=True)
            yield {"event": "step", "data": {
                "i": i,
                "top": [{**self._tok_info(int(t)), "logit": round(float(logits[t]), 4), "prob": round(float(probs[t]), 6)} for t in topi],
                "chosen": {**self._tok_info(next_id), "logit": round(float(logits[next_id]), 4),
                           "prob": round(float(probs[next_id]), 6), "rank": rank, "is_eos": next_id in self.eos_ids},
                "stats": {"logsumexp": round(float(torch.logsumexp(logits / max(temperature, 1e-6), 0)), 4),
                          "max_logit": round(float(logits.max()), 4), "min_logit": round(float(logits.min()), 4),
                          "vocab": int(logits.numel()), "temperature": temperature,
                          "nucleus_size": nucleus["size"], "nucleus_mass": nucleus["mass"]},
                "text_so_far": text,
            }}
            if next_id in self.eos_ids:
                break
            cur = torch.tensor([[next_id]])
        yield {"event": "done", "data": {
            "model": LOCAL_MODEL_NAME, "text": text, "steps": len(out_ids),
            "finish_reason": "eos" if out_ids and out_ids[-1] in self.eos_ids else "length",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }}


@lru_cache(maxsize=1)
def get_local_generator() -> LocalGenerator:
    return LocalGenerator()
