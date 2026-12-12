"""Encoder: SamLowe/roberta-base-go_emotions with every intermediate number exposed.

This is the exact model the capstone slides used: the embedding rows printed on
slides 3 and 13 match this checkpoint's word-embedding matrix to the last digit.
Everything the front end animates is computed here from the real weights.
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = Path(
    os.environ.get("LLMDEMO_ENCODER_DIR", ROOT / "models" / "roberta-base-go_emotions")
)
MODEL_NAME = "SamLowe/roberta-base-go_emotions"
MAX_TOKENS = 64  # hard cap on encoder input length (incl. <s> and </s>)


def _np(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().to(torch.float32).numpy()


@dataclass
class Token:
    index: int
    id: int
    piece: str            # raw byte-level BPE piece, e.g. "Ġlove"
    text: str             # decoded text without the leading space, e.g. "love"
    leading_space: bool   # True when the piece starts with Ġ (a word boundary)
    is_special: bool      # <s>, </s>, <pad>, <unk>
    position_id: int      # RoBERTa position id (starts at padding_idx + 1 = 2)


@dataclass
class ForwardTrace:
    text: str
    ids: list[int]
    tokens: list[Token]
    word_emb: np.ndarray       # (T, 768) rows of E selected by token id
    pos_emb: np.ndarray        # (T, 768) rows of P selected by position id
    type_emb: np.ndarray       # (768,) token-type row 0 (identical for every token)
    emb_sum: np.ndarray        # (T, 768) word + position + type, before LayerNorm
    emb_out: np.ndarray        # (T, 768) after LayerNorm (= hidden_states[0])
    hidden_states: np.ndarray  # (13, T, 768) input embedding output + 12 layer outputs
    attentions: np.ndarray     # (12, 12, T, T) softmax weights; rows are queries
    cls: np.ndarray            # (768,) final hidden state of <s>, what the head reads
    dense_pre: np.ndarray      # (768,) W_dense @ cls + b_dense
    dense_out: np.ndarray      # (768,) tanh(dense_pre)
    z: np.ndarray              # (28,) logits = W_out @ dense_out + b_out
    p: np.ndarray              # (28,) sigmoid(z), one independent probability per label


class Encoder:
    def __init__(self, model_dir: Path | str = DEFAULT_MODEL_DIR):
        self.model_dir = Path(model_dir)
        # the fast tokenizer's truncation setting is shared mutable state: two threads tokenizing at
        # once raise "Already borrowed". Every caller that touches self.tok holds this lock.
        self.lock = threading.RLock()
        self.tok = AutoTokenizer.from_pretrained(self.model_dir)
        # eager attention so output_attentions returns the real softmax weights
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_dir, attn_implementation="eager"
        ).eval()
        cfg = self.model.config
        self.labels: list[str] = [cfg.id2label[i] for i in range(cfg.num_labels)]
        self.num_layers: int = cfg.num_hidden_layers
        self.num_heads: int = cfg.num_attention_heads
        emb = self.model.roberta.embeddings
        self.padding_idx: int = emb.word_embeddings.padding_idx
        self.E = _np(emb.word_embeddings.weight)        # (50265, 768)
        self.P = _np(emb.position_embeddings.weight)    # (514, 768)
        self.T = _np(emb.token_type_embeddings.weight)  # (1, 768)
        self.ln_w = _np(emb.LayerNorm.weight)
        self.ln_b = _np(emb.LayerNorm.bias)
        self.ln_eps = float(emb.LayerNorm.eps)
        head = self.model.classifier
        self.W_dense = _np(head.dense.weight)   # (768, 768)
        self.b_dense = _np(head.dense.bias)     # (768,)
        self.W_out = _np(head.out_proj.weight)  # (28, 768)
        self.b_out = _np(head.out_proj.bias)    # (28,)
        self.vocab_size, self.hidden = self.E.shape

    # ---- tokenization -------------------------------------------------
    def encode_ids(self, text: str) -> list[int]:
        with self.lock:
            return self.tok(text, truncation=True, max_length=MAX_TOKENS)["input_ids"]

    def count_tokens(self, text: str) -> int:
        """Token count before truncation, <s> and </s> included."""
        with self.lock:
            return len(self.tok(text, verbose=False)["input_ids"])

    def position_ids(self, ids: list[int]) -> list[int]:
        """RoBERTa: positions count non-pad tokens, offset by padding_idx."""
        out, n = [], 0
        for i in ids:
            if i == self.padding_idx:
                out.append(self.padding_idx)
            else:
                n += 1
                out.append(n + self.padding_idx)
        return out

    def tokens(self, ids: list[int]) -> list[Token]:
        with self.lock:
            return self._tokens(ids)

    def _tokens(self, ids: list[int]) -> list[Token]:
        pieces = self.tok.convert_ids_to_tokens(ids)
        pos = self.position_ids(ids)
        specials = set(self.tok.all_special_ids)
        out = []
        for i, (tid, piece) in enumerate(zip(ids, pieces)):
            special = tid in specials
            if special:
                text, lead = piece, False
            else:
                decoded = self.tok.convert_tokens_to_string([piece])
                lead = decoded.startswith(" ")
                text = decoded[1:] if lead else decoded
            out.append(Token(i, int(tid), piece, text, lead, special, pos[i]))
        return out

    # ---- forward pass with everything exposed ---------------------------
    @torch.no_grad()
    def forward(self, text: str) -> ForwardTrace:
        with self.lock:
            enc = self.tok(text, return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
        out = self.model(**enc, output_hidden_states=True, output_attentions=True)
        ids = enc["input_ids"][0].tolist()
        toks = self.tokens(ids)
        hidden_states = np.stack([_np(h[0]) for h in out.hidden_states])  # (13, T, 768)
        attentions = np.stack([_np(a[0]) for a in out.attentions])        # (12, 12, T, T)
        pos = [t.position_id for t in toks]
        word_emb = self.E[ids]
        pos_emb = self.P[pos]
        type_emb = self.T[0]
        emb_sum = word_emb + pos_emb + type_emb
        emb_out = hidden_states[0]
        cls = hidden_states[-1][0]
        dense_pre = self.W_dense @ cls + self.b_dense
        dense_out = np.tanh(dense_pre)
        z = self.W_out @ dense_out + self.b_out
        z_model = _np(out.logits[0])
        if not np.allclose(z, z_model, atol=1e-3):
            raise RuntimeError(f"head reconstruction mismatch: {z[:4]} vs {z_model[:4]}")
        p = 1.0 / (1.0 + np.exp(-z))
        return ForwardTrace(
            text=text, ids=ids, tokens=toks, word_emb=word_emb, pos_emb=pos_emb,
            type_emb=type_emb, emb_sum=emb_sum, emb_out=emb_out,
            hidden_states=hidden_states, attentions=attentions, cls=cls,
            dense_pre=dense_pre, dense_out=dense_out, z=z, p=p,
        )

    # ---- slide-faithful sentence vector: mean of input token embeddings ----
    def mean_pool_static(self, text: str, include_special: bool = False):
        ids = self.encode_ids(text)
        all_toks = self.tokens(ids)
        # inputs made only of special tokens would average zero rows: fall back to all tokens
        toks = [t for t in all_toks if include_special or not t.is_special] or all_toks
        vec = self.E[[t.id for t in toks]].mean(axis=0)
        return vec, toks

    def layer_norm(self, x: np.ndarray) -> np.ndarray:
        mu = x.mean(-1, keepdims=True)
        var = x.var(-1, keepdims=True)
        return (x - mu) / np.sqrt(var + self.ln_eps) * self.ln_w + self.ln_b


def cosine_pieces(a: np.ndarray, b: np.ndarray, k: int = 4) -> dict:
    dot = float(a @ b)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return {
        "dot": dot, "norm_a": na, "norm_b": nb,
        "norm_a_sq": na * na, "norm_b_sq": nb * nb,
        "cos": dot / (na * nb) if na and nb else 0.0,
        "terms": [[float(a[i]), float(b[i]), float(a[i] * b[i])] for i in range(min(k, len(a)))],
    }


@lru_cache(maxsize=1)
def get_encoder() -> Encoder:
    return Encoder()
