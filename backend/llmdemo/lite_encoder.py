"""Small GoEmotions encoder with an inspectable, bounded NumPy forward pass.

This is the trained MiniLMv2 RoBERTa checkpoint, with row-wise int8 stored
weights. Lookup rows and projections are dequantized to float32 as needed. The
trace contains the values from this very forward pass, including attention;
neither PyTorch nor Transformers is needed by the deployed runtime.
"""
from __future__ import annotations

import math
import os
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .lite_tokenizer import TokenizerAdapter
from .lite_weights import QUANTIZATION_FORMAT, WeightStore

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = Path(
    os.environ.get("LLMDEMO_ENCODER_DIR", ROOT / "models" / "lite-minilm")
)
MODEL_NAME = "minuva/MiniLMv2-goemotions-v2"
MODEL_REVISION = "3e59ad6fd4ae23daec0df463e2734d8ddf0039a8"
CACHE_FINGERPRINT = f"{MODEL_NAME}@{MODEL_REVISION}:{QUANTIZATION_FORMAT}"
MAX_TOKENS = 64


@dataclass
class Token:
    index: int
    id: int
    piece: str
    text: str
    leading_space: bool
    is_special: bool
    position_id: int


@dataclass
class ForwardTrace:
    text: str
    ids: list[int]
    tokens: list[Token]
    word_emb: np.ndarray
    pos_emb: np.ndarray
    type_emb: np.ndarray
    emb_sum: np.ndarray
    emb_out: np.ndarray
    hidden_states: np.ndarray
    attentions: np.ndarray
    cls: np.ndarray
    dense_pre: np.ndarray
    dense_out: np.ndarray
    z: np.ndarray
    p: np.ndarray


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray,
                eps: float) -> np.ndarray:
    centered = x - x.mean(axis=-1, keepdims=True)
    variance = np.mean(centered * centered, axis=-1, keepdims=True)
    return centered / np.sqrt(variance + eps) * weight + bias


def _gelu(x: np.ndarray) -> np.ndarray:
    """Exact erf GELU; bounded activations avoid a SciPy runtime dependency."""
    scaled = x * np.float32(1.0 / math.sqrt(2.0))
    erf = np.fromiter((math.erf(float(value)) for value in scaled.flat),
                      dtype=np.float32, count=x.size).reshape(x.shape)
    return (x * np.float32(0.5)) * (np.float32(1.0) + erf)


def _softmax(x: np.ndarray) -> np.ndarray:
    values = np.exp(x - x.max(axis=-1, keepdims=True))
    return values / values.sum(axis=-1, keepdims=True)


class Encoder:
    def __init__(self, model_dir: Path | str = DEFAULT_MODEL_DIR):
        self.model_dir = Path(model_dir)
        self.lock = threading.RLock()
        self.tok = TokenizerAdapter(self.model_dir)
        self.weights = WeightStore(self.model_dir)
        cfg = self.config = self.weights.config
        self.metadata = dict(self.weights.metadata)
        self.quantization = "int8"
        self.cache_fingerprint = (
            f"{self.metadata['model_id']}@{self.metadata['revision']}:"
            f"{self.metadata['quantization']}"
        )
        self.metadata["cache_fingerprint"] = self.cache_fingerprint
        if (cfg.get("model_type") != "roberta"
                or cfg.get("hidden_act") != "gelu"
                or cfg.get("position_embedding_type", "absolute") != "absolute"):
            raise ValueError("the lightweight encoder requires RoBERTa with exact GELU and absolute positions")
        self.labels = [cfg["id2label"][str(i)] for i in range(len(cfg["id2label"]))]
        self.num_layers = int(cfg["num_hidden_layers"])
        self.num_heads = int(cfg["num_attention_heads"])
        self.padding_idx = int(cfg["pad_token_id"])
        self.E = self.weights["roberta.embeddings.word_embeddings.weight"]
        self.P = self.weights["roberta.embeddings.position_embeddings.weight"]
        self.T = self.weights["roberta.embeddings.token_type_embeddings.weight"]
        self.ln_w = self.weights["roberta.embeddings.LayerNorm.weight"]
        self.ln_b = self.weights["roberta.embeddings.LayerNorm.bias"]
        self.ln_eps = float(cfg["layer_norm_eps"])
        # These two small matrices are exposed to the frontend's head arithmetic.
        # Together they use less than 0.7 MB; the vocabulary table stays mapped.
        self.W_dense = self.weights["classifier.dense.weight"][:]
        self.b_dense = self.weights["classifier.dense.bias"]
        self.W_out = self.weights["classifier.out_proj.weight"][:]
        self.b_out = self.weights["classifier.out_proj.bias"]
        self.vocab_size, self.hidden = self.E.shape
        if self.hidden % self.num_heads:
            raise ValueError("encoder hidden size must divide evenly into attention heads")
        self.head_dim = self.hidden // self.num_heads

    def encode_ids(self, text: str) -> list[int]:
        with self.lock:
            return self.tok(text, truncation=True, max_length=MAX_TOKENS)["input_ids"]

    def count_tokens(self, text: str) -> int:
        with self.lock:
            return len(self.tok(text)["input_ids"])

    def position_ids(self, ids: list[int]) -> list[int]:
        out, n = [], 0
        for tid in ids:
            if tid == self.padding_idx:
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
        positions = self.position_ids(ids)
        specials = set(self.tok.all_special_ids)
        result = []
        for i, (tid, piece) in enumerate(zip(ids, pieces)):
            special = tid in specials
            if special:
                text, leading_space = piece, False
            else:
                decoded = self.tok.convert_tokens_to_string([piece])
                leading_space = decoded.startswith(" ")
                text = decoded[1:] if leading_space else decoded
            result.append(Token(i, int(tid), piece, text, leading_space, special, positions[i]))
        return result

    def _linear(self, x: np.ndarray, prefix: str) -> np.ndarray:
        return self.weights[prefix + ".weight"].matmul(x) + self.weights[prefix + ".bias"]

    def _norm(self, x: np.ndarray, prefix: str) -> np.ndarray:
        return _layer_norm(x, self.weights[prefix + ".weight"],
                           self.weights[prefix + ".bias"], self.ln_eps)

    def forward(self, text: str) -> ForwardTrace:
        with self.lock:
            ids = self.encode_ids(text)
            tokens = self._tokens(ids)
            positions = [token.position_id for token in tokens]
            word_emb = self.E[ids]
            pos_emb = self.P[positions]
            type_emb = self.T[0]
            emb_sum = word_emb + pos_emb + type_emb
            emb_out = self.layer_norm(emb_sum)
            hidden = np.empty((self.num_layers + 1, len(ids), self.hidden), dtype=np.float32)
            attentions = np.empty((self.num_layers, self.num_heads, len(ids), len(ids)), dtype=np.float32)
            hidden[0] = emb_out
            x = emb_out
            for layer in range(self.num_layers):
                prefix = f"roberta.encoder.layer.{layer}"
                projections = []
                for name in ("query", "key", "value"):
                    projected = self._linear(x, f"{prefix}.attention.self.{name}")
                    projections.append(projected.reshape(len(ids), self.num_heads, self.head_dim).transpose(1, 0, 2))
                query, key, value = projections
                # The encoder has bidirectional attention. A single unpadded
                # tokenizer result has an all-ones mask, as in the HF model.
                scores = np.matmul(query, key.transpose(0, 2, 1)) / np.float32(math.sqrt(self.head_dim))
                attention = _softmax(scores)
                attentions[layer] = attention
                context = np.matmul(attention, value).transpose(1, 0, 2).reshape(len(ids), self.hidden)
                attention_output = self._linear(context, f"{prefix}.attention.output.dense")
                x = self._norm(x + attention_output, f"{prefix}.attention.output.LayerNorm")
                intermediate = _gelu(self._linear(x, f"{prefix}.intermediate.dense"))
                layer_output = self._linear(intermediate, f"{prefix}.output.dense")
                x = self._norm(x + layer_output, f"{prefix}.output.LayerNorm")
                hidden[layer + 1] = x
            cls = hidden[-1, 0]
            dense_pre = self.W_dense @ cls + self.b_dense
            dense_out = np.tanh(dense_pre)
            z = self.W_out @ dense_out + self.b_out
            p = np.float32(1.0) / (np.float32(1.0) + np.exp(-z))
            return ForwardTrace(
                text=text, ids=ids, tokens=tokens, word_emb=word_emb, pos_emb=pos_emb,
                type_emb=type_emb, emb_sum=emb_sum, emb_out=emb_out,
                hidden_states=hidden, attentions=attentions, cls=cls,
                dense_pre=dense_pre, dense_out=dense_out, z=z, p=p,
            )

    def mean_pool_static(self, text: str, include_special: bool = False):
        ids = self.encode_ids(text)
        all_tokens = self.tokens(ids)
        tokens = [token for token in all_tokens if include_special or not token.is_special] or all_tokens
        vector = self.E[[token.id for token in tokens]].mean(axis=0)
        return vector, tokens

    def layer_norm(self, x: np.ndarray) -> np.ndarray:
        return _layer_norm(x, self.ln_w, self.ln_b, self.ln_eps)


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
