"""Build the JSON trace the front end animates. Real numbers only; see docs/TRACE_SCHEMA.md."""
from __future__ import annotations

import hashlib
import json
import mmap
import os
import time
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np

from .encoder import MAX_TOKENS, MODEL_NAME, Encoder, cosine_pieces, get_encoder

ROOT = Path(__file__).resolve().parents[2]
REFERENCES_PATH = Path(os.environ.get("LLMDEMO_REFERENCES", ROOT / "data" / "references.json"))
DIMS_SHOWN = 8
MAX_REFERENCES = 48  # the trace carries the closest 48 FAQ entries (n_references says how many the bank holds)
ENCODER_NAME = MODEL_NAME
LITE_RUNTIME = os.environ.get("LLMDEMO_RUNTIME", "torch") == "lite"
THRESHOLD = 0.5  # emotion: a label is selected when its sigmoid probability reaches this
# FAQ: when the best cosine reaches this gate, the reply model receives the closest phrasing of each topic among the
# MAX_REFERENCES entries as reference (backend/llmdemo/hosted_reply.py reads it from here)
REFERENCE_GATE = 0.5
TRACE_VERSION = 1


def fl(x, nd: int = 4) -> float:
    return float(round(float(x), nd))


def lst(v, nd: int = 4) -> list[float]:
    return [fl(x, nd) for x in np.asarray(v, dtype=np.float64).ravel()]


def preview(v: np.ndarray, k: int = DIMS_SHOWN) -> dict:
    return {"first": lst(v[:k]), "norm": fl(np.linalg.norm(v))}


def token_dict(t) -> dict:
    return {
        "index": t.index, "id": t.id, "piece": t.piece, "text": t.text,
        "leading_space": t.leading_space, "is_special": t.is_special, "position_id": t.position_id,
    }


class _Entries(Sequence):
    """The bank's entries as {id, group, text, answer} dicts, built on demand (a bank may hold 500,000 phrasings)."""

    def __init__(self, bank: "ReferenceBank"):
        self._bank = bank

    def __len__(self) -> int:
        return len(self._bank.texts)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self._bank.entry(j) for j in range(*i.indices(len(self)))]
        return self._bank.entry(i)


class LearnedFull(Exception):
    """learn() was asked for a new entry while the taught entries already number the limit."""


class ReferenceBank:
    """The FAQ bank: one entry per phrasing, in file order ({topic}-1, {topic}-2, ...; a topic has one or more).

    Ranking uses the unit-length phrasing vectors as a float16 matrix (1.5 KB per phrasing), cached on disk next to the
    bank file (backend/scripts/build_faq_cache.py builds it ahead of time) and memory-mapped. Cosines come from float32
    products over CHUNK_ROWS rows at a time; the rows the trace shows are then recomputed exactly (float32 vectors from
    the encoder), so every printed number is what the full float32 computation gives.

    Taught entries (learn(), POST /api/teach) follow the file's entries: topic learned-<n>, one phrasing learned-<n>-1.
    Their unit rows live in memory only (self.learned_unit); the cache file is never rewritten, and a restart forgets
    them."""

    CACHE_FORMAT = "mean_static-unit-float16-v2"  # change it when the cached vectors are computed differently
    CHUNK_ROWS = 512 if LITE_RUNTIME else 32_768  # compact runtime: <1 MiB scratch per product
    # A float16 unit row moves a cosine by at most 2^-11 (each component rounds by that much relatively; Cauchy-Schwarz),
    # 3e-5 measured. Entries within MARGIN of the cut are recomputed exactly, so the kept rows are exactly the closest.
    MARGIN = 1e-3

    def __init__(self, enc: Encoder, path: Path = REFERENCES_PATH):
        self.enc = enc
        self.path = Path(path)
        raw = self.path.read_bytes()
        data = json.loads(raw)
        # the cosine under which no FAQ entry is used (the match line); a number in the data file so it is visible
        default_threshold = 0.85 if LITE_RUNTIME else data["match_threshold"]
        self.threshold = float(os.environ.get("LLMDEMO_MATCH_THRESHOLD", default_threshold))
        if not np.isfinite(self.threshold) or not 0 <= self.threshold <= 1:
            raise ValueError("the FAQ match threshold must be between zero and one")
        self.topic_ids, self.answers, self.texts = [], [], []
        topic_of, k_of = [], []
        for t, topic in enumerate(data["topics"]):
            self.topic_ids.append(topic["id"])
            self.answers.append(topic["answer"])
            for k, question in enumerate(topic["questions"], start=1):
                self.texts.append(question)
                topic_of.append(t)
                k_of.append(k)
        del data
        self.topic_of = np.asarray(topic_of, dtype=np.int32)
        self.k_of = np.asarray(k_of, dtype=np.int32)
        self.items = _Entries(self)
        identity = getattr(enc, "cache_fingerprint", ENCODER_NAME)
        self.digest = hashlib.sha1(raw + f"|{identity}|{self.CACHE_FORMAT}".encode()).hexdigest()
        self.cache_stem = f"{self.path.stem}-lite" if LITE_RUNTIME else self.path.stem
        del raw
        self.unit = self._unit_matrix()  # float16, memory-mapped; row i belongs to entry i
        self._release_cache_pages()
        # the file's entries end here; taught entries are rows n_file, n_file + 1, ... with their unit rows in memory
        self.n_file, self._n_file_topics = len(self.texts), len(self.topic_ids)
        self._file_topic_of, self._file_k_of = self.topic_of, self.k_of
        self.learned_unit = np.zeros((0, self.enc.hidden), dtype=np.float16)

    @property
    def n_learned(self) -> int:
        return len(self.texts) - self.n_file

    def learn(self, question: str, answer: str, limit: int | None = None) -> dict:
        """Add a taught entry, or replace the answer of the taught entry whose question is the same (case and spacing
        aside). Both texts are trimmed and their runs of whitespace collapsed. Raises LearnedFull when a new entry is
        needed and `limit` taught entries exist. Holds the encoder lock, which every ranking holds, so no ranking sees
        a half-added row; `texts` grows last because its length is the bank's length."""
        question, answer = " ".join(question.split()), " ".join(answer.split())
        key = question.casefold()
        with self.enc.lock:
            for i in range(self.n_file, len(self.texts)):
                if self.texts[i].casefold() == key:
                    t = int(self.topic_of[i])
                    self.answers[t] = answer
                    return self._learned(t, i, replaced=True)
            if limit is not None and self.n_learned >= limit:
                raise LearnedFull
            vec = np.asarray(self.enc.mean_pool_static(question)[0], dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            if not np.isfinite(norm) or norm == 0:
                raise ValueError("the question has no vector to rank")
            t = len(self.topic_ids)
            self.topic_ids.append(f"learned-{self.n_learned + 1}")
            self.answers.append(answer)
            self.topic_of = np.append(self.topic_of, np.int32(t))
            self.k_of = np.append(self.k_of, np.int32(1))
            self.learned_unit = np.vstack([self.learned_unit, (vec / norm).astype(np.float16)[None]])
            self.texts.append(question)
            return self._learned(t, len(self.texts) - 1, replaced=False)

    def _learned(self, t: int, i: int, replaced: bool) -> dict:
        return {"id": self.topic_ids[t], "question": self.texts[i], "answer": self.answers[t], "replaced": replaced,
                "n_learned": self.n_learned, "n_references": len(self.texts)}

    def forget_learned(self) -> None:
        """Remove every taught entry; the bank is again exactly the file's (the tests call it in teardown)."""
        with self.enc.lock:
            del self.texts[self.n_file:]
            self.topic_of, self.k_of = self._file_topic_of, self._file_k_of
            del self.topic_ids[self._n_file_topics:], self.answers[self._n_file_topics:]
            self.learned_unit = self.learned_unit[:0]

    def entry(self, i: int) -> dict:
        t = int(self.topic_of[i])
        return {"id": f"{self.topic_ids[t]}-{int(self.k_of[i])}", "group": self.topic_ids[t], "text": self.texts[i],
                "answer": self.answers[t]}

    def vec(self, i: int) -> np.ndarray:
        """Entry i's exact vector: the mean of its static word rows (float32), as the trace shows it."""
        return self.enc.mean_pool_static(self.texts[i])[0]

    def cache_files(self) -> tuple[Path, Path]:
        cache = self.path.parent / ".cache"
        return cache / f"{self.cache_stem}-{self.digest}.npy", cache / f"{self.cache_stem}-{self.digest}.json"

    def _unit_matrix(self) -> np.ndarray:
        """The unit phrasing vectors from .cache/<stem>-<sha1>.npy next to the bank file (ids and phrasings beside it in
        <stem>-<sha1>.json). The sha1 covers the file, the encoder and the format, so a cache is used only for exactly
        the file it was built from; otherwise the vectors are encoded again (written chunk by chunk, so building never
        holds the whole matrix) and older caches of the same file removed."""
        npy, ids = self.cache_files()
        shape = (len(self.texts), self.enc.hidden)
        if npy.is_file():
            unit = np.load(npy, mmap_mode="r")
            if unit.shape == shape and unit.dtype == np.float16:
                return unit
        cache = npy.parent
        cache.mkdir(exist_ok=True)
        if not (cache / ".gitignore").exists():
            (cache / ".gitignore").write_text("*\n")  # derived data: never committed
        tmp = npy.with_name(f"{npy.name}.{os.getpid()}.tmp")  # whole files only: another process may be reading
        out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=shape)
        for start in range(0, shape[0], self.CHUNK_ROWS):
            block = np.stack([self.enc.mean_pool_static(t)[0] for t in self.texts[start:start + self.CHUNK_ROWS]])
            out[start:start + len(block)] = (block / np.linalg.norm(block, axis=1, keepdims=True)).astype(np.float16)
        out.flush()
        del out
        os.replace(tmp, npy)
        tmp = ids.with_name(f"{ids.name}.{os.getpid()}.tmp")
        with open(tmp, "w") as f:
            f.write("[")
            for i in range(shape[0]):
                f.write(("," if i else "") + json.dumps([self.entry(i)["id"], self.texts[i]], ensure_ascii=False))
            f.write("]")
        os.replace(tmp, ids)
        for old in cache.glob(f"{self.cache_stem}-*"):
            if not LITE_RUNTIME and old.name.startswith(f"{self.path.stem}-lite-"):
                continue  # retain the other runtime's cache
            if old.name not in (npy.name, ids.name):
                old.unlink()
        return np.load(npy, mmap_mode="r")

    def _release_cache_pages(self) -> None:
        """Keep Linux's read-only FAQ page cache from crowding out the models.

        These are advisory eviction hints, not changes to the stored vectors.
        The compact service serializes inference, and every scoring block is a
        float32 copy before its underlying read-only pages are released.
        """
        if not LITE_RUNTIME or not hasattr(os, "posix_fadvise"):
            return
        mapping = getattr(self.unit, "_mmap", None)
        if mapping is None or not hasattr(mapping, "madvise"):
            return
        try:
            mapping.madvise(mmap.MADV_DONTNEED)
            with self.cache_files()[0].open("rb") as cache:
                os.posix_fadvise(cache.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass  # unsupported hints do not change scoring or cache validity

    def scores(self, units: np.ndarray) -> np.ndarray:
        """Approximate cosines in bounded chunks; selected rows are recomputed exactly. The memory-mapped rows come in
        chunks, then the taught rows (at most a few hundred, in memory) in one product."""
        units = np.atleast_2d(np.asarray(units, dtype=np.float32))
        learned = self.learned_unit
        out = np.empty((units.shape[0], self.n_file + len(learned)), dtype=np.float32)
        try:
            for block_index, start in enumerate(range(0, self.n_file, self.CHUNK_ROWS)):
                block = self.unit[start:start + self.CHUNK_ROWS].astype(np.float32)
                out[:, start:start + len(block)] = units @ block.T
                if LITE_RUNTIME and block_index % 16 == 15:
                    self._release_cache_pages()
        finally:
            self._release_cache_pages()
        out[:, self.n_file:] = units @ learned.astype(np.float32).T
        return out

    def public(self, offset: int = 0, limit: int | None = None) -> list[dict]:
        end = len(self.texts) if limit is None else offset + limit
        return self.items[offset:end]

    def _exact_rows(self, qvec: np.ndarray, fast: np.ndarray, n_keep: int, k_terms: int) -> tuple[list[dict], dict]:
        """The n_keep closest entries by the printed cosine, computed exactly. On equal printed cosines a taught entry
        comes before a file entry (the newest knowledge wins a tie); otherwise ties keep file order. Every entry the cut
        could still reach (approximate cosine within MARGIN of the n_keep-th) is recomputed; no other one can reach it.
        Rows of taught entries carry "learned": true; other rows have no such key."""
        cut = -np.partition(-fast, n_keep - 1)[n_keep - 1]
        rows, vecs = [], {}
        for j in np.flatnonzero(fast >= cut - self.MARGIN):  # in file order
            j = int(j)
            it = self.entry(j)
            vec = vecs[j] = self.vec(j)
            cp = cosine_pieces(qvec, vec, k=k_terms)
            rows.append({
                "id": it["id"], "text": it["text"], "group": it["group"], "answer": it["answer"],
                "first": lst(vec[:DIMS_SHOWN]), "norm": fl(cp["norm_b"]), "_row": j,
                "dot": fl(cp["dot"]), "cos": fl(cp["cos"]),
                "terms": [[fl(a), fl(b), fl(ab, 6)] for a, b, ab in cp["terms"]],
                **({"learned": True} if j >= self.n_file else {}),
            })
        # stable: equal printed cosines put taught entries first, then keep file order
        rows.sort(key=lambda r: (-r["cos"], r["_row"] < self.n_file))
        return rows[:n_keep], vecs

    def best_many(self, qvecs: list[np.ndarray], batch: int = 16) -> list[dict]:
        """The closest entry of each query, exactly as similarity() finds it: for checking a large bank quickly."""
        out = []
        for start in range(0, len(qvecs), batch):
            part = [np.asarray(q, dtype=np.float32) for q in qvecs[start:start + batch]]
            units = np.stack([q / (np.linalg.norm(q) or np.float32(1.0)) for q in part])
            for q, fast in zip(part, self.scores(units)):
                row = self._exact_rows(q, fast, 1, 0)[0][0]
                row.pop("_row")
                out.append(row)
        return out

    def similarity(self, qvec: np.ndarray, k_terms: int = DIMS_SHOWN) -> dict:
        # every cosine from one (chunked) matrix product, to find the closest entries; the shown numbers are then
        # computed exactly for those alone, so the kept entries and their order are exactly those of sorting the whole
        # bank by the printed cosine (ties in file order)
        q = np.asarray(qvec, dtype=np.float32)
        fast = self.scores(q / (np.linalg.norm(q) or np.float32(1.0)))[0]
        rows, vecs = self._exact_rows(qvec, fast, min(MAX_REFERENCES, len(self.texts)), k_terms)
        # the drawings use the same entries the list shows, in file order
        shown = sorted(r.pop("_row") for r in rows)
        row_of = {self.entry(j)["id"]: j for j in shown}
        # 2-D shadow of the 768-D vectors for drawing arrows: PCA over query + references
        M = np.stack([qvec] + [vecs[j] for j in shown])
        C = M - M.mean(axis=0)
        _, S, Vt = np.linalg.svd(C, full_matrices=False)
        proj = C @ Vt[:2].T
        for axis in (0, 1):  # deterministic orientation: first reference positive on both axes
            if proj[1, axis] < 0:
                proj[:, axis] *= -1
        explained = (S[:2] ** 2) / float((S ** 2).sum())
        # exact plane: span(a, b_best). The angle between a and the best reference is exact here;
        # every other reference is its true shadow onto this plane.
        u1 = qvec / (np.linalg.norm(qvec) or 1.0)
        u2, n2 = None, 0.0
        # second axis: the best reference made orthogonal to a; if the best is parallel to a (cos = 1,
        # e.g. the query is itself in the bank) use the next reference, and finally a PCA axis, always orthogonalised
        candidates = [vecs[row_of[r["id"]]] for r in rows[:3]] + [Vt[1]]
        for cand in candidates:
            u2 = cand - float(cand @ u1) * u1
            n2 = float(np.linalg.norm(u2))
            if n2 > 1e-6:
                break
        u2 = u2 / n2
        ab = lambda v: [fl(float(v @ u1)), fl(float(v @ u2))]
        projection_ab = {"kind": "span_ab", "best": rows[0]["id"], "query": ab(qvec),
                         "refs": [{"id": self.entry(j)["id"], "xy": ab(vecs[j])} for j in shown]}
        return {
            "method": "mean_static",
            "query": preview(qvec),
            "references": rows,
            "n_references": len(self.texts),
            "best": rows[0]["id"],
            "threshold": fl(self.threshold),
            "matched": bool(rows[0]["cos"] >= self.threshold),
            "reference_gate": REFERENCE_GATE,
            "n_topics": len({r["group"] for r in rows}),
            "projection": {
                "kind": "pca2", "explained": lst(explained, 3),
                "query": lst(proj[0]),
                "refs": [{"id": self.entry(j)["id"], "xy": lst(proj[k + 1])} for k, j in enumerate(shown)],
            },
            "projection_ab": projection_ab,
        }


@lru_cache(maxsize=1)
def get_bank() -> ReferenceBank:
    return ReferenceBank(get_encoder())


def build_trace(text: str, enc: Encoder | None = None, bank: ReferenceBank | None = None,
                include_attention: bool = True) -> dict:
    enc = enc or get_encoder()
    bank = bank or get_bank()
    with enc.lock:  # one trace at a time: the tokenizer is not thread-safe, and timing excludes the wait
        return _build_trace(text, enc, bank, include_attention)


def _build_trace(text: str, enc: Encoder, bank: ReferenceBank, include_attention: bool) -> dict:
    t0 = time.perf_counter()
    tr = enc.forward(text)
    T = len(tr.ids)
    n_full = enc.count_tokens(text)  # before the 64-token cut, <s> and </s> included
    truncated = n_full > MAX_TOKENS

    # other rows of E to draw the big table with: familiar words that are not in this input
    familiar = ["Ġthe", "Ġcat", "Ġhappy", "Ġmath", "Ġmusic", "Ġwater", "Ġcity", "Ġdog", "Ġbook", "Ġgreen"]
    sample_ids = []
    for piece in familiar:
        tid = enc.tok.convert_tokens_to_ids(piece)
        if isinstance(tid, int) and tid != enc.tok.unk_token_id and tid not in tr.ids and tid not in sample_ids:
            sample_ids.append(int(tid))
        if len(sample_ids) == 6:
            break
    sample_ids.sort()

    layers = []
    for l in range(enc.num_layers):
        h = tr.hidden_states[l + 1]
        layers.append({
            "index": l,
            "attention": np.round(tr.attentions[l].astype(np.float64), 3).tolist() if include_attention else None,
            "out": [preview(h[t]) for t in range(T)],
            "cos_to_input": [fl(cosine_pieces(enc.E[tr.ids[t]], h[t])["cos"]) for t in range(T)],
        })

    mean_vec, pooled = enc.mean_pool_static(text)
    sim = bank.similarity(mean_vec)

    order = [int(i) for i in np.argsort(-tr.p)]
    top = [{"label": enc.labels[i], "z": fl(tr.z[i]), "p": fl(tr.p[i])} for i in order]
    partial = []
    for i in order[:5]:
        w, x = enc.W_out[i], tr.dense_out
        terms = [[fl(w[j]), fl(x[j]), fl(w[j] * x[j], 6)] for j in range(DIMS_SHOWN)]
        rest = float(w @ x) - float(sum(w[j] * x[j] for j in range(DIMS_SHOWN)))
        partial.append({"label": enc.labels[i], "terms": terms, "rest": fl(rest), "bias": fl(enc.b_out[i]), "z": fl(tr.z[i])})

    emotion = {
        "labels": enc.labels,
        "threshold": THRESHOLD,
        "cls": {**preview(tr.cls), "full": lst(tr.cls)},
        "dense": {
            "W_shape": [enc.hidden, enc.hidden],
            "W_first": [lst(enc.W_dense[r, :DIMS_SHOWN]) for r in range(DIMS_SHOWN)],
            "b_first": lst(enc.b_dense[:DIMS_SHOWN]),
            "pre_first": lst(tr.dense_pre[:DIMS_SHOWN]),
            "out": {**preview(tr.dense_out), "full": lst(tr.dense_out)},
        },
        "out_proj": {
            "W_shape": [len(enc.labels), enc.hidden],
            "W_first": [lst(enc.W_out[r, :DIMS_SHOWN]) for r in range(len(enc.labels))],
            "b": lst(enc.b_out),
        },
        "z": lst(tr.z), "p": lst(tr.p), "top": top, "partial_sums": partial,
        "selected": [enc.labels[i] for i in range(len(enc.labels)) if tr.p[i] >= THRESHOLD],
    }

    return {
        "version": TRACE_VERSION,
        "input": {"text": text, "truncated": truncated, "max_tokens": MAX_TOKENS, "n_tokens_full": n_full},
        "model": {
            "encoder": ENCODER_NAME, "hidden": enc.hidden, "layers": enc.num_layers, "heads": enc.num_heads,
            **({"quantization": enc.quantization} if hasattr(enc, "quantization") else {}),
            "vocab": enc.vocab_size, "labels": enc.labels, "padding_idx": enc.padding_idx,
        },
        "tokens": [token_dict(t) for t in tr.tokens],
        "embedding": {
            "dims_shown": DIMS_SHOWN,
            "E_shape": [enc.vocab_size, enc.hidden], "P_shape": list(enc.P.shape),
            "word": [preview(v) for v in tr.word_emb],
            "position": [preview(v) for v in tr.pos_emb],
            "type": preview(tr.type_emb),
            "sum": [preview(v) for v in tr.emb_sum],
            "out": [preview(v) for v in tr.emb_out],
            "layer_norm": {
                "eps": enc.ln_eps, "gamma_first": lst(enc.ln_w[:DIMS_SHOWN]), "beta_first": lst(enc.ln_b[:DIMS_SHOWN]),
                # per token: mean and spread of its 768 summed components, the two numbers LayerNorm subtracts and divides by
                "per_token": [{"mu": fl(v.mean()), "sigma": fl(float(np.sqrt(v.var() + enc.ln_eps)))} for v in tr.emb_sum],
            },
            "sample_rows": [{"id": i, "piece": enc.tok.convert_ids_to_tokens(i), "first": lst(enc.E[i][:DIMS_SHOWN])} for i in sample_ids],
        },
        "layers": layers,
        "sentence": {
            "cls": {**preview(tr.cls), "full": lst(tr.cls)},
            "mean_static": {**preview(mean_vec), "full": lst(mean_vec), "pooled_token_indices": [t.index for t in pooled]},
        },
        "similarity": sim,
        "emotion": emotion,
        "timing": {"encoder_ms": fl((time.perf_counter() - t0) * 1000, 1)},
    }
