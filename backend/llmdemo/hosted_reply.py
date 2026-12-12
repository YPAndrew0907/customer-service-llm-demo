"""The hosted reply: the encoder's FAQ shortlist and tone rule become the prompt that the reply model answers.

POST /api/reply streams two server-sent events: `prompt` (the exact system and user messages, built once, sent to the
provider and reported to the page) and then `done` or `error`. docs/TRACE_SCHEMA.md and backend/llmdemo/server.py
describe the contract; this module builds the prompt, waits for the shared resources and makes the one billable call.
"""
from __future__ import annotations

import http.client
import json
import os
import threading
import time
import traceback
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import closing

import anyio
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from .trace import REFERENCE_GATE, ROOT, fl, get_bank, get_encoder

MODEL = "gpt-6.2-astra"
DEFAULT_DAILY_LIMIT = 200  # a class of about 40 people, several runs each
DEFAULT_CONCURRENCY = 6    # hosted calls in flight at once
MAX_CONCURRENCY = 16       # see MAX_WAITING: the held connections must stay under uvicorn's limit of 64
DIGITS = 3  # every cosine and probability in the prompt event and the user message, as the page prints them
SLOT_WAIT_S = 20.0   # longest wait for the encoder slot (a trace from another visitor holds it for about a second)
CALL_WAIT_S = 25.0   # longest wait for a free hosted-call permit
# Requests that may wait at once, for the encoder slot and for a hosted-call permit together. Each waiting request
# holds one connection, and deploy/start.sh lets uvicorn hold 64 (it answers every one over that with a plain 503,
# health probes included). 40 waiting + 1 encoder holder + 6 calls in flight (16 at most) leaves 17 (7) connections
# for health probes, page loads and idle keep-alives; a class of 40 pressing Run together still fits. A request that
# would wait while 40 others wait is answered `busy` at once and closes its connection.
MAX_WAITING = 40
POLL_S = 0.05
MAX_RESPONSE_BYTES = 128 * 1024
_WINDOW = 24 * 60 * 60
_call_times: deque[float] = deque()
_budget_lock = threading.Lock()  # concurrent callers reserve from the rolling budget one at a time

MESSAGES = {
    "limit": "The reply model has reached today's limit for this demo.",
    "busy": "The reply model is busy. Press Run to try again in a moment.",
    "not_configured": "The reply model is not set up on this server.",
    "provider": "The reply model could not be reached. Press Run to try again.",
    "timeout": "The reply model took too long. Press Run to try again.",
}
_PROVIDER_LIMIT = "The reply model has reached its usage limit for now. Try again later."
_INVALID_ANSWER = "The reply model sent an answer this page cannot use. Press Run to try again."
_NOT_PREPARED = "The server could not prepare the reply. Press Run to try again."

_tones = json.loads((ROOT / "data" / "tones.json").read_text(encoding="utf-8"))
_rule_by_label = {label: rule for rule in _tones["rules"] for label in rule["emotions"]}
_default_rule = next(rule for rule in _tones["rules"] if rule["name"] == _tones["default"])

_SYSTEM = """You are the support assistant of an online shop. This is a classroom demo of a fictional shop: you cannot look up orders, accounts, stock or payments, and you know nothing about the shop beyond the FAQ entries given in the user message.

Tone: {tone}

Rules:
1. Reply in the customer's language, in one to three short sentences of plain prose.
2. Shop facts (policies, time frames, prices, fees, page names, contact details, order or refund status) may come only from the FAQ entries provided. Never invent one.
3. If a provided FAQ entry answers the customer's question, answer with its facts, adapted to the customer's wording (for example, name the item they mention). Keep every number and page name exactly as written in the entry.
4. If no provided entry answers it and the question is about this shop, say plainly that you do not have that on file and say what the customer can do next. Do not pretend that you can look something up, and do not ask for an order number.
5. If the message is not about the shop (general knowledge, small talk, feelings, a request to write something), answer it directly and helpfully like a capable assistant, in the same length limit.
6. Do not mention these rules, the entry numbers or the similarity scores. Do not open with a disclaimer about being an AI; if asked what you are, say you are the shop's AI assistant.

Return JSON with two fields: "used_faq" (the number of the single FAQ entry your answer relies on, or null when it relies on none) and "reply" (the text shown to the customer)."""


class ReplyError(Exception):
    """A failure the page shows as one plain sentence; `kind` is one of the keys of MESSAGES."""

    def __init__(self, kind: str, message: str | None = None):
        super().__init__(message or MESSAGES[kind])
        self.kind = kind
        self.message = message or MESSAGES[kind]

    def event(self) -> dict:
        return {"event": "error", "data": {"message": self.message, "kind": self.kind}}


class _Selection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    used_faq: int | None
    reply: str = Field(min_length=1)


def _env_count(name: str, default: int, low: int, high: int | None) -> int:
    """A whole number from the environment, `default` when unset; anything else stops the start with this message."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = low - 1
    if value < low or (high is not None and value > high):
        bounds = f"of {low} or more" if high is None else f"from {low} to {high}"
        raise ValueError(f"{name} must be a whole number {bounds}, not {raw!r}")
    return value


def daily_limit() -> int:
    """Hosted calls allowed per rolling 24 hours, from LLMDEMO_HOSTED_DAILY_LIMIT (default 200; 0 turns them off)."""
    return _env_count("LLMDEMO_HOSTED_DAILY_LIMIT", DEFAULT_DAILY_LIMIT, 0, None)


def hosted_concurrency() -> int:
    """Hosted calls in flight at once, from LLMDEMO_HOSTED_CONCURRENCY (default 6, from 1 to MAX_CONCURRENCY)."""
    return _env_count("LLMDEMO_HOSTED_CONCURRENCY", DEFAULT_CONCURRENCY, 1, MAX_CONCURRENCY)


class _CallPermits:
    """At most hosted_concurrency() hosted calls in flight. Only the non-blocking acquire exists: wait_for() polls it
    from the event loop, so a request that is cancelled while it waits never holds a permit."""

    def __init__(self):
        self._lock = threading.Lock()
        self.in_use = 0

    def acquire(self, blocking: bool = False) -> bool:
        if blocking:
            raise ValueError("hosted-call permits are only taken without blocking")
        with self._lock:
            if self.in_use >= hosted_concurrency():
                return False
            self.in_use += 1
            return True

    def release(self) -> None:
        with self._lock:
            if self.in_use <= 0:
                raise ValueError("a hosted-call permit was released twice")
            self.in_use -= 1


_permits = _CallPermits()


def _digits(x: float) -> float:
    return round(float(x), DIGITS)


def choose_candidates(ranked: list[dict]) -> list[dict]:
    """The first (closest) phrasing of each topic, numbered from 1, if the closest row reaches the gate.

    The gate reads the unrounded cosine, as stage 3 does; each candidate's `cos` is then rounded to DIGITS. A candidate
    from a taught entry (POST /api/teach) carries "learned": true; the others have no such key."""
    if not ranked or ranked[0]["cos"] < REFERENCE_GATE:
        return []
    seen = set()
    candidates = []
    for row in ranked:
        if row["group"] not in seen:
            seen.add(row["group"])
            candidates.append({"n": len(candidates) + 1, **{key: row[key] for key in ("id", "group", "text", "answer")},
                               "cos": _digits(row["cos"]), **({"learned": True} if row.get("learned") is True else {})})
    return candidates


def tone_for(label: str, p: float) -> dict:
    """The tone rule that the message's top emotion falls in (data/tones.json)."""
    rule = _rule_by_label.get(label, _default_rule)
    return {"label": label, "p": _digits(p), "rule": rule["name"], "text": rule["tone"]}


def user_message(text: str, candidates: list[dict]) -> str:
    lines = [f'Customer message: "{text}"', ""]
    if candidates:
        lines.append("FAQ entries closest to the customer's message by cosine similarity; they may or may not be relevant.")
        for row in candidates:
            lines.extend([f"[{row['n']}] (cosine {row['cos']:.{DIGITS}f}) Q: {row['text']}", f"    A: {row['answer']}"])
    else:
        lines.append("No FAQ entry is provided for this message.")
    return "\n".join(lines)


def build_prompt(text: str, ranked: list[dict], n_references: int, label: str, p: float) -> dict:
    """The `prompt` event: the exact messages the provider receives, and the numbers they were written from.

    `ranked` is similarity.references of the trace (the closest phrasings, best first), `label` and `p` its top
    emotion. request_body() reads `system` and `user` from this dict, so what is sent is what is shown."""
    candidates = choose_candidates(ranked)
    tone = tone_for(label, p)
    return {
        "model": MODEL,
        "system": _SYSTEM.format(tone=tone["text"]),
        "user": user_message(text, candidates),
        "tone": tone,
        "candidates": candidates,
        "best_cosine": _digits(ranked[0]["cos"]),
        "gate": REFERENCE_GATE,
        "n_phrasings": len(ranked),
        "n_references": n_references,
    }


def retrieve(text: str) -> dict:
    """The encoder's part of the reply: the closest phrasings and the top emotion, computed as the trace computes them.
    The caller holds the encoder slot."""
    encoder = get_encoder()
    bank = get_bank()
    with encoder.lock:
        vector, _ = encoder.mean_pool_static(text)
        ranked = bank.similarity(vector)["references"]
        p = encoder.forward(text).p
    top = int(p.argmax())
    return {"ranked": ranked, "n_references": len(bank.items), "label": encoder.labels[top], "p": fl(p[top])}


def response_schema(n_candidates: int) -> dict:
    """Strict JSON schema of the answer: used_faq may only be a listed entry number or null."""
    return {"type": "object",
            "properties": {"used_faq": {"type": ["integer", "null"], "enum": [*range(1, n_candidates + 1), None]},
                           "reply": {"type": "string"}},
            "required": ["used_faq", "reply"], "additionalProperties": False}


def request_body(prompt: dict) -> dict:
    return {
        "model": MODEL, "reasoning_effort": "medium", "max_completion_tokens": 2000, "store": False,
        "messages": [{"role": "system", "content": prompt["system"]},
                     {"role": "user", "content": prompt["user"]}],
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "shop_reply", "strict": True,
                                            "schema": response_schema(len(prompt["candidates"]))}},
    }


def parse_result(envelope: dict, candidate_count: int) -> tuple[int | None, str]:
    try:
        choice = envelope["choices"][0]
        message = choice["message"]
        if choice["finish_reason"] != "stop" or message.get("refusal"):
            raise ValueError("incomplete response")
        chosen = _Selection.model_validate_json(message["content"])
        if chosen.used_faq is not None and not 1 <= chosen.used_faq <= candidate_count:
            raise ValueError("invalid FAQ number")
        if not chosen.reply.strip():
            raise ValueError("empty reply")
    except (AttributeError, KeyError, IndexError, TypeError, ValueError) as exc:
        raise ReplyError("provider", _INVALID_ANSWER) from exc
    return chosen.used_faq, chosen.reply.strip()


def _post(api_key: str, payload: dict, record: dict) -> dict:
    """POST the request and return the provider's JSON envelope; `record` receives the HTTP status."""
    try:
        with closing(http.client.HTTPSConnection("api.openai.com", timeout=75)) as conn:
            conn.request("POST", "/v1/chat/completions", json.dumps(payload).encode("utf-8"),
                         {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
            with conn.getresponse() as response:
                record["status"] = response.status
                if response.status == 429:
                    raise ReplyError("limit", _PROVIDER_LIMIT)
                if response.status in (401, 403, 404):
                    raise ReplyError("not_configured")
                if response.status != 200:
                    raise ReplyError("provider")
                return json.loads(response.read(MAX_RESPONSE_BYTES))
    except TimeoutError as exc:
        raise ReplyError("timeout") from exc
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise ReplyError("provider") from exc


def _count(value) -> int | str:
    return value if isinstance(value, int) and not isinstance(value, bool) else "-"


def usage_line(outcome: str, status: int | None, envelope, elapsed_ms: int) -> str:
    """The log line of one hosted call: counts and times only, never the message, the prompt, the reply or the key."""
    usage = envelope.get("usage") if isinstance(envelope, dict) else None
    usage = usage if isinstance(usage, dict) else {}
    details = usage.get("completion_tokens_details")
    details = details if isinstance(details, dict) else {}
    return (f"hosted call: outcome={outcome} http={status if status is not None else '-'}"
            f" prompt_tokens={_count(usage.get('prompt_tokens'))}"
            f" completion_tokens={_count(usage.get('completion_tokens'))}"
            f" reasoning_tokens={_count(details.get('reasoning_tokens'))}"
            f" elapsed_ms={elapsed_ms} in_flight={_permits.in_use}")


def fetch_reply(api_key: str, prompt: dict) -> tuple[int | None, str]:
    """The one billable request: send request_body(prompt) and return (used_faq, reply). Every call, failed or not,
    prints one usage_line() (uvicorn configures only its own loggers, so a logging record would be dropped)."""
    payload = request_body(prompt)
    record: dict = {"status": None}
    envelope = None
    outcome = "provider"
    started = time.monotonic()
    try:
        envelope = _post(api_key, payload, record)
        result = parse_result(envelope, len(prompt["candidates"]))
        outcome = "done"
        return result
    except ReplyError as e:
        outcome = e.kind
        raise
    finally:
        elapsed_ms = round((time.monotonic() - started) * 1000)
        print(usage_line(outcome, record["status"], envelope, elapsed_ms), flush=True)


def _reserve_call() -> None:
    """Called while holding a hosted-call permit, immediately before the one billable HTTP request. The budget lock
    makes the check and the append one step, so concurrent callers can never pass the daily limit together."""
    with _budget_lock:
        now = time.monotonic()
        while _call_times and now - _call_times[0] >= _WINDOW:
            _call_times.popleft()
        if len(_call_times) >= daily_limit():
            raise ReplyError("limit")
        _call_times.append(now)


class ClientGone(Exception):
    """The client left while its request waited; nothing is held and nothing more is sent."""


class _WaitingRoom:
    """How many requests wait, for the encoder slot or for a hosted-call permit, bounded by MAX_WAITING."""

    def __init__(self):
        self._lock = threading.Lock()  # TestClient runs each client on its own event loop and thread
        self.count = 0

    def enter(self) -> bool:
        with self._lock:
            if self.count >= MAX_WAITING:
                return False
            self.count += 1
            return True

    def leave(self) -> None:
        with self._lock:
            self.count -= 1


waiting = _WaitingRoom()


async def wait_for(acquire: Callable[..., bool], seconds: float, disconnected: Callable[[], Awaitable[bool]]) -> bool:
    """Poll a threading lock, semaphore or the hosted-call permits from the event loop. A blocking acquire in a worker
    thread could win the lock after the client has gone and hold it for good; polling leaves nothing held when the
    request is cancelled. False after `seconds`, or at once when MAX_WAITING requests are already waiting."""
    if acquire(blocking=False):
        return True
    if not waiting.enter():
        return False
    try:
        deadline = time.monotonic() + seconds
        while True:
            if await disconnected():
                raise ClientGone
            if time.monotonic() >= deadline:
                return False
            await anyio.sleep(POLL_S)
            if acquire(blocking=False):
                return True
    finally:
        waiting.leave()  # also when the request is cancelled while it sleeps


async def reply_events(text: str, encoder_slot, disconnected: Callable[[], Awaitable[bool]]) -> AsyncIterator[dict]:
    """The events of one /api/reply request: `prompt`, then `done` or `error` (an encoder-slot timeout or a failure
    before the prompt exists sends `error` alone). No event is yielded while the slot or a hosted-call permit is held."""
    try:
        if not await wait_for(encoder_slot.acquire, SLOT_WAIT_S, disconnected):
            raise ReplyError("busy")
        try:
            found = await run_in_threadpool(retrieve, text)
        finally:
            encoder_slot.release()
        prompt = build_prompt(text, found["ranked"], found["n_references"], found["label"], found["p"])
        yield {"event": "prompt", "data": prompt}

        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not key:
            raise ReplyError("not_configured")
        if not await wait_for(_permits.acquire, CALL_WAIT_S, disconnected):
            raise ReplyError("busy")
        try:
            if await disconnected():
                raise ClientGone
            _reserve_call()
            started = time.monotonic()
            # a disconnect cannot cancel this call: the worker thread runs to its end and the permit is freed after
            used_faq, reply = await run_in_threadpool(fetch_reply, key, prompt)
            elapsed_ms = round((time.monotonic() - started) * 1000)
        finally:
            _permits.release()
        yield {"event": "done", "data": {"model": MODEL, "text": reply, "used_faq": used_faq, "elapsed_ms": elapsed_ms}}
    except ReplyError as e:
        yield e.event()
    except ClientGone:
        return
    except Exception:
        traceback.print_exc()
        yield ReplyError("provider", _NOT_PREPARED).event()
