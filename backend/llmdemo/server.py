"""FastAPI server: trace, the hosted reply (SSE), references, fixtures and the built front end; POST /api/teach only
with LLMDEMO_TEACH=1; the local generator's two endpoints only with LLMDEMO_LOCAL_GENERATOR=1."""
from __future__ import annotations

import json
import os
import re
import threading
from contextlib import aclosing, asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

import anyio
from fastapi import APIRouter, FastAPI, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator, model_validator
from starlette.concurrency import run_in_threadpool

from . import hosted_reply
from .encoder import MAX_TOKENS
from .generate import (LOCAL_MODEL_DIR, LOCAL_MODEL_NAME, MAX_REPLY_TOKENS, GeneratorBusy, build_messages, build_prompt,
                       get_local_generator)
from .trace import ENCODER_NAME, ROOT, LearnedFull, build_trace, get_bank, get_encoder

FIXTURES = ROOT / "fixtures"
DIST = ROOT / "frontend" / "dist"
MAX_TEXT_CHARS = 2000
MAX_REQUEST_BYTES = 128 * 1024
MAX_HISTORY_MESSAGES = 64
MAX_CONTEXT_CHARS = 4000
LITE_RUNTIME = os.environ.get("LLMDEMO_RUNTIME", "torch") == "lite"
TRACE_WAIT_S = 20.0  # longest wait of /api/trace for the encoder slot (one trace holds it for about a second)
TRACE_BUSY = "the encoder is busy with other visitors' messages; press Run to try again in a moment"
DEFAULT_TEACH_MAX = 100
MAX_TEACH_MAX = 100  # at most 100 taught rows of 384 (lite) or 768 float16 numbers in memory
TEACH_QUESTION = "the question needs 2 to 25 words"
TEACH_ANSWER = "the answer needs 2 to 60 words"
TEACH_FULL = "the FAQ cannot take more new entries until the server restarts"
TEACH_OFF = "this server does not take new FAQ entries"


def teach_enabled() -> bool:
    """LLMDEMO_TEACH=1 registers POST /api/teach (default off): a visitor's question and answer join the FAQ bank in
    memory. Off, the path answers 404 for every method."""
    return os.environ.get("LLMDEMO_TEACH", "0") == "1"


def teach_max() -> int:
    """Taught entries the bank takes before a restart, from LLMDEMO_TEACH_MAX (default 100, from 1 to 100)."""
    return hosted_reply._env_count("LLMDEMO_TEACH_MAX", DEFAULT_TEACH_MAX, 1, MAX_TEACH_MAX)


def local_generator_enabled() -> bool:
    """LLMDEMO_LOCAL_GENERATOR=1 registers POST /api/generate and POST /api/step_trace (default off). The page does
    not use them, and each anonymous call would load the local reply model and hold the encoder slot (lite runtime)
    for up to a minute. Off, both paths answer 404 and nothing loads the generator."""
    return os.environ.get("LLMDEMO_LOCAL_GENERATOR", "0") == "1"


def _require_generator() -> bool:
    """LLMDEMO_REQUIRE_GENERATOR=1: the local reply model must load at start and /api/health waits for it. Honoured only
    with LLMDEMO_LOCAL_GENERATOR=1; production runs with all three at 0, and nothing else depends on this flag."""
    return os.environ.get("LLMDEMO_REQUIRE_GENERATOR", "0") == "1" and local_generator_enabled()


def _loaded(getter) -> bool:
    info = getattr(getter, "cache_info", None)
    return bool(info and info().currsize > 0)


def _warm(local_generator: bool | None = None) -> None:
    # a malformed LLMDEMO_HOSTED_DAILY_LIMIT, LLMDEMO_HOSTED_CONCURRENCY or LLMDEMO_TEACH_MAX stops the start with its
    # own message
    hosted_reply.daily_limit()
    hosted_reply.hosted_concurrency()
    teach_max()
    get_encoder()
    get_bank()
    enabled = local_generator_enabled() if local_generator is None else local_generator
    asked = (os.environ.get("LLMDEMO_REQUIRE_GENERATOR", "0") == "1"
             or os.environ.get("LLMDEMO_PRELOAD_GENERATOR", "0") == "1")
    if asked and not enabled:
        print("LLMDEMO_PRELOAD_GENERATOR and LLMDEMO_REQUIRE_GENERATOR are ignored: LLMDEMO_LOCAL_GENERATOR is not 1")
    # the page never calls the local reply model, so it is loaded at start only when asked for
    if asked and enabled:
        try:
            get_local_generator()
        except Exception as e:  # keep serving traces even if the generator is unavailable
            if os.environ.get("LLMDEMO_REQUIRE_GENERATOR", "0") == "1":
                raise RuntimeError("the reply model must load before this service is ready") from e
            print("local generator unavailable:", e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _warm(app.state.local_generator)
    yield


class _RequestLimits:
    """Bound streamed request bytes and admit one inference per model.

    The page's endpoints, /api/trace, /api/reply and (with LLMDEMO_TEACH=1) /api/teach, receive the
    encoder slot through the request state and wait for it themselves (bounded, polled on the event loop,
    so a waiting request holds no worker thread and gives up when its client leaves). Validation runs
    first, so an invalid request never waits. /api/trace holds the slot while it builds the trace;
    /api/teach while it adds one row to the bank; /api/reply holds it only while
    the encoder ranks the FAQ and reads the emotion, and releases it before the hosted call. At most
    hosted_reply.MAX_WAITING requests wait at once, for this slot and for the hosted-call permits together;
    a request that would wait beyond that is answered busy at once (/api/trace: 503 TRACE_BUSY).

    The local generator's endpoints (/api/generate, /api/step_trace; unused by the page; only with
    LLMDEMO_LOCAL_GENERATOR=1) are admitted here after the body arrives, without waiting, so a slow upload
    cannot reserve the model. Their slot remains held until the complete response ends, including SSE
    disconnect cleanup. With the flag off they take no slot and answer 404. Response chunks pass through
    untouched; buffering them would prevent live token streaming.
    """

    def __init__(self, app, local_generator: bool = False, teach: bool = False):
        self.app = app
        self.local_generator = local_generator
        self.encoder_paths = ("/api/reply", "/api/trace", "/api/teach") if teach else ("/api/reply", "/api/trace")
        self.encoder_slot = threading.BoundedSemaphore(1)
        self.generator_slot = (self.encoder_slot if os.environ.get("LLMDEMO_RUNTIME") == "lite"
                               else threading.BoundedSemaphore(1))

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        too_large = f"the request is too large; the limit is {MAX_REQUEST_BYTES // 1024} KiB"
        headers = dict(scope.get("headers", ()))
        try:
            declared = int(headers.get(b"content-length", b"0"))
        except ValueError:
            declared = 0  # the counted bytes below are authoritative, including chunked requests
        if declared > MAX_REQUEST_BYTES:
            return await JSONResponse(status_code=413, content={"detail": too_large})(scope, receive, send)
        path = scope.get("path")
        slot = None
        if scope.get("method") == "POST":
            if path in self.encoder_paths:
                scope.setdefault("state", {})["encoder_slot"] = self.encoder_slot
            elif self.local_generator and path in ("/api/generate", "/api/step_trace"):
                slot = self.generator_slot
        count, admitted = 0, False

        async def limited_receive():
            nonlocal count, admitted
            message = await receive()
            if message["type"] == "http.request":
                count += len(message.get("body", b""))
                if count > MAX_REQUEST_BYTES:
                    raise HTTPException(413, too_large)
                if slot is not None and not admitted and not message.get("more_body", False):
                    if not slot.acquire(blocking=False):
                        raise HTTPException(503, "the model is busy with another message; try again in a moment",
                                            headers={"Retry-After": "2"})
                    admitted = True
            return message

        try:
            await self.app(scope, limited_receive, send)
        finally:
            if admitted:
                slot.release()


# ---------------------------------------------------------------- readable errors
# Error bodies are shown in the UI: {"detail": "<one sentence>"} for every 4xx/5xx, and for a 422 the
# raw pydantic list under "errors" as well.
def _error_text(e: BaseException) -> str:
    msg = " ".join(str(e).split())
    if not isinstance(e, (RuntimeError, ValueError)) or not msg:
        msg = f"{type(e).__name__}: {msg}" if msg else type(e).__name__
    return msg if len(msg) <= 300 else msg[:299] + "\u2026"


def _validation_text(errors: list[dict]) -> str:
    out = []
    for err in errors:
        loc = [str(x) for x in err.get("loc", ()) if x != "body"]
        field = ".".join(loc)
        kind = err.get("type", "")
        if kind == "json_invalid":
            out.append("the request is not valid JSON")
        elif loc[:1] == ["text"] and kind in ("missing", "string_too_short"):
            out.append("the message is empty")
        elif kind == "string_unicode":  # a lone UTF-16 surrogate: valid JSON, not text
            out.append(f"{'the message' if field == 'text' else field or 'the request'} contains a broken character")
        elif loc[:1] == ["text"] and kind == "string_too_long":
            n = len(err.get("input") or "")
            out.append(f"the message is too long: {n:,} characters, the limit is {MAX_TEXT_CHARS:,}")
        else:
            msg = str(err.get("msg", "invalid")).removeprefix("Value error, ")
            out.append(f"{field}: {msg}" if field and kind != "value_error" else msg)  # our own sentences name their field
    return "; ".join(dict.fromkeys(out)) or "the request is invalid"


async def _invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
    errors = list(exc.errors())
    # the offending input is not echoed back: it can be 2,000 characters, or not encodable at all
    slim = [{k: e[k] for k in ("type", "loc", "msg") if k in e} for e in errors]
    return JSONResponse(status_code=422, content={"detail": _validation_text(errors), "errors": jsonable_encoder(slim)})


async def _crashed(_: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": _error_text(exc)})


# ---------------------------------------------------------------- requests
class _TextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)

    @field_validator("text")
    @classmethod
    def _readable_text(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("the message is only whitespace")
        return v  # unstripped: input.text stays exactly what was typed


class ReplyRequest(_TextRequest):
    """{"text"}: validated as /api/trace validates it; the server computes everything else."""


class TraceRequest(_TextRequest):
    include_attention: bool = True


class _ContextRequest(_TextRequest):
    history: list[dict[str, Any]] = Field(default_factory=list, max_length=MAX_HISTORY_MESSAGES)
    emotions: list[dict[str, Any]] = Field(default_factory=list, max_length=28)   # [{label, p}] from the trace
    # the closest FAQ entry {id, text, cos, answer} when the trace says similarity.matched, else null
    reference: dict[str, Any] | None = None

    @staticmethod
    def _bounded_strings(value: dict, fields: dict[str, int], name: str) -> dict:
        for key, limit in fields.items():
            text = value.get(key)
            if text is not None and (not isinstance(text, str) or len(text) > limit):
                raise ValueError(f"{name}.{key} must be text of at most {limit:,} characters")
        return value

    @field_validator("history")
    @classmethod
    def _bounded_history(cls, value):
        for item in value:
            cls._bounded_strings(item, {"role": 20, "content": MAX_CONTEXT_CHARS}, "history")
        return value

    @field_validator("emotions")
    @classmethod
    def _bounded_emotions(cls, value):
        for item in value:
            cls._bounded_strings(item, {"label": 40}, "emotions")
        return value

    @field_validator("reference")
    @classmethod
    def _bounded_reference(cls, value):
        if value is not None:
            cls._bounded_strings(value, {"id": 128, "group": 128, "text": MAX_TEXT_CHARS,
                                         "answer": MAX_CONTEXT_CHARS}, "reference")
        return value


_CJK = re.compile("[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")  # kana, Han ideographs, Hangul syllables


def teach_words(text: str) -> int:
    """The words of a taught text. Text in Latin script: the pieces between spaces. Chinese, Japanese and Korean are
    written without spaces, so each of their characters counts as one word and the other pieces count when they
    hold a letter or a digit (a lone full-width question mark is not a word)."""
    cjk = len(_CJK.findall(text))
    if not cjk:
        return len(text.split())
    return cjk + sum(1 for piece in _CJK.sub(" ", text).split() if any(ch.isalnum() for ch in piece))


class TeachRequest(BaseModel):
    """{"question", "answer"}: each trimmed and its runs of whitespace collapsed to one space, then measured."""
    question: str
    answer: str

    @model_validator(mode="after")
    def _bounded_pair(self):
        self.question, self.answer = " ".join(self.question.split()), " ".join(self.answer.split())
        if not 2 <= teach_words(self.question) <= 25 or len(self.question) > 200:
            raise ValueError(TEACH_QUESTION)
        if not 2 <= teach_words(self.answer) <= 60 or len(self.answer) > 400:
            raise ValueError(TEACH_ANSWER)
        return self


class GenerateRequest(_ContextRequest):
    temperature: float = Field(default=1e-6 if LITE_RUNTIME else 0.7, ge=0.0, le=2.0)
    top_k: int = Field(default=10, ge=1, le=50)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    max_new_tokens: int = Field(default=min(120, MAX_REPLY_TOKENS), ge=1, le=MAX_REPLY_TOKENS)
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)  # None: a fresh seed, reported in the prompt event


api = APIRouter()        # the page's endpoints and the fixtures
teach_api = APIRouter()  # POST /api/teach, registered only with LLMDEMO_TEACH=1
local_api = APIRouter()  # the local generator's endpoints, registered only with LLMDEMO_LOCAL_GENERATOR=1


@api.get("/api/health")
def health() -> dict:
    # Unhealthy unless the encoder and the FAQ bank are available, whatever the generator flags say: both are loaded
    # at start (cached), so these calls are free, and a load that failed raises again here. The local reply model is
    # checked only when it is required, and never loaded from here (about 1 GB).
    try:
        encoder, bank = get_encoder(), get_bank()
    except Exception as e:
        raise HTTPException(503, f"the encoder or the FAQ bank could not be loaded ({_error_text(e)})") from e
    local_loaded = _loaded(get_local_generator)  # reads the cache only
    if _require_generator() and not (_loaded(get_encoder) and _loaded(get_bank) and local_loaded):
        raise HTTPException(503, "the models and reference bank are not ready yet")
    return {
        "ok": True,
        "encoder": {"name": ENCODER_NAME, "max_tokens": MAX_TOKENS, "labels": len(encoder.labels)},
        "generator": {"enabled": local_generator_enabled(), "available": LOCAL_MODEL_DIR.is_dir(),
                      "loaded": local_loaded, "model": LOCAL_MODEL_NAME,
                      "max_new_tokens": MAX_REPLY_TOKENS},
        "hosted": {"model": hosted_reply.MODEL, "configured": bool(os.environ.get("OPENAI_API_KEY", "").strip()),
                   "daily_limit": hosted_reply.daily_limit()},
        "runtime": os.environ.get("LLMDEMO_RUNTIME", "torch"),
        "references": len(bank.items),
        "teach": {"enabled": teach_enabled(), "learned": bank.n_learned, "max": teach_max()},
    }


@api.post("/api/trace")
async def trace(req: TraceRequest, request: Request) -> JSONResponse:
    """Waits up to TRACE_WAIT_S for the encoder slot (another visitor's trace or reply retrieval may hold it), then
    builds the trace. A client that leaves while waiting is dropped and holds nothing."""
    slot = request.state.encoder_slot
    try:
        admitted = await hosted_reply.wait_for(slot.acquire, TRACE_WAIT_S, request.is_disconnected)
    except hosted_reply.ClientGone:
        admitted = False
    if not admitted:  # the refusal also closes the connection, so it stops counting against uvicorn's limit
        raise HTTPException(503, TRACE_BUSY, headers={"Retry-After": "2", "Connection": "close"})
    try:
        # the response body is rendered in the worker as well, so a large trace never blocks the event loop
        return await run_in_threadpool(
            lambda: JSONResponse(build_trace(req.text, include_attention=req.include_attention)))
    finally:
        slot.release()


def _learn(question: str, answer: str) -> dict:
    try:
        return get_bank().learn(question, answer, limit=teach_max())  # under the encoder lock, as every ranking is
    except LearnedFull:
        raise HTTPException(409, TEACH_FULL) from None


@teach_api.post("/api/teach")
async def teach(req: TeachRequest, request: Request) -> JSONResponse:
    """Adds the question and its answer to the FAQ bank in memory as a new topic with one phrasing, or replaces the
    answer of the taught entry with the same question. Waits for the encoder slot as /api/trace does."""
    slot = request.state.encoder_slot
    try:
        admitted = await hosted_reply.wait_for(slot.acquire, TRACE_WAIT_S, request.is_disconnected)
    except hosted_reply.ClientGone:
        admitted = False
    if not admitted:
        raise HTTPException(503, TRACE_BUSY, headers={"Retry-After": "2", "Connection": "close"})
    try:
        return JSONResponse(await run_in_threadpool(_learn, req.question, req.answer))
    finally:
        slot.release()


MAX_REFERENCES_PAGE = 500  # the bank may hold tens of thousands of entries: /api/references returns a page of them


@api.get("/api/references")
def references(offset: int = Query(0, ge=0), limit: int = Query(MAX_REFERENCES_PAGE, ge=1, le=MAX_REFERENCES_PAGE)) -> dict:
    bank = get_bank()
    return {"references": bank.public(offset, limit), "offset": offset, "n_total": len(bank.items)}


def _sse(ev: dict) -> str:
    return f"event: {ev['event']}\ndata: {json.dumps(ev['data'], ensure_ascii=False)}\n\n"


class _ClosingStream(StreamingResponse):
    """Closes the event generator however the response ends. Starlette leaves it suspended when the
    client goes away (Replay, a new message, a refresh), and the local generator holds the model lock
    while suspended: every later reply waited on it for good."""

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await self.body_iterator.aclose()


@api.post("/api/reply")
def reply(req: ReplyRequest, request: Request) -> StreamingResponse:
    """The hosted reply as server-sent events: `prompt` (the exact messages sent), then `done` or `error`.

    Every stream ends with `Connection: close`: the headers go out before the outcome is known, a refused request
    must not keep its connection idle against uvicorn's limit, and the page's next request comes after a minute of
    animation, long after a 5 s keep-alive would have expired anyway."""
    slot = request.state.encoder_slot

    async def events():
        async with aclosing(hosted_reply.reply_events(req.text, slot, request.is_disconnected)) as it:
            async for ev in it:
                yield _sse(ev)

    return _ClosingStream(events(), media_type="text/event-stream",
                          headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "close"})


@local_api.post("/api/generate")
def generate(req: GenerateRequest) -> StreamingResponse:
    async def events():
        # every stream ends with exactly one `done` or one `error` (data.message is one readable sentence)
        it = None
        try:
            prompt = build_prompt(req.emotions, req.reference)
            system = prompt["system_prompt"]
            messages = build_messages(system, req.history, req.text,
                                      **({"prompt_parts": prompt["parts"]} if LITE_RUNTIME else {}))
            gen = await run_in_threadpool(_local_generator)
            it = gen.stream(messages, temperature=req.temperature, top_k=req.top_k, top_p=req.top_p,
                            max_new_tokens=req.max_new_tokens, seed=req.seed, avoid_refusals=True)  # original runtime can redraw flat refusals
            while (ev := await run_in_threadpool(next, it, None)) is not None:  # model steps run off the event loop
                if ev["event"] == "prompt":
                    ev["data"]["system_prompt"] = system
                    ev["data"]["prompt_parts"] = prompt["parts"]  # where each coloured span of the prompt came from
                yield _sse(ev)
        except Exception as e:  # surface the failure to the client instead of a dropped stream
            yield _sse({"event": "error", "data": {"status": None, "message": _error_text(e)}})
        finally:
            if it is not None:
                it.close()  # releases the model lock now

    return _ClosingStream(events(), media_type="text/event-stream",
                          headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@lru_cache(maxsize=1)
def _local_vocab() -> int | None:
    """Rows of the reply model's table, from its config: validating token ids never loads the weights."""
    try:
        return int(json.loads((LOCAL_MODEL_DIR / "config.json").read_text())["vocab_size"])
    except (OSError, ValueError, KeyError):
        return None


def _local_generator():
    try:
        return get_local_generator()
    except Exception as e:
        if not (LOCAL_MODEL_DIR / "config.json").is_file():
            raise RuntimeError(f"the local reply model is not installed (no {LOCAL_MODEL_DIR.name} under models/)") from e
        raise RuntimeError(f"the local reply model could not be loaded ({_error_text(e)})") from e


TokenId = Annotated[int, Field(ge=0)]


class StepTraceRequest(_ContextRequest):
    prefix_ids: list[TokenId] = Field(default_factory=list, max_length=MAX_REPLY_TOKENS)  # reply token ids generated so far
    chosen_id: TokenId | None = None                       # the token the run actually chose at this step, if known
    temperature: float = Field(default=1e-6 if LITE_RUNTIME else 0.7, ge=0.0, le=2.0)
    top_k: int = Field(default=10, ge=1, le=50)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _ids_in_vocab(self):
        vocab = _local_vocab()
        bad = [i for i in [*self.prefix_ids, *([self.chosen_id] if self.chosen_id is not None else [])] if vocab and i >= vocab]
        if bad:
            raise ValueError(f"token id {bad[0]} is outside the reply model's table (ids run from 0 to {vocab - 1:,})")
        return self


@local_api.post("/api/step_trace")
def step_trace(req: StepTraceRequest) -> dict:
    """The whole calculation for one decoding position of the local reply model, on demand."""
    prompt = build_prompt(req.emotions, req.reference)
    system = prompt["system_prompt"]
    messages = build_messages(system, req.history, req.text,
                              **({"prompt_parts": prompt["parts"]} if LITE_RUNTIME else {}))
    try:
        gen = _local_generator()
    except RuntimeError as e:
        raise HTTPException(503, str(e)) from e
    try:
        return gen.trace_position(messages, req.prefix_ids, req.temperature, req.top_p, req.top_k, req.chosen_id)
    except GeneratorBusy as e:
        raise HTTPException(503, str(e)) from e
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@api.get("/api/fixtures")
def list_fixtures() -> dict:
    return {"fixtures": sorted(p.stem for p in FIXTURES.glob("*.json"))}


@api.get("/api/fixtures/{name}")
def fixture(name: str) -> FileResponse:
    path = FIXTURES / f"{Path(name).name}.json"
    if not path.is_file():
        raise HTTPException(404, f"there is no fixture called {Path(name).name!r}")
    return FileResponse(path, media_type="application/json")


LOCAL_GENERATOR_OFF = "this server does not run the local reply model"


async def _local_generator_off(_: Request) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": LOCAL_GENERATOR_OFF})


async def _teach_off(_: Request) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": TEACH_OFF})


ALL_METHODS = ["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]


def create_app(local_generator: bool | None = None, teach: bool | None = None) -> FastAPI:
    """The application. `local_generator` (default: LLMDEMO_LOCAL_GENERATOR) decides whether POST /api/generate and
    POST /api/step_trace exist, and `teach` (default: LLMDEMO_TEACH) whether POST /api/teach does. Off, each path
    answers 404 for every method before the static mount, which would answer a POST with 405, and the request-limits
    middleware hands it no slot."""
    enabled = local_generator_enabled() if local_generator is None else local_generator
    teach_on = teach_enabled() if teach is None else teach
    application = FastAPI(title="llm-demo backend", version="0.1.0", lifespan=lifespan)
    application.state.local_generator = enabled
    application.state.teach = teach_on
    application.add_middleware(_RequestLimits, local_generator=enabled, teach=teach_on)
    # No cross-origin caller is allowed unless LLMDEMO_ALLOWED_ORIGINS lists it (comma-separated). The deployed page
    # and the API share one origin, and the Vite dev server proxies /api, so neither needs an entry. (The default used
    # to follow LLMDEMO_REQUIRE_GENERATOR, which production now sets to 0.)
    application.add_middleware(
        CORSMiddleware, allow_origins=[origin.strip() for origin in os.environ.get("LLMDEMO_ALLOWED_ORIGINS", "").split(",")
                                       if origin.strip()], allow_methods=["GET", "POST"], allow_headers=["Content-Type"])
    application.add_exception_handler(RequestValidationError, _invalid_request)
    application.add_exception_handler(Exception, _crashed)
    application.include_router(api)
    if enabled:
        application.include_router(local_api)
    else:
        for path in ("/api/generate", "/api/step_trace"):
            application.add_route(path, _local_generator_off, methods=ALL_METHODS)
    if teach_on:
        application.include_router(teach_api)
    else:
        application.add_route("/api/teach", _teach_off, methods=ALL_METHODS)
    if DIST.is_dir():
        application.mount("/", StaticFiles(directory=DIST, html=True), name="frontend")
    return application


app = create_app()
