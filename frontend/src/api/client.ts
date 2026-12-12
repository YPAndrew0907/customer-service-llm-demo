import type { ReplyErrorKind, ReplyEvent, Trace } from "../types/trace";
import type { TeachPair } from "./parseTeach";

export { parseTeach, type TeachPair } from "./parseTeach";

const BASE = import.meta.env.VITE_API_BASE ?? "";

/** The backend's limit on one message (TraceRequest / ReplyRequest text max_length). */
export const MAX_CHARS = 2000;

/**
 * An error whose message is a finished sentence for the screen: plain words, no status code, no
 * internal name. The page shows the message of this type only; anything else becomes RUN_FAILED.
 */
export class ScreenError extends Error {}

// Every sentence the notice line can show for a failed trace, by the case that produces it.
/** fetch rejected (no connection), a gateway error (502, 504), an empty or non-JSON 5xx from a proxy or
 *  a restarting host, a missing route, or a 200 whose body is not the JSON it should be */
export const SERVER_DOWN = "The demo server cannot be reached right now; press Run to try again in a moment.";
/** a 503 or 429 without a readable detail, such as uvicorn's plain-text over-limit refusal */
export const SERVER_BUSY = "The demo server is busy with other visitors; press Run to try again in a moment.";
/** a 500 from the server's own error handler (its detail names internals and is never shown) */
export const SERVER_FAILED = "Something went wrong on the demo server; press Run to try again.";
/** a 422 whose detail is not one of the server's sentences about the message */
export const MESSAGE_INVALID = "The demo server could not read this message; change it and press Run again.";
/** a 413 (the request body is over the server's byte limit) */
export const MESSAGE_TOO_LARGE = "This message is too long for the demo; shorten it and press Run.";
/** a failure the page did not foresee (thrown by the page itself, not by a response) */
export const RUN_FAILED = "The demo could not finish this run; press Run to try again.";

/** The server's own lower-case detail ("the encoder is busy ...; press Run ...") as one sentence. */
function sentence(detail: string): string {
  const s = detail.trim().replace(/\s+/g, " ");
  return s.charAt(0).toUpperCase() + s.slice(1) + (/[.!?]$/.test(s) ? "" : ".");
}

/** The detail of a JSON error body when it is one of the server's own sentences: text that starts
 *  with "the " and stays short. Anything else (a field path, an exception name) is never shown. */
async function readDetail(r: Response): Promise<{ json: boolean; detail: string | null; overLimit: boolean }> {
  const body = await r.text().catch(() => "");
  try {
    const j = JSON.parse(body) as { detail?: unknown };
    const d = typeof j?.detail === "string" ? j.detail.trim() : "";
    return { json: true, detail: /^the [a-z]/i.test(d) && d.length <= 200 && !/[{}<>()]/.test(d) ? d : null, overLimit: false };
  } catch {
    // uvicorn's --limit-concurrency refusal: 503, text/plain, "Service Unavailable"
    const plain = (r.headers.get("content-type") ?? "").startsWith("text/plain");
    return { json: false, detail: null, overLimit: plain && body.trim().toLowerCase() === "service unavailable" };
  }
}

/** fetch, with a network failure (server not running) turned into a plain sentence. */
async function call(url: string, init?: RequestInit): Promise<Response> {
  try {
    return await fetch(url, init);
  } catch (e) {
    if (init?.signal?.aborted) throw e;
    throw new ScreenError(SERVER_DOWN);
  }
}

/** One plain sentence for a failed response. */
async function failure(r: Response): Promise<ScreenError> {
  const { json, detail, overLimit } = await readDetail(r);
  if (r.status === 503 || r.status === 429) {
    // the encoder slot stayed taken (a JSON detail), or uvicorn refused the connection (plain text);
    // any other non-JSON 503 is a host page while the server restarts
    if (json && detail) return new ScreenError(sentence(detail));
    return new ScreenError(json || overLimit || r.status === 429 ? SERVER_BUSY : SERVER_DOWN);
  }
  if (r.status === 422) return new ScreenError(detail && /^the message\b/i.test(detail) ? sentence(detail) : MESSAGE_INVALID);
  if (r.status === 413) return new ScreenError(MESSAGE_TOO_LARGE);
  if (r.status === 500 && json) return new ScreenError(SERVER_FAILED);
  return new ScreenError(SERVER_DOWN); // a gateway or proxy page, a missing route, a restarting host
}

/** The JSON body of a 200, or SERVER_DOWN when it is not JSON (a captive portal or proxy page). */
async function readJson<T>(r: Response): Promise<T> {
  try {
    return (await r.json()) as T;
  } catch {
    throw new ScreenError(SERVER_DOWN);
  }
}

export async function fetchTrace(text: string, includeAttention = true, signal?: AbortSignal): Promise<Trace> {
  const r = await call(`${BASE}/api/trace`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, include_attention: includeAttention }),
    signal,
  });
  if (!r.ok) throw await failure(r);
  return readJson<Trace>(r);
}

/** The server's answer when it took a taught pair (POST /api/teach). */
export interface TeachResult {
  id: string;
  question: string;
  answer: string;
  replaced: boolean;     // the same question was taught before; its answer was replaced
  n_learned: number;
  n_references: number;  // phrasings in the whole FAQ bank now
}

/** a 404: the server runs without the teach feature */
export const TEACH_OFF = "This demo server does not take new FAQ entries.";

/** One plain sentence for a refused teach: the server's own sentence for 409 and 422, else as for a trace. */
async function teachFailure(r: Response): Promise<ScreenError> {
  if (r.status === 404) return new ScreenError(TEACH_OFF);
  if (r.status !== 409 && r.status !== 422) return failure(r);
  const { detail } = await readDetail(r);
  if (detail) return new ScreenError(sentence(detail));
  return new ScreenError(r.status === 422 ? MESSAGE_INVALID : SERVER_DOWN);
}

/** POST /api/teach: the server adds the pair to its FAQ bank (in memory only) before the run on the question. */
export async function teach(pair: TeachPair, signal?: AbortSignal): Promise<TeachResult> {
  const r = await call(`${BASE}/api/teach`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(pair),
    signal,
  });
  if (!r.ok) throw await teachFailure(r);
  const res = await readJson<TeachResult>(r);
  if (typeof res?.n_references !== "number") throw new ScreenError(SERVER_DOWN); // not the JSON it should be
  return res;
}

/** GET a recorded file from fixtures/ (a trace, or reply-<name> for its recorded reply events). */
export async function fetchFixtureFile<T>(name: string, signal?: AbortSignal): Promise<T> {
  const r = await call(`${BASE}/api/fixtures/${encodeURIComponent(name)}`, { signal });
  if (r.status === 404) throw new ScreenError(`There is no recorded example called "${name.replace(/^reply-/, "")}".`);
  if (!r.ok) throw await failure(r);
  return readJson<T>(r);
}

export const fetchFixture = (name: string, signal?: AbortSignal) => fetchFixtureFile<Trace>(name, signal);

/** Reads a text/event-stream body and delivers each `event:` / `data:` block. Resolves when the stream ends. */
async function readEvents<E>(body: ReadableStream<Uint8Array>, onEvent: (ev: E) => void): Promise<void> {
  const reader = body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf = (buf + dec.decode(value, { stream: true })).replace(/\r\n/g, "\n"); // over the whole buffer: a \r\n can straddle two chunks
    let idx: number;
    while ((idx = buf.indexOf("\n\n")) >= 0) {
      const block = buf.slice(0, idx);
      buf = buf.slice(idx + 2);
      let event = "message";
      const dataLines: string[] = [];
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
      }
      if (dataLines.length) onEvent({ event, data: JSON.parse(dataLines.join("\n")) } as E);
    }
  }
}

/**
 * The reply request failed before any event arrived: a plain sentence for stage 7, no status code.
 * The wording follows the server's own `error` events, so stage 7 reads the same either way.
 */
export class ReplyRefused extends ScreenError {
  constructor(message: string, readonly kind: ReplyErrorKind) { super(message); }
}

const REPLY_UNREACHABLE = "The reply model could not be reached. Press Run to try again.";
const REPLY_BUSY = "The reply model is busy. Press Run to try again in a moment.";

async function replyRefusal(r: Response): Promise<ReplyRefused> {
  const { json, detail, overLimit } = await readDetail(r);
  // the server's own sentence when it sent one; otherwise a 429, uvicorn's plain-text over-limit 503
  // or a JSON 503 without a readable detail mean the server is full right now
  if ((r.status === 429 || r.status === 503) && detail) return new ReplyRefused(sentence(detail), "busy");
  if (r.status === 429 || (r.status === 503 && (overLimit || json))) return new ReplyRefused(REPLY_BUSY, "busy");
  // the server's own sentence about the message (empty, too long, a broken character)
  if (r.status === 422) return new ReplyRefused(detail && /^the message\b/i.test(detail) ? sentence(detail) : MESSAGE_INVALID, "network");
  if (r.status === 413) return new ReplyRefused(MESSAGE_TOO_LARGE, "network");
  // anything else (a missing route, a proxy or host page, a crash) means the reply model could not be reached
  return new ReplyRefused(REPLY_UNREACHABLE, "network");
}

/**
 * POST /api/reply and deliver its server-sent events (prompt, then done or error). Resolves when the
 * stream ends. A request that fails before the stream starts throws ReplyRefused.
 */
export async function streamReply(text: string, onEvent: (ev: ReplyEvent) => void, signal?: AbortSignal): Promise<void> {
  let r: Response;
  try {
    r = await fetch(`${BASE}/api/reply`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
      signal,
    });
  } catch (e) {
    if (signal?.aborted) throw e;
    throw new ReplyRefused(REPLY_UNREACHABLE, "network");
  }
  if (!r.ok || !r.body) throw await replyRefusal(r);
  await readEvents(r.body, onEvent);
}
