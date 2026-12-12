import { useCallback, useEffect, useRef, useState } from "react";
import { fetchFixture, fetchFixtureFile, fetchTrace, ReplyRefused, RUN_FAILED, ScreenError, streamReply, teach } from "../api/client";
import type { TeachPair, TeachResult } from "../api/client";
import type { GenState } from "../scenes/types";
import type { ReplyEvent, Trace } from "../types/trace";

export type RunStatus = "idle" | "teaching" | "tracing" | "ready" | "error";

export const idleGen = (): GenState => ({ status: "idle" });

export function reduceGen(g: GenState, ev: ReplyEvent): GenState {
  switch (ev.event) {
    case "prompt": return { ...g, status: "running", prompt: ev.data };
    case "done": return { ...g, status: "done", done: ev.data, error: undefined };
    case "error": return { ...g, status: "error", error: ev.data };
  }
}

/** The stream closed before it said how the call ended. */
const ENDED_EARLY = "The reply model stopped before it finished. Press Run to try again.";
/** A recorded run replays its result this long after the prompt, so stage 6 is not ahead of a live run. */
const FIXTURE_REPLY_MS = 1200;

const sleep = (ms: number, signal?: AbortSignal) =>
  new Promise<void>((resolve) => {
    const id = setTimeout(resolve, ms);
    signal?.addEventListener("abort", () => { clearTimeout(id); resolve(); }, { once: true });
  });

/** Plays a recorded reply: the prompt at once, then done or error after a short delay. */
async function replayFixtureReply(name: string, onEvent: (ev: ReplyEvent) => void, signal: AbortSignal) {
  const { events } = await fetchFixtureFile<{ events: ReplyEvent[] }>(`reply-${name}`, signal);
  for (const ev of events) {
    if (signal.aborted) return;
    if (ev.event !== "prompt") await sleep(FIXTURE_REPLY_MS, signal);
    if (signal.aborted) return;
    onEvent(ev);
  }
}

/**
 * One run: the encoder's trace for the message, then the hosted reply for the same message. Each run
 * is single-turn: nothing from an earlier run is kept or sent. With a fixture name, both come from
 * fixtures/<name>.json and fixtures/reply-<name>.json instead.
 *
 * With a taught pair (never with a fixture), the server first adds it to its FAQ bank; the run on the
 * question follows only when it did, and `taught` holds the server's answer until the next run. A refused
 * pair is an error like a failed trace, but the previous run stays on screen: nothing new starts.
 */
export function useRun(fixture: string | null) {
  const [status, setStatus] = useState<RunStatus>("idle");
  const [error, setError] = useState<string | null>(null);
  const [trace, setTrace] = useState<Trace | null>(null);
  const [gen, setGen] = useState<GenState>(idleGen());
  const [runId, setRunId] = useState(0);
  const [taught, setTaught] = useState<(TeachResult & { asked: string }) | null>(null); // asked: the question as run
  const abortRef = useRef<AbortController | null>(null);

  const run = useCallback(async (text: string, pair: TeachPair | null = null) => {
    abortRef.current?.abort();
    const ac = new AbortController();
    abortRef.current = ac;
    setError(null);
    setTaught(null);
    let userText = text;
    if (pair && !fixture) {
      setStatus("teaching");
      try {
        const res = await teach(pair, ac.signal);
        if (ac.signal.aborted) return;
        // the question as the server stored it: on a repeat in another case it keeps the first spelling,
        // and the encoder is cased, so only that spelling scores 1.000 against the taught entry
        const asked = typeof res.question === "string" && res.question.trim() ? res.question : pair.question;
        setTaught({ ...res, asked });
        userText = asked;
      } catch (e) {
        if (ac.signal.aborted) return;
        setError(e instanceof ScreenError ? e.message : RUN_FAILED);
        setStatus("error");
        return;
      }
    }
    setStatus("tracing");
    setTrace(null);
    setGen(idleGen());
    setRunId((n) => n + 1);

    // 1. the trace: a failure here leaves nothing to show, so it goes to the notice line
    let tr: Trace;
    try {
      // on slow wifi the web fonts can arrive mid-stage and reflow every number: wait for them, 2 s at most
      await Promise.race([document.fonts?.ready, sleep(2000, ac.signal)]);
      if (ac.signal.aborted) return;
      tr = fixture ? await fetchFixture(fixture, ac.signal) : await fetchTrace(userText, true, ac.signal);
    } catch (e) {
      if (ac.signal.aborted) return;
      // only a finished sentence reaches the notice line, never a status code or an exception's text
      setError(e instanceof ScreenError ? e.message : RUN_FAILED);
      setStatus("error");
      return;
    }
    if (ac.signal.aborted) return;
    setTrace(tr);
    setStatus("ready");

    // 2. the reply: a failure here keeps the trace on screen and becomes gen.error (stage 7 says it)
    const onEvent = (ev: ReplyEvent) => {
      if (!ac.signal.aborted) setGen((g) => reduceGen(g, ev));
    };
    setGen({ status: "running" });
    try {
      if (fixture) await replayFixtureReply(fixture, onEvent, ac.signal);
      else await streamReply(userText, onEvent, ac.signal);
      if (ac.signal.aborted) return;
      setGen((g) => (g.status === "running" ? { ...g, status: "error", error: { message: ENDED_EARLY, kind: "network" } } : g));
    } catch (e) {
      if (ac.signal.aborted) return;
      // a refused request and a missing recording say why; a stream that broke off reads like one that ended early
      const error = e instanceof ReplyRefused ? { message: e.message, kind: e.kind }
        : { message: e instanceof ScreenError ? e.message : ENDED_EARLY, kind: "network" as const };
      setGen((g) => ({ ...g, status: "error", error }));
    }
  }, [fixture]);

  useEffect(() => () => abortRef.current?.abort(), []);

  return { status, error, trace, gen, runId, run, taught };
}
