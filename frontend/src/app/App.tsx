import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { MAX_CHARS, parseTeach, type TeachResult } from "../api/client";
import { charsRead } from "../scenes/pieces";
import { STAGES } from "../scenes/registry";
import type { SceneControls, SeekRequest } from "../scenes/types";
import type { Trace } from "../types/trace";
import Controls, { stepSpeed } from "./Controls";
import SceneGuard from "./SceneGuard";
import { useRun } from "./useRun";

/** The question that failed in class: the page opens with it, ready to run. */
const DEFAULT_TEXT = "Where's the refund of my keyboard?";
const PLACEHOLDER = "Ask the shop a question, or teach it one: Q: … A: …";
const START_LINE = "Ask the shop a question and press Run.";
const PIPELINE = "text → numbers → one vector → similarity (facts) → emotion (tone) → system prompt → reply";
/** The contact link in the strip's bottom right corner (styles.css .contact). */
const CONTACT_URL = "https://yipeng-wang.onrender.com/";

// URL options for tests and development: ?fixture=<name>&autorun=1, &stage=<id>, &speed=<n>
const params = new URLSearchParams(window.location.search);
const FIXTURE = params.get("fixture");
const AUTORUN = params.get("autorun") === "1";
const START_STAGE = Math.max(0, STAGES.findIndex((s) => s.id === params.get("stage"))); // first run only
const START_SPEED = Number(params.get("speed")) > 0 ? Number(params.get("speed")) : 1;
const LAST = STAGES.length - 1;
const IDLE_MS = 2500; // the chrome hides this long after the mouse stops
const START_MAX_W = 680; // the centred composer's widest
const MOVE_MS = 300; // centre to strip

/** The encoder reads at most max_tokens tokens; a longer message says so on the notice line. */
function truncationNote(trace: Trace): string | null {
  if (!trace.input.truncated) return null;
  const { read, total } = charsRead(trace);
  return `The encoder reads only the first ${trace.input.max_tokens} tokens of this message (${read} of ${total} characters).`;
}

/** The server took a `Q: … A: …` pair; the run on the question follows. */
function taughtNote(t: TeachResult): string {
  return t.replaced
    ? "Updated that answer in the FAQ. Running your question."
    : `Added to the FAQ, which now holds ${t.n_references.toLocaleString("en-US")} questions. Running your question.`;
}

export default function App() {
  const { status, error, trace, gen, runId, run, taught } = useRun(FIXTURE);
  const [draft, setDraft] = useState(FIXTURE ? "" : DEFAULT_TEXT);
  const [stage, setStage] = useState(0);
  const [replays, setReplays] = useState(0); // Play after the end starts the run again from stage 1
  const [playing, setPlaying] = useState(true);
  const [ended, setEnded] = useState(false);
  const [speed, setSpeed] = useState(START_SPEED);
  const [progress, setProgress] = useState(0);
  const [seek, setSeekState] = useState<SeekRequest | null>(null); // jump request; a new object each time so repeats re-apply
  const seekN = useRef(0);
  const setSeek = useCallback((f: number | null) => setSeekState(f == null ? null : { f, n: ++seekN.current }), []);
  const posRef = useRef({ progress: 0, duration: 0 }); // latest timeline position, for keyboard scrubbing
  const stageRef = useRef(0);

  // Everything but the header shows while the mouse moves and fades after IDLE_MS. Keys never wake
  // it: arrow scrubbing must not pop the composer up.
  const [idle, setIdle] = useState(true);
  useEffect(() => {
    let timer = 0;
    const wake = () => {
      setIdle(false);
      window.clearTimeout(timer);
      timer = window.setTimeout(() => setIdle(true), IDLE_MS);
    };
    const leave = () => { window.clearTimeout(timer); setIdle(true); };
    // a button clicked with the mouse gives its focus back, so the chrome can fade and Space stays a shortcut
    const unfocus = (e: MouseEvent) => {
      if (e.detail > 0) (e.target as HTMLElement | null)?.closest?.("button")?.blur();
    };
    window.addEventListener("mousemove", wake);
    document.documentElement.addEventListener("mouseleave", leave);
    window.addEventListener("click", unfocus);
    return () => {
      window.removeEventListener("mousemove", wake);
      document.documentElement.removeEventListener("mouseleave", leave);
      window.removeEventListener("click", unfocus);
      window.clearTimeout(timer);
    };
  }, []);

  // new run: back to the first stage (the ?stage= jump applies until a message is sent from the composer)
  const startStage = useRef(START_STAGE);
  useEffect(() => {
    setStage(startStage.current); setPlaying(true); setEnded(false); setProgress(0); setSeek(null);
  }, [runId, setSeek]);
  useEffect(() => { stageRef.current = stage; }, [stage]);
  useEffect(() => { posRef.current = { progress: 0, duration: 0 }; }, [stage, replays]); // a new scene reports its own position

  /** Play / Pause. Play after the last stage has finished starts the run again from stage 1. */
  const play = useCallback((on: boolean) => {
    if (on && ended) {
      setEnded(false); setSeek(null); setStage(0); setReplays((n) => n + 1);
    }
    setPlaying(on);
  }, [ended, setSeek]);

  /** Move the scene's playhead by dt seconds (negative = back); crossing an edge changes stage. Pauses playback. */
  const scrub = useCallback((dt: number) => {
    const { progress: pr, duration } = posRef.current;
    const st = stageRef.current;
    setPlaying(false);
    if (duration <= 0) return;
    const next = pr + dt / duration;
    setEnded(false);
    if (next < 0) {
      if (st > 0) { setStage(st - 1); setSeek(1); } // previous stage, at its end
      else setSeek(0);
    } else if (next > 1) {
      if (st < LAST) { setStage(st + 1); setSeek(0); }
      else setSeek(1);
    } else setSeek(next);
  }, [setSeek]);

  useEffect(() => {
    if (AUTORUN && FIXTURE) void run("");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // keyboard: space = play/pause, arrows and , . scrub, up/down = speed, r = restart the stage
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement | null;
      const tag = el?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || el?.isContentEditable) return;
      if (tag === "BUTTON" && (e.key === " " || e.key === "Enter")) return; // a button reached with Tab keeps its own Space/Enter
      if (e.metaKey || e.ctrlKey || e.altKey) return; // leave browser shortcuts alone (Shift is used for bigger steps)
      const once = !e.repeat; // holding a toggle key must not flicker
      if (e.key === " ") { e.preventDefault(); if (once) play(!playing); }
      const FRAME = 1 / 30, STEP = 5 * FRAME, BIG = 1;
      if (e.key === "ArrowLeft") { e.preventDefault(); scrub(-(e.shiftKey ? BIG : STEP)); }
      if (e.key === "ArrowRight") { e.preventDefault(); scrub(e.shiftKey ? BIG : STEP); }
      if (e.key === ",") scrub(-FRAME);
      if (e.key === ".") scrub(FRAME);
      if (e.key === "ArrowUp") { e.preventDefault(); setSpeed((s) => stepSpeed(s, 1)); }
      if (e.key === "ArrowDown") { e.preventDefault(); setSpeed((s) => stepSpeed(s, -1)); }
      if ((e.key === "r" || e.key === "R") && once) { setEnded(false); setSeek(0); setPlaying(true); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [scrub, setSeek, play, playing]);

  const advance = useCallback(() => {
    setSeek(null); // a stage that advances on its own starts the next one from the beginning
    if (stageRef.current >= LAST) { setPlaying(false); setEnded(true); return; }
    setStage((s) => Math.min(s + 1, LAST));
  }, [setSeek]);

  const controls: SceneControls = useMemo(
    () => ({
      playing, speed, seek,
      onComplete: advance,
      onProgress: (p, d) => { posRef.current = { progress: p, duration: d }; setProgress(p); },
    }),
    [playing, speed, seek, advance],
  );

  const busy = status === "teaching" || status === "tracing" || gen.status === "running";
  const text = draft.trim();
  const tooLong = !FIXTURE && text.length > MAX_CHARS;
  const canRun = !busy && (FIXTURE ? true : text.length > 0 && !tooLong); // blank or over-long input never reaches the backend

  // The sent question stays in the box after a run (the page keeps no thread, so it is the record of
  // what was asked); focusing the box selects it whole, so typing replaces it and Enter runs it again.
  const inputRef = useRef<HTMLInputElement>(null);
  const sentText = useRef<string | null>(FIXTURE ? null : DEFAULT_TEXT);
  useEffect(() => {
    if (FIXTURE && trace) { setDraft(trace.input.text); sentText.current = trace.input.text; }
  }, [trace]);
  useEffect(() => { if (!FIXTURE) inputRef.current?.select(); }, []); // the opening question, ready to run or to type over
  // a taught pair: the input keeps the question alone, which is what runs
  useEffect(() => { if (taught) { setDraft(taught.asked); sentText.current = taught.asked; } }, [taught]);
  const selectAll = () => {
    const el = inputRef.current;
    if (el && el.value === sentText.current) requestAnimationFrame(() => el.select()); // after the click places the caret
  };
  const submit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!canRun) return;
    (document.activeElement as HTMLElement | null)?.blur(); // the composer fades with the rest once the run starts
    startStage.current = 0;
    sentText.current = text;
    void run(text, FIXTURE ? null : parseTeach(text)); // `Q: … A: …` teaches the FAQ first, then runs the question
  };

  const current = STAGES[stage];
  const Scene = current.Component;

  // one line under the composer: a refusal, a refused teach or a failed trace, else the truncation note,
  // else the taught pair's note (the reply's own failure is told once, in stage 7)
  const alert = tooLong
    ? `${text.length.toLocaleString("en-US")} characters; one message can have at most ${MAX_CHARS.toLocaleString("en-US")}.`
    : status === "error" ? error
    : null;
  const note = alert ? null : (trace ? truncationNote(trace) : null) ?? (taught ? taughtNote(taught) : null);

  // Start page: until the first trace arrives the composer sits in the middle of the stage. It stays in
  // the footer's DOM and grid (one input, the strip's layout untouched) and is only translated onto a
  // slot in the empty frame. When the first trace arrives the phase goes "start" -> "moving": the
  // composer slides down to the strip while the start text fades, and stage 1 mounts only when the
  // slide has finished ("run"), so the scene never draws under the moving input and starts at t = 0.
  // Fixture pages keep the strip from the first paint, so an autorun never shows the composer in the middle.
  const [phase, setPhase] = useState<"start" | "moving" | "run">(FIXTURE || AUTORUN ? "run" : "start");
  useEffect(() => { if (trace && phase === "start") setPhase("moving"); }, [trace, phase]);
  const start = phase === "start";
  const moving = phase === "moving";
  const frameRef = useRef<HTMLDivElement>(null);
  const slotRef = useRef<HTMLDivElement>(null);
  const composerRef = useRef<HTMLFormElement>(null);
  const noticeRef = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    if (!start) return;
    const place = () => {
      const frame = frameRef.current, slot = slotRef.current, form = composerRef.current, notice = noticeRef.current;
      if (!frame || !slot || !form || !notice) return;
      const els = [form, notice];
      const cap = Math.min(START_MAX_W, frame.getBoundingClientRect().width - 48);
      for (const el of els) { el.style.transform = ""; el.style.maxWidth = `${cap}px`; }
      const f = form.getBoundingClientRect(); // where the strip puts it
      slot.style.width = `${f.width}px`;
      slot.style.height = `${notice.getBoundingClientRect().bottom - f.top}px`;
      const s = slot.getBoundingClientRect();
      for (const el of els) el.style.transform = `translate(${s.left - f.left}px, ${s.top - f.top}px)`;
    };
    place();
    void document.fonts?.ready.then(place);
    window.addEventListener("resize", place);
    return () => window.removeEventListener("resize", place);
  }, [start, alert, note]);
  useLayoutEffect(() => {
    if (!moving) return;
    const els = [composerRef.current, noticeRef.current].filter((el): el is HTMLFormElement | HTMLDivElement => !!el);
    const moves = els.map((el) => {
      const from = { transform: el.style.transform || "none", maxWidth: el.style.maxWidth || "none" };
      el.style.transform = ""; el.style.maxWidth = "";
      const to = { transform: "none", maxWidth: `${el.getBoundingClientRect().width}px` };
      return el.animate([from, to], { duration: MOVE_MS, easing: "cubic-bezier(0.33, 0, 0.2, 1)" });
    });
    let live = true;
    void Promise.all(moves.map((m) => m.finished)).catch(() => {}).finally(() => { if (live) setPhase("run"); });
    return () => { live = false; for (const m of moves) m.cancel(); };
  }, [moving]);
  const onScreen = trace && phase === "run" ? trace : null; // the trace the frame and the header show

  // nothing to hide behind before a run is on screen; a refused teach keeps the run on screen and its sentence in sight
  const chromeHidden = idle && !!onScreen && status !== "error";
  return (
    <div className={`app${chromeHidden ? " idle" : ""}${start || moving ? " lift" : ""}${start ? " start" : !onScreen ? " bare" : ""}`}>
      <header className="topbar">
        <span className="brand">How a language model thinks</span>
        <span className="question">
          {onScreen && (
            <>
              <span className="n">{current.n}</span>
              <span className="title">{current.title}</span>
              <span className="q">{current.question}</span>
            </>
          )}
        </span>
      </header>
      <section className="stage">
        <div className="frame" data-testid="stage-frame" data-stage={current.id} ref={frameRef}>
          {onScreen ? (
            <SceneGuard key={`${runId}-${stage}-${replays}`} stage={current.id}>
              <Scene trace={onScreen} gen={gen} controls={controls} />
            </SceneGuard>
          ) : start || moving ? (
            <div className={`empty start${moving ? " leaving" : ""}`}>
              <p>{START_LINE}</p>
              <div className="slot" ref={slotRef} aria-hidden="true" />
              <p className="dim">{PIPELINE}</p>
            </div>
          ) : (
            <div className="empty">
              <p>{status === "tracing" ? "Running the encoder…" : "Type a question below and press Run."}</p>
              {status !== "tracing" && <p className="dim">{PIPELINE}</p>}
            </div>
          )}
        </div>
      </section>
      <footer className="bottom">
        <Controls playing={playing} onPlay={play} speed={speed} onSpeed={setSpeed} progress={progress} />
        <form className="composer" onSubmit={submit} ref={composerRef}>
          <input
            ref={inputRef}
            data-testid="composer-input"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onFocus={selectAll}
            placeholder={PLACEHOLDER}
            aria-label="message"
            aria-invalid={tooLong || undefined}
            disabled={busy}
            autoFocus={!FIXTURE}
          />
          <button data-testid="composer-send" type="submit" className="run" disabled={!canRun}>{busy ? "Working…" : "Run"}</button>
        </form>
        {/* always one line tall, so a message never shrinks the stage */}
        <div className={`notice${alert ? " error" : ""}`} role={alert ? "alert" : undefined} data-testid="notice" ref={noticeRef}>{alert ?? note}</div>
        {/* the way back for a visitor who arrived from outside: one quiet link in the strip's bottom right corner */}
        <a className="contact" data-testid="contact-link" href={CONTACT_URL} target="_blank" rel="noopener">Contact: Yipeng Wang <span aria-hidden="true">↗</span></a>
      </footer>
    </div>
  );
}
