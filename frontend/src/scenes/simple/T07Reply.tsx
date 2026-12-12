// Stage 7, reply. It opens on stage 6's last frame (the same column, from the same model): the
// instructions fade, and the customer's line moves up as the question being answered. Then the hosted
// model's reply (gen.done.text) appears word by word in large type under it (the hosted call does not
// stream, so this is a reveal, not sampling); under the reply the FAQ entry the model says it used
// (gen.done.used_faq, looked up in gen.prompt.candidates) in the cosine colour, that entry's answer
// verbatim in the quieter cosine colour (at most two lines, cut with an ellipsis), the closest entry when
// that is a different one, the words the reply shares with the shown answer marked in both, and a
// one-line recap of the whole run. A failed call (gen.error) shows the event's sentence in the reply's
// place and nothing else.
import gsap from "gsap";
import { type CSSProperties, useLayoutEffect, useMemo, useRef } from "react";
import type { ReplyCandidate, Trace } from "../../types/trace";
import { fadeIn, fadeOut } from "../../viz/anim";
import { Label, MONO, NUM_STYLE, Scene, UI, uiWidthEstimate } from "../../viz/primitives";
import { fmt, role, theme } from "../../viz/theme";
import { useLiveSceneTimeline } from "../../viz/timeline";
import { L } from "../layout";
import { spaceDelimited } from "../pieces";
import type { GenState, SceneControls, SceneProps } from "../types";
import { Captions, capSwap, holdUntil, SZ, wrapLines } from "./common";
import { ANSWER, InstructionsColumn, instructionsModel } from "./T06Prompt";

type Timeline = gsap.core.Timeline;
const HIDDEN = { opacity: 0 } as const;

// ------------------------------------------------------------------ geometry

/** The reply's box: left edge and width of the wrapping column, the tallest the reply may grow. */
const REPLY = { x: 140, w: 1000, maxH: 290, lh: 1.35 } as const;
/** Reply type sizes, largest first: the first at which the measured reply fits its height is used. */
const REPLY_SIZES = [SZ.big, 34, 32, 30, 28, 26, SZ.text, 22, 20] as const;
/**
 * The block (reply, entry line, answer, quiet line) is centred on cy, its top never above topMin (or
 * `gap` under the carried question), the centre of its last line never below lastMax (above the recap).
 */
const BLOCK = { cy: 326, topMin: 84, lastMax: 556 } as const;
/** The carried question: where its top goes, and the space between it and the reply. */
const QUESTION = { top: 36, gap: 40 } as const;
/** From the reply's last line to the entry line's centre; the quiet line's pitch under the line above it. */
const ENTRY = { gap: 54, pitch: 38, size: SZ.text, quietSize: SZ.note } as const;
/** The used entry's answer: type size, wrap width, line pitch, at most two lines, its gap under the entry line. */
const ANS = { size: SZ.note, w: REPLY.w, pitch: 24, maxLines: 2, gap: 34 } as const;
/** The recap's centre line (above a two-line caption). */
const RECAP_Y = 596;
const LINE_MAX_W = L.W - 2 * L.marginX;
/** The marks' label: size, and its distance under the answer's last line. */
const MARK = { size: 15, gap: 26 } as const;
/** The reveal: every word fades in over `fade` s, all of them within `total` s. */
const REVEAL = { fade: 0.35, total: 2.6, maxGap: 0.2 } as const;

// ------------------------------------------------------------------ text helpers

/** At most n characters, with an ellipsis when cut. (Copied from T06Reply.) */
function clip(t: string, n: number): string {
  const a = Array.from(t);
  return a.length <= n ? t : a.slice(0, n - 1).join("").trimEnd() + "…";
}

/** Box of an HTML element (inside a foreignObject) in the svg's user units. (Copied from T06Reply.) */
function htmlBox(root: SVGSVGElement, el: Element): { x: number; y: number; w: number; h: number } | null {
  const m = root.getScreenCTM();
  if (!m) return null;
  const r = el.getBoundingClientRect();
  const inv = m.inverse();
  const a = new DOMPoint(r.left, r.top).matrixTransform(inv);
  const b = new DOMPoint(r.right, r.bottom).matrixTransform(inv);
  return { x: a.x, y: a.y, w: b.x - a.x, h: b.y - a.y };
}

/** East Asian wide characters (no spaces between words): each is its own reveal step. */
const WIDE = /[ᄀ-ᅟ⺀-꓏가-힣豈-﫿︰-﹏＀-｠　-〿]/u;

/** One span of the reply. `g` is its reveal group (a space-delimited word, or one wide character). */
interface Unit { t: string; g: number; mark: boolean }
type Piece = Unit | { space: string };

/** ten common English function words of 5+ letters, never counted as facts (copied from T06Reply) */
const FUNCTION_WORDS = new Set(["about", "after", "their", "there", "these", "those", "which", "would", "could", "within"]);
/** A word that can carry a fact: a number, or 5+ letters and not a function word (copied from T06Reply). */
const countable = (w: string) => /^\d+$/.test(w) || (/^\p{L}{5,}$/u.test(w) && !FUNCTION_WORDS.has(w));

/** The countable words of `text`, lower case. */
const vocabOf = (text: string) => new Set((text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []).filter(countable));

/**
 * The reply cut into spans: whitespace stays as text between them; each space-delimited word is split
 * into its letter-and-digit runs and the characters around them (so a mark never colours the full stop
 * after a word), and text without spaces into single characters. A run is marked when it is a countable
 * word (case-insensitive) that also occurs in `answer`, the part of the used entry's answer on screen.
 */
function replyPieces(text: string, answer: string | null): { pieces: Piece[]; groups: number; marks: number } {
  const vocab = vocabOf(answer ?? "");
  const pieces: Piece[] = [];
  let g = -1;
  let marks = 0;
  for (const tok of text.match(/\s+|\S+/g) ?? []) {
    if (/^\s/.test(tok)) {
      pieces.push({ space: tok });
      continue;
    }
    g++;
    // a word: wide characters one by one, the rest as letter-and-digit runs and what lies between them
    for (const part of tok.match(/[\p{L}\p{N}]+|[^\p{L}\p{N}]+/gu) ?? []) {
      const chars = Array.from(part);
      if (chars.some((c) => WIDE.test(c))) {
        let run = "";
        const flush = () => { if (run) { pieces.push({ t: run, g, mark: false }); run = ""; } };
        chars.forEach((c, k) => {
          if (WIDE.test(c)) {
            flush();
            if (k > 0 || pieces.length) g++;
            pieces.push({ t: c, g, mark: false });
          } else run += c;
        });
        flush();
        continue;
      }
      const w = part.toLowerCase();
      const mark = /^[\p{L}\p{N}]+$/u.test(part) && countable(w) && vocab.has(w);
      if (mark) marks++;
      pieces.push({ t: part, g, mark });
    }
  }
  // groups are numbered from 0 in reading order; a leading wide character may have skipped 0
  const used = Array.from(new Set(pieces.flatMap((p) => ("t" in p ? [p.g] : [])))).sort((a, b) => a - b);
  const renum = new Map(used.map((v, i) => [v, i]));
  for (const p of pieces) if ("t" in p) p.g = renum.get(p.g)!;
  return { pieces, groups: used.length, marks };
}

/**
 * The used entry's answer, verbatim and quoted, wrapped to at most ANS.maxLines lines. A longer answer is
 * cut at a word (or, without spaces, a character) on the last line, which ends in "…" before the closing
 * quote. `shown` is the answer's text on screen (without the quotes and the ellipsis).
 */
function answerLines(answer: string): { lines: string[]; shown: string } {
  const t = answer.trim().replace(/\s+/g, " ");
  if (!t) return { lines: [], shown: "" };
  const all = wrapLines(`“${t}”`, ANS.size, ANS.w);
  if (all.length <= ANS.maxLines) return { lines: all, shown: t };
  const lines = all.slice(0, ANS.maxLines);
  const spaced = /\s/.test(t);
  const fits = (s: string) => uiWidthEstimate(`${s}…”`, ANS.size) <= ANS.w;
  let last = lines[lines.length - 1];
  // the line as wrapped ends at a word; drop words (or characters) until the ellipsis and quote fit
  while (last && !fits(last)) last = spaced && last.includes(" ") ? last.slice(0, last.lastIndexOf(" ")) : Array.from(last).slice(0, -1).join("");
  last = last.replace(/[\s,;:.]+$/u, "");
  lines[lines.length - 1] = `${last}…”`;
  const shown = lines.join(spaced ? " " : "").replace(/^“/, "").replace(/…”$/, "");
  return { lines, shown };
}

/** One line of the answer as runs of text, the words it shares with the reply marked (see replyPieces). */
function answerRuns(line: string, replyVocab: Set<string>): { t: string; mark: boolean }[] {
  return (line.match(/[\p{L}\p{N}]+|[^\p{L}\p{N}]+/gu) ?? []).map((t) => {
    const w = t.toLowerCase();
    return { t, mark: /^[\p{L}\p{N}]+$/u.test(t) && countable(w) && replyVocab.has(w) };
  });
}

/** A quoted question clipped so `line(q)` fits `maxW` at `size`. */
function fitQuote(question: string, line: (q: string) => string, size: number, maxW: number): string {
  let n = Array.from(question).length;
  const quote = (k: number) => `“${clip(question, k)}”`;
  while (n > 8 && uiWidthEstimate(line(quote(n)), size) > maxW) n--;
  return quote(n);
}

// ------------------------------------------------------------------ model

interface Seg { t: string; color: string; mono?: boolean }

function model(trace: Trace, gen: GenState) {
  const prompt = gen.prompt ?? null;
  const done = gen.done ?? null;
  // a failed call, or (never seen) a reply with no text: one plain sentence in the reply's place
  const error = gen.status === "error"
    ? gen.error ?? { message: "The reply model could not be reached. Press Run to try again.", kind: "network" as const }
    : gen.done && !gen.done.text.trim() ? { message: "The reply model sent back an empty reply. Press Run to try again.", kind: "provider" as const } : null;
  const cands = prompt?.candidates ?? [];
  const used: ReplyCandidate | null = done && done.used_faq != null ? cands.find((c) => c.n === done.used_faq) ?? null : null;
  const closest = cands.find((c) => c.n === 1) ?? null;
  const text = done?.text.trim() ?? "";
  // the used entry's answer (at most two lines); the reply's words are marked against the part on screen
  const ans = used && text ? answerLines(used.answer ?? "") : { lines: [], shown: "" };
  const reply = replyPieces(text, ans.lines.length ? ans.shown : null);
  const replyVocab = vocabOf(text);
  const answer = ans.lines.map((l) => answerRuns(l, replyVocab));
  const answerMarks = answer.flat().filter((r) => r.mark).length;

  // the entry the model used, and the closest one when that is another entry (one quiet line)
  const nSent = cands.length;
  const entrySegs = (q: string): Seg[] => used
    ? [
      { t: `used FAQ entry `, color: role.best }, { t: `${used.n}`, color: role.best, mono: true },
      { t: ` of `, color: role.best }, { t: `${nSent}`, color: role.best, mono: true },
      { t: ` · cosine `, color: role.best }, { t: fmt(used.cos, 3), color: role.best, mono: true },
      { t: ` · ${q}`, color: role.best },
      ...(used.learned ? [{ t: " · added live", color: role.best }] : []), // taught while the server runs
    ]
    : [];
  const segText = (s: Seg[]) => s.map((x) => x.t).join("");
  const entry = used ? entrySegs(fitQuote(used.text, (q) => segText(entrySegs(q)), ENTRY.size, LINE_MAX_W)) : null;
  const closestSegs = (q: string): Seg[] => closest
    ? [
      { t: `closest was entry `, color: theme.textDim }, { t: `${closest.n}`, color: theme.textDim, mono: true },
      { t: ` · cosine `, color: theme.textDim }, { t: fmt(closest.cos, 3), color: theme.textDim, mono: true },
      { t: ` · ${q}`, color: theme.textDim },
    ]
    : [];
  const quiet: Seg[] | null = !done || !text
    ? null
    : used
      ? (used.n !== 1 && closest ? closestSegs(fitQuote(closest.text, (q) => segText(closestSegs(q)), ENTRY.quietSize, LINE_MAX_W)) : null)
      : prompt && nSent === 0
        ? [
          { t: "No FAQ entry was sent: the best cosine, ", color: theme.textDim }, { t: fmt(prompt.best_cosine, 3), color: theme.textDim, mono: true },
          { t: ", is under ", color: theme.textDim }, { t: fmt(prompt.gate, 2), color: theme.textDim, mono: true }, { t: ".", color: theme.textDim },
        ]
        : nSent > 0
          ? nSent === 1
            ? [{ t: "The model did not use the ", color: theme.textDim }, { t: "1", color: theme.textDim, mono: true }, { t: " entry sent.", color: theme.textDim }]
            : [{ t: "The model used none of the ", color: theme.textDim }, { t: `${nSent}`, color: theme.textDim, mono: true }, { t: " entries sent.", color: theme.textDim }]
          : null;

  // the recap: the whole run in numbers, in forms from fullest to shortest; the closing shows the first that fits
  const nPooled = trace.sentence.mean_static.pooled_token_indices.length;
  const unit = spaceDelimited(trace) ? "word" : "piece";
  const top = trace.emotion.top[0];
  const tone = prompt?.tone ?? null;
  const gate = prompt?.gate ?? trace.similarity.reference_gate ?? 0.5;
  const best = prompt?.best_cosine ?? trace.similarity.references[0]?.cos ?? null;
  const A = " → ";
  const recapForm = (vector: boolean, words: boolean, longCos: boolean): Seg[] => {
    const out: Seg[] = [];
    const head = `${words ? `${nPooled} ${unit}${nPooled === 1 ? "" : "s"}${A}` : ""}${vector ? `one vector${A}` : ""}`;
    if (head) out.push({ t: head, color: theme.textDim });
    if (best != null) {
      if (nSent > 0) out.push({ t: `${nSent} entr${nSent === 1 ? "y" : "ies"} sent, ${longCos ? "best cosine" : "best"} `, color: role.best }, { t: fmt(best, 3), color: role.best, mono: true });
      else out.push({ t: `nothing close (${longCos ? "best cosine" : "best"} `, color: theme.textDim }, { t: fmt(best, 3), color: theme.textDim, mono: true }, { t: " < ", color: theme.textDim }, { t: fmt(gate, 2), color: theme.textDim, mono: true }, { t: ")", color: theme.textDim });
      out.push({ t: " · ", color: theme.textDim });
    }
    out.push({ t: `${top.label} `, color: role.follow }, { t: fmt(top.p, 3), color: role.follow, mono: true });
    if (tone) out.push({ t: `${A}${tone.rule} tone`, color: role.follow });
    return out;
  };
  const recaps = [recapForm(true, true, true), recapForm(false, true, true), recapForm(false, true, false), recapForm(false, false, false)];

  // the error sentence in the reply's place: one or two lines, never shrunk below SZ.text
  const errSize = error ? ([30, 28, 26, SZ.text] as const).find((s) => uiWidthEstimate(error.message, s) <= REPLY.w) ?? SZ.text : SZ.text;
  const errLines = error ? wrapLines(clip(error.message, 240), errSize, REPLY.w) : [];

  return {
    prompt, done, error, used, text, reply, answer, answerMarks, entry, quiet, recaps, errSize, errLines,
    caps: {
      c1: "The reply model read the instructions from stage 6 and wrote this reply.",
      c2: "Every step before the reply was arithmetic on real numbers. Try another sentence.",
      cErr: "Every step before the reply was arithmetic on real numbers.",
    },
  };
}

type Model = ReturnType<typeof model>;

// ------------------------------------------------------------------ beats

/** Sets the reply's type size: the largest of REPLY_SIZES whose measured height fits `maxH`; returns its measured box. */
function sizeReply(root: SVGSVGElement, maxH: number): { h: number; left: number; right: number } {
  const inner = root.querySelector<HTMLDivElement>(".t7-inner");
  const spans = Array.from(root.querySelectorAll<HTMLSpanElement>(".t7-w"));
  if (!inner) return { h: 0, left: REPLY.x, right: REPLY.x };
  const measure = () => {
    const boxes = spans.map((s) => htmlBox(root, s)).filter((b): b is NonNullable<typeof b> => !!b && b.w > 0);
    if (!boxes.length) return null;
    const top = Math.min(...boxes.map((b) => b.y));
    const bottom = Math.max(...boxes.map((b) => b.y + b.h));
    return { h: bottom - top, left: Math.min(...boxes.map((b) => b.x)), right: Math.max(...boxes.map((b) => b.x + b.w)) };
  };
  let got = null as ReturnType<typeof measure>;
  for (const size of REPLY_SIZES) {
    inner.style.fontSize = `${size}px`;
    got = measure();
    if (!got || got.h <= maxH) break;
  }
  return got ?? { h: 0, left: REPLY.x, right: REPLY.x };
}

/** The customer's line in the carried column (stage 6's user message, first line). */
const carriedLine = (root: SVGSVGElement) => root.querySelector<HTMLElement>(".t7-carry .t6-line[data-customer]");

/**
 * Where the carried question ends once it has moved up (QUESTION.top plus its measured height), or null
 * when nothing is carried. Its height does not change when it moves, so this holds before and after.
 */
function questionBottom(root: SVGSVGElement): number | null {
  const el = carriedLine(root);
  const b = el ? htmlBox(root, el) : null;
  return b ? QUESTION.top + b.h : null;
}

/**
 * Stage 6's last frame becomes this stage's first: the system message, the labels, the boxes and the
 * rest of the user message fade; the customer's line (same place, size and colour) moves up and stays
 * as the question the reply answers. Then, if the reply is not here yet, the waiting line.
 */
function carryBeat(tl: Timeline, root: SVGSVGElement, waiting: () => boolean) {
  const col = root.querySelector(".t7-carry");
  const line = carriedLine(root);
  if (!col || !line) return;
  const rest = Array.from(col.querySelectorAll(".t6-line, .t6-label")).filter((el) => el !== line);
  fadeOut(tl, rest, 0.5, 0.15);
  tl.to(col.querySelectorAll(".t6-box"), {
    backgroundColor: "rgba(16, 19, 26, 0)", borderColor: "rgba(39, 48, 67, 0)", duration: 0.5, ease: theme.ease.inOut,
  }, 0.15);
  // up to QUESTION.top and centred on its text (the union of its spans), measured on the tween's first
  // frame (fonts loaded, the column laid out), before any move
  let d: { x: number; y: number } | null = null;
  const delta = () => {
    if (!d) {
      const b = htmlBox(root, line);
      const ink = Array.from(line.querySelectorAll("span")).map((s) => htmlBox(root, s)).filter((v): v is NonNullable<typeof v> => !!v && v.w > 0);
      const left = ink.length ? Math.min(...ink.map((v) => v.x)) : b?.x ?? 0;
      const right = ink.length ? Math.max(...ink.map((v) => v.x + v.w)) : (b ? b.x + b.w : 0);
      d = { x: L.W / 2 - (left + right) / 2, y: b ? QUESTION.top - b.y : 0 };
    }
    return d;
  };
  tl.to(line, { x: () => delta().x, y: () => delta().y, duration: 0.9, ease: theme.ease.inOut }, 0.55);
  // the waiting line only while the reply is still on its way (a call, not a tween: a replay never shows it)
  tl.call(() => {
    const wait = root.querySelector(".t7-wait");
    if (wait && waiting()) gsap.to(wait, { opacity: 1, duration: 0.3, ease: theme.ease.smooth });
  }, [], 1.45);
}

/**
 * The waiting line goes once the result is here, outside the timeline: a rewind to 0 (r, scrubbing)
 * must not bring "waiting" back while the reply is at hand. The scene's gsap context still reverts it.
 */
function leaveWaiting(root: SVGSVGElement) {
  const wait = root.querySelector(".t7-wait");
  if (wait) {
    gsap.killTweensOf(wait);
    gsap.to(wait, { opacity: 0, duration: 0.3, ease: theme.ease.smooth });
  }
}

/** The reply arrived: it appears word by word, then the entry it used and its answer, the marks and the recap. */
function replyBeat(tl: Timeline, root: SVGSVGElement, m: Model, complete: () => void) {
  leaveWaiting(root);
  const replyG = root.querySelector<SVGGElement>(".t7-reply");
  if (!replyG) return;
  const markEl = root.querySelector<SVGTextElement>(".t7-mark");
  const markedSpans = Array.from(root.querySelectorAll<HTMLSpanElement>(".t7-w[data-mark='1']"));
  const answerMarks = Array.from(root.querySelectorAll<SVGTSpanElement>(".t7-amark"));
  const entryEl = root.querySelector<SVGGElement>(".t7-entry");
  const answerEl = root.querySelector<SVGGElement>(".t7-answer");
  const quietEl = root.querySelector<SVGGElement>(".t7-quiet");

  // the lines under the reply, as offsets from the reply's last line: entry, answer, the marks' label, quiet
  const nAns = entryEl && answerEl ? m.answer.length : 0;
  let y: number = ENTRY.gap;
  const entryOff = entryEl ? y : null;
  const answerOff = nAns ? y + ANS.gap : null;
  if (answerOff != null) y = answerOff + (nAns - 1) * ANS.pitch;
  const markOff = markEl && answerOff != null ? y + MARK.gap : null;
  if (markOff != null) y = markOff;
  const quietOff = quietEl ? (entryEl ? y + ENTRY.pitch : y) : null;
  if (quietOff != null) y = quietOff;
  const tail = entryEl || quietEl ? y : 0;

  // the reply's size: the largest that leaves room for the lines under it between the question and the recap
  const qBottom = questionBottom(root);
  const topMin = qBottom != null ? qBottom + QUESTION.gap : BLOCK.topMin;
  const box = sizeReply(root, Math.max(60, Math.min(REPLY.maxH, BLOCK.lastMax - tail - topMin)));
  // the reply box's top inside the foreignObject (its first span's top), so the block is placed by its ink
  const firstSpan = root.querySelector(".t7-w");
  const spanTop0 = firstSpan ? htmlBox(root, firstSpan)?.y ?? 0 : 0;
  const lineH = Math.max(1, box.h);
  const top = Math.max(topMin, Math.min(BLOCK.cy - (lineH + tail) / 2, BLOCK.lastMax - lineH - tail));
  const dx = (L.W - (box.right - box.left)) / 2 - box.left;
  gsap.set(replyG, { x: dx, y: top - spanTop0 });
  const bottom = top + lineH;
  if (entryEl && entryOff != null) gsap.set(entryEl, { y: bottom + entryOff });
  if (answerEl && answerOff != null) gsap.set(answerEl, { y: bottom + answerOff });
  if (markEl && markOff != null) gsap.set(markEl, { y: bottom + markOff });
  if (quietEl && quietOff != null) gsap.set(quietEl, { y: bottom + quietOff });

  // the reply, one word (or one wide character) after another
  const c1 = root.querySelector(".c1");
  if (c1) fadeIn(tl, c1, 0.4, 0.2);
  const t0 = 0.4;
  const n = m.reply.groups;
  const gap = n > 1 ? Math.min(REVEAL.maxGap, (REVEAL.total - REVEAL.fade) / (n - 1)) : 0;
  for (let g = 0; g < n; g++) fadeIn(tl, root.querySelectorAll(`.t7-w[data-g="${g}"]`), REVEAL.fade, t0 + g * gap);
  const revealed = t0 + (n - 1) * gap + REVEAL.fade;

  // the entry it used and its answer (or why none), then the closest one when that is another entry
  let at = revealed + 0.5;
  if (entryEl) { fadeIn(tl, entryEl, 0.5, at); at += 0.7; }
  if (answerEl && nAns) { fadeIn(tl, answerEl, 0.5, at); at += 1.2; }
  if (quietEl) { fadeIn(tl, quietEl, 0.5, at); at += 0.9; }

  // the marks: the words the reply shares with the answer on screen turn the cosine colour in both
  if (markEl && (markedSpans.length || answerMarks.length)) {
    const STAG = 0.07;
    const t = at + 0.3;
    markedSpans.forEach((s, i) => {
      tl.fromTo(s, { color: theme.text }, { color: role.best, duration: 0.4, ease: theme.ease.inOut, immediateRender: false }, t + i * STAG);
    });
    answerMarks.forEach((s, i) => {
      tl.fromTo(s, { fill: ANSWER }, { fill: role.best, duration: 0.4, ease: theme.ease.inOut, immediateRender: false }, t + i * STAG);
    });
    fadeIn(tl, markEl, 0.35, t + 0.2);
    at = t + 0.4 + Math.max(markedSpans.length, answerMarks.length) * STAG + 0.3;
  }

  // the recap: the first form whose measured line fits the frame
  const forms = Array.from(root.querySelectorAll<SVGGElement>(".t7-recap"));
  const fits = (g: SVGGElement) => {
    const el = g.querySelector("text");
    return !el || el.getComputedTextLength() <= LINE_MAX_W;
  };
  const recap = forms.find(fits) ?? forms[forms.length - 1];
  const end = Math.max(at + 1.5, 8.6);
  capSwap(tl, c1, root.querySelector(".c2"), end);
  if (recap) fadeIn(tl, recap, 0.5, end);
  holdUntil(tl, end + 0.7 + 6.5);
  tl.call(complete);
}

/** The call failed: its sentence in the reply's place, then the closing caption. */
function errorBeat(tl: Timeline, root: SVGSVGElement, complete: () => void) {
  leaveWaiting(root);
  fadeIn(tl, root.querySelector(".t7-error"), 0.5, 0.3);
  fadeIn(tl, root.querySelector(".cerr"), 0.4, 1.2);
  holdUntil(tl, 7);
  tl.call(complete);
}

// ------------------------------------------------------------------ live bookkeeping (adapted from T06Reply's useLiveBeats)

/**
 * Appends the carry from stage 6 at once (when there is one) and the result beat once the reply (or its
 * failure) is here, in that order; a new timeline (StrictMode remount) gets both again.
 */
function useBeats(
  live: ReturnType<typeof useLiveSceneTimeline>,
  carry: ((tl: Timeline, root: SVGSVGElement) => void) | null,
  ready: boolean,
  build: (tl: Timeline, root: SVGSVGElement, complete: () => void) => void,
  controls: SceneControls,
) {
  const st = useRef<{ tl: Timeline | null; carried: boolean; added: boolean }>({ tl: null, carried: false, added: false });
  const ctl = useRef(controls);
  ctl.current = controls;
  const fn = useRef(build);
  fn.current = build;
  useLayoutEffect(() => {
    const tl = live.timeline();
    const root = live.ref.current;
    if (!tl || !root) return;
    if (st.current.tl !== tl) st.current = { tl, carried: false, added: false };
    if (carry && !st.current.carried) {
      st.current.carried = true;
      live.append((sub) => carry(sub, root));
    }
    if (!ready || st.current.added) return;
    st.current.added = true;
    // every pass over the end reports it (r restarts the stage, and the last stage must end again)
    live.append((sub) => fn.current(sub, root, () => ctl.current.onComplete?.()));
    // a timeline that sat empty while it waited may have finished; carry on from where it is
    if (ctl.current.playing) tl.play();
  });
}

// ------------------------------------------------------------------ scene

function SegText({ segs, size }: { segs: readonly Seg[]; size: number }) {
  return (
    <text x={L.W / 2} y={0} textAnchor="middle" dominantBaseline="central" fontFamily={UI} fontSize={size} style={{ whiteSpace: "pre" }}>
      {segs.map((s, i) => (
        <tspan key={i} fill={s.color} fontFamily={s.mono ? MONO : undefined} style={s.mono ? NUM_STYLE : undefined}>{s.t}</tspan>
      ))}
    </text>
  );
}

export default function T07Reply({ trace, gen, controls }: SceneProps) {
  const m = useMemo(() => model(trace, gen), [trace, gen]);
  const ready = !!m.done || !!m.error;
  const live = useLiveSceneTimeline(controls, ready);
  // stage 6's last frame (the same column from the same model), carried only when the instructions were
  // here as the stage began
  const prompt = gen.prompt;
  const carryModel = useMemo(() => (prompt ? instructionsModel(trace, prompt) : null), [trace, prompt]);
  const carried = useRef(!!carryModel);
  const carry = carried.current ? carryModel : null;
  // the waiting line exists only when the reply was not here as the stage began (no flash on a replay);
  // with a carry it shows after the carry, and only while the reply is still on its way
  const waited = useRef(!ready);
  const readyRef = useRef(ready);
  readyRef.current = ready;
  useBeats(
    live,
    carry ? (tl, root) => carryBeat(tl, root, () => !readyRef.current) : null,
    ready,
    (tl, root, complete) => (m.error ? errorBeat(tl, root, complete) : replyBeat(tl, root, m, complete)),
    controls,
  );

  return (
    <Scene ref={live.ref} aria-label="Reply">
      {/* where stage 6 left off: the instructions as sent; the customer's line stays as the question */}
      {carry && (
        <g className="t7-carry">
          <InstructionsColumn p={carry} final />
        </g>
      )}

      {waited.current && (
        <g className="t7-wait" style={carry ? HIDDEN : undefined}>
          <Label x={L.W / 2} y={BLOCK.cy} text="waiting for the reply model…" size={SZ.note} color={theme.textDim} />
        </g>
      )}

      {m.error && (
        <g className="t7-error" style={HIDDEN}>
          {m.errLines.map((t, i) => (
            <Label key={i} x={L.W / 2} y={BLOCK.cy + (i - (m.errLines.length - 1) / 2) * m.errSize * 1.35} text={t} size={m.errSize} color={theme.text} />
          ))}
        </g>
      )}

      {m.done && !m.error && (
        <g className="t7-block">
          {/* the reply: one span per word part or wide character; placed and sized by the beat */}
          <g className="t7-reply">
            <foreignObject x={REPLY.x} y={0} width={REPLY.w} height={REPLY.maxH + 120} style={{ overflow: "visible" }}>
              <div className="t7-inner" data-testid="reply-text" style={{ fontFamily: UI, fontSize: SZ.big, lineHeight: REPLY.lh, color: theme.text, whiteSpace: "pre-line", overflowWrap: "break-word", textWrap: "pretty" } as CSSProperties}>
                {m.reply.pieces.map((p, i) => ("space" in p
                  ? p.space
                  : <span key={i} className="t7-w" data-g={p.g} data-mark={p.mark ? "1" : undefined} style={HIDDEN}>{p.t}</span>))}
              </div>
            </foreignObject>
          </g>
          {m.entry && (
            <g className="t7-entry" style={HIDDEN}><SegText segs={m.entry} size={ENTRY.size} /></g>
          )}
          {/* the used entry's answer, verbatim, in the quieter cosine colour (lines placed from y = 0 by the beat) */}
          {m.entry && m.answer.length > 0 && (
            <g className="t7-answer" style={HIDDEN}>
              {m.answer.map((runs, i) => (
                <text key={i} x={L.W / 2} y={i * ANS.pitch} textAnchor="middle" dominantBaseline="central" fontFamily={UI} fontSize={ANS.size} fill={ANSWER} style={{ whiteSpace: "pre" }}>
                  {runs.map((r, j) => <tspan key={j} className={r.mark ? "t7-amark" : undefined}>{r.t}</tspan>)}
                </text>
              ))}
            </g>
          )}
          {m.entry && m.answer.length > 0 && (m.reply.marks > 0 || m.answerMarks > 0) && (
            <text className="t7-mark" x={L.W / 2} y={0} textAnchor="middle" dominantBaseline="central" fontFamily={UI} fontSize={MARK.size} fill={role.best} style={HIDDEN}>Words in both the reply and this answer</text>
          )}
          {m.quiet && (
            <g className="t7-quiet" style={HIDDEN}><SegText segs={m.quiet} size={ENTRY.quietSize} /></g>
          )}
          {m.recaps.map((segs, i) => (
            <g key={i} className="t7-recap" data-form={i} transform={`translate(0 ${RECAP_Y})`} style={HIDDEN}><SegText segs={segs} size={SZ.text} /></g>
          ))}
        </g>
      )}

      <Captions className="c1" text={m.caps.c1} />
      <Captions className="c2" text={m.caps.c2} />
      <Captions className="cerr" text={m.caps.cErr} />
    </Scene>
  );
}
