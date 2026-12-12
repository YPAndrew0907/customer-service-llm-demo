// Simple mode, stage 6: system prompt. The two results of the mathematics become words for the reply
// model. Sources first: the top feeling (from stage 5's bars) with the tone rule it picks and the rule's
// sentence (yellow), and the closest FAQ entries from stage 3 (teal: "[n] cosine question"), or one dim
// line when none is close enough. Then the instructions as the reply model receives them, cut from the
// exact strings of the prompt event (gen.prompt.system and gen.prompt.user, never rebuilt or reformatted
// here) and folded to what the mathematics wrote:
//   system message: its opening sentence, the "Tone: ..." line with the tone sentence large in yellow,
//                   one dim bracketed marker for the fixed rules and the closing line;
//   user message:   the customer's message, the heading of the entries, the first entries (their
//                   "[n] (cosine ...) Q: ..." line in teal, the "A: ..." line in a quieter teal, cut to one
//                   line), one dim bracketed marker for the entries not shown.
// Every piece of text in the two panels is a verbatim slice of the sent strings, except the fold markers
// (dim, italic, in square brackets) and the ellipsis that ends a cut answer.
// Stage 7 opens on this stage's last frame: it renders the same column (InstructionsColumn, final) from
// the same model (instructionsModel), then keeps only the customer's line.
// Data: gen.prompt (system, user, tone, candidates, best_cosine, gate), trace.emotion.top (the bars).
import gsap from "gsap";
import { type CSSProperties, useLayoutEffect, useMemo, useRef } from "react";
import type { ReplyCandidate, ReplyErrorData, ReplyPromptData, Trace } from "../../types/trace";
import { fadeIn, fadeOut, tweenValue } from "../../viz/anim";
import { KNOCKOUT, Label, MONO, monoWidth, NUM_STYLE, Scene, UI, uiWidthEstimate } from "../../viz/primitives";
import { fmt, role, theme } from "../../viz/theme";
import { useLiveSceneTimeline } from "../../viz/timeline";
import { L } from "../layout";
import type { SceneControls, SceneProps } from "../types";
import { Captions, capSwap, fitWrapped, q, qa, SZ, TextBlock } from "./common";
import { barsModel, EmotionBars } from "./T05Feeling";

type Timeline = gsap.core.Timeline;
const HIDDEN = { opacity: 0 } as const;

// ------------------------------------------------------------------ geometry (viewBox units)

/** The instructions column: both messages, stacked, full width, above the caption band. */
const COL = { x: L.marginX, w: L.W - 2 * L.marginX, top: 20, bottom: 630 } as const;
/** label row, box padding and border, gap between the two messages */
const BOX = { label: 28, labelSize: 16, padX: 18, padY: 10, border: 1, gap: 16 } as const;
/** text width inside a message box */
const TEXT_W = COL.w - 2 * (BOX.padX + BOX.border);
/** The sources, in the lower half while the instructions are still empty. Left: emotion; right: cosine. */
const SRC = { lx: L.marginX, lw: 520, rx: 616, rw: L.W - L.marginX - 616, y0: 432, noteY: 470, textY: 508, bottom: 600, pitch: 36, size: 18 } as const;
const MAX_SHOWN = 3;
/** line height of every line in the two messages */
const LH = 1.3;
/** the customer's message is cut after this many lines (up to 2,000 characters can be sent) */
const CUST_LINES = 3;

/** Type sizes of the two messages, largest first; the first at which everything fits is used. */
interface Sizes { open: number; tone: number; fold: number; cust: number; head: number; q: number; a: number }
const TIERS: readonly Sizes[] = [
  { open: 21, tone: 30, fold: 18, cust: 26, head: 19, q: 23, a: 19 },
  { open: 20, tone: 28, fold: 17, cust: 24, head: 18, q: 21, a: 18 },
  { open: 19, tone: 26, fold: 16, cust: 22, head: 17, q: 20, a: 17 },
  { open: 18, tone: 24, fold: 16, cust: 20, head: 16, q: 19, a: 16 },
  { open: 17, tone: 22, fold: 15, cust: 19, head: 15, q: 18, a: 15 },
  { open: 16, tone: 20, fold: 15, cust: 18, head: 15, q: 17, a: 15 },
];

/** a colour between `a` and `b` (hex), `t` of the way from b to a */
function mix(a: string, b: string, t: number): string {
  const ch = (s: string, i: number) => parseInt(s.slice(1 + 2 * i, 3 + 2 * i), 16);
  return "#" + [0, 1, 2].map((i) => Math.round(ch(a, i) * t + ch(b, i) * (1 - t)).toString(16).padStart(2, "0")).join("");
}
/** the answers: the cosine colour, quieter (stage 7 shows the used entry's answer in it too) */
export const ANSWER = mix(role.best, theme.bg, 0.7);

// ------------------------------------------------------------------ the exact strings, cut and folded

/**
 * fixed, tone, customer, idx, cos, q, entry, answer, nofaq: verbatim slices of the sent strings.
 * cut: the ellipsis that ends a cut answer. fold: a marker for folded text (dim, italic, bracketed).
 */
type Kind = "fixed" | "tone" | "customer" | "idx" | "cos" | "q" | "entry" | "answer" | "cut" | "nofaq" | "fold";
interface Part { text: string; kind: Kind; n?: number; more?: boolean }
/** One line (or wrapped paragraph) of a message: its parts, type size, space above; `one` keeps it to one line. */
interface Line { parts: Part[]; size: number; gap: number; one?: boolean; balance?: boolean; customer?: boolean }

const colorOf = (k: Kind) =>
  k === "tone" ? role.follow
    : k === "customer" ? theme.text
      : k === "fixed" || k === "fold" ? theme.textDim
        : k === "answer" || k === "cut" ? ANSWER
          : role.best;

const part = (text: string, kind: Kind, n?: number): Part[] => (text ? [{ text, kind, n }] : []);
const FIXED_NOTE = "fixed text, the same for every question (folded)";

/**
 * The system message, folded: its opening sentence (with " […]" when more text follows before the tone
 * line), the line that holds the tone sentence, and one marker for everything after it (the rules,
 * counted from the text, and the closing line).
 */
function systemLines(system: string, tone: string, S: Sizes): Line[] {
  const at = tone ? system.indexOf(tone) : -1;
  const ls = at < 0 ? system.length : system.lastIndexOf("\n", at) + 1;
  const stop = /\.(?=\s|$)/.exec(system);
  const nl = system.indexOf("\n");
  let openEnd = stop ? stop.index + 1 : nl < 0 ? system.length : nl;
  if (openEnd > ls) openEnd = 0; // the tone line starts inside the first sentence: no opening line
  const lines: Line[] = [];
  if (openEnd > 0) {
    const skipped = system.slice(openEnd, ls).trim() !== "";
    lines.push({ size: S.open, gap: 0, parts: [...part(system.slice(0, openEnd), "fixed"), ...(skipped ? part(" […]", "fold") : [])] });
  }
  if (at < 0) {
    // the tone sentence is not in the message (never seen): only the marker for the rest
    if (system.slice(openEnd).trim()) lines.push({ size: S.fold, gap: lines.length ? 0.5 * S.open : 0, one: true, parts: part(`[the rest: ${FIXED_NOTE}]`, "fold") });
    return lines;
  }
  let le = system.indexOf("\n", at + tone.length);
  if (le < 0) le = system.length;
  lines.push({
    size: S.tone, gap: lines.length ? 0.45 * S.open : 0, balance: true,
    parts: [...part(system.slice(ls, at), "fixed"), ...part(tone, "tone"), ...part(system.slice(at + tone.length, le), "fixed")],
  });
  const after = system.slice(le);
  if (after.trim()) {
    const rules = Array.from(after.matchAll(/^[ \t]*(\d+)\.[ \t].*$/gm));
    let what = "the rest";
    if (rules.length) {
      const last = rules[rules.length - 1];
      const closing = after.slice((last.index ?? 0) + last[0].length).trim() !== "";
      const first = rules[0][1];
      what = `${rules.length === 1 ? `Rule ${first}` : `Rules ${first} to ${last[1]}`}${closing ? " and the closing line" : ""}`;
    }
    lines.push({ size: S.fold, gap: 0.4 * S.tone, one: true, parts: part(`[${what}: ${FIXED_NOTE}]`, "fold") });
  }
  return lines;
}

/**
 * The user message, folded: the customer's line (cut after CUST_LINES lines), then either the sentence
 * that says no entry is provided, or the heading of the entries, the first `k` entries (the question line
 * whole, the answer line cut to one line) and one marker for the rest. Returns how many entries it shows.
 */
function userLines(user: string, cands: readonly ReplyCandidate[], k: number, S: Sizes): { lines: Line[]; shown: number } {
  const lines: Line[] = [];
  const cm = /^(Customer message: )("[\s\S]*?")(?=\n\n|$)/.exec(user);
  let i: number;
  if (cm) {
    lines.push(customerLine(cm[1], cm[2], "customer", S.cust));
    i = cm[0].length;
  } else {
    const e = user.indexOf("\n\n");
    const first = e < 0 ? user : user.slice(0, e);
    lines.push(customerLine("", first, "fixed", S.cust));
    i = first.length;
  }
  const gap1 = 0.5 * S.cust;
  if (!cands.length) {
    // under the gate: the sentence that says no entry is provided
    const t = user.slice(i).replace(/^\n+/, "");
    if (t) lines.push({ size: S.q, gap: gap1, parts: part(t, cm ? "nofaq" : "fixed") });
    return { lines, shown: 0 };
  }
  // entry starts ("\n[n] "), in order
  const starts: number[] = [];
  for (let j = 0; j < cands.length; j++) {
    const s = user.indexOf(`\n[${cands[j].n}] `, j ? starts[j - 1] + 1 : i);
    if (s < 0) break;
    starts.push(s);
  }
  if (!starts.length) {
    lines.push({ size: S.fold, gap: gap1, one: true, parts: part(`[the rest of the message: ${cands.length} FAQ entr${cands.length === 1 ? "y" : "ies"} (folded)]`, "fold") });
    return { lines, shown: 0 };
  }
  const head = user.slice(i, starts[0]).replace(/^\n+/, "");
  if (head) lines.push({ size: S.head, gap: gap1, parts: part(head, "fixed") });
  const shown = Math.min(k, starts.length);
  let cut = 0;
  for (let j = 0; j < shown; j++) {
    const n = cands[j].n;
    const entry = user.slice(starts[j] + 1, j + 1 < starts.length ? starts[j + 1] : user.length);
    const nl = entry.indexOf("\n");
    const qLine = nl < 0 ? entry : entry.slice(0, nl);
    const rest = nl < 0 ? "" : entry.slice(nl + 1);
    const parts: Part[] = [];
    const hm = /^(\[\d+\])( \(cosine )([^)\s]+)(\) Q: )/.exec(qLine);
    if (!hm) parts.push(...part(qLine, "entry", n));
    else {
      parts.push(...part(hm[1], "idx", n), ...part(hm[2], "entry", n), ...part(hm[3], "cos", n), ...part(hm[4], "entry", n));
      const after = qLine.slice(hm[0].length);
      const qt = cands[j].text;
      if (qt && after.startsWith(qt)) parts.push(...part(qt, "q", n), ...part(after.slice(qt.length), "entry", n));
      else parts.push(...part(after, "entry", n));
    }
    lines.push({ size: S.q, gap: j ? 0.35 * S.q : 0.3 * S.head, parts });
    if (rest.trim()) {
      const nl2 = rest.indexOf("\n");
      const aLine = (nl2 < 0 ? rest : rest.slice(0, nl2)).replace(/\s+$/, "");
      const more = nl2 >= 0 && rest.slice(nl2).trim() !== "";
      const a = fitOneLine(aLine, S.a, TEXT_W);
      const isCut = more || a.length < aLine.length;
      if (isCut) cut++;
      lines.push({ size: S.a, gap: 0, one: true, parts: [...part(a, "answer", n), ...(isCut ? part("…", "cut", n) : [])] });
    }
  }
  const restN = cands.length - shown;
  const cutNote = cut === 1 ? "long answer cut to one line" : "long answers cut to one line";
  const note = restN > 0
    ? `[… ${restN} more entr${restN === 1 ? "y" : "ies"}, folded${cut ? `; ${cutNote}` : ""}]`
    : cut ? `[${cutNote}]` : "";
  if (note) lines.push({ size: S.fold, gap: 0.45 * S.q, one: true, parts: [{ text: note, kind: "fold", more: restN > 0 }] });
  return { lines, shown };
}

/** The customer's line; a quote longer than CUST_LINES lines is cut at a space and a marker counts the rest. */
function customerLine(prefix: string, quote: string, kind: Kind, size: number): Line {
  const line = (qt: string, marker: string): Line => ({ size, gap: 0, customer: true, parts: [...part(prefix, "fixed"), ...part(qt, kind), ...part(marker, "fold")] });
  const whole = line(quote, "");
  const maxH = CUST_LINES * size * LH + 2;
  if (linesHeight([whole]) <= maxH) return whole;
  const chars = Array.from(quote);
  const marker = (k: number) => ` [… ${(chars.length - k).toLocaleString("en-US")} more characters, folded]`;
  const at = (k: number) => line(chars.slice(0, k).join(""), marker(k));
  let lo = 0;
  let hi = chars.length - 1;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (linesHeight([at(mid)]) <= maxH) lo = mid;
    else hi = mid - 1;
  }
  const head = chars.slice(0, lo).join("");
  const sp = head.lastIndexOf(" ");
  const k = sp > head.length / 2 ? Array.from(head.slice(0, sp)).length : lo;
  return at(k);
}

/** The longest prefix of `text` (cut at a space) that fits `maxW` on one line at `size` with "…" after it. */
function fitOneLine(text: string, size: number, maxW: number): string {
  if (textWidth(text, size) <= maxW) return text;
  const lead = /^\s*/.exec(text)?.[0].length ?? 0;
  const cuts: number[] = [];
  for (let i = lead; i < text.length; i++) if (text[i] === " ") cuts.push(i);
  const trim = (c: number) => text.slice(0, c).replace(/[\s,;:]+$/, "");
  let lo = -1;
  let hi = cuts.length - 1;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (textWidth(trim(cuts[mid]) + "…", size) <= maxW) lo = mid;
    else hi = mid - 1;
  }
  if (lo >= 0) return trim(cuts[lo]);
  // one long word: cut by characters
  let s = text;
  while (s.length > lead + 1 && textWidth(s + "…", size) > maxW) s = s.slice(0, -1);
  return s;
}

// ------------------------------------------------------------------ measuring (the browser lays out the exact text)

let probe: HTMLDivElement | null = null;
function getProbe(): HTMLDivElement {
  if (!probe) {
    probe = document.createElement("div");
    probe.setAttribute("aria-hidden", "true");
    probe.style.cssText = `position:absolute;left:-10000px;top:0;visibility:hidden;display:flow-root;font-family:${UI}`;
    document.body.appendChild(probe);
  }
  probe.style.width = `${TEXT_W}px`;
  return probe;
}

/** The style of one line, shared by the scene and the probe. */
const lineStyle = (l: Line): CSSProperties => ({
  fontSize: l.size, lineHeight: LH, marginTop: l.gap, overflowWrap: "break-word",
  ...(l.one ? { whiteSpace: "pre", overflow: "hidden", textOverflow: "ellipsis" } : { whiteSpace: "pre-wrap" }),
  ...(l.balance ? { textWrap: "balance" } : {}),
} as CSSProperties);
const partStyle = (p: Part): CSSProperties => ({
  color: colorOf(p.kind), ...(p.kind === "cos" ? { ...NUM_STYLE, fontFamily: MONO } : {}), ...(p.kind === "fold" ? { fontStyle: "italic" } : {}),
});

function probeLine(l: Line): HTMLDivElement {
  const d = document.createElement("div");
  d.style.fontSize = `${l.size}px`;
  d.style.lineHeight = String(LH);
  d.style.marginTop = `${l.gap}px`;
  d.style.whiteSpace = l.one ? "pre" : "pre-wrap";
  d.style.overflowWrap = "break-word";
  if (l.one) d.style.overflow = "hidden";
  if (l.balance) d.style.setProperty("text-wrap", "balance");
  for (const p of l.parts) {
    const s = document.createElement("span");
    if (p.kind === "fold") s.style.fontStyle = "italic";
    if (p.kind === "cos") {
      s.style.fontVariantNumeric = "tabular-nums";
      s.style.fontFamily = MONO;
    }
    s.textContent = p.text;
    d.appendChild(s);
  }
  return d;
}

/** Height of `lines` stacked in a message box, in viewBox units. */
function linesHeight(lines: readonly Line[]): number {
  if (typeof document === "undefined") return lines.reduce((h, l) => h + l.gap + l.size * LH, 0);
  const pr = getProbe();
  pr.replaceChildren(...lines.map(probeLine));
  return pr.getBoundingClientRect().height;
}

/** Width of `text` on one line at `size`, in viewBox units. */
function textWidth(text: string, size: number): number {
  if (typeof document === "undefined") return uiWidthEstimate(text, size);
  const pr = getProbe();
  const s = document.createElement("span");
  s.style.fontSize = `${size}px`;
  s.style.whiteSpace = "pre";
  s.textContent = text;
  pr.replaceChildren(s);
  return s.getBoundingClientRect().width;
}

// ------------------------------------------------------------------ model

function model(trace: Trace, prompt: ReplyPromptData | undefined, failed: ReplyErrorData | undefined) {
  const bars = barsModel(trace);
  const top = trace.emotion.top[0];
  const feelRow = { nameW: uiWidthEstimate(top.label, bars.labelSize), valW: monoWidth(fmt(top.p, 3), bars.vSize) };
  if (!prompt) return { prompt: null, failed: failed ?? null, bars, top, feelRow } as const;

  const tone = prompt.tone;
  const cands = prompt.candidates;

  // the largest sizes and the most entries (at most 3) that fit the column
  const avail = COL.bottom - COL.top;
  const chrome = 2 * BOX.label + BOX.gap + 4 * (BOX.padY + BOX.border);
  let fit: { S: Sizes; sys: Line[]; user: Line[]; shown: number; h: number } | null = null;
  search: for (let k = Math.min(MAX_SHOWN, cands.length); k >= 0; k--) {
    for (const S of TIERS) {
      const u = userLines(prompt.user, cands, k, S);
      if (u.shown < k) continue search;
      const sys = systemLines(prompt.system, tone.text, S);
      const h = chrome + linesHeight(sys) + linesHeight(u.lines);
      if (h <= avail) {
        fit = { S, sys, user: u.lines, shown: u.shown, h };
        break search;
      }
    }
  }
  if (!fit) {
    const S = TIERS[TIERS.length - 1];
    const u = userLines(prompt.user, cands, 0, S);
    const sys = systemLines(prompt.system, tone.text, S);
    fit = { S, sys, user: u.lines, shown: 0, h: chrome + linesHeight(sys) + linesHeight(u.lines) };
  }
  const { S, shown } = fit;
  const colTop = COL.top + Math.max(0, (avail - fit.h) / 2);
  const rest = cands.length - shown;
  const hasTone = fit.sys.some((l) => l.parts.some((p) => p.kind === "tone"));

  // the sources: left, the tone rule and its sentence; right, the entries shown below (or one dim line)
  const toneNote = `Tone rule for ${tone.label}: ${tone.rule}`;
  const toneBlock = fitWrapped(tone.text, SRC.lw, SRC.bottom - SRC.textY, [22, 20, SZ.note]);
  const toneWords = Array.from(tone.text.matchAll(/\S+/g), (w) => ({ text: w[0], at: w.index ?? 0 }));
  const srcSize = SRC.size;
  const idxW = Math.max(...cands.slice(0, shown).map((c) => uiWidthEstimate(`[${c.n}]`, srcSize)), 0) + 12;
  const cosTexts = cands.slice(0, shown).map((c) => fmt(c.cos, 3));
  const cosW = Math.max(...cosTexts.map((t) => monoWidth(t, srcSize)), 0) + 14;
  const qW = SRC.rw - idxW - cosW;
  const srcLines = cands.slice(0, shown).map((c, j) => ({
    c,
    y: SRC.noteY + j * SRC.pitch,
    idx: `[${c.n}]`,
    cos: cosTexts[j],
    q: fitLine(c.text, srcSize, qW),
  }));
  const moreSrc = rest > 0 ? `… ${rest} more entr${rest === 1 ? "y" : "ies"}` : null;
  const moreY = SRC.noteY + shown * SRC.pitch;
  const noneText = cands.length ? null : `Best cosine ${fmt(prompt.best_cosine, 3)} is under the gate ${fmt(prompt.gate, 2)}: no FAQ entry is sent.`;
  const noneSize = noneText ? [17, 16, 15].find((s) => uiWidthEstimate(noneText, s) * 0.96 <= SRC.rw) ?? 15 : 15;

  return {
    prompt, failed: null, bars, top, feelRow, caps: {
      c1: cands.length
        ? "The numbers become words again: the top feeling picks a tone rule, the cosine search picks FAQ entries."
        : "The numbers become words again: the top feeling picks a tone rule, and no FAQ entry is close enough to send.",
      c2: cands.length
        ? "The tone rule's sentence goes into the system message, the closest entries into the user message."
        : "The tone rule's sentence goes into the system message; the user message says no FAQ entry is provided.",
      c3: cands.length
        ? "The tone sentence, the customer's message and the entries change with each question. The folded text never does."
        : "The tone sentence and the customer's message change with each question. The folded text never does.",
    },
    S, sysLines: fit.sys, userLines: fit.user, colTop, hasTone, shown, rest, toneNote, toneBlock, toneWords, srcLines, idxW, cosW, srcSize,
    moreSrc, moreY, noneText, noneSize,
  } as const;
}

/** `text` cut at a word with "…" until it fits `maxW` at `size`. */
function fitLine(text: string, size: number, maxW: number): string {
  if (uiWidthEstimate(text, size) <= maxW) return text;
  const words = text.split(/\s+/);
  for (let n = words.length - 1; n >= 1; n--) {
    const t = words.slice(0, n).join(" ").replace(/[,;:.]$/, "") + "…";
    if (uiWidthEstimate(t, size) <= maxW) return t;
  }
  let s = text;
  while (s.length > 2 && uiWidthEstimate(s + "…", size) > maxW) s = s.slice(0, -1);
  return s + "…";
}

type Model = ReturnType<typeof model>;
export type PromptModel = Extract<Model, { prompt: ReplyPromptData }>;

/**
 * The models this stage built, by prompt event. The layout is measured in the browser, and a font that
 * loads between two measurements (the CJK fallback) moves the column by a fraction of a pixel, so stage 7
 * takes the very model this stage drew its last frame from.
 */
const builtModels = new WeakMap<ReplyPromptData, { trace: Trace; m: PromptModel }>();

function promptModel(trace: Trace, prompt: ReplyPromptData): PromptModel {
  const hit = builtModels.get(prompt);
  if (hit && hit.trace === trace) return hit.m;
  const m = model(trace, prompt, undefined) as PromptModel;
  builtModels.set(prompt, { trace, m });
  return m;
}

/** The model of this stage for a prompt event (stage 7 lays out the same column from it). */
export function instructionsModel(trace: Trace, prompt: ReplyPromptData): PromptModel {
  return promptModel(trace, prompt);
}

// ------------------------------------------------------------------ the flight: pieces of text into the exact strings

interface FlyPiece {
  src: SVGTextElement;   // where the piece waits (an SVG <text>)
  srcAt: number;         // its first character there
  dst: HTMLElement;      // the span of the message it lands in (one Text node)
  dstAt: number;         // its first character in that span
  copy: SVGTextElement;  // the hidden copy that flies
  from: number;          // font size at take-off
  to: number;            // font size on landing
  delay: number;         // take-off, seconds after the flight starts
  swap?: boolean;        // other words land: the copy fades out before the span fades in (no crossfade of two texts)
}

const FLY = { dur: 0.8, tail: 0.25, arc: 18 } as const;

/**
 * Each copy leaves its source (same place, size and colour), flies on a shallow arc to the same text in
 * the message and grows or shrinks to the message's size; it waits there until every piece bound for the
 * same span has landed, then hands over to the span (which appears as the copies fade). Sources hide at
 * the start (their copies sit exactly on them). Positions are measured on the first frame of the flight
 * (fonts loaded, text wrapped). Returns the end time.
 */
function flyPieces(tl: Timeline, pieces: FlyPiece[], at: number): number {
  if (!pieces.length) return at;
  const hand = new Map<HTMLElement, number>();
  pieces.forEach((p) => hand.set(p.dst, Math.max(hand.get(p.dst) ?? 0, p.delay + FLY.dur)));
  const swaps = new Set(pieces.filter((p) => p.swap).map((p) => p.dst));
  const total = Math.max(...Array.from(hand, ([el, h]) => h + (swaps.has(el) ? FLY.tail : 0))) + FLY.tail;
  const layer = pieces[0].copy.parentNode as SVGGElement;
  let geo: { sx: number; sy: number; tx: number; ty: number }[] | null = null;
  const measure = () => {
    const C = layer.getScreenCTM();
    if (!C) return null;
    const inv = C.inverse();
    const range = document.createRange();
    return pieces.map((p) => {
      const e = p.src.getExtentOfChar(Math.min(p.srcAt, Math.max(0, p.src.getNumberOfChars() - 1)));
      const M = p.src.getScreenCTM();
      const s = M ? new DOMPoint(e.x, e.y + e.height / 2).matrixTransform(M).matrixTransform(inv) : new DOMPoint(e.x, e.y);
      const node = p.dst.firstChild;
      let t = s;
      if (node instanceof Text) {
        const a = Math.min(p.dstAt, node.length);
        range.setStart(node, a);
        range.setEnd(node, Math.min(node.length, a + 1));
        const r = range.getClientRects()[0] ?? range.getBoundingClientRect();
        t = new DOMPoint(r.left, (r.top + r.bottom) / 2).matrixTransform(inv);
      }
      return { sx: s.x, sy: s.y, tx: t.x, ty: t.y };
    });
  };
  const ease = gsap.parseEase(theme.ease.inOut);
  const r2 = (v: number) => String(Math.round(v * 100) / 100);
  tweenValue(tl, 0, 1, (r) => {
    if (r <= 0 || r >= 1) {
      for (const p of pieces) p.copy.style.visibility = "hidden";
      return;
    }
    if (!geo) geo = measure();
    if (!geo) return;
    const t = r * total;
    pieces.forEach((p, k) => {
      const g = geo![k];
      const u = ease(Math.min(1, Math.max(0, (t - p.delay) / FLY.dur)));
      const h = hand.get(p.dst) ?? 0;
      const lift = FLY.arc * Math.sin(Math.PI * u);
      p.copy.setAttribute("x", r2(g.sx + (g.tx - g.sx) * u));
      p.copy.setAttribute("y", r2(g.sy + (g.ty - g.sy) * u - lift));
      p.copy.setAttribute("font-size", r2(p.from + (p.to - p.from) * u));
      p.copy.style.opacity = String(t > h ? Math.max(0, 1 - (t - h) / FLY.tail) : 1);
      p.copy.style.visibility = "visible";
    });
  }, { dur: total, pos: at, ease: "none" });
  // one value, one place: the sources hide as their copies take over, each span appears as its copies settle
  tl.set(Array.from(new Set(pieces.map((p) => p.src))), { opacity: 0 }, at);
  hand.forEach((h, el) => fadeIn(tl, el, FLY.tail, at + h + (swaps.has(el) ? FLY.tail : 0)));
  return at + total;
}

// ------------------------------------------------------------------ the beats

function buildPrompt(tl: Timeline, root: SVGSVGElement, m: PromptModel, complete: () => void) {
  const eb = q(root, ".t6-bars");
  const labels = qa(eb, ".dist-label");
  const values = qa(eb, ".dist-value");
  const feel = q<SVGTextElement>(root, ".t6-src-label");
  const pv = q<SVGTextElement>(root, ".t6-src-value");
  fadeOut(tl, q(root, ".t6-wait"), 0.3, 0);
  fadeIn(tl, q(root, ".c1"), 0.4, 0.2);

  // ---- 1. sources. The top feeling's name and probability leave the bars (identical copies take
  //         their place) and move to the left source; the rest of the bars goes.
  tl.set([labels[0], values[0]], { opacity: 0 }, 0.2);
  tl.set(qa(root, ".t6-src-feel"), { opacity: 1 }, 0.2);
  fadeOut(tl, [...qa(eb, ".dist-bar"), ...labels.slice(1), ...values.slice(1), ...qa(eb, ".dist-axis, .eb-thr, .eb-thr-label, .eb-more")], 0.4, 0.2);
  const lab0 = { x: m.bars.valueAt(0).x, y: m.bars.labelY };
  const val0 = m.bars.valueAt(0);
  const textW = (el: SVGTextElement, est: number) => el.getComputedTextLength() || est;
  const nameW = () => textW(feel, m.feelRow.nameW);
  const valW = () => textW(pv, m.feelRow.valW);
  tl.to(q(root, ".t6-src-feel[data-part=label]"), { x: () => SRC.lx + nameW() / 2 - lab0.x, y: SRC.y0 - lab0.y, duration: 0.8, ease: theme.ease.inOut }, 0.5);
  tl.to(q(root, ".t6-src-feel[data-part=value]"), { x: () => SRC.lx + nameW() + 16 + valW() / 2 - val0.x, y: SRC.y0 - val0.y, duration: 0.8, ease: theme.ease.inOut }, 0.5);
  tl.to([feel, pv], { fill: role.follow, duration: 0.4, ease: theme.ease.inOut }, 0.7);
  fadeIn(tl, q(root, ".t6-src-tone-note"), 0.4, 1.3);
  fadeIn(tl, q(root, ".t6-src-tone-text"), 0.4, 1.6);
  // the closest entries from stage 3, one line at a time (or the one dim line when none is close enough)
  fadeIn(tl, qa(root, ".t6-src-head, .t6-src-none"), 0.4, 2.0);
  qa(root, ".t6-src-line").forEach((el, j) => fadeIn(tl, el, 0.4, 2.3 + 0.2 * j));
  fadeIn(tl, qa(root, ".t6-src-more"), 0.4, 2.3 + 0.2 * m.shown);

  // ---- 2. the system message forms: its opening sentence and the fold markers, a gap for the tone sentence
  const SYS = 6.6;
  capSwap(tl, q(root, ".c1"), q(root, ".c2"), SYS);
  const box = (k: string) => q<HTMLElement>(root, `.t6-box[data-for=${k}]`);
  const formBox = (k: string, at: number) => {
    fadeIn(tl, q(root, `.t6-label[data-for=${k}]`), 0.5, at);
    tl.fromTo(box(k), { backgroundColor: "rgba(16, 19, 26, 0)", borderColor: "rgba(39, 48, 67, 0)" },
      { backgroundColor: theme.bgPanel, borderColor: theme.gridStrong, duration: 0.6, ease: theme.ease.inOut, immediateRender: false }, at);
  };
  formBox("sys", SYS);
  fadeIn(tl, qa(root, ".t6-sys .t6-fixed, .t6-sys .t6-fold"), 0.6, SYS + 0.1);

  // ---- 3. the tone sentence flies word by word into its gap and lights up there
  const copies = (kind: string) => qa<SVGTextElement>(root, `.t6-copy[data-kind=${kind}]`);
  const span = (sel: string) => root.querySelector<HTMLElement>(sel);
  let at = SYS + 1.0;
  // the feeling and the rule's name are not written into the instructions: they go before the sentence flies
  fadeOut(tl, qa(root, ".t6-src-feel, .t6-src-tone-note"), 0.3, at - 0.4);
  const toneSpan = span(".t6-sys .t6-tone");
  const toneSrc = qa<SVGTextElement>(root, ".t6-src-tone-text text");
  const toneCopies = copies("tone");
  if (toneSpan && toneCopies.length === m.toneWords.length) {
    // each source line's words, in reading order, paired with the same words in the span
    const srcWords = toneSrc.flatMap((el) => Array.from((el.textContent ?? "").matchAll(/\S+/g), (w) => ({ el, i: w.index ?? 0 })));
    if (srcWords.length === m.toneWords.length) {
      // a small stagger: the sentence travels as one group and re-lines itself on the way
      const gap = Math.min(0.025, 0.4 / Math.max(1, m.toneWords.length - 1));
      at = flyPieces(tl, m.toneWords.map((w, k) => ({
        src: srcWords[k].el, srcAt: srcWords[k].i, dst: toneSpan, dstAt: w.at, copy: toneCopies[k],
        from: m.toneBlock.size, to: m.S.tone, delay: k * gap,
      })), at);
    }
  }
  if (at === SYS + 1.0) {
    // the sentence could not be paired: the source fades and the sentence appears in place
    fadeOut(tl, q(root, ".t6-src-tone-text"), 0.4, at);
    if (toneSpan) fadeIn(tl, toneSpan, 0.5, at + 0.2);
    at += 0.6;
  }

  // ---- 4. the entries fly into the user message (their number, cosine and question), the count of the
  //         rest onto its fold marker, or the dim no-entry line onto the sentence that says so; then the
  //         user message forms around them
  at += 0.5;
  fadeOut(tl, qa(root, ".t6-src-head"), 0.3, at);
  const pieces: FlyPiece[] = [];
  const user = (sel: string) => span(`.t6-user ${sel}`);
  m.srcLines.forEach((ln, j) => {
    const n = ln.c.n;
    const delay = j * 0.25;
    for (const [kind, sel] of [["idx", ".t6-idx"], ["cos", ".t6-cos"], ["q", ".t6-q"]] as const) {
      const src = root.querySelector<SVGTextElement>(`.t6-src-line[data-n="${n}"] text[data-part=${kind}]`);
      const dst = user(`${sel}[data-n="${n}"]`);
      const copy = root.querySelector<SVGTextElement>(`.t6-copy[data-kind=${kind}][data-n="${n}"]`);
      if (src && dst && copy) pieces.push({ src, srcAt: 0, dst, dstAt: 0, copy, from: m.srcSize, to: m.S.q, delay });
      else if (src) fadeOut(tl, src, 0.3, at);
    }
  });
  const moreSrc = root.querySelector<SVGTextElement>(".t6-src-more text");
  const moreDst = user(".t6-fold[data-more]");
  const moreCopy = root.querySelector<SVGTextElement>(".t6-copy[data-kind=more]");
  if (moreSrc && moreDst && moreCopy) {
    // lands on the marker's own "… N more entries"
    pieces.push({ src: moreSrc, srcAt: 0, dst: moreDst, dstAt: Math.max(0, (moreDst.textContent ?? "").indexOf("…")), copy: moreCopy, from: 16, to: m.S.fold, delay: m.srcLines.length * 0.25 });
  } else if (moreSrc) fadeOut(tl, q(root, ".t6-src-more"), 0.3, at);
  const noneSrc = root.querySelector<SVGTextElement>(".t6-src-none text");
  const nofaq = user(".t6-nofaq");
  const noneCopy = root.querySelector<SVGTextElement>(".t6-copy[data-kind=none]");
  if (noneSrc && nofaq && noneCopy) pieces.push({ src: noneSrc, srcAt: 0, dst: nofaq, dstAt: 0, copy: noneCopy, from: m.noneSize, to: m.S.q, delay: 0, swap: true });
  else if (noneSrc) fadeOut(tl, q(root, ".t6-src-none"), 0.3, at);
  const landed = flyPieces(tl, pieces, at);
  const USER = landed + 0.1;
  formBox("user", USER);
  const flown = new Set<Element>(pieces.map((p) => p.dst));
  fadeIn(tl, qa(root, ".t6-user span").filter((el) => !flown.has(el)), 0.6, USER + 0.1);

  // ---- 5. the whole instructions, as sent and folded; the closing caption (each caption is up at least 4 s)
  const c3 = Math.max(USER + 0.8, SYS + 0.3 + 4.6);
  capSwap(tl, q(root, ".c2"), q(root, ".c3"), c3);
  const end = c3 + 0.3 + 7; // time to read the instructions
  tl.call(complete, [], end);
}

function buildFailed(tl: Timeline, root: SVGSVGElement, complete: () => void) {
  fadeOut(tl, qa(root, ".t6-wait, .t6-bars"), 0.4, 0);
  fadeIn(tl, q(root, ".t6-failed"), 0.5, 0.4);
  tl.call(complete, [], 3.4);
}

// ------------------------------------------------------------------ scene

function Copy({ kind, n, text, color, size = SZ.text, mono = false }: { kind: string; n?: number; text: string; color: string; size?: number; mono?: boolean }) {
  return (
    <text className="t6-copy" data-kind={kind} data-n={n} x={0} y={0} fontFamily={mono ? MONO : UI} fontSize={size} fill={color}
      dominantBaseline="central" textAnchor="start" style={{ ...(mono ? NUM_STYLE : {}), visibility: "hidden", whiteSpace: "pre" }}>{text}</text>
  );
}

function Lines({ lines, final }: { lines: readonly Line[]; final: boolean }) {
  return (
    <>
      {lines.map((l, i) => (
        <div key={i} className="t6-line" data-customer={l.customer ? "1" : undefined} style={lineStyle(l)}>
          {l.parts.map((p, j) => (
            <span key={j} className={`t6-${p.kind}`} data-n={p.n} data-more={p.more ? "1" : undefined} style={{ opacity: final ? 1 : 0, ...partStyle(p) }}>{p.text}</span>
          ))}
        </div>
      ))}
    </>
  );
}

/** A message box before it forms (transparent) and after (the panel colour and border it ends with). */
const boxStyle = (final: boolean): CSSProperties => ({
  padding: `${BOX.padY}px ${BOX.padX}px`, borderRadius: 6,
  border: `${BOX.border}px solid ${final ? theme.gridStrong : "rgba(39, 48, 67, 0)"}`, background: final ? theme.bgPanel : "rgba(16, 19, 26, 0)",
});
const labelStyle = (final: boolean): CSSProperties => ({ height: BOX.label, lineHeight: `${BOX.label}px`, fontSize: BOX.labelSize, color: theme.textDim, opacity: final ? 1 : 0 });

/**
 * The instructions as the reply model receives them: slices of the exact system and user strings. Hidden
 * pieces (`final` false) for this stage's timeline to form; as this stage leaves them (`final`) for stage 7.
 */
export function InstructionsColumn({ p, final = false }: { p: PromptModel; final?: boolean }) {
  return (
    <foreignObject className="t6-col" x={COL.x} y={p.colTop} width={COL.w} height={COL.bottom - p.colTop} style={{ overflow: "visible" }}>
      <div style={{ fontFamily: UI, color: theme.textDim }}>
        <div className="t6-label" data-for="sys" style={labelStyle(final)}>System message</div>
        <div className="t6-box" data-for="sys" style={boxStyle(final)}>
          <div className="t6-sys" data-testid={final ? undefined : "prompt-system"}><Lines lines={p.sysLines} final={final} /></div>
        </div>
        <div style={{ height: BOX.gap }} />
        <div className="t6-label" data-for="user" style={labelStyle(final)}>User message</div>
        <div className="t6-box" data-for="user" style={boxStyle(final)}>
          <div className="t6-user" data-testid={final ? undefined : "prompt-user"}><Lines lines={p.userLines} final={final} /></div>
        </div>
      </div>
    </foreignObject>
  );
}

export default function T06Prompt({ trace, gen, controls }: SceneProps) {
  // keyed on the prompt event (and the error only when no prompt came): `done` arriving mid-stage must not rebuild
  const failed = gen.prompt ? undefined : gen.status === "error" ? gen.error : undefined;
  const m: Model = useMemo(() => (gen.prompt ? promptModel(trace, gen.prompt) : model(trace, undefined, failed)), [trace, gen.prompt, failed]);
  const ready = !!m.prompt || !!m.failed;
  const live = useLiveSceneTimeline(controls, ready);
  const ctl = useRef<SceneControls>(controls);
  ctl.current = controls;

  // one beat per timeline instance, appended once the prompt (or the failure) is here
  const built = useRef<Timeline | null>(null);
  useLayoutEffect(() => {
    const tl = live.timeline();
    const root = live.ref.current;
    if (!tl || !root || !ready || built.current === tl) return;
    built.current = tl;
    const complete = () => ctl.current.onComplete?.();
    live.append((sub) => (m.prompt ? buildPrompt(sub, root, m as PromptModel, complete) : buildFailed(sub, root, complete)));
  });

  const p = m.prompt ? (m as PromptModel) : null;
  return (
    <Scene ref={live.ref} aria-label="System prompt">
      {/* where stage 5 left off */}
      <EmotionBars trace={trace} className="t6-bars" />
      <Label className="t6-wait" x={L.W / 2} y={590} text={ready ? "" : "Waiting for the server to write the instructions…"} size={SZ.note} color={theme.textDim} />
      {/* no prompt came (the call failed first): one quiet line; the error sentence itself is stage 7's */}
      {m.failed && (
        <g className="t6-failed" style={HIDDEN}>
          <Label x={L.W / 2} y={L.H / 2 - 20} text="No instructions were written this time." size={SZ.note} color={theme.textDim} />
        </g>
      )}

      {/* copies of the top bar's name and value (same place, font and size), moved to the left source */}
      <g className="t6-src-feel" data-part="label" style={HIDDEN}>
        <text className="t6-src-label" x={m.bars.valueAt(0).x} y={m.bars.labelY} textAnchor="middle" dominantBaseline="central" fontFamily={UI} fontSize={m.bars.labelSize} fill={theme.text}>{m.top.label}</text>
      </g>
      <g className="t6-src-feel" data-part="value" style={HIDDEN}>
        <text className="t6-src-value" x={m.bars.valueAt(0).x} y={m.bars.valueAt(0).y} textAnchor="middle" dominantBaseline="central" fontFamily={MONO}
          fontSize={m.bars.vSize} fill={theme.text} style={{ ...NUM_STYLE, ...KNOCKOUT }}>{fmt(m.top.p, 3)}</text>
      </g>

      {p && (
        <>
          {/* left source: the tone rule the top feeling picks, and its sentence */}
          <Label className="t6-src-tone-note" x={SRC.lx} y={SRC.noteY} text={p.toneNote} anchor="start" size={SZ.note} color={role.follow} />
          <g className="t6-src-tone-text" style={HIDDEN}>
            <TextBlock x={SRC.lx} y={SRC.textY} lines={p.toneBlock.lines} size={p.toneBlock.size} pitch={p.toneBlock.pitch} color={role.follow} />
          </g>

          {/* right source: the closest FAQ entries (number, cosine, question), or the one dim line */}
          {p.srcLines.length > 0 && <Label className="t6-src-head" x={SRC.rx} y={SRC.y0} text="Closest FAQ entries, one per topic" anchor="start" size={SZ.note} color={theme.textDim} />}
          {p.srcLines.map((ln) => (
            <g key={ln.c.n} className="t6-src-line" data-n={ln.c.n} style={HIDDEN}>
              <text data-part="idx" x={SRC.rx} y={ln.y} dominantBaseline="central" fontFamily={UI} fontSize={p.srcSize} fill={role.best}>{ln.idx}</text>
              <text data-part="cos" x={SRC.rx + p.idxW} y={ln.y} dominantBaseline="central" fontFamily={MONO} fontSize={p.srcSize} fill={role.best} style={NUM_STYLE}>{ln.cos}</text>
              <text data-part="q" x={SRC.rx + p.idxW + p.cosW} y={ln.y} dominantBaseline="central" fontFamily={UI} fontSize={p.srcSize} fill={role.best} style={{ whiteSpace: "pre" }}>{ln.q}</text>
            </g>
          ))}
          {p.moreSrc && (
            <g className="t6-src-more" style={HIDDEN}>
              <text x={SRC.rx} y={p.moreY} dominantBaseline="central" fontFamily={UI} fontSize={16} fill={theme.textDim}>{p.moreSrc}</text>
            </g>
          )}
          {p.noneText && (
            <g className="t6-src-none" style={HIDDEN}>
              <text x={SRC.rx} y={SRC.y0} dominantBaseline="central" fontFamily={UI} fontSize={p.noneSize} fill={theme.textDim}>{p.noneText}</text>
            </g>
          )}

          {/* the instructions as the reply model receives them: slices of the exact system and user strings */}
          <InstructionsColumn p={p} />

          {/* the flying copies, in front of everything */}
          <g className="t6-copies" pointerEvents="none">
            {p.toneWords.map((w, i) => <Copy key={`t${i}`} kind="tone" text={w.text} color={role.follow} />)}
            {p.srcLines.map((ln) => (
              <g key={ln.c.n}>
                <Copy kind="idx" n={ln.c.n} text={ln.idx} color={role.best} />
                <Copy kind="cos" n={ln.c.n} text={ln.cos} color={role.best} mono />
                <Copy kind="q" n={ln.c.n} text={ln.q} color={role.best} />
              </g>
            ))}
            {p.moreSrc && <Copy kind="more" text={p.moreSrc} color={theme.textDim} />}
            {p.noneText && <Copy kind="none" text={p.noneText} color={theme.textDim} />}
          </g>

          <Captions className="c1" text={p.caps.c1} />
          <Captions className="c2" text={p.caps.c2} />
          <Captions className="c3" text={p.caps.c3} />
        </>
      )}
    </Scene>
  );
}
