// Simple mode, stage 6: reply. The top feeling with its tone rule's sentence (yellow) and the closest FAQ
// question's answer (teal, the facts) are written into the reply model's instructions (gen.prompt.system_prompt,
// split by gen.prompt.prompt_parts and coloured where they landed); then the reply model
// picks one piece at a time (gen.steps: its top 5 candidates as bars, the drawn one joins the reply);
// the finished reply with a one-line recap of the whole run.
import gsap from "gsap";
import { type CSSProperties, useLayoutEffect, useMemo, useRef } from "react";
import type { GenStepData, PromptParts, Trace } from "../../types/trace";
import { fadeIn, fadeOut, flyClone, holdBeat, moveTo, tweenValue } from "../../viz/anim";
import { KNOCKOUT, Label, MONO, monoWidth, NUM_STYLE, Scene, UI, uiWidthEstimate } from "../../viz/primitives";
import { fmt, role, SPACE_MARK, theme } from "../../viz/theme";
import { useLiveSceneTimeline } from "../../viz/timeline";
import { L } from "../layout";
import { genTokenText, spaceDelimited } from "../pieces";
import { promptAssembly, type PromptSpan } from "../promptText";
import { piecesFromSteps, type ReplyPiece } from "../S10Decode";
import type { LegacyGenState as GenState, SceneControls, LegacySceneProps as SceneProps } from "../types";
import { Captions, fitWrapped, q, qa, swap, SZ, TextBlock, wrapLines } from "./common";
import { barsModel, EmotionBars } from "./T05Feeling";

type Timeline = gsap.core.Timeline;
const HIDDEN = { opacity: 0 } as const;

// ------------------------------------------------------------------ geometry

/**
 * Where the sources wait before they are written into the instructions. Left column (lx, width lw): the
 * top feeling's name and value on row y0, the tone-rule note on noteY, the tone sentence from textY.
 * Right column (rx, width rw): the note about the closest question on y0, its answer from ansY (or the
 * one dim no-match note on y0). Nothing goes below bottom (the instructions start at PARA.y).
 */
const SRC = { lx: 96, lw: 500, rx: 660, rw: 524, y0: 112, noteY: 152, textY: 190, ansY: 150, bottom: 276 } as const;
/** the instructions paragraph */
const PARA = { x: 160, y: 296, w: 960, h: 300, size: SZ.text, lh: 1.5 } as const;
/** the candidate bars: label right edge, bar start, full-length bar (p = 1), rows */
const CAND = { labelRight: 470, barX: 490, barW: 470, y0: 150, rowH: 48, barH: 26, n: 5 } as const;
/** the growing reply */
const REPLY = { x: 160, y: 418, w: 960, h: 196, lh: 1.35 } as const;
const REPLY_SIZES = [30, 28, 26, 24, 22, 20, 18] as const;

// ------------------------------------------------------------------ text helpers (copied from S10Decode)

/** Largest type size (up to 30) at which the whole reply fits its box. Adapted from S10Decode. */
function replySize(text: string): number {
  const chars = Array.from(text).length;
  const breaks = (text.match(/\n/g) ?? []).length;
  for (const size of REPLY_SIZES) {
    const perLine = Math.floor(REPLY.w / (0.5 * size)) * 0.9; // word wrap loses ~10 %
    if ((Math.ceil(chars / perLine) + breaks) * REPLY.lh * size <= REPLY.h) return size;
  }
  return REPLY_SIZES[REPLY_SIZES.length - 1];
}

/** At most n characters, with an ellipsis when cut. */
function clip(t: string, n: number): string {
  const a = Array.from(t);
  return a.length <= n ? t : a.slice(0, n - 1).join("").trimEnd() + "…";
}

/** A candidate as the viewer reads it (as the pieces of stage 1): a leading space shows as a dim ␣, a line break as ↵. */
function candLabel(t: string): { lead: boolean; text: string } {
  if (/^<\|[a-z_]+\|>$/.test(t)) return { lead: false, text: "stop" }; // the reply model's end marker, named as the caption names it
  if (t.trim() === "") return { lead: false, text: t.includes("\n") ? "↵" : SPACE_MARK };
  const lead = t.startsWith(" ");
  let s = t.trim().replace(/\r?\n/g, "↵");
  if (Array.from(s).length > 14) s = Array.from(s).slice(0, 13).join("") + "…";
  return { lead, text: s };
}

/** Box of an HTML element (inside a foreignObject) in the svg's user units. Copied from S10Decode's htmlBox. */
function htmlBox(root: SVGSVGElement, el: Element): { x: number; y: number; w: number; h: number } | null {
  const m = root.getScreenCTM();
  if (!m) return null;
  const r = el.getBoundingClientRect();
  const inv = m.inverse();
  const a = new DOMPoint(r.left, r.top).matrixTransform(inv);
  const b = new DOMPoint(r.right, r.bottom).matrixTransform(inv);
  return { x: a.x, y: a.y, w: b.x - a.x, h: b.y - a.y };
}

/** A flight target measured when the copy takes off (fonts loaded, text wrapped), not when the beat is built. */
function htmlTarget(root: SVGSVGElement, el: Element): { x: number; y: number } {
  let c: { x: number; y: number } | null = null;
  const get = () => {
    if (!c) {
      const b = htmlBox(root, el);
      c = b ? { x: b.x + b.w / 2, y: b.y + b.h / 2 } : { x: L.W / 2, y: L.H / 2 };
    }
    return c;
  };
  return { get x() { return get().x; }, get y() { return get().y; } };
}


// ------------------------------------------------------------------ the instructions, split where the numbers landed

type SegKind = "plain" | "feel" | "p" | "tone" | "facts" | "nomatch";
interface ParaSplit { segs: { text: string; kind: SegKind }[]; has: (k: Exclude<SegKind, "plain">) => boolean }

/**
 * The no-match sentence of the instructions (nothing matched, so no facts): prompt_parts has no span for
 * it, so it is the text between the tone sentence and the fixed sentence that holds "one or two
 * sentences" (the template's order). Null when it cannot be found.
 */
function noMatchSentence(prompt: string, parts: PromptParts | null): string | null {
  if (!parts || parts.facts) return null;
  const toneAt = prompt.indexOf(parts.tone.text);
  if (toneAt < 0) return null;
  const from = toneAt + parts.tone.text.length;
  const fixed = prompt.indexOf("one or two sentences", from);
  if (fixed < 0) return null;
  // back to the start of the fixed sentence
  const head = prompt.slice(from, fixed);
  const end = Math.max(head.lastIndexOf(". "), head.lastIndexOf("! "), head.lastIndexOf("? "));
  const s = (end >= 0 ? head.slice(0, end + 1) : "").trim();
  return s && prompt.includes(s) ? s : null;
}

/**
 * The instructions cut into spans: "feel" (the label inside prompt_parts.emotion.text), "p" (the
 * probability digits inside it), "tone" (prompt_parts.tone.text), "facts" (prompt_parts.facts.text) and,
 * nothing matched, "nomatch" (the sentence that says there are no facts, see noMatchSentence).
 * Without prompt_parts (an older recording) the label and its probability are found by string search
 * and the facts by the closest question's answer.
 */
function splitPrompt(prompt: string, parts: PromptParts | null, label: string, factsFallback: string | null, literalSpans?: PromptSpan[]): ParaSplit {
  type Mark = { at: number; len: number; kind: Exclude<SegKind, "plain"> };
  const marks: Mark[] = [];
  const add = (m: Mark) => {
    if (m.at >= 0 && m.len > 0 && !marks.some((o) => m.at < o.at + o.len && o.at < m.at + m.len)) marks.push(m);
  };
  const emo = parts ? parts.emotion : { label, text: `${label} (probability ` };
  if (emo) {
    const at = prompt.indexOf(emo.text);
    if (at >= 0 && emo.text.startsWith(emo.label)) {
      add({ at, len: emo.label.length, kind: "feel" });
      const pAt = at + emo.label.length + " (probability ".length;
      add({ at: pAt, len: /^[0-9.]+/.exec(prompt.slice(pAt))?.[0].length ?? 0, kind: "p" });
    }
  }
  if (literalSpans) {
    literalSpans.forEach((span) => {
      if (span.tag === "tone" || span.tag === "facts") add({ at: span.start, len: span.end - span.start, kind: span.tag });
    });
  } else if (parts) add({ at: prompt.indexOf(parts.tone.text), len: parts.tone.text.length, kind: "tone" });
  const facts = parts ? parts.facts?.text ?? null : factsFallback;
  if (facts && !literalSpans) add({ at: prompt.indexOf(facts), len: facts.length, kind: "facts" });
  const none = facts ? null : noMatchSentence(prompt, parts);
  if (none) add({ at: prompt.indexOf(none, parts ? prompt.indexOf(parts.tone.text) : 0), len: none.length, kind: "nomatch" });
  marks.sort((x, y) => x.at - y.at);
  const segs: ParaSplit["segs"] = [];
  let i = 0;
  for (const m of marks) {
    if (m.at > i) segs.push({ text: prompt.slice(i, m.at), kind: "plain" });
    segs.push({ text: prompt.slice(m.at, m.at + m.len), kind: m.kind });
    i = m.at + m.len;
  }
  if (i < prompt.length) segs.push({ text: prompt.slice(i), kind: "plain" });
  return { segs, has: (k) => marks.some((m) => m.kind === k) };
}

// ------------------------------------------------------------------ the facts marks (the word rule copied from S11Reply)

const MAX_MARKS = 12;
/** ten common English function words of 5+ letters, never counted as facts (as S11Reply) */
const FUNCTION_WORDS = new Set(["about", "after", "their", "there", "these", "those", "which", "would", "could", "within"]);
/** A word that can carry a fact: a number, or 5+ letters and not a function word (as S11Reply). */
const countable = (w: string) => /^\d+$/.test(w) || (/^\p{L}{5,}$/u.test(w) && !FUNCTION_WORDS.has(w));

/**
 * Reply words that also occur in the FAQ answer (case-insensitive, countable words only, at most 12), as
 * groups of step indices: a word's pieces, in reading order. Copied from S11Reply's factsWords.
 */
function factsWords(pieces: ReplyPiece[], facts: string | null): number[][] {
  if (!facts) return [];
  const vocab = new Set((facts.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []).filter(countable));
  const spans: [number, number][] = [];
  let at = 0;
  pieces.forEach((p) => {
    spans.push([at, at + (p.eos ? 0 : p.text.length)]);
    at += p.eos ? 0 : p.text.length;
  });
  const text = pieces.map((p) => (p.eos ? "" : p.text)).join("");
  const out: number[][] = [];
  for (const mt of text.matchAll(/[\p{L}\p{N}]+/gu)) {
    if (out.length >= MAX_MARKS) break;
    const w = mt[0].toLowerCase();
    if (!countable(w) || !vocab.has(w)) continue;
    const a = mt.index!;
    const b = a + mt[0].length;
    const steps = spans.flatMap(([s, e], i) => (!pieces[i].eos && s < b && e > a ? [i] : []));
    if (steps.length) out.push(steps);
  }
  return out;
}

// ------------------------------------------------------------------ live beats bookkeeping (adapted from S10Decode)

interface LiveState { tl: Timeline | null; count: number; closed: boolean; completed: boolean }

function useLiveBeats(
  live: ReturnType<typeof useLiveSceneTimeline>,
  target: number,
  finished: boolean,
  beat: (tl: Timeline, root: SVGSVGElement, k: number) => void,
  closing: (tl: Timeline, root: SVGSVGElement, complete: () => void) => void,
  controls: SceneControls,
) {
  const st = useRef<LiveState>({ tl: null, count: 0, closed: false, completed: false });
  const ctl = useRef(controls);
  ctl.current = controls;
  const fns = useRef({ beat, closing });
  fns.current = { beat, closing };
  useLayoutEffect(() => {
    const tl = live.timeline();
    const root = live.ref.current;
    if (!tl || !root) return;
    // a new timeline (StrictMode remount) starts with no beats
    if (st.current.tl !== tl) st.current = { tl, count: 0, closed: false, completed: st.current.completed };
    const s = st.current;
    while (s.count < target) {
      const k = s.count;
      live.append((sub) => fns.current.beat(sub, root, k));
      s.count++;
    }
    if (finished && !s.closed) {
      s.closed = true;
      const complete = () => {
        if (s.completed) return;
        s.completed = true;
        ctl.current.onComplete?.();
      };
      live.append((sub) => fns.current.closing(sub, root, complete));
    }
  });
}

// ------------------------------------------------------------------ model

interface RecapSeg { t: string; color: string }
/** s11.factsMark (the label Full uses) */
const FACTS_MARK = "Words also in the FAQ answer";
const MARK = { size: 15, lift: 14 } as const;

function model(trace: Trace, gen: GenState) {
  const prompt = gen.prompt;
  const done = gen.status === "done" || gen.status === "error";
  const top = trace.emotion.top[0];
  const sim = trace.similarity;
  const best = sim.references[0];
  const pp = prompt?.prompt_parts ?? null;
  // the facts: the answer the backend wrote into the instructions (an older recording: the closest answer when matched)
  const facts = pp ? pp.facts?.text ?? null : sim.matched ? best?.answer ?? null : null;
  const assembly = prompt ? promptAssembly(trace, prompt) : null;
  const parts = assembly ? splitPrompt(assembly.text, pp, top.label, facts, assembly.roleAware ? assembly.spans : undefined) : null;
  // The compact prompt also includes the actual augmented user message. Keep the complete text in its box.
  const promptSize = assembly?.roleAware
    ? [PARA.size, 22, 20, 18, 16, 14].find((size) => Math.ceil(assembly.text.length / (PARA.w / (size * 0.55))) * size * PARA.lh <= PARA.h - 12) ?? 14
    : PARA.size;
  const tone = pp?.tone ?? null;
  // the sources (see SRC): the tone rule (t06.toneSrc) and its sentence; the closest question's answer
  // (t06.answerSrcNote over it) or, nothing matched, one dim note (t06.noMatchSrc)
  const bm = barsModel(trace);
  const feelRow = { nameW: uiWidthEstimate(top.label, bm.labelSize), valW: monoWidth(fmt(top.p, 3), bm.vSize) };
  // t06.toneSrc
  const toneNote = tone ? `Our rule for ${top.label}: ${tone.rule}` : null;
  const toneBlock = tone ? fitWrapped(tone.text, SRC.lw, SRC.bottom - SRC.textY) : null;
  const question = pp?.facts?.question ?? best?.text ?? "";
  const ansNote = (() => {
    let n = 30;
    const note = (k: number) => `Answer to closest question: “${clip(question, k)}”`;
    while (n > 8 && uiWidthEstimate(note(n), SZ.note) > SRC.rw) n--;
    return note(n);
  })();
  const ansBlock = facts ? fitWrapped(facts, SRC.rw, SRC.bottom - SRC.ansY) : null;
  // the words that fly one by one into the instructions
  const words = (t: string) => t.match(/\S+/g) ?? [];
  const toneWords = toneBlock && tone ? words(tone.text) : null;
  const factWords = ansBlock && facts ? words(facts) : null;
  // when it needs two lines, they break at the clause
  const noMatch = !facts && !sim.matched && best
    ? (() => {
      const a = `Cosine ${fmt(best.cos, 3)} is under the match line ${fmt(sim.threshold, 2)},`;
      const b = "so the reply gets no facts.";
      const one = wrapLines(`${a} ${b}`, SZ.note, SRC.rw);
      return one.length === 1 ? one : [...wrapLines(a, SZ.note, SRC.rw), b];
    })()
    : null;
  const steps = gen.steps;
  const pieces = piecesFromSteps(steps);
  const replyText = gen.done?.text ?? gen.text;
  const vocab = prompt?.vocab ?? steps[0]?.stats.vocab ?? null;
  // the n stage 2 averages over, named as stage 2 names it: words, or pieces for a script the list cuts into bytes
  const nPooled = trace.sentence.mean_static.pooled_token_indices.length;
  const unit = spaceDelimited(trace) ? "word" : "piece";
  const nReply = steps.filter((s) => !s.chosen.is_eos).length;
  // the recap, two paths side by side: the cosine and what it decided (teal: "the facts", t06.recapFacts;
  // not matched, the cosine dim teal and "no match (under thr)", t06.recapNoMatch, dim), then " · ", then
  // the feeling and its tone rule (yellow); the rest dim. "one vector" goes when the line would not fit.
  const ARROW = " → ";
  const recapSegs = (withVector: boolean): RecapSeg[] => {
    const out: RecapSeg[] = [{ t: `${nPooled} ${unit}${nPooled === 1 ? "" : "s"}${ARROW}${withVector ? `one vector${ARROW}` : ""}`, color: theme.textDim }];
    if (best) {
      if (facts) out.push({ t: `cos ${fmt(best.cos, 3)}${ARROW}the facts`, color: role.best });
      else out.push({ t: `cos ${fmt(best.cos, 3)}`, color: theme.blueDim }, { t: `${ARROW}no match (under ${fmt(sim.threshold, 2)})`, color: theme.textDim });
      out.push({ t: " · ", color: theme.textDim });
    }
    out.push({ t: `${top.label} ${fmt(top.p, 3)}${tone ? `${ARROW}${tone.rule}` : ""}`, color: role.follow });
    out.push({ t: `${ARROW}${nReply} reply piece${nReply === 1 ? "" : "s"}`, color: theme.textDim });
    return out;
  };
  // both forms are drawn hidden; the closing measures the long one and shows the short one only if it overflows
  const recap = recapSegs(true);
  const recapShort = recapSegs(false);
  // the facts marks on the finished reply: only when an FAQ answer went into the instructions
  const marks = sim.matched && facts ? factsWords(pieces, facts) : [];
  // the instructions' no-match sentence: the dim note flies onto it
  const noMatchSpan = !!parts?.has("nomatch");
  return {
    prompt, done, top, best, facts, parts, tone, feelRow, toneNote, toneBlock, ansNote, ansBlock, toneWords, factWords, noMatch, noMatchSpan, steps, pieces, replyText, vocab, recap, recapShort, marks, promptSize,
    size: replySize(replyText),
    bars: bm,
    caps: {
      // t06.c1; with no facts (nothing matched) the facts half would contradict the no-match note: t06.c1NotMatched
      c1: facts
        ? "The numbers become words again: the tone rule and the facts are written into the reply model's instructions."
        : "The numbers become words again: the tone rule is written into the reply model's instructions.",
      c2: vocab
        ? `For each piece of the reply the model gives a probability to each of ${vocab.toLocaleString("en-US")} candidates and draws one.`
        : "For each piece of the reply the model gives a probability to each candidate and draws one.",
      c3: replyText.trim() === ""
        ? "The reply model drew the stop token first, so its reply is empty. Try another sentence."
        : "Every step was arithmetic on real numbers. Try another sentence.",
      err: `The reply model failed: ${clip(gen.error ?? "unknown error", 120)}`,
    },
  };
}

type Model = ReturnType<typeof model>;

// ------------------------------------------------------------------ beats

/** A word flight: each copy flies `fly` s; take-offs `gap` s apart (at most `spread` s in all); copies and span hand over in the last `tail` s. */
const WORDS = { fly: 0.7, gap: 0.055, spread: 1.0, tail: 0.2 } as const;

/**
 * One flying copy per word (the `<text>`s of `copies`, hidden until their flight): each word leaves the
 * source block where it is drawn there (same size, same place) and lands on the same word inside `span`,
 * growing to the instructions' size, so the block re-wraps into the span's line breaks on the way. The
 * last word leaves first (reading order backwards is bottom-up at both ends), each leaves straight down
 * and lands straight down: no copy crosses a word still waiting in the source or one that has landed. The
 * source hides at take-off, landed copies wait in place and hand over to the span at the end.
 * Returns when the span is fully shown, or null when the words of source, copies and span do not pair up
 * (the caller then flies the block as one copy).
 */
function flyWords(tl: Timeline, src: SVGGraphicsElement, span: Element, copies: SVGGElement, at: number, fromSize: number, toSize: number = PARA.size): number | null {
  const lines = src instanceof SVGTextElement ? [src] : qa<SVGTextElement>(src, "text");
  const els = qa<SVGTextElement>(copies, "text");
  const node = span.firstChild;
  if (!(node instanceof Text) || !els.length) return null;
  const from = lines.flatMap((el) => Array.from((el.textContent ?? "").matchAll(/\S+/g), (w) => ({ el, i: w.index ?? 0 })));
  const to = Array.from(node.data.matchAll(/\S+/g), (w) => ({ i: w.index ?? 0, n: w[0].length }));
  if (from.length !== els.length || to.length !== els.length) return null;
  // positions in the copies' own coordinates, measured on the first in-flight render (fonts loaded, text laid out)
  let geo: { sx: number; sy: number; tx: number; ty: number; delay: number }[] | null = null;
  const measure = () => {
    const C = copies.getScreenCTM();
    if (!C) return null;
    const inv = C.inverse();
    const range = document.createRange();
    return from.map((f, k) => {
      const e = f.el.getExtentOfChar(f.i);
      const M = f.el.getScreenCTM();
      const s = M ? new DOMPoint(e.x, e.y + e.height / 2).matrixTransform(M).matrixTransform(inv) : new DOMPoint(e.x, e.y);
      range.setStart(node, to[k].i);
      range.setEnd(node, to[k].i + to[k].n);
      const r = range.getBoundingClientRect();
      const t = new DOMPoint(r.left, (r.top + r.bottom) / 2).matrixTransform(inv);
      return { sx: s.x, sy: s.y, tx: t.x, ty: t.y, delay: (n - 1 - k) * gap };
    });
  };
  const n = els.length;
  const gap = n > 1 ? Math.min(WORDS.gap, WORDS.spread / (n - 1)) : 0;
  const total = WORDS.fly + (n - 1) * gap + WORDS.tail;
  const ease = gsap.parseEase(theme.ease.inOut);
  const r2 = (v: number) => String(Math.round(v * 100) / 100);
  tweenValue(tl, 0, 1, (r) => {
    if (r <= 0 || r >= 1) {
      for (const e of els) e.style.visibility = "hidden";
      return;
    }
    if (!geo) geo = measure();
    if (!geo) return;
    const t = r * total;
    const op = t > total - WORDS.tail ? Math.max(0, (total - t) / WORDS.tail) : 1;
    els.forEach((e, k) => {
      const g = geo![k];
      const u = ease(Math.min(1, Math.max(0, (t - g.delay) / WORDS.fly)));
      // a cubic whose handles point straight down from the source and straight up from the target
      const d = Math.max(30, (g.ty - g.sy) / 2);
      const [a, b, c, w] = [(1 - u) ** 3, 3 * (1 - u) ** 2 * u, 3 * (1 - u) * u ** 2, u ** 3];
      e.setAttribute("x", r2((a + b) * g.sx + (c + w) * g.tx));
      e.setAttribute("y", r2(a * g.sy + b * (g.sy + d) + c * (g.ty - d) + w * g.ty));
      e.setAttribute("font-size", r2(fromSize + (toSize - fromSize) * u));
      e.style.opacity = String(op);
      e.style.visibility = "visible";
    });
  }, { dur: total, pos: at, ease: "none" });
  // one value, one place: the source hides as its words take off, the span appears as they settle
  tl.set(src, { opacity: 0 }, at);
  fadeIn(tl, span, WORDS.tail, at + total - WORDS.tail);
  return at + total;
}

/**
 * The feeling (from the bars) with its tone rule's sentence, and the closest question's answer (the
 * facts), are written into the instructions: each flies onto its own span, which appears as it lands.
 */
function introBeat(tl: Timeline, root: SVGSVGElement, m: Model) {
  const eb = q(root, ".t6-bars");
  const bars = qa(eb, ".dist-bar");
  const labels = qa(eb, ".dist-label");
  const values = qa(eb, ".dist-value");
  // the bars' own name and value hand over to identical copies in groups this scene can move
  // (flyClone copies an element as it was at build time, so the flown element must not move itself)
  const feel = q(root, ".t6-src-label");
  const pv = q(root, ".t6-src-value");
  fadeOut(tl, q(root, ".t6-wait"), 0.3, 0);
  fadeIn(tl, q(root, ".c1"), 0.4, 0.2);
  tl.set([labels[0], values[0]], { opacity: 0 }, 0.2);
  tl.set(qa(root, ".t6-src-feel"), { opacity: 1 }, 0.2);
  // everything but the top feeling's name and probability leaves; those two move up and turn yellow
  fadeOut(tl, [...bars, ...labels.slice(1), ...values.slice(1), ...qa(eb, ".dist-axis, .eb-thr, .eb-thr-label, .eb-more")], 0.4, 0.2);
  const lab0 = { x: m.bars.valueAt(0).x, y: m.bars.labelY };
  const val0 = m.bars.valueAt(0);
  // the name starts at the left column's edge and the value follows it: measured when the move starts
  // (fonts loaded), the estimate only if the text cannot be measured
  const textW = (el: Element, est: number) => (el instanceof SVGTextElement ? el.getComputedTextLength() : 0) || est;
  const nameW = () => textW(feel, m.feelRow.nameW);
  const valW = () => textW(pv, m.feelRow.valW);
  tl.to(q(root, ".t6-src-feel[data-part=label]"), { x: () => SRC.lx + nameW() / 2 - lab0.x, y: SRC.y0 - lab0.y, duration: 0.8, ease: theme.ease.inOut }, 0.5);
  tl.to(q(root, ".t6-src-feel[data-part=value]"), { x: () => SRC.lx + nameW() + 16 + valW() / 2 - val0.x, y: SRC.y0 - val0.y, duration: 0.8, ease: theme.ease.inOut }, 0.5);
  // fill only: the value carries a background-coloured knockout stroke that must stay dark
  tl.to([feel, pv], { fill: role.follow, duration: 0.4, ease: theme.ease.inOut }, 0.7);
  // the tone rule the feeling picks, then the closest question's answer (or why there is none)
  fadeIn(tl, qa(root, ".t6-src-tone"), 0.4, 1.2);
  fadeIn(tl, qa(root, ".t6-src-ans, .t6-src-nomatch"), 0.4, 1.6);
  // the completed sources (feeling, tone rule and sentence, answer or no-match note) stay still for 4 s
  // (the Simple minimum) before the first word leaves
  const SOURCES_DONE = 2.0;
  let at = SOURCES_DONE + 4;
  // the instructions are laid out (the flights' targets) but drawn only once every piece has landed: the
  // pieces arrive on an empty stage and the dim text forms around them, so no copy ever crosses text
  const para = q(root, ".t6-para");
  fadeIn(tl, para, 0.01, at - 0.7);
  const span = (k: string) => root.querySelector(`.t6-seg[data-kind="${k}"]`);
  const opt = (sel: string) => root.querySelector<SVGGraphicsElement>(sel);
  // the paragraph fills from the bottom up, so nothing flies across a piece that has landed: the facts
  // (lowest), then the tone sentence, then the feeling's name and value (top line)
  const words = (k: string) => root.querySelector<SVGGElement>(`.t6-words[data-kind=${k}]`);
  // nothing matched: the dim no-match note flies as one copy onto the instructions' no-match sentence (the
  // facts' place and timing), so that sentence has a visible source; without that sentence it stays and
  // fades with the instructions
  const sentences: [Element | null, SVGGraphicsElement | null, SVGGraphicsElement | null, SVGGElement | null, number][] = [
    [span("facts"), opt(".t6-src-ans-text"), opt(".t6-src-ans-note"), words("facts"), m.ansBlock?.size ?? SZ.text],
    ...(m.noMatchSpan ? [[span("nomatch"), opt(".t6-src-nomatch-text"), null, null, SZ.note] as [Element | null, SVGGraphicsElement | null, null, null, number]] : []),
    [span("tone"), opt(".t6-src-tone-text"), opt(".t6-src-tone-note"), words("tone"), m.toneBlock?.size ?? SZ.text],
  ];
  let landed = at;
  // one copy flies; the source hides while it flies, the span appears as it lands
  const single = (target: Element, src: SVGGraphicsElement, t: number) => {
    flyClone(tl, src, htmlTarget(root, target), root, 0.8, t, { arc: 30 });
    const wrap = root.lastElementChild; // flyClone resyncs the copy's own style every frame: fade its wrap
    if (wrap?.classList.contains("fly-clone")) fadeOut(tl, wrap, 0.2, t + 0.6);
    tl.set(src, { opacity: 0 }, t);
    fadeIn(tl, target, 0.2, t + 0.6);
    return t + 0.8;
  };
  for (const [target, src, note, copies, size] of sentences) {
    if (!src) continue;
    if (note) fadeOut(tl, note, 0.4, at);
    if (!target) {
      // a source that has no place in the instructions just fades
      fadeOut(tl, src, 0.4, at);
      continue;
    }
    // word by word, landing re-wrapped as its span (one copy of the whole block if the words do not pair up)
    const end = (copies ? flyWords(tl, src, target, copies, at, size, m.promptSize) : null) ?? single(target, src, at);
    landed = Math.max(landed, end);
    at = end - 0.2; // the next leaves as this one hands over to its span
  }
  for (const [target, src, kind, size] of [[span("feel"), feel, "feel", m.bars.labelSize], [span("p"), pv, "p", m.bars.vSize]] as const) {
    const copies = words(kind);
    if (target) landed = Math.max(landed, (copies ? flyWords(tl, src, target, copies, at, size, m.promptSize) : null) ?? single(target, src, at));
    else fadeOut(tl, src, 0.4, at);
  }
  // the rest of the instructions forms around the landed pieces
  fadeIn(tl, qa(root, ".t6-plain"), 0.5, landed);
  tl.to({}, { duration: 0.01 }, Math.max(5.6, landed + 3)); // the whole instructions stay 2.5 s; c1 at least 5.4 s
}

/** Shows candidates for step k: labels, values, bars grown to `grow` of their length, the drawn one yellow when `pick`. */
function writeStep(root: SVGSVGElement, s: GenStepData | null, grow: number, pick: boolean) {
  for (let i = 0; i < CAND.n; i++) {
    const c = s?.top[i];
    const lab = root.querySelector(`.t6-cand-label[data-i="${i}"]`);
    const val = root.querySelector(`.t6-cand-value[data-i="${i}"]`);
    const bar = root.querySelector(`.t6-cand-bar[data-i="${i}"]`);
    if (!lab || !val || !bar) continue;
    const chosen = !!c && pick && c.id === s?.chosen.id;
    // the piece in the mono font, like the pieces of stage 1; its ␣ mark is a separate dim text, so a
    // flying copy of the label carries the word only
    const cl = c ? candLabel(genTokenText(c)) : null;
    lab.textContent = cl ? cl.text : "";
    const mark = root.querySelector(`.t6-cand-mark[data-i="${i}"]`);
    if (mark) {
      mark.textContent = cl?.lead ? SPACE_MARK : "";
      mark.setAttribute("x", String(Math.round((CAND.labelRight - (cl ? monoWidth(cl.text, SZ.text) : 0)) * 100) / 100));
    }
    lab.setAttribute("fill", chosen ? role.follow : theme.text);
    const w = c ? Math.max(1, c.prob * CAND.barW * grow) : 0;
    bar.setAttribute("width", String(Math.round(w * 100) / 100));
    bar.setAttribute("fill", chosen ? role.follow : role.base);
    val.textContent = c && grow > 0 ? fmt(c.prob, 3) : "";
    val.setAttribute("x", String(Math.round((CAND.barX + w + 12) * 100) / 100));
    val.setAttribute("fill", chosen ? role.follow : theme.textDim);
  }
}

function stepBeat(tl: Timeline, root: SVGSVGElement, m: Model, k: number) {
  const s = m.steps[k];
  const prev = k > 0 ? m.steps[k - 1] : null;
  const slow = k < 3;
  if (k === 0) {
    fadeOut(tl, [q(root, ".t6-para"), q(root, ".c1"), ...qa(root, ".t6-src-nomatch")], 0.4, 0);
    fadeIn(tl, q(root, ".c2"), 0.4, 0.3);
    fadeIn(tl, q(root, ".t6-cands"), 0.3, 0.4);
  }
  const t0 = k === 0 ? 0.6 : 0;
  // the new candidates replace the previous step's (scrubbing back restores those)
  tweenValue(tl, 0, 1, (r) => (r > 0 ? writeStep(root, s, r, false) : writeStep(root, prev, 1, true)), { dur: slow ? 0.35 : 0.08, pos: t0, ease: theme.ease.out });
  const tPick = t0 + (slow ? 0.45 : 0.08);
  swap(tl, tPick, (on) => writeStep(root, s, 1, on));
  const pieceEl = root.querySelector(`.t6-tok[data-step="${k}"]`);
  const prevEl = k > 0 ? root.querySelector(`.t6-tok[data-step="${k - 1}"]`) : null;
  if (s.chosen.is_eos || !pieceEl || m.pieces[k]?.text === "") {
    if (prevEl) tl.to(prevEl, { color: theme.text, duration: 0.2 }, tPick);
    tl.to({}, { duration: 0.01 }, tPick + (slow ? 0.6 : 0.07));
    return;
  }
  // the drawn piece flies from its bar only when it is one of the 5 bars shown (it can rank lower)
  const row = s.top.slice(0, CAND.n).findIndex((c) => c.id === s.chosen.id);
  const tLand = tPick + (slow && row >= 0 ? 0.6 : 0.02);
  if (slow && row >= 0) {
    // the copy is yellow like the drawn piece and appears only once it has cleared its source, so the
    // label is never doubled at take-off (flyClone copies the label's build-time white fill)
    flyClone(tl, q(root, `.t6-cand-label[data-i="${row}"]`), htmlTarget(root, pieceEl), root, 0.55, tPick + 0.05, { arc: 20 });
    const wrap = root.lastElementChild;
    if (wrap?.classList.contains("fly-clone")) {
      wrap.querySelector("text")?.setAttribute("fill", role.follow);
      fadeIn(tl, wrap, 0.07, tPick + 0.05 + 0.17);
    }
  }
  // one yellow at a time: the previous piece settles when the new one is drawn
  if (prevEl) tl.to(prevEl, { color: theme.text, duration: 0.2 }, tPick);
  tl.set(pieceEl, { color: role.follow }, tLand);
  fadeIn(tl, pieceEl, slow ? 0.15 : 0.05, tLand);
  tl.to({}, { duration: 0.01 }, tLand + (slow ? 0.35 : 0.06));
}

/** `hold`: seconds to wait first, so the decoding caption has had its 4 s. */
function closingBeat(tl: Timeline, root: SVGSVGElement, m: Model, gen: GenState, complete: () => void, hold: number) {
  if (gen.status === "error") {
    fadeOut(tl, qa(root, ".c1, .c2, .t6-wait, .t6-para, .t6-cands, .t6-src-nomatch"), 0.3, 0);
    fadeIn(tl, q(root, ".cerr"), 0.4, 0.3);
    tl.to({}, { duration: 0.01 }, 4.5);
    tl.call(complete);
    return;
  }
  const reply = q(root, ".t6-reply");
  const inner = root.querySelector(".t6-inner");
  const box = inner ? htmlBox(root, inner) : null;
  const h = box && box.h > 0 ? box.h : REPLY.lh * m.size;
  // the text's own width (a one-line reply is narrower than its box), from the pieces' boxes
  const rights = qa(root, ".t6-tok").map((e) => (e.textContent ? htmlBox(root, e) : null)).filter((b): b is NonNullable<typeof b> => !!b && b.w > 0).map((b) => b.x + b.w);
  const textW = rights.length ? Math.max(...rights) - REPLY.x : REPLY.w;
  // the reply takes the middle of the frame; the recap sits under it
  const topY = Math.max(150, 330 - h / 2);
  tl.addLabel("c", hold);
  fadeOut(tl, qa(root, ".t6-cands, .c2"), 0.4, "c+=0.2");
  moveTo(tl, reply, { x: Math.max(0, (L.W - textW) / 2 - REPLY.x), y: topY - REPLY.y }, 1.0, "c+=0.5");
  const last = qa(root, ".t6-tok").filter((e) => e.textContent).pop();
  if (last) tl.to(last, { color: theme.text, duration: 0.3 }, "c+=0.5");
  // the facts marks: reply words that also occur in the FAQ answer turn teal one after another, with the
  // label Full uses over the first marked word of the top line (or under one on the last line, or over
  // the reply's first line), placed from the pieces' boxes once the reply has moved
  let after = 1.4;
  const markEl = root.querySelector<SVGTextElement>(".t6-mark");
  if (m.marks.length && markEl) {
    const STAG = 0.07;
    const at = 1.6;
    m.marks.forEach((word, i) => {
      const spans = word.map((k) => root.querySelector(`.t6-tok[data-step="${k}"]`)).filter((e): e is Element => !!e);
      tl.fromTo(spans, { color: theme.text }, { color: role.best, duration: 0.4, ease: theme.ease.inOut, immediateRender: false }, `c+=${at + i * STAG}`);
    });
    let placed = false;
    tweenValue(tl, 0, 1, (r) => {
      if (r <= 0 || placed) return;
      type Box = { x0: number; x1: number; top: number; bottom: number };
      const boxes = (k: number): Box[] => {
        const el = root.querySelector(`.t6-tok[data-step="${k}"]`);
        const M = root.getScreenCTM();
        if (!el || !M || !el.textContent) return [];
        const inv = M.inverse();
        const n = Math.max(1, Array.from(el.textContent).length);
        return Array.from(el.getClientRects()).map((rc) => {
          const a = new DOMPoint(rc.left, rc.top).matrixTransform(inv);
          const b = new DOMPoint(rc.right, rc.bottom).matrixTransform(inv);
          const lead = /^\s/.test(el.textContent ?? "") ? (b.x - a.x) / n : 0; // a piece's leading space is not marked
          return { x0: a.x + lead, x1: b.x, top: a.y, bottom: b.y };
        });
      };
      const all = m.pieces.flatMap((p, k) => (p.eos ? [] : boxes(k)));
      if (!all.length) return;
      const topLine = Math.min(...all.map((b) => b.top));
      const lastLine = Math.max(...all.map((b) => b.bottom));
      const same = (a: number, b: number) => Math.abs(a - b) < m.size * 0.5;
      const words = m.marks.map((wd) => boxes(wd[0])[0]).filter((b): b is Box => !!b);
      const w = markEl.getComputedTextLength();
      const right = L.W - L.marginX;
      const above = words.find((b) => same(b.top, topLine));
      const below = above ? null : words.find((b) => same(b.bottom, lastLine));
      const x = Math.min((above ?? below ?? all[0]).x0, right - w);
      const y = below ? below.bottom + MARK.lift : topLine - MARK.lift;
      markEl.setAttribute("transform", `translate(${Math.round(x * 100) / 100} ${Math.round(y * 100) / 100})`);
      placed = true;
    }, { dur: 0.001, pos: `c+=${at - 0.01}`, ease: "none" });
    fadeIn(tl, markEl, 0.35, `c+=${at + 0.2}`);
    after = at + 0.4 + m.marks.length * STAG + 0.3;
  }
  // one line at SZ.text: the short form (no "one vector") when the measured long line would not fit the frame
  const long = q(root, ".t6-recap[data-form=long]");
  const short = root.querySelector<SVGGraphicsElement>(".t6-recap[data-form=short]");
  const longText = long.querySelector("text");
  const recap = short && longText instanceof SVGTextElement && longText.getComputedTextLength() > L.W - 2 * L.marginX ? short : long;
  gsap.set(recap, { y: topY + h + 56 });
  fadeIn(tl, recap, 0.5, `c+=${after}`);
  fadeIn(tl, q(root, ".c3"), 0.4, `c+=${after + 0.2}`);
  holdBeat(tl, 4.2);
  tl.call(complete);
}

// ------------------------------------------------------------------ scene

/** Hidden `<text>`s, one per word, placed and shown by flyWords. */
function WordCopies({ kind, words, color, mono = false }: { kind: string; words: readonly string[]; color: string; mono?: boolean }) {
  return (
    <g className="t6-words" data-kind={kind} pointerEvents="none">
      {words.map((w, i) => (
        <text key={i} x={0} y={0} fontFamily={mono ? MONO : UI} fontSize={SZ.text} fill={color} dominantBaseline="central" textAnchor="start"
          style={{ ...(mono ? NUM_STYLE : {}), visibility: "hidden", whiteSpace: "pre" }}>{w}</text>
      ))}
    </g>
  );
}

export default function T06Reply({ trace, gen, controls }: SceneProps) {
  const m = useMemo(() => model(trace, gen), [trace, gen]);
  const live = useLiveSceneTimeline(controls, m.done);

  // when the decoding caption appeared (timeline seconds), so the closing keeps it up at least 4 s
  const capStart = useRef<number | null>(null);
  // one intro beat once the instructions exist, then one beat per sampled step
  const target = m.prompt ? 1 + m.steps.length : 0;
  const beat = (tl: Timeline, root: SVGSVGElement, k: number) => {
    if (k === 1) capStart.current = (live.timeline()?.duration() ?? 0) + 0.3;
    if (k === 0) introBeat(tl, root, m);
    else stepBeat(tl, root, m, k - 1);
  };
  const closing = (tl: Timeline, root: SVGSVGElement, complete: () => void) => {
    const now = live.timeline()?.duration() ?? 0;
    closingBeat(tl, root, m, gen, complete, capStart.current === null ? 0 : Math.max(0, capStart.current + 4 - 0.2 - now));
  };
  useLiveBeats(live, target, m.done, beat, closing, controls);

  return (
    <Scene ref={live.ref} aria-label="Reply">
      {/* where stage 5 left off */}
      <EmotionBars trace={trace} className="t6-bars" />
      {/* shown only while the instructions have not arrived (a replay with the reply at hand never flashes it) */}
      <Label className="t6-wait" x={L.W / 2} y={590} text={m.prompt || gen.status === "error" ? "" : "waiting for the reply model…"} size={SZ.note} color={theme.textDim} />

      {/* copies of the top bar's name and value (same place, font and size), moved by the intro */}
      <g className="t6-src-feel" data-part="label" style={HIDDEN}>
        <text className="t6-src-label" x={m.bars.valueAt(0).x} y={m.bars.labelY} textAnchor="middle" dominantBaseline="central" fontFamily={UI} fontSize={m.bars.labelSize} fill={theme.text}>{m.top.label}</text>
      </g>
      <g className="t6-src-feel" data-part="value" style={HIDDEN}>
        <text className="t6-src-value" x={m.bars.valueAt(0).x} y={m.bars.valueAt(0).y} textAnchor="middle" dominantBaseline="central" fontFamily={MONO}
          fontSize={m.bars.vSize} fill={theme.text} style={{ ...NUM_STYLE, ...KNOCKOUT }}>{fmt(m.top.p, 3)}</text>
      </g>

      {/* the tone rule the top feeling picks, and its sentence (left); the closest question's answer, or why there is none (right) */}
      {m.toneNote && m.toneBlock && (
        <g className="t6-src-tone" style={HIDDEN}>
          <Label className="t6-src-tone-note" x={SRC.lx} y={SRC.noteY} text={m.toneNote} anchor="start" size={SZ.note} color={role.follow} />
          <TextBlock className="t6-src-tone-text" x={SRC.lx} y={SRC.textY} lines={m.toneBlock.lines} size={m.toneBlock.size} pitch={m.toneBlock.pitch} color={role.follow} />
        </g>
      )}
      {m.ansBlock && (
        <g className="t6-src-ans" style={HIDDEN}>
          <Label className="t6-src-ans-note" x={SRC.rx} y={SRC.y0} text={m.ansNote} anchor="start" size={SZ.note} color={theme.textDim} />
          <TextBlock className="t6-src-ans-text" x={SRC.rx} y={SRC.ansY} lines={m.ansBlock.lines} size={m.ansBlock.size} pitch={m.ansBlock.pitch} color={role.best} />
        </g>
      )}
      {m.noMatch && (
        <g className="t6-src-nomatch" style={HIDDEN}>
          <TextBlock className="t6-src-nomatch-text" x={SRC.rx} y={SRC.y0} lines={m.noMatch} size={SZ.note} pitch={SZ.note * 1.4} color={theme.textDim} />
        </g>
      )}

      {/* the instructions for the reply model */}
      {m.parts && (
        <foreignObject className="t6-para" data-testid="prompt-assembly" x={PARA.x} y={PARA.y} width={PARA.w} height={PARA.h} style={HIDDEN}>
          <div style={{ fontFamily: UI, fontSize: m.promptSize, lineHeight: PARA.lh, color: theme.textDim, textAlign: "center", textWrap: "balance" } as CSSProperties}>
            {m.parts.segs.map((sg, i) => sg.kind === "plain"
              ? <span key={i} className="t6-plain" style={{ opacity: 0 }}>{sg.text}</span>
              : <span key={i} className="t6-seg" data-kind={sg.kind} style={{ opacity: 0, color: sg.kind === "facts" ? role.best : sg.kind === "nomatch" ? theme.textDim : role.follow, fontFamily: sg.kind === "p" ? MONO : UI }}>{sg.text}</span>)}
          </div>
        </foreignObject>
      )}

      {/* one copy per word of the tone sentence and of the facts, flown by flyWords */}
      {m.toneWords && <WordCopies kind="tone" words={m.toneWords} color={role.follow} />}
      {m.factWords && <WordCopies kind="facts" words={m.factWords} color={role.best} />}
      <WordCopies kind="feel" words={[m.top.label]} color={role.follow} />
      <WordCopies kind="p" words={[fmt(m.top.p, 3)]} color={role.follow} mono />

      {/* the reply model's top candidates for the current step */}
      <g className="t6-cands" style={HIDDEN}>
        {Array.from({ length: CAND.n }, (_, i) => {
          const cy = CAND.y0 + i * CAND.rowH;
          return (
            <g key={i}>
              <text className="t6-cand-mark" data-i={i} x={CAND.labelRight} y={cy} textAnchor="end" dominantBaseline="central" fontFamily={MONO} fontSize={SZ.text} fill={theme.textDim} />
              <text className="t6-cand-label" data-i={i} x={CAND.labelRight} y={cy} textAnchor="end" dominantBaseline="central" fontFamily={MONO} fontSize={SZ.text} fill={theme.text} style={{ whiteSpace: "pre" }} />
              <rect className="t6-cand-bar" data-i={i} x={CAND.barX} y={cy - CAND.barH / 2} width={0} height={CAND.barH} fill={role.base} />
              <text className="t6-cand-value" data-i={i} x={CAND.barX + 12} y={cy} dominantBaseline="central" fontFamily={MONO} fontSize={SZ.text} fill={theme.textDim} style={NUM_STYLE} />
            </g>
          );
        })}
      </g>

      {/* the reply, one piece per step */}
      <g className="t6-reply">
        <foreignObject x={REPLY.x} y={REPLY.y} width={REPLY.w} height={REPLY.h + 200} style={{ overflow: "visible" }}>
          <div className="t6-inner" style={{ fontFamily: UI, fontSize: m.size, lineHeight: REPLY.lh, color: theme.text, whiteSpace: "pre-wrap", overflowWrap: "break-word" }}>
            {m.pieces.map((p, i) => <span key={i} className="t6-tok" data-step={i} style={HIDDEN}>{p.eos ? "" : p.text}</span>)}
          </div>
        </foreignObject>
      </g>
      {/* the facts marks' label (s11.factsMark), placed by the closing */}
      {m.marks.length > 0 && (
        <text className="t6-mark" x={0} y={0} dominantBaseline="central" fontFamily={UI} fontSize={MARK.size} fill={role.best} style={HIDDEN}>{FACTS_MARK}</text>
      )}
      {/* the recap, long and short (no "one vector"); the closing shows the one that fits */}
      {([["long", m.recap], ["short", m.recapShort]] as const).map(([form, segs]) => (
        <g key={form} className="t6-recap" data-form={form} style={HIDDEN}>
          <text x={L.W / 2} y={0} textAnchor="middle" dominantBaseline="central" fontFamily={UI} fontSize={SZ.text} style={{ whiteSpace: "pre" }}>
            {segs.map((sg, i) => <tspan key={i} fill={sg.color}>{sg.t}</tspan>)}
          </text>
        </g>
      ))}

      <Captions className="c1" text={m.caps.c1} />
      <Captions className="c2" text={m.caps.c2} />
      <Captions className="c3" text={m.caps.c3} />
      <Captions className="cerr" text={m.caps.err} />
    </Scene>
  );
}
