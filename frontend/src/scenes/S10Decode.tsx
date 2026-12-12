// Scene 11: decoding. It opens on the frame scene 10 (S10Inside) ends with: the assistant header at
// HEAD and the first reply token (gen.steps[0], drawn there) already in the reply box, panel empty.
// From step 1 on, one beat per generated token, appended to a live timeline as the generation
// events arrive (they may arrive much faster than the beats play; the timeline buffers them).
// The top-k candidates of every step as bars (plus one bar for the rest of the vocabulary), the
// softmax formula, a top-5 table and the top_p cutoff; the chosen token flies from its bar into the
// growing reply. Every beat is atomic: bars, labels, table, cutoff, highlight and rank note always
// describe the same step.
import gsap from "gsap";
import { useLayoutEffect, useMemo, useRef } from "react";
import type { GenPromptData, GenStepData, Trace } from "../types/trace";
import { fadeIn, fadeOut, flyClone, holdBeat, tweenValue } from "../viz/anim";
import { Caption, Distribution, distributionLayout, Label, MONO, MONO_EM, NUM_STYLE, Scene, Tex, UI, UI_EM, uiWidthEstimate } from "../viz/primitives";
import { fmt, role, SPACE_MARK, theme } from "../viz/theme";
import { useLiveSceneTimeline } from "../viz/timeline";
import { L } from "./layout";
import { genTokenText } from "./pieces";
import { scaledScoreText } from "./numberFormat";
import { renderedPromptSpans, type SpanTag } from "./promptText";
import type { LegacyGenState as GenState, SceneControls, LegacySceneProps as SceneProps } from "./types";

type Timeline = gsap.core.Timeline;

// ------------------------------------------------------------------ the reply block (shared with scenes 10 and 12)

/** "<|im_start|>assistant": the header above the reply (scene 10 moves the template's last line here). */
export const HEAD = { x: L.marginX, y: 52, size: 16 } as const;
/** The reply: UI font in a fixed box; the type shrinks (by tier) rather than scroll. */
export const REPLY = { x: L.marginX, y: 74, w: L.W - 2 * L.marginX, h: 196, lh: 1.35 } as const;
const REPLY_SIZES = [30, 28, 26, 24, 22, 20, 18] as const;

export interface ReplyPiece { text: string; eos: boolean }

/** Text each step adds to the reply: the growth of text_so_far (robust to multi-byte pieces). */
export function piecesFromSteps(steps: GenStepData[]): ReplyPiece[] {
  // a character split over several byte tokens decodes to U+FFFD until its last byte arrives: leave the
  // incomplete tail out, so the step that completes it adds the whole character
  const stable = (i: number) => (i < 0 ? "" : steps[i].text_so_far.replace(/\uFFFD+$/, ""));
  return steps.map((s, i) => {
    if (s.chosen.is_eos) return { text: s.chosen.token, eos: true };
    const prev = stable(i - 1);
    const cur = stable(i);
    let text = cur.startsWith(prev) ? cur.slice(prev.length) : s.chosen.token;
    text = text.replace(/\r?\n(\s*\n)+/g, "\n");
    if (i === 0 || prev.trim() === "") text = text.replace(/^\s+/, "");
    return { text, eos: false };
  });
}

/**
 * A dim note under the softmax table (scenes 10 and 11): one line, or at most `max` lines split after a
 * "; " or ": " when every part fits on its line, else word-wrapped (never breaking inside a clause if it can help it).
 */
export function noteLines(text: string, width: number, max = 3): string[] {
  const one = wrapUiText(text, theme.size.small, width);
  if (one.length <= 1) return one;
  for (const sep of ["; ", ": ", ", "]) {
    const at = [...text.matchAll(new RegExp(sep, "g"))].map((m) => m.index!);
    // the split nearest the middle whose two parts each fit one line
    const ok = at
      .map((i) => [text.slice(0, i + 1), text.slice(i + 2)])
      .filter((two) => two.every((t) => wrapUiText(t, theme.size.small, width).length === 1));
    if (ok.length) return ok.sort((a, b) => Math.abs(a[0].length - a[1].length) - Math.abs(b[0].length - b[1].length))[0];
  }
  return one.slice(0, max);
}

/** Largest type size at which the whole reply fits the box (conservative width estimate). */
export function replyTier(pieces: ReplyPiece[]): { size: number; fits: boolean } {
  const text = pieces.map((p) => (p.eos ? "  " : p.text)).join("");
  const breaks = pieces.reduce((a, p) => a + (p.eos ? 0 : (p.text.match(/\n/g) ?? []).length), 0);
  for (const size of REPLY_SIZES) {
    const lines = Math.ceil(uiWidthEstimate(text, size) / (REPLY.w * 0.9)) + breaks; // word wrap loses ~10 %
    if (lines * REPLY.lh * size <= REPLY.h) return { size, fits: true };
  }
  return { size: REPLY_SIZES[REPLY_SIZES.length - 1], fits: false };
}

/**
 * The reply as HTML in a foreignObject: the browser wraps it, and hidden spans keep their place.
 * `placed` leading pieces are shown even when `hidden` (the decode scene opens with the first one
 * placed, in yellow while `lastPlacedYellow`: the token scene 10 just drew).
 */
export function ReplyBlock({ pieces, size, hidden, placed = 0, lastPlacedYellow = false }: { pieces: ReplyPiece[]; size: number; hidden: boolean; placed?: number; lastPlacedYellow?: boolean }) {
  const shown = (i: number) => !hidden || i < placed;
  const tint = (i: number) => (lastPlacedYellow && i === placed - 1 ? { color: theme.yellow } : {});
  return (
    <foreignObject className="d-replybox" x={REPLY.x} y={REPLY.y} width={REPLY.w} height={REPLY.h}>
      <div className="d-clip" style={{ width: "100%", height: "100%", overflow: "hidden" }}>
        <div
          className="d-inner"
          style={{ position: "relative", fontFamily: UI, fontSize: size, lineHeight: REPLY.lh, color: theme.text, whiteSpace: "pre-wrap", overflowWrap: "break-word" }}
        >
          {pieces.map((p, i) =>
            p.eos ? (
              <span
                key={i}
                className="d-tok d-eos"
                data-step={i}
                style={{ fontFamily: MONO, fontSize: Math.max(15, Math.round(size * 0.62)), color: theme.textDim, marginLeft: i === 0 ? 0 : "0.5em", opacity: shown(i) ? 1 : 0, ...tint(i) }}
              >
                {p.text}
              </span>
            ) : (
              <span key={i} className="d-tok" data-step={i} style={{ opacity: shown(i) ? 1 : 0, ...tint(i) }}>
                {p.text}
              </span>
            ),
          )}
        </div>
      </div>
    </foreignObject>
  );
}

/** Centre of an HTML element (a reply span) in the svg's user units. */
export function htmlCentre(root: SVGSVGElement, el: Element): [number, number] | null {
  const m = root.getScreenCTM();
  if (!m) return null;
  const r = el.getBoundingClientRect();
  const p = new DOMPoint(r.left + r.width / 2, r.top + r.height / 2).matrixTransform(m.inverse());
  return [p.x, p.y];
}

/** Box of a rendered reply span in the svg's user units (the decode scene's own measure). */
export function htmlBox(root: SVGSVGElement, el: Element): { x: number; y: number; w: number; h: number } | null {
  const m = root.getScreenCTM();
  if (!m) return null;
  const r = el.getBoundingClientRect();
  const inv = m.inverse();
  const a = new DOMPoint(r.left, r.top).matrixTransform(inv);
  const b = new DOMPoint(r.right, r.bottom).matrixTransform(inv);
  return { x: a.x, y: a.y, w: b.x - a.x, h: b.y - a.y };
}

/**
 * Where the first reply piece (gen.steps[0]) sits in the decode scene's opening, in svg user units:
 * the reply box's top-left, first line, UI font at the reply's type size. `size` comes from
 * replyTier over ALL the steps given (pass gen.steps, not [gen.steps[0]]), exactly as the decode
 * scene computes it, so the piece does not change size at the scene boundary. With `root` (an svg
 * holding a ReplyBlock of the same pieces and size), the box is measured from the rendered span
 * `.d-tok[data-step="0"]` (the span's content box); otherwise it is the first LINE box (x, y = REPLY.y,
 * h = REPLY.lh * size) with w the conservative UI width estimate. The two agree on cy (the glyphs are
 * centred in the line box) but not on y/h, so land on (cx, cy), not on the rectangle. A flying copy
 * should be a <text> in UI at `size`, textAnchor "middle", dominantBaseline "central", landing on
 * (cx, cy), the same way the decode scene flies its tokens (flyClone onto a probe).
 */
export function firstPieceBox(steps: GenStepData[], root?: SVGSVGElement | null) {
  const pieces = piecesFromSteps(steps);
  const size = replyTier(pieces).size;
  const text = pieces[0]?.text ?? "";
  const h = REPLY.lh * size;
  let box: { x: number; y: number; w: number; h: number } = { x: REPLY.x, y: REPLY.y, w: uiWidthEstimate(text, size), h };
  const el = root?.querySelector(`.d-replybox .d-tok[data-step="0"]`);
  const measured = root && el ? htmlBox(root, el) : null;
  if (measured && measured.w > 0) box = measured;
  return { ...box, cx: box.x + box.w / 2, cy: box.y + box.h / 2, size, text, fontFamily: UI, color: theme.yellow };
}

/** The last line of the chat template, where the reply continues (special token dim, as in scene 9). */
export function AssistantHeader({ className }: { className?: string }) {
  return (
    <text className={className} x={HEAD.x} y={HEAD.y} dominantBaseline="central" fontFamily={MONO} fontSize={HEAD.size} fill={theme.text} style={{ ...NUM_STYLE, whiteSpace: "pre" }}>
      <tspan fill={role.special}>{"<|im_start|>"}</tspan>
      <tspan>assistant</tspan>
    </text>
  );
}

export function isStopToken(token: string): boolean {
  return token === "<|im_end|>" || token === "<|endoftext|>";
}

/** A stop token among the top 3 that was not chosen (the reply could have ended here). */
export function skippedStop(s: GenStepData) {
  return s.top.slice(0, 3).find((t) => isStopToken(t.token) && t.id !== s.chosen.id) ?? null;
}

/** The chosen piece as quoted text (trimmed; a whitespace piece keeps its visible marker). */
export function pieceText(t: string): string {
  return t.trim() ? t.trim() : tokenLabel(t);
}

/** "The stop token (<|im_end|>) has p = 0.184; “Good” has 0.641, so the reply goes on." (optionally with the rescaled p) */
export function stopSentence(s: GenStepData, rescaled: number | null = null): string | null {
  const stop = skippedStop(s);
  if (!stop) return null;
  const r = rescaled === null ? "" : ` (${fmt(rescaled, 3)} after rescaling)`;
  return `The stop token (${stop.token}) has p = ${fmt(stop.prob, 3)}; “${pieceText(genTokenText(s.chosen))}” has ${fmt(s.chosen.prob, 3)}${r}, so the reply goes on.`;
}

// ------------------------------------------------------------------ captions (shared with scene 9)

const CAP2 = { a: L.captionY - 16, b: L.captionY + 16 } as const;

/**
 * A caption that would not fit one line at 24 is split in two (never shrunk): at a sentence or clause end
 * near the middle when both lines fit, otherwise at the space nearest the middle.
 */
export function captionLines(text: string): string[] {
  const maxW = L.W - 2 * L.marginX;
  const fits = (t: string) => uiWidthEstimate(t, theme.size.caption) * 0.96 <= maxW;
  if (fits(text)) return [text];
  let best = -1;
  let score = Infinity;
  for (let i = 1; i < text.length - 1; i++) {
    if (text[i] !== " ") continue;
    const before = text.slice(Math.max(0, i - 2), i);
    const weight = /[.!?;:]["”)]?$/.test(before) ? 0 : /[,)]$/.test(before) ? 0.12 : 0.3;
    const s = Math.abs(i - text.length / 2) / text.length + weight + (fits(text.slice(0, i)) && fits(text.slice(i + 1)) ? 0 : 10);
    if (s < score) { score = s; best = i; }
  }
  return best < 0 ? [text] : [text.slice(0, best), text.slice(best + 1)];
}

/** One caption (one or two lines), hidden until its beat fades it in. */
export function Captions({ className, text }: { className: string; text: string }) {
  const lines = captionLines(text);
  return (
    <g className={className} style={HIDDEN}>
      {lines.length === 1 ? <Caption y={L.captionY} text={lines[0]} /> : lines.map((t, i) => <Caption key={i} y={i === 0 ? CAP2.a : CAP2.b} text={t} />)}
    </g>
  );
}

/** Word wrap for UI-font text using the conservative width estimate; the lines are balanced (no lone word on the last one). */
export function wrapUiText(text: string, size: number, width: number): string[] {
  const words = text.split(/\s+/).filter(Boolean);
  const wrap = (maxChars: number) => {
    const out: string[] = [];
    let line = "";
    for (const w of words) {
      if (line && Array.from(line + " " + w).length > maxChars) { out.push(line); line = w; }
      else line = line ? `${line} ${w}` : w;
    }
    if (line) out.push(line);
    return out;
  };
  const maxChars = Math.max(8, Math.floor(width / (UI_EM * size)));
  const greedy = wrap(maxChars);
  // the narrowest measure that still needs no more lines than the greedy wrap
  let best = greedy;
  for (let c = maxChars - 1; c >= 8 && greedy.length > 1; c--) {
    const w = wrap(c);
    if (w.length > greedy.length) break;
    best = w;
  }
  return best;
}

// ------------------------------------------------------------------ the chat template block (scene 9 draws it, scene 10 starts from it)

/** Template text: the size of the header line; the block (lines, token row, count) is centred in the frame. */
export const TPL = { x0: L.marginX, size: HEAD.size, pitch: 36, maxLines: 9, chipGap: 92, countGap: 72, centreY: 352 } as const;
export const TCW = TPL.size * MONO_EM;
const TCOLS = Math.floor((L.W - 2 * L.marginX) / TCW);
const SPECIAL_RE = /<\|[^|]*\|>/g;

/** The spans of the system prompt that came from numbers: the emotion, the tone rule's sentence, the FAQ facts. */
export type { SpanTag } from "./promptText";
export type TplTag = SpanTag | "special" | "dim" | null;
export interface TRun { text: string; tag: TplTag }
export interface TLine { runs: TRun[]; text: string; raw?: number; skip?: number; cols: number[] }
export const TPL_FILL: Record<Exclude<TplTag, null>, string> = { emo: theme.yellow, tone: theme.yellow, facts: theme.teal, special: role.special, dim: theme.textDim };

/**
 * Shorten one template line to `max` columns at word boundaries, eliding the middle and never the
 * kept spans (the number-made spans, and the last word, where <|im_end|> sits). Each output column
 * remembers its source column (-1 for an ellipsis), and runs carry the colour tags.
 */
export function elideLine(line: string, keeps: { start: number; end: number; tag: SpanTag }[], max: number): TLine {
  const chars = Array.from(line);
  const tagOf = (i: number): TplTag => {
    const k = keeps.find((s) => i >= s.start && i < s.end);
    if (k) return k.tag;
    for (const m of line.matchAll(SPECIAL_RE)) if (i >= m.index! && i < m.index! + m[0].length) return "special";
    return null;
  };
  let out: { ch: string; src: number }[];
  if (chars.length <= max) {
    out = chars.map((ch, i) => ({ ch, src: i }));
  } else {
    const words = Array.from(line.matchAll(/\S+/g)).map((m) => ({ s: m.index!, e: m.index! + m[0].length }));
    const must = words.map((w, i) => i === words.length - 1 || keeps.some((k) => w.s < k.end && w.e > k.start));
    const mustIdx = must.flatMap((b, i) => (b ? [i] : []));
    // context reads best leading into a coloured span; then the line's start; little around the last word
    const lead = (m: number) => (keeps.some((k) => k.tag === "emo" && words[m].s < k.end && words[m].e > k.start) ? 1 : 3);
    let anchors = mustIdx;
    const score = (i: number) => Math.min(i * 2 + 2.5, ...anchors.map((m) => (i < m ? (m - i) * lead(m) : (i - m) * 2)));
    const kept = new Set(mustIdx);
    const render = (set: Set<number>) => {
      const idx = Array.from(set).sort((a, b) => a - b);
      const o: { ch: string; src: number }[] = [];
      const ell = () => Array.from(" … ").forEach((ch) => o.push({ ch, src: -1 }));
      if (idx[0] > 0) { o.push({ ch: "…", src: -1 }); o.push({ ch: " ", src: -1 }); }
      idx.forEach((wi, j) => {
        if (j > 0) {
          if (wi === idx[j - 1] + 1) for (let c = words[idx[j - 1]].e; c < words[wi].s; c++) o.push({ ch: line[c], src: c });
          else ell();
        }
        for (let c = words[wi].s; c < words[wi].e; c++) o.push({ ch: line[c], src: c });
      });
      return o;
    };
    // the kept spans alone too long: each span keeps its first words. Drop the last kept word of the longest
    // span (the emotion span only when nothing else is left), never a span's first word, until the line fits
    const dropped = new Set<number>();
    const spanWords = keeps.map((k) => words.flatMap((w, i) => (i !== words.length - 1 && w.s < k.end && w.e > k.start ? [i] : [])));
    const keptLen = (ws: number[]) => ws.reduce((a, i) => a + words[i].e - words[i].s + 1, 0);
    while (render(kept).length > max) {
      const live = spanWords.map((ws, si) => ({ si, ws: ws.filter((i) => kept.has(i)) })).filter((x) => x.ws.length > 1);
      const pool = live.some((x) => keeps[x.si].tag !== "emo") ? live.filter((x) => keeps[x.si].tag !== "emo") : live;
      const pick = pool.sort((a, b) => keptLen(b.ws) - keptLen(a.ws))[0];
      if (!pick) break;
      const wi = pick.ws[pick.ws.length - 1];
      kept.delete(wi);
      dropped.add(wi);
    }
    anchors = Array.from(kept);
    const order = words.map((_, i) => i).filter((i) => !must[i] && !dropped.has(i)).sort((a, b) => score(a) - score(b));
    for (const i of order) {
      kept.add(i);
      if (render(kept).length > max) kept.delete(i);
    }
    out = render(kept);
  }
  const runs: TRun[] = [];
  out.forEach(({ ch, src }) => {
    const tag: TplTag = src < 0 ? "dim" : tagOf(src);
    const last = runs[runs.length - 1];
    if (last && last.tag === tag) last.text += ch;
    else runs.push({ text: ch, tag });
  });
  return { runs, text: out.map((o) => o.ch).join(""), cols: out.map((o) => o.src) };
}

/**
 * The chat template as display lines and their positions. The block it heads (lines, the token row
 * TPL.chipGap below the last line, the count TPL.countGap below that) is centred on TPL.centreY, so
 * scene 9 and scene 10 compute the same positions from the same data.
 */
export function templateBlock(trace: Trace, p: GenPromptData) {
  const spans = renderedPromptSpans(trace, p);
  const rawLines = p.rendered ? p.rendered.split("\n") : [];
  let lines: TLine[] = [];
  if (p.rendered) {
    const raw = rawLines.slice();
    while (raw.length && raw[raw.length - 1] === "") raw.pop();
    let offset = 0;
    const all = raw.map((l, i) => {
      const keeps = spans.filter((s) => s.start < offset + l.length && s.end > offset)
        .map((s) => ({ start: Math.max(0, s.start - offset), end: Math.min(l.length, s.end - offset), tag: s.tag }));
      offset += l.length + 1;
      return { ...elideLine(l, keeps, TCOLS), raw: i };
    });
    const skipLine = (k: number): TLine => ({ runs: [], text: "", skip: k, cols: [] });
    lines = all.length <= TPL.maxLines ? all : [...all.slice(0, 4), skipLine(all.length - 8), ...all.slice(-4)];
  }
  const n = Math.max(1, lines.length);
  const height = (n - 1) * TPL.pitch + TPL.chipGap + TPL.countGap;
  const top = Math.round(TPL.centreY - height / 2);
  const y = (i: number) => top + i * TPL.pitch;
  const bottom = y(n - 1);
  const last = lines[lines.length - 1];
  const endsAtAssistant = !!last && /^<\|im_start\|>assistant\s*$/.test(last.text);
  return { lines, rawLines, y, top, bottom, chipRowY: bottom + TPL.chipGap, countY: bottom + TPL.chipGap + TPL.countGap, endsAtAssistant };
}
export type TemplateBlockLayout = ReturnType<typeof templateBlock>;

/**
 * The template lines (and the "continues from here" note after the last one). `lineClass` goes on
 * every line and the note; the last line also gets `lastClass` when it is the assistant header.
 * `withoutHeader` leaves that last line out (for a scene that draws it as its own header and moves it).
 */
export function TemplateLines({ block, lineClass, lastClass, withoutHeader = false }: { block: TemplateBlockLayout; lineClass: string; lastClass: string; withoutHeader?: boolean }) {
  const { lines } = block;
  return (
    <>
      {lines.map((l, i) =>
        withoutHeader && block.endsAtAssistant && i === lines.length - 1 ? null : l.skip ? (
          <text key={i} className={lineClass} x={TPL.x0} y={block.y(i)} dominantBaseline="central" fontFamily={UI} fontSize={theme.size.small} fill={theme.textDim}>{`⋮ ${l.skip} more lines`}</text>
        ) : (
          <text
            key={i}
            className={i === lines.length - 1 && block.endsAtAssistant ? `${lineClass} ${lastClass}` : lineClass}
            x={TPL.x0}
            y={block.y(i)}
            dominantBaseline="central"
            fontFamily={MONO}
            fontSize={TPL.size}
            fill={theme.text}
            style={{ ...NUM_STYLE, whiteSpace: "pre" }}
          >
            {l.runs.map((s, j) => (
              <tspan key={j} fill={s.tag ? TPL_FILL[s.tag] : undefined}>{s.text}</tspan>
            ))}
          </text>
        ),
      )}
      {lines.length > 0 && (
        <Label
          className={`${lineClass} tpl-cont`}
          x={TPL.x0 + (Array.from(lines[lines.length - 1].text).length + 2) * TCW}
          y={block.y(lines.length - 1)}
          text="← the reply continues from here"
          anchor="start"
          size={theme.size.small}
          color={theme.textDim}
        />
      )}
    </>
  );
}

// ------------------------------------------------------------------ layout constants

/** bars of the current step (scene 10 draws its softmax beat with the same geometry) */
export const D = { x: 64, y: 322, w: 660, h: 178, labelSize: 15 } as const;
const BASE = D.y + D.h;

/**
 * Right column: formula, top-5 table, constants, then the note on the current pick (dim, under the table).
 * The table style is shared by the three tables of stages 7, 10 and 11: dim 15-unit column heads, no rule,
 * rows 28 apart at 17 units (words in the UI font or tokens in mono, numbers in mono, right-aligned).
 */
export const R = { x0: 776, x1: 1216, texY: 334, headY: 398, row0: 428, rowH: 28, size: 17, statY: 572, noteY: 596, noteLH: 20, noteLines: 3 } as const;
const TABLE_ROWS = 5;
export const COL = { tok: R.x0 + 6, z: 980, zt: 1088, p: 1206 } as const; // the columns of the softmax table (scene 10 uses them too)

// ------------------------------------------------------------------ helpers

/** Token text as a bar label: visible space marker, ↵ for newlines, at most 12 characters. */
function tokenLabel(t: string): string {
  let s = t.replace(/\r?\n/g, "↵").replace(/^ /, SPACE_MARK);
  if (Array.from(s).length > 12) s = Array.from(s).slice(0, 11).join("") + "…";
  return s;
}

/** A step function on the timeline: `fn(true)` once the playhead passes `pos`, `fn(false)` before it (scrub-safe). */
function swap(tl: Timeline, pos: gsap.Position, fn: (on: boolean) => void) {
  tweenValue(tl, 0, 1, (v) => fn(v > 0), { dur: 0.001, pos, ease: "none" });
}

function q<T extends Element = SVGGraphicsElement>(root: ParentNode, sel: string): T | null {
  return root.querySelector(sel) as T | null;
}
function qa<T extends Element = SVGGraphicsElement>(root: ParentNode, sel: string): T[] {
  return Array.from(root.querySelectorAll(sel)) as T[];
}

const HIDDEN = { opacity: 0 } as const;

/** Nucleus of a step: the last bar inside top_p (cumulative p first reaches it), or K if the top K never do. */
function nucleus(s: GenStepData, topP: number) {
  let c = 0;
  for (let j = 0; j < s.top.length; j++) {
    c += s.top[j].prob;
    if (c >= topP) return { cut: j, mass: c };
  }
  return { cut: s.top.length, mass: c };
}

type Kind = "fast" | "normal" | "linger" | "final";

/** Seconds per phase: bar tween (the first beat: the panel fading in), settle before the pick, flight, hold after the note. */
const INTRO = { bars: 0.6, gap: 0.6, fly: 0.5, hold: 0.7 } as const;
const TIMING: Record<Kind, { bars: number; gap: number; fly: number; hold: number }> = {
  fast: { bars: 0.04, gap: 0.02, fly: 0.07, hold: 0.01 },
  normal: { bars: 0.09, gap: 0.03, fly: 0.1, hold: 0.01 },
  linger: { bars: 0.16, gap: 0.04, fly: 0.26, hold: 0.5 },
  final: { bars: 0.16, gap: 0.04, fly: 0.26, hold: 0.8 },
};
const FIRST_LINGER_EXTRA = 0.8; // the first surprising pick and the skipped stop get read in full
const PAST_TOPK_EXTRA = 0.3; // the first step whose cutoff reaches past the top K

// ------------------------------------------------------------------ entry

export default function S10Decode({ trace, gen, controls }: SceneProps) {
  if (gen.steps.length === 0) return <DecodeWaiting gen={gen} />;
  return <DecodeLocal trace={trace} gen={gen} controls={controls} />;
}

/** Before the first step exists (or if generation failed before it): a static frame, no timeline, never completes. */
function DecodeWaiting({ gen }: { gen: GenState }) {
  const msg = gen.status === "error" ? `the reply model failed: ${gen.error ?? "unknown error"}` : "waiting for the first token…";
  return (
    <Scene aria-label="Decoding">
      <AssistantHeader />
      <Label x={REPLY.x} y={REPLY.y + 24} text={msg} anchor="start" size={theme.size.label} color={gen.status === "error" ? theme.red : theme.textDim} />
    </Scene>
  );
}

// ------------------------------------------------------------------ live beats bookkeeping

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
    // a new timeline (StrictMode remount, rebuild) starts with no beats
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


function DecodeLocal({ gen, controls }: SceneProps) {
  // closed: the stream is finished, so the end of the timeline is the end of the scene (play from there advances)
  const live = useLiveSceneTimeline(controls, gen.status === "done" || gen.status === "error");
  const steps = gen.steps;
  const first = steps[0];
  const K = first.top.length; // candidates shown per step; one more bar holds the rest of the vocabulary
  const n = K + 1;
  const vocab = first.stats.vocab;
  const T = gen.prompt?.temperature ?? first.stats.temperature;
  const topP = gen.prompt?.top_p ?? 1;
  const hasTopP = gen.prompt?.top_p !== undefined && topP < 1;
  const dl = distributionLayout(D.w, D.h, n);
  const vSize = Math.min(theme.size.small, (dl.slot * 0.94) / (MONO_EM * 5));
  const valueY = (v: number) => D.h - dl.barH(v) - 6 - vSize * 0.6; // in the Distribution's local coordinates
  const restLabel = `other ${(vocab - K).toLocaleString("en-US")}`;

  const pieces = useMemo(() => piecesFromSteps(steps), [steps]);
  const tier = useMemo(() => replyTier(pieces), [pieces]);
  const zeroItems = useMemo(() => Array.from({ length: n }, () => ({ label: "", value: 0 })), [n]);

  const last = steps[steps.length - 1];
  const words = steps.filter((s) => !s.chosen.is_eos).length;
  const tokensWord = `${words} token${words === 1 ? "" : "s"}`;
  const stopText = last.chosen.is_eos
    ? words === 0 ? `The first token drawn is ${last.chosen.token}, so the reply is empty` : `${tokensWord} + ${last.chosen.token}`
    : gen.done?.finish_reason === "length" && gen.prompt?.max_new_tokens
      ? `${tokensWord} (the ${gen.prompt.max_new_tokens}-token limit)`
      : tokensWord;
  // what changed since scene 10: one more token in, the same layers, a new set of scores
  const nPrompt = gen.prompt?.prompt_tokens?.length ?? gen.prompt?.n_prompt_tokens ?? 0;
  const nLayers = gen.prompt?.arch?.layers ?? gen.trace?.arch.layers ?? null;
  // s10.decodeCap1 (two lines; the second only when T ≠ 1)
  const c1a = [
    `“${pieceText(genTokenText(first.chosen))}” goes in as ${nPrompt ? `token ${nPrompt + 1}` : "the next token"}, and the ${nLayers ? `${nLayers} ` : ""}layers run again to score all ${vocab.toLocaleString("en-US")} next tokens.`,
    ...(T < 1 ? [`Dividing by temperature T = ${T} (< 1) widens the gaps between scores.`] : T > 1 ? [`Dividing by temperature T = ${T} (> 1) narrows the gaps between scores.`] : []),
  ];
  const endCaption = gen.status === "error"
    ? `The reply model failed: ${gen.error ?? "unknown error"}`
    : words === 0 && last.chosen.is_eos ? `${stopText}.` : `${stopText}, each drawn from ${vocab.toLocaleString("en-US")} scores.`;

  /** per step: the bar the chosen token leaves from (its own, or the rest-of-vocabulary bar) */
  const slotOf = (s: GenStepData) => {
    const j = s.top.findIndex((t) => t.id === s.chosen.id);
    return j >= 0 ? j : K;
  };
  const restOf = (s: GenStepData) => Math.max(0, 1 - s.top.reduce((a, t) => a + t.prob, 0));
  const valuesOf = (s: GenStepData | null) => (s ? [...s.top.map((t) => t.prob), restOf(s)] : Array.from({ length: n }, () => 0));
  const cutOf = (s: GenStepData | null) => (s && hasTopP ? nucleus(s, topP) : { cut: K, mass: s ? 1 - restOf(s) : 0 });
  const cutX = (s: GenStepData | null) => {
    const { cut } = cutOf(s);
    return cut < K ? D.x + (cut + 1) * dl.slot : D.x + D.w;
  };

  /** the nucleus reaches past the top K bars: its exact mass is not in the trace */
  const pastTopK = (s: GenStepData) => hasTopP && nucleus(s, topP).cut === K;
  const firstPastTopK = steps.findIndex((s, i) => i > 0 && !s.chosen.is_eos && pastTopK(s));
  const kindOf = (k: number): Kind => {
    const s = steps[k];
    if (s.chosen.is_eos) return "final";
    if (s.chosen.rank > 1 || skippedStop(s) || k === firstPastTopK) return "linger";
    if (s.chosen.prob > 0.8) return "fast";
    return "normal";
  };
  const firstSurprise = steps.findIndex((s, i) => i > 0 && s.chosen.rank > 1);
  const extraOf = (k: number) =>
    k === firstSurprise || (k > 0 && skippedStop(steps[k])) ? FIRST_LINGER_EXTRA : k === firstPastTopK ? PAST_TOPK_EXTRA : 0;
  /** step 0 is not a beat (scene 10 drew it); step 1 is the opening beat, at the slower intro pace */
  const timingOf = (k: number) => (k === 1 ? INTRO : TIMING[kindOf(k)]);
  const beatDur = (k: number) => {
    if (k === 0) return 0;
    const t = timingOf(k);
    return t.bars + t.gap + t.fly + t.hold + extraOf(k);
  };
  /** captions change only at beat starts, each one staying at least 3.3 s */
  const captionSchedule = (k: number) => {
    let t = 0;
    let cap: "c1a" | "c1b" | "c2" = "c1a";
    let since = 0;
    for (let i = 0; i < k; i++) {
      t += beatDur(i);
      if (t - since >= 3.3 && cap !== "c2") { cap = cap === "c1a" ? "c1b" : "c2"; since = t; }
    }
    return { cap, since, t };
  };
  const captionAt = (k: number) => captionSchedule(k).cap;

  /** p of the pick after rescaling over the nucleus (p / Σ p of the kept set), when the kept set is all on screen */
  const rescaledOf = (s: GenStepData): number | null => {
    if (!hasTopP) return null;
    const { cut, mass } = nucleus(s, topP);
    const j = slotOf(s);
    // from the rounded values on screen (the pick's p and the cut label's Σ p), so the division can be checked by eye
    const shown = Number(fmt(mass, 3));
    return cut < K && j <= cut && shown > 0 ? Number(fmt(s.chosen.prob, 3)) / shown : null;
  };
  const rankNote = (k: number) => {
    const s = steps[k];
    const p = fmt(s.chosen.prob, 3);
    const tok = pieceText(genTokenText(s.chosen));
    if (s.chosen.is_eos) return `draws ${s.chosen.token} (p = ${p}): the stop token, so the reply ends`;
    const rs = kindOf(k) === "linger" ? rescaledOf(s) : null;
    const stop = stopSentence(s, rs);
    if (stop) return stop;
    const pp = rs === null ? `p = ${p}` : `p = ${p}; ${fmt(rs, 3)} after rescaling`;
    if (s.chosen.rank === 1) return `draws “${tok}”, rank 1 (${pp})`;
    if (slotOf(s) === K) return `draws “${tok}”, rank ${s.chosen.rank} (${pp}), from outside the top ${K}`;
    if (k === firstSurprise) return `draws “${tok}”, rank ${s.chosen.rank} (${pp}): not always the top one`;
    return `draws “${tok}”, rank ${s.chosen.rank} (${pp})`;
  };
  const noteW = R.x1 - COL.tok;

  /** Write everything that describes step k (or nothing, k < 0): labels, values, table, cutoff label, colours, note. */
  const render = (root: SVGSVGElement, k: number, picked: boolean) => {
    const s = k >= 0 ? steps[k] : null;
    const vals = valuesOf(s);
    const { cut, mass } = cutOf(s);
    const slot = s ? slotOf(s) : -1;
    const inside = (j: number) => j <= cut;
    qa(root, ".dist-bar").forEach((b, j) => {
      (b as SVGElement).style.fill = picked && j === slot ? theme.yellow : inside(j) ? theme.blue : theme.blueDim;
    });
    qa(root, ".dist-value").forEach((v, j) => {
      v.textContent = s ? fmt(vals[j], 3) : "";
      v.setAttribute("y", String(valueY(vals[j])));
      v.setAttribute("fill-opacity", inside(j) ? "1" : "0.45");
    });
    qa(root, ".d-label").forEach((el, j) => {
      el.textContent = !s ? "" : j < K ? tokenLabel(genTokenText(s.top[j])) : restLabel;
      el.setAttribute("fill-opacity", inside(j) ? "1" : "0.45");
      (el as SVGElement).style.fill = picked && j === slot ? theme.yellow : j < K ? theme.text : theme.textDim;
    });
    for (let r = 0; r < TABLE_ROWS; r++) {
      const t = s?.top[r];
      qa(root, `.d-tt[data-row="${r}"]`).forEach((el) => {
        const c = el.getAttribute("data-col");
        el.textContent = !t ? "" : c === "tok" ? tokenLabel(genTokenText(t)) : c === "z" ? fmt(t.logit, 3) : c === "zt" ? scaledScoreText(t.logit / T) : fmt(t.prob, 3);
        (el as SVGElement).style.fill = picked && r === slot ? theme.yellow : inside(r) ? theme.text : theme.textDim;
      });
    }
    const cl = q(root, ".d-cut-label");
    if (cl) {
      cl.textContent = !s || !hasTopP ? "" : cut < K ? `Σ p = ${fmt(mass, 3)} ≥ ${topP}` : `top ${K}: Σ p = ${fmt(mass, 3)} < ${topP}`;
      const right = cutX(s) > D.x + D.w - 180;
      cl.setAttribute("x", right ? "-8" : "8");
      cl.setAttribute("text-anchor", right ? "end" : "start");
    }
    const cn = q(root, ".d-cut-note");
    if (cn) {
      cn.textContent = s && cut === K && hasTopP ? `the ${topP} cutoff reaches past the top ${K}` : "";
      const right = cutX(s) > D.x + D.w - 180;
      cn.setAttribute("x", right ? "-8" : "8");
      cn.setAttribute("text-anchor", right ? "end" : "start");
    }
    const note = s && picked && (k === 1 || (kindOf(k) !== "fast" && kindOf(k) !== "normal")) ? noteLines(rankNote(k), noteW, R.noteLines) : [];
    qa(root, ".d-rank-line").forEach((el, i) => {
      el.textContent = note[i] ?? "";
    });
  };

  /** Bar heights and the cutoff move together from one step's values to the next. */
  const morph = (root: SVGSVGElement, from: GenStepData | null, to: GenStepData, r: number) => {
    const a = valuesOf(from);
    const b = valuesOf(to);
    qa(root, ".dist-bar").forEach((bar, j) => bar.setAttribute("height", String(dl.barH(a[j] + (b[j] - a[j]) * r))));
    // each value rides on its bar's top, so a label never sits inside a bar that is still moving
    qa(root, ".dist-value").forEach((v, j) => v.setAttribute("y", String(valueY(a[j] + (b[j] - a[j]) * r))));
    const cut = q(root, ".d-cut");
    if (cut) {
      const x0 = from ? cutX(from) : cutX(to);
      cut.setAttribute("transform", `translate(${x0 + (cutX(to) - x0) * r} 0)`);
    }
  };

  // reply bookkeeping: per step, the scroll of the reply needed to show it (only when the type cannot shrink further)
  const scrolls = useRef<number[]>([]);
  const setScroll = (root: SVGSVGElement, v: number) => {
    const inner = q<HTMLElement>(root, ".d-inner");
    const clip = q<HTMLElement>(root, ".d-clip");
    if (inner) inner.style.transform = v > 0 ? `translateY(${-v}px)` : "";
    if (clip) {
      const mask = v > 0 ? "linear-gradient(to bottom, transparent 0, #000 30px)" : "";
      clip.style.maskImage = mask;
      clip.style.setProperty("-webkit-mask-image", mask);
    }
  };
  const span = (root: SVGSVGElement, k: number) => q<HTMLElement>(root, `.d-tok[data-step="${k}"]`);

  const beat = (tl: Timeline, root: SVGSVGElement, k: number) => {
    // step 0 is already in the reply (scene 10 drew it): no beat
    if (k === 0) return;
    const s = steps[k];
    const opening = k === 1;
    // the panel was empty before the opening beat: no step-0 candidates were ever shown here
    const prev = opening ? null : steps[k - 1];
    const tm = timingOf(k);

    if (opening) {
      // the panel's first state (step 1's candidates, written below at "go") fades in as a whole, with the first caption
      tl.addLabel("go", 0);
      fadeIn(tl, qa(root, ".d-panel"), tm.bars, "go");
      fadeIn(tl, q(root, ".d-cap-c1a"), 0.5, "go");
    } else {
      tl.addLabel("go", 0);
      const from = captionAt(k);
      const was = captionAt(k - 1);
      if (from !== was) {
        fadeOut(tl, q(root, `.d-cap-${was}`), 0.25, "go");
        fadeIn(tl, q(root, `.d-cap-${from}`), 0.35, "go+=0.2");
      }
    }

    // 1. step k's candidates: every label, value and table cell switches at once; the previous pick is released
    // (on the opening, scene 10's drawn token stays yellow until the panel is in)
    swap(tl, "go", (on) => render(root, on ? k : opening ? -1 : k - 1, !on && !opening));
    swap(tl, opening ? `go+=${tm.bars}` : "go", (on) => {
      const pe = span(root, k - 1);
      if (pe) pe.style.color = on ? (steps[k - 1].chosen.is_eos ? theme.textDim : theme.text) : theme.yellow;
    });
    // 2. bars (and the cutoff) move to step k's probabilities; on the opening they stand at them as the panel fades in
    if (opening) swap(tl, "go", (on) => morph(root, null, s, on ? 1 : 0));
    else tweenValue(tl, 0, 1, (r) => morph(root, prev, s, r), { dur: tm.bars, pos: "go", ease: theme.ease.inOut });

    // 3. settled: the pick turns yellow, the token flies into the reply, the note says what was drawn
    const pickT = tm.bars + tm.gap;
    const pick = `go+=${pickT}`;
    swap(tl, pick, (on) => {
      render(root, k, on);
      if (!on) return;
      // where the piece will sit (the reply scrolls only if the type cannot shrink further)
      const el = span(root, k);
      const inner = q<HTMLElement>(root, ".d-inner");
      if (el && inner) {
        const bottom = el.offsetTop + el.offsetHeight;
        const v = Math.max(scrolls.current[k - 1] ?? 0, bottom - REPLY.h);
        scrolls.current[k] = v;
        setScroll(root, v);
        const c = htmlCentre(root, el);
        const probe = q(root, ".d-probe");
        if (c && probe) {
          probe.setAttribute("x", String(c[0] - 0.5));
          probe.setAttribute("y", String(c[1] - 0.5));
        }
      }
    });
    const src = q(root, `.d-fly[data-step="${k}"]`);
    const probe = q(root, ".d-probe");
    if (src && probe && (s.chosen.is_eos || pieces[k]?.text.trim())) flyClone(tl, src, probe, root, tm.fly, `go+=${pickT + 0.01}`, { arc: 30 });
    swap(tl, `go+=${pickT + 0.01 + tm.fly}`, (on) => {
      const el = span(root, k);
      if (el) {
        el.style.opacity = on ? "1" : "0";
        el.style.color = theme.yellow;
      }
      if (!on) setScroll(root, scrolls.current[k - 1] ?? 0);
    });
    holdBeat(tl, tm.hold + extraOf(k));
  };

  const closing = (tl: Timeline, root: SVGSVGElement, complete: () => void) => {
    const k = steps.length - 1;
    swap(tl, 0, (on) => {
      const el = span(root, k);
      if (el) el.style.color = on ? (steps[k].chosen.is_eos ? theme.textDim : theme.text) : theme.yellow;
    });
    // the caption up at the end of the steps keeps its 3 s even on a short reply (none is up if step 0 was the only one)
    const sch = captionSchedule(steps.length);
    const wait = steps.length > 1 ? Math.max(0, 3.3 - (sch.t - sch.since)) : 0;
    tl.addLabel("end", wait);
    // the analysis panel goes; the reply stays where it is (scene 12 starts from it)
    fadeOut(tl, qa(root, ".d-panel"), 0.5, "end+=0.1");
    fadeOut(tl, qa(root, ".d-cap-c1a, .d-cap-c1b, .d-cap-c2"), 0.3, "end");
    fadeIn(tl, q(root, ".d-cap-c3"), 0.5, "end+=0.35");
    holdBeat(tl, 3.0);
    if (gen.status !== "error") {
      fadeOut(tl, q(root, ".d-cap-c3"), 0.35);
      tl.call(complete);
    }
  };

  useLiveBeats(live, steps.length, gen.status === "done" || gen.status === "error", beat, closing, controls);

  return (
    <Scene ref={live.ref} aria-label="Decoding">
      {/* scene 10's last frame: the header, and the first token (step 0) already drawn into the reply, yellow */}
      <AssistantHeader className="d-head" />
      <ReplyBlock pieces={pieces} size={tier.size} hidden placed={1} lastPlacedYellow />

      {/* candidates of the current step; the panel starts hidden and fades in with step 1 */}
      <g className="d-panel" style={HIDDEN}>
        <Distribution x={D.x} y={D.y} w={D.w} h={D.h} items={zeroItems} digits={3} />
        {Array.from({ length: n }, (_, j) => (
          <text
            key={j}
            className="d-label"
            data-index={j}
            transform={`translate(${D.x + dl.cx(j) + D.labelSize * 0.3} ${BASE + 10}) rotate(-40)`}
            textAnchor="end"
            dominantBaseline="central"
            fontFamily={MONO}
            fontSize={D.labelSize}
            fill={j < K ? theme.text : theme.textDim}
            style={{ ...NUM_STYLE, whiteSpace: "pre" }}
          />
        ))}
        {hasTopP && (
          <g className="d-cut" transform={`translate(${D.x + D.w} 0)`}>
            <line x1={0} x2={0} y1={D.y - 24} y2={BASE} stroke={theme.textDim} strokeWidth={1.5} strokeDasharray="5 4" />
            <text className="d-cut-label" x={8} y={D.y - 30} dominantBaseline="central" fontFamily={MONO} fontSize={15} fill={theme.textDim} style={NUM_STYLE} />
            <text className="d-cut-note" x={8} y={D.y - 11} dominantBaseline="central" fontFamily={UI} fontSize={15} fill={theme.textDim} />
          </g>
        )}
      </g>
      <g className="d-rank d-panel" style={HIDDEN}>
        {Array.from({ length: R.noteLines }, (_, i) => (
          <text key={i} className="d-rank-line" x={COL.tok} y={R.noteY + i * R.noteLH} fontFamily={UI} fontSize={theme.size.small} fill={theme.textDim} dominantBaseline="central" style={NUM_STYLE} />
        ))}
      </g>

      {/* the rule, the top of the table, the constants */}
      <g className="d-panel" style={HIDDEN}>
        <Tex x={(R.x0 + R.x1) / 2} y={R.texY} tex={String.raw`p_v = \dfrac{e^{z_v/T}}{\sum_{u=1}^{${vocab.toLocaleString("en-US").replace(/,/g, "{,}")}} e^{z_u/T}}`} size={21} />
        <g>
          <text x={COL.tok} y={R.headY} fontFamily={UI} fontSize={theme.size.small} fill={theme.textDim} dominantBaseline="central">token</text>
          <text x={COL.z} y={R.headY} fontFamily={UI} fontSize={theme.size.small} fill={theme.textDim} dominantBaseline="central" textAnchor="end">logit z</text>
          <text x={COL.zt} y={R.headY} fontFamily={UI} fontSize={theme.size.small} fill={theme.textDim} dominantBaseline="central" textAnchor="end">z / T</text>
          <text x={COL.p} y={R.headY} fontFamily={UI} fontSize={theme.size.small} fill={theme.textDim} dominantBaseline="central" textAnchor="end">p</text>
        </g>
        {Array.from({ length: TABLE_ROWS }, (_, r) =>
          (["tok", "z", "zt", "p"] as const).map((c) => (
            <text
              key={`${r}-${c}`}
              className="d-tt"
              data-row={r}
              data-col={c}
              x={COL[c]}
              y={R.row0 + r * R.rowH}
              textAnchor={c === "tok" ? "start" : "end"}
              dominantBaseline="central"
              fontFamily={MONO}
              fontSize={R.size}
              fill={theme.text}
              style={{ ...NUM_STYLE, whiteSpace: "pre" }}
            />
          )),
        )}
        <text x={COL.tok} y={R.statY} fontFamily={MONO} fontSize={theme.size.small} fill={theme.textDim} dominantBaseline="central" style={NUM_STYLE}>
          {`T = ${T}${hasTopP ? ` · top_p = ${topP}` : ""}`}
        </text>
      </g>

      {/* the flying copies start above the chosen bar, in the reply's font and size */}
      {steps.map((s, i) => {
        const j = slotOf(s);
        const v = valuesOf(s)[j];
        const eos = s.chosen.is_eos;
        return (
          <text
            key={i}
            className="d-fly"
            data-step={i}
            x={D.x + dl.cx(j)}
            y={D.y + valueY(v) - vSize * 0.6 - 18}
            textAnchor="middle"
            dominantBaseline="central"
            fontFamily={eos ? MONO : UI}
            fontSize={eos ? Math.max(15, Math.round(tier.size * 0.62)) : tier.size}
            fill={theme.yellow}
            style={{ whiteSpace: "pre", visibility: "hidden" }}
          >
            {eos ? s.chosen.token : (pieces[i]?.text ?? s.chosen.token).trim() || s.chosen.token}
          </text>
        );
      })}
      <rect className="d-probe" x={0} y={0} width={1} height={1} fill="none" />

      {/* captions start hidden (style), so one appended later never shows before its beat */}
      <g className="d-cap-c1a" style={HIDDEN}>
        {c1a.length === 1 ? <Caption y={L.captionY} text={c1a[0]} /> : c1a.map((t, i) => <Caption key={i} y={i === 0 ? CAP2.a : CAP2.b} text={t} />)}
      </g>
      <g className="d-cap-c1b" style={HIDDEN}>
        <Caption y={L.captionY} text={hasTopP ? `Keep the most likely tokens up to a total of ${topP}, rescale, and draw one.` : "Then one token is drawn at random, in proportion to its probability."} />
      </g>
      <g className="d-cap-c2" style={HIDDEN}><Caption y={L.captionY} text="The drawn token joins the reply, and the model runs again for the next one." /></g>
      <g className="d-cap-c3" style={HIDDEN}><Caption y={L.captionY} text={endCaption} /></g>
    </Scene>
  );
}
