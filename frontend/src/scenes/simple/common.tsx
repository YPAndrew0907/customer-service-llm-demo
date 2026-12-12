// Shared by the six Simple-mode stages: one set of sizes, one number row, one caption helper, one fold
// label, the timeline shorthands. Every stage imports these from here, so the same kind of thing looks
// the same in every frame.
import gsap from "gsap";
import type { Trace } from "../../types/trace";
import { fadeIn, fadeOut, flyClone, tweenValue } from "../../viz/anim";
import { Bracket, Caption, cls, DecimalNumber, Label, MONO_EM, uiWidthEstimate } from "../../viz/primitives";
import { theme } from "../../viz/theme";
import { L } from "../layout";

/** Components shown per vector in Simple mode. */
export const DIMS = 4;

/**
 * The text sizes of Simple mode. Three per frame: `big` (the opening sentence and its pieces in
 * stage 1, the finished reply in stage 6), `text` (pieces, words, numbers and captions: theme.size.caption
 * is 24 too) and `note` (dim notes, "… n more", axis labels). `tex` is the KaTeX size whose glyphs
 * match `text` (KaTeX draws at 1.21 em), `texNote` the one matching `note`.
 */
export const SZ = { big: 36, text: 24, note: 18, tex: 20, texNote: 15 } as const;
/** Advance of one mono character at the number size. */
export const CW = MONO_EM * SZ.text;
/** Column width of a number row: a 4-decimal value ("−0.0267") plus a 16-unit gap. */
export const CELL_W = 118;
/** Bracket height of a number row. */
export const ROW_H = 38;
const ROW_PAD = 12;
/** Vertical columns (stages 4 and 5): row pitch, decimals, top edge. */
export const COL = { cellH: 42, digits: 3, y: 262 } as const;
/** Left edge of the left column and right edge of the right column in stages 4 and 5. */
export const SIDE = 150;

/** "50,265" */
export const thousands = (n: number) => Math.round(n).toLocaleString("en-US");

/** "… 764 more", the components a row does not show. */
export function moreText(trace: Trace): string {
  return `… ${trace.model.hidden - DIMS} more`;
}

/** The fold: the folded middle of a long input, the same words and size in every stage. */
export const foldText = (n: number) => `… ${n} more`;
export const FOLD_SIZE = SZ.note;

/**
 * Geometry of a number row in its local coordinates (origin = left bracket stroke, y = centre line).
 * Every row shares these columns, so decimal points line up from row to row and a value printed with
 * 3 or 4 decimals keeps its decimal point in the same place.
 */
export function numRowLayout(more: string) {
  const moreW = Math.ceil(uiWidthEstimate(more, SZ.note)) + 4;
  /** left edge of the decimal-point character in column j */
  const pointX = (j: number) => ROW_PAD + j * CELL_W + (CELL_W - 7 * CW) / 2 + 2 * CW;
  /** right edge of a value printed with `digits` decimals in column j */
  const endX = (j: number, digits: number) => pointX(j) + (1 + digits) * CW;
  const moreX = ROW_PAD + DIMS * CELL_W + 2;
  const w = moreX + moreW + ROW_PAD;
  return { pointX, endX, moreX, moreW, w, cellCx: (j: number) => ROW_PAD + (j + 0.5) * CELL_W };
}

export interface NumRowProps {
  x: number;
  y: number;
  values: readonly number[];
  digits: number;
  color: string;
  more: string;
  /** brackets and the "… n more" note; false draws the numbers only (a precision swap laid over a framed row) */
  frame?: boolean;
  className?: string;
  cellClass?: string;
  "data-index"?: number;
}

/**
 * A row vector: the first 4 numbers between brackets, then a dim "… 764 more". Root `<g>` at
 * translate(x y), so moveTo(tl, root, {x, y}) places it absolutely. Parts: `.nr-cell[data-col]`
 * (DecimalNumber), `.nr-bracket`, `.nr-more`.
 */
export function NumRow({ x, y, values, digits, color, more, frame = true, className, cellClass, ...rest }: NumRowProps) {
  const lay = numRowLayout(more);
  return (
    <g className={className} transform={`translate(${x} ${y})`} data-index={rest["data-index"]}>
      {frame && <Bracket className="nr-bracket" x={0} y={-ROW_H / 2} h={ROW_H} side="left" color={color} tick={8} />}
      {values.slice(0, DIMS).map((v, j) => (
        <DecimalNumber key={j} className={cls("nr-cell", cellClass)} data-col={j} x={lay.endX(j, digits)} y={0} value={v} digits={digits} size={SZ.text} anchor="end" color={color} />
      ))}
      {frame && <Label className="nr-more" x={lay.moreX} y={0} text={more} size={SZ.note} color={theme.textDim} anchor="start" />}
      {frame && <Bracket className="nr-bracket" x={lay.w} y={-ROW_H / 2} h={ROW_H} side="right" color={color} tick={8} />}
    </g>
  );
}

// ------------------------------------------------------------------ captions

const CAP_PITCH = 32;
const CAP_MAX_W = L.W - 2 * L.marginX;

/** Fits one caption line (the estimate runs about 4 % wide for this font). */
export const captionFits = (text: string) => uiWidthEstimate(text, theme.size.caption) * 0.96 <= CAP_MAX_W;

/** One caption split near its middle, preferring a sentence or clause end, when it does not fit one line (never shrunk). */
export function captionLines(text: string): string[] {
  if (captionFits(text)) return [text];
  let at = -1;
  let score = Infinity;
  for (let i = 1; i < text.length - 1; i++) {
    if (text[i] !== " ") continue;
    const before = text.slice(Math.max(0, i - 2), i);
    const weight = /[.!?;:]["”)]?$/.test(before) ? 0 : /[,)]$/.test(before) ? 0.12 : 0.3;
    const s = Math.abs(i - text.length / 2) / text.length + weight;
    if (s < score) {
      score = s;
      at = i;
    }
  }
  return at < 0 ? [text] : [text.slice(0, at), text.slice(at + 1)];
}

/**
 * A caption (one or two lines) in a group the timeline fades in and out; hidden until its beat. A string
 * is split by captionLines when it does not fit; an array is taken as the caption's own lines (the
 * writer's two-line captions), never re-split.
 */
export function Captions({ className, text }: { className: string; text: string | readonly string[] }) {
  const lines = typeof text === "string" ? captionLines(text) : [...text];
  const y0 = L.captionY - ((lines.length - 1) * CAP_PITCH) / 2;
  return (
    <g className={className} style={{ opacity: 0 }}>
      {lines.map((t, i) => (
        <Caption key={i} y={y0 + i * CAP_PITCH} text={t} />
      ))}
    </g>
  );
}

/** Swap one caption for the next: the old one fades, then the new one (never overlapping). */
export function capSwap(tl: gsap.core.Timeline, from: Element | null, to: Element | null, at: number) {
  if (from) fadeOut(tl, from, 0.3, at);
  if (to) fadeIn(tl, to, 0.4, from ? at + 0.3 : at);
}

// ------------------------------------------------------------------ timeline shorthands

export function q<T extends Element = SVGGraphicsElement>(root: ParentNode, sel: string): T {
  const el = root.querySelector(sel);
  if (!el) throw new Error(`simple scene: no element matches ${sel}`);
  return el as T;
}
export function qa<T extends Element = SVGGraphicsElement>(root: ParentNode, sel: string): T[] {
  return Array.from(root.querySelectorAll(sel)) as T[];
}

/** Show or hide in one instant (a number swapping precision, a value landing). */
export const show = (tl: gsap.core.Timeline, els: Element | Element[] | null, at: gsap.Position) => fadeIn(tl, els, 0.01, at);
export const hide = (tl: gsap.core.Timeline, els: Element | Element[] | null, at: gsap.Position) => fadeOut(tl, els, 0.01, at);

/** A hold that keeps the timeline at least until `at`. */
export const holdUntil = (tl: gsap.core.Timeline, at: gsap.Position) => tl.to({}, { duration: 0.01 }, at);

/**
 * flyClone whose copy appears only once it has cleared its source, so a departing copy never doubles
 * the number it leaves (copied from S07Similarity's flyCopy).
 */
export function flyCopy(tl: gsap.core.Timeline, from: SVGGraphicsElement, to: SVGGraphicsElement | readonly [number, number], root: SVGSVGElement, dur: number, at: number, arc = 0) {
  flyClone(tl, from, to, root, dur, at, { arc });
  const wrap = root.lastElementChild;
  if (wrap?.classList.contains("fly-clone")) fadeIn(tl, wrap, 0.12 * dur, at + 0.3 * dur);
}

/** A step function on the timeline: `fn(true)` once the playhead passes `pos`, `fn(false)` before it (scrub-safe). Copied from S10Decode. */
export function swap(tl: gsap.core.Timeline, pos: gsap.Position, fn: (on: boolean) => void) {
  tweenValue(tl, 0, 1, (v) => fn(v > 0), { dur: 0.001, pos, ease: "none" });
}

// ------------------------------------------------------------------ wrapped text

/**
 * Greedy word wrap with the conservative UI-font estimate (lines come out a little short, never long).
 * Text without spaces (CJK) wraps between characters.
 */
export function wrapLines(text: string, size: number, maxW: number): string[] {
  const words = /\s/.test(text.trim()) ? text.trim().split(/\s+/) : Array.from(text.trim());
  const sep = /\s/.test(text.trim()) ? " " : "";
  const lines: string[] = [];
  let cur = "";
  for (const w of words) {
    const next = cur ? cur + sep + w : w;
    if (cur && uiWidthEstimate(next, size) > maxW) {
      lines.push(cur);
      cur = w;
    } else cur = next;
  }
  if (cur) lines.push(cur);
  return lines;
}

/** The largest of `sizes` at which `text` wraps into `maxW` with its last line ending above `maxH` (line pitch lh × size); else the smallest. */
export function fitWrapped(text: string, maxW: number, maxH: number, sizes: readonly number[] = [SZ.text, 22, 20, SZ.note], lh = 1.3) {
  for (const size of sizes) {
    const lines = wrapLines(text, size, maxW);
    if ((lines.length - 1) * lh * size + size <= maxH) return { size, lines, pitch: lh * size };
  }
  const size = sizes[sizes.length - 1];
  return { size, lines: wrapLines(text, size, maxW), pitch: lh * size };
}

/** Wrapped lines (from wrapLines / fitWrapped) as one `<g>` of Labels, the first centred on y, anchor start at x. */
export function TextBlock({ className, x, y, lines, size, pitch, color }: { className?: string; x: number; y: number; lines: readonly string[]; size: number; pitch: number; color: string }) {
  return (
    <g className={className}>
      {lines.map((t, i) => <Label key={i} x={x} y={y + i * pitch} text={t} size={size} color={color} anchor="start" />)}
    </g>
  );
}
