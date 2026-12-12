// Scene 5 · Attention. Starts on scene 4's last frame (a column of LayerNorm output under every chip),
// collapses each column into its chip and slides the chips down onto one baseline, where one token's
// attention row is drawn as arcs, stacked into a sum of 1, mixed into its column, and then run through
// every layer. It ends on the payoff (what the focus token reads most at layer 12) and then switches the
// query to <s>, the vector the emotion head reads. Scene 6 starts from that last frame, so the line
// geometry and the end-state parts are exported.
import { useMemo } from "react";
import type { Trace } from "../types/trace";
import { drawPath, fadeIn, fadeOut, holdBeat, pulse, setNumber, tweenValue } from "../viz/anim";
import {
  attentionArcPath, Caption, DecimalNumber, Label, MONO_EM, monoWidth, Scene, Tex, TokenChip,
  tokenChipLayout, uiWidthEstimate, VectorColumn, vectorColumnLayout,
} from "../viz/primitives";
import { fmt, role, theme, tokenColor } from "../viz/theme";
import { useSceneTimeline, type TimelineBuilder } from "../viz/timeline";
import { L, visibleTokenIndices } from "./layout";
import { NORM_PREFIX, RowEllipsis, tokenRow, TokenUnit, type TokenRow } from "./S03Lookup";
import { pieceName, pieceView } from "./pieces";
import { pickFocusToken, pickHead, tokenDisplay } from "./shared";
import type { SceneProps } from "./types";

// ------------------------------------------------------------------ layout (viewBox units)

const LINE_X0 = 56;      // left edge of the first label on the line
const LINE_X1 = 1044;    // right edge of the last label; the right panel (x > 1090) holds the query's column
const LINE_Y = 420;      // centre line of the labels on the line
const LABEL_SIZES = [18, 17, 16, 15] as const; // label size on the line: the largest that fits, never below 15
const LABEL_GAP = 10;    // clear space between neighbouring labels (the ␣ cell adds its own)
const NUM_SIZE = 15;     // the weights under the keys, and the 1 − cos values under the meter
const NUM_GAP = 8;       // clear space between neighbouring numbers in one row
const ARC_MAX_H = 230;   // arcs never rise above LINE_Y - ARC_MAX_H (the layer counter lives at the top left)
const ARC_MAX_PX = 12;   // stroke width of the largest weight any arc of the scene shows
const MIN_ARC_OP = 0.08;
const BAR_OPACITY = 0.75; // weight and meter bars: data, in blue, a step quieter than the arcs
const BAND_H = 64;       // bars under the tokens: weights (step 2), then 1 - cos (step 4)
const COL_CX = 1152;     // centre of the query column (and of the weight stack in step 2)
const COL_TOP = 215;
const COL_CELL = 30;
const COL_SIZE = 18;
const PANEL_R = 1216;    // right margin for the formulas
const STACK_TOP_MIN = 250; // the stacked weights of step 2 never rise above this
const LAYER_DT = 0.25;   // seconds per layer in the sweep
const CAP_MAX_W = L.W - 2 * L.marginX;
const LN_TEX = `\\hat e = \\gamma \\odot \\frac{e - \\mu}{\\sigma} + \\beta`; // scene 4's last formula

const r3 = (v: number) => Math.round(v * 1000) / 1000;

// ------------------------------------------------------------------ data

/** One position on the attention line: a token, or a run of hidden tokens merged into "…". */
export type Slot = { kind: "tok"; i: number } | { kind: "gap"; from: number; to: number };

/**
 * Tokens drawn on the line: visibleTokenIndices(T, m) plus the focus token and the one before it; every
 * run of hidden tokens becomes one "…" slot that carries the summed attention of the tokens it hides
 * (a sum of real weights, so a row still adds up to 1).
 */
function buildSlots(T: number, q: number, m: number): Slot[] {
  const keep = new Set(visibleTokenIndices(T, m).shown);
  keep.add(q);
  if (q - 1 >= 0) keep.add(q - 1);
  const toSlots = () => {
    const idx = [...keep].sort((a, b) => a - b);
    const out: Slot[] = [];
    idx.forEach((i, n) => {
      if (n > 0 && i > idx[n - 1] + 1) out.push({ kind: "gap", from: idx[n - 1] + 1, to: i - 1 });
      out.push({ kind: "tok", i });
    });
    return out;
  };
  let slots = toSlots();
  const fixed = (i: number) => i === 0 || i === q || i === q - 1 || i === T - 1;
  while (slots.length > m) {
    // widen an existing fold rather than open a new one; among those, drop the token farthest from q
    const cands = [...keep].filter((i) => !fixed(i));
    if (!cands.length) break;
    const nextToFold = (i: number) => !keep.has(i - 1) || !keep.has(i + 1);
    cands.sort((a, b) => Number(nextToFold(b)) - Number(nextToFold(a)) || Math.abs(b - q) - Math.abs(a - q));
    keep.delete(cands[0]);
    slots = toSlots();
  }
  return slots;
}

interface Placement {
  size: number;
  /** label centres (each weight sits directly under its label) */
  xs: number[];
  /** TokenChip x (left edge) of every slot */
  lefts: number[];
  widths: number[];
}

const NUM_W = monoWidth("0.000", NUM_SIZE);

/**
 * Lay the slots out on one baseline at label size `size`: neighbouring labels 10 units apart by their own
 * widths, and never so close that the weights printed under them (one row) would touch. Null if it does not fit.
 */
function place(trace: Trace, slots: readonly Slot[], size: number): Placement | null {
  const widths = slots.map((s) => {
    if (s.kind === "gap") return MONO_EM * size;
    return tokenChipLayout({ ...pieceView(trace, s.i), size }).w;
  });
  const n = slots.length;
  const ext = widths.map((w) => Math.max(w / 2, NUM_W / 2));
  const avail = LINE_X1 - LINE_X0;
  const c = [0];
  for (let s = 1; s < n; s++) c[s] = c[s - 1] + Math.max((widths[s - 1] + widths[s]) / 2 + LABEL_GAP, NUM_W + NUM_GAP);
  const span = ext[0] + c[n - 1] + ext[n - 1];
  if (span > avail) return null;
  const extra = avail - span;
  const xs = c.map((v, s) => LINE_X0 + ext[0] + v + (n > 1 ? (extra * s) / (n - 1) : extra / 2));
  return { size, xs, lefts: xs.map((x, s) => x - widths[s] / 2), widths };
}

/** A query row of one layer/head, folded onto the slots. */
function slotRow(row: readonly number[], slots: readonly Slot[]): number[] {
  return slots.map((s) => {
    if (s.kind === "tok") return row[s.i] ?? 0;
    let sum = 0;
    for (let k = s.from; k <= s.to; k++) sum += row[k] ?? 0;
    return sum;
  });
}

/** The three keys with the largest weights in a raw query row, the query itself excluded. */
function top3(row: readonly number[], self: number): number[] {
  return row
    .map((w, k) => ({ w, k }))
    .filter((e) => e.k !== self)
    .sort((a, b) => b.w - a.w)
    .slice(0, 3)
    .map((e) => e.k);
}

interface LayerView {
  head: number;              // pickHead for this layer (0-based)
  rowMaxRaw: number;         // largest weight of that head's row (unfolded)
  w: number[] | null;        // per-slot weights of the focus query, null if the trace has no attention
  cos: number[];             // per-slot cos_to_input (NaN for gap slots)
  out: number[];             // focus token's first components after this layer
}

const niceCeil = (v: number) => [0.05, 0.1, 0.2, 0.25, 0.5, 1].find((s) => s >= v - 1e-9) ?? 1;

/** Geometry and data of the attention line, shared with scene 6 (which starts from this scene's last frame). */
export function attentionLine(trace: Trace) {
  const T = trace.tokens.length;
  const q = pickFocusToken(trace);
  // largest labels that fit on one baseline with one row of weights; fold more tokens only if 15 does not fit
  const m0 = Math.min(T, L.maxArcTokens);
  let slots = buildSlots(T, q, m0);
  let P: Placement | null = null;
  for (const size of LABEL_SIZES) {
    P = place(trace, slots, size);
    if (P) break;
  }
  for (let m = m0 - 1; !P && m >= 5; m--) {
    slots = buildSlots(T, q, m);
    P = place(trace, slots, LABEL_SIZES[LABEL_SIZES.length - 1]);
  }
  if (!P) {
    slots = buildSlots(T, q, 5);
    const xs = slots.map((_, s) => LINE_X0 + ((LINE_X1 - LINE_X0) * (s + 0.5)) / slots.length);
    P = { size: 15, xs, lefts: xs, widths: slots.map(() => 0) };
  }
  const qSlot = slots.findIndex((s) => s.kind === "tok" && s.i === q);
  const layers: LayerView[] = trace.layers.map((layer, l) => {
    const head = pickHead(trace, l, q);
    const att = layer.attention;
    const raw = att ? att[head][q] : null;
    return {
      head,
      rowMaxRaw: raw ? Math.max(...raw) : 1,
      w: raw ? slotRow(raw, slots) : null,
      cos: slots.map((s) => (s.kind === "tok" ? layer.cos_to_input[s.i] : NaN)),
      out: layer.out[q].first,
    };
  });
  const lastL = trace.layers.length - 1;
  // the payoff: what the focus token reads most at the last layer
  const focusRaw = trace.layers[lastL].attention?.[layers[lastL].head]?.[q] ?? null;
  const focusTop = focusRaw ? top3(focusRaw, q) : [];
  // the closing beat: the query switches to <s> (token 0), the vector the emotion head reads
  const sHead = pickHead(trace, lastL, 0);
  const sRaw = trace.layers[lastL].attention?.[sHead]?.[0] ?? null;
  const closing = {
    qSlot: Math.max(0, slots.findIndex((s) => s.kind === "tok" && s.i === 0)),
    head: sHead,
    w: sRaw ? slotRow(sRaw, slots) : null,
    top: sRaw ? top3(sRaw, 0) : [],
    out: trace.layers[lastL].out[0].first,
  };

  // the walk-through starts at the first layer whose chosen head is not one-hot
  const l0 = Math.max(0, layers.findIndex((v) => v.w !== null && v.rowMaxRaw < 0.9));
  const walk = layers.slice(l0);
  const maxW = Math.max(1e-6, ...walk.flatMap((v) => v.w ?? []), ...(closing.w ?? []));
  const arcScale = ARC_MAX_PX / maxW; // one scale for the whole scene: width stays proportional to the weight
  const colors = slots.map((s) => (s.kind === "tok" ? tokenColor(s.i, trace.tokens[s.i].is_special) : theme.textDim));

  const size = P.size;
  const anchorY = LINE_Y - size * 0.75;
  const underY = LINE_Y + size * 0.62 + 1;
  const weightY = underY + 20;
  const bandTop = weightY + 22;
  const baseline = bandTop + BAND_H;
  const valueY = baseline + 16;   // 1 − cos printed under each meter bar
  const legendY = baseline + 40;
  const gaps = P.xs.slice(1).map((x, s) => x - P!.xs[s]);
  const minGap = gaps.length ? Math.min(...gaps) : 60;
  const barW = Math.max(6, Math.min(24, minGap * 0.6));
  const bx0 = P.xs[0] - Math.max(barW, 14);
  const bx1 = P.xs[P.xs.length - 1] + Math.max(barW, 14);

  // weight bars: one nice scale for step 2 (the walk-through layer); the stack uses the same scale when it fits
  const w0 = layers[l0].w ?? slots.map(() => 0);
  const wTop = niceCeil(Math.max(...w0));
  const stackH = Math.min(BAND_H / wTop, baseline - STACK_TOP_MIN); // units per 1.0 of weight in the stack
  // 1 - cos meter: a cos below 0 makes the bar pass the "cos = 0" line, so the scale has headroom
  const moved = walk.flatMap((v) => v.cos.filter((c) => Number.isFinite(c)).map((c) => 1 - c));
  const mMax = Math.max(1, ...moved) * 1.06;
  const meterH = (c: number) => (Number.isFinite(c) ? Math.max(0, ((1 - c) / mMax) * BAND_H) : 0);
  const unrelatedY = baseline - BAND_H / mMax;
  // the right panel: column, then its status lines and the cos readout under it
  const statusY = COL_TOP + (closing.out.length + 1) * COL_CELL + 28;

  return {
    T, q, slots, qSlot, P, size, layers, l0, lastL, arcScale, colors, focusTop, closing,
    anchorY, weightY, valueY, legendY, bandTop, baseline, barW, bx0, bx1, wTop, stackH, mMax, meterH, unrelatedY, statusY,
    row: tokenRow(trace),
  };
}
export type AttentionLine = ReturnType<typeof attentionLine>;

export const arcWidth = (A: AttentionLine, w: number) => Math.round(Math.max(0.75, w * A.arcScale) * 100) / 100;
export const arcOpacity = (w: number, rowMax: number) =>
  Math.round((MIN_ARC_OP + (1 - MIN_ARC_OP) * Math.min(1, w / Math.max(1e-9, rowMax))) * 100) / 100;

/** The right panel's column geometry (scene 6 grows the <s> column out of it). */
export const PANEL = { cx: COL_CX, top: COL_TOP, cell: COL_CELL, size: COL_SIZE } as const;

const layerText = (l: number) => `${l + 1}`;
const headText = (trace: Trace, head: number) => `head ${head + 1} of ${trace.model.heads}`;

/** Split a caption that would not fit one line at size 24 into two, at the punctuation nearest the middle. */
export function captionLines(text: string): string[] {
  if (uiWidthEstimate(text, theme.size.caption) <= CAP_MAX_W) return [text];
  const mid = text.length / 2;
  let best = -1;
  for (const sep of ["; ", ". ", ": ", ", ", " "]) {
    let i = text.indexOf(sep);
    while (i >= 0) {
      if (best < 0 || Math.abs(i - mid) < Math.abs(best - mid)) best = i;
      i = text.indexOf(sep, i + 1);
    }
    if (best >= 0 && Math.abs(best - mid) < text.length * 0.25) break;
  }
  if (best < 0) return [text];
  const cut = best + 1;
  return [text.slice(0, cut).trim(), text.slice(cut).trim()];
}

/** One caption: each part on its own line(s), a part too wide for one line split in two; same size, never shrunk. */
export function CaptionBlock({ text, className, ...rest }: { text: string | readonly string[]; className: string; [k: `data-${string}`]: string | number }) {
  const lines = (typeof text === "string" ? [text] : text).flatMap(captionLines);
  const dy = theme.size.caption * 1.25;
  return (
    <g className={className} {...rest}>
      {lines.map((t, j) => (
        <Caption key={j} text={t} y={L.captionY - (lines.length - 1) * (dy - 18) + j * dy} />
      ))}
    </g>
  );
}

/** A token as the captions quote it (straight quotes; a byte piece is named by its character: "我" (byte 2 of 2)). */
const tokName = (trace: Trace, i: number) => pieceName(trace, i, '""');
const quoted = (trace: Trace, ks: readonly number[]) => ks.map((k) => tokName(trace, k)).join(", ");

/** The payoff after the sweep: what the focus token reads most at the last layer, then how far every vector moved. */
export function payoffCaption(trace: Trace, A: AttentionLine): string[] {
  const nL = trace.layers.length;
  const last = trace.layers[nL - 1];
  // the smallest meter bar (each bar is 1 − cos, printed to 3 decimals under it)
  const minBar = Math.min(...last.cos_to_input.map((c) => 1 - c));
  const lines: string[] = [];
  if (A.focusTop.length) lines.push(`In layer ${nL}, ${tokName(trace, A.q)} gives the most weight to ${quoted(trace, A.focusTop)}.`);
  lines.push(
    `After ${nL} layers, no vector points the way its table row did: every bar is at least ${fmt(minBar, 3)}.`,
  );
  return lines;
}

/** The caption scene 5 ends on (scene 6 starts with it on screen): the <s> query's strongest keys. */
export function finalCaption(trace: Trace, A: AttentionLine): string | string[] {
  if (!A.closing.top.length) return `x is the <s> vector after layer ${trace.layers.length}: the one the emotion head reads.`;
  // one head of the last layer, not all of x: the head label on screen names the head, the caption the layer
  return [`In layer ${trace.layers.length}, <s> (the vector the emotion head reads)`, `gives the most weight to ${quoted(trace, A.closing.top)}.`];
}

// ------------------------------------------------------------------ parts shared with scene 6

/** "layer N of 12" and the head line, top left. */
export function LayerHeader({ trace, A, l, head, className }: { trace: Trace; A: AttentionLine; l: number; head?: number; className: string }) {
  const nLayers = trace.layers.length;
  return (
    <g className={className}>
      <Label x={L.marginX} y={80} text="layer" anchor="start" size={24} mono color={theme.text} />
      <text
        className="s5-layer-num"
        x={L.marginX + monoWidth("layer 12", 24)}
        y={80}
        textAnchor="end"
        dominantBaseline="central"
        fontFamily={theme.font.mono}
        fontSize={24}
        fill={theme.text}
        style={{ fontVariantNumeric: "tabular-nums" }}
      >
        {layerText(l)}
      </text>
      <Label x={L.marginX + monoWidth("layer 12 ", 24)} y={80} text={`of ${nLayers}`} anchor="start" size={24} mono color={theme.text} />
      <text className="s5-head" x={L.marginX} y={112} dominantBaseline="central" fontFamily={theme.font.ui} fontSize={16} fill={theme.textDim}>
        {headText(trace, head ?? A.layers[l].head)}
      </text>
    </g>
  );
}

/** The labels on the line: one TokenChip per token slot, "…" per folded run. Each sits in a `.s5-lcw` wrapper. */
export function LineChips({ trace, A, start }: { trace: Trace; A: AttentionLine; start?: (s: number) => string | undefined }) {
  const { P, slots } = A;
  return (
    <g className="s5-line">
      {slots.map((sl, s) => (
        <g key={s} className={`s5-lcw s5-lcw-${sl.kind}`} data-slot={s} transform={start?.(s)}>
          {sl.kind === "tok" ? (
            <TokenChip
              x={P.lefts[s]}
              y={LINE_Y}
              {...pieceView(trace, sl.i)}
              special={trace.tokens[sl.i].is_special}
              color={A.colors[s]}
              size={P.size}
            />
          ) : (
            <Label x={P.xs[s]} y={LINE_Y} text="…" mono size={P.size} color={theme.textDim} />
          )}
        </g>
      ))}
    </g>
  );
}

/** "N more" under every folded run (a count, so 15 units), on the row of meter values (a fold has no meter bar). */
export function GapNotes({ A, className }: { A: AttentionLine; className: string }) {
  return (
    <g className={className}>
      {A.slots.map((sl, s) => (sl.kind === "gap" ? (
        <Label key={s} x={A.P.xs[s]} y={A.valueY} text={`${sl.to - sl.from + 1} more`} size={15} color={theme.textDim} />
      ) : null))}
    </g>
  );
}

/** Where the band behind a query's label sits. */
export function focusBandGeom(A: AttentionLine, s: number) {
  const w = A.P.widths[s] + 12;
  const h = A.P.size * 1.7;
  return { x: A.P.xs[s] - w / 2, y: LINE_Y - h / 2 + 1, w, h };
}

/** Yellow band behind the label of the query being followed (the one followed object). */
export function FocusBand({ A, qSlot, className }: { A: AttentionLine; qSlot?: number; className: string }) {
  const g = focusBandGeom(A, qSlot ?? A.qSlot);
  return <rect className={className} x={r3(g.x)} y={r3(g.y)} width={r3(g.w)} height={r3(g.h)} rx={4} fill={role.follow} fillOpacity={0.18} />;
}

/** One query's arcs for one row of weights (per slot); `reverse` draws each arc from the key into the query. */
export function LineArcs({ A, w, qSlot, reverse = false, className }: { A: AttentionLine; w: readonly number[]; qSlot?: number; reverse?: boolean; className: string }) {
  const { P } = A;
  const qs0 = qSlot ?? A.qSlot;
  const rowMax = Math.max(1e-9, ...w);
  const order = w.map((_, k) => k).sort((a, b) => w[a] - w[b]); // strongest on top
  return (
    <g className={className} fill="none" stroke={role.base} strokeLinecap="round">
      {order.map((k) => (
        <path
          key={k}
          className="s5-arc"
          data-k={k}
          d={reverse ? attentionArcPath(P.xs[k], P.xs[qs0], A.anchorY, ARC_MAX_H) : attentionArcPath(P.xs[qs0], P.xs[k], A.anchorY, ARC_MAX_H)}
          strokeWidth={arcWidth(A, w[k])}
          strokeOpacity={arcOpacity(w[k], rowMax)}
        />
      ))}
    </g>
  );
}

/** One row of weights, each number directly under its label. */
export function WeightRow({ A, w, className, numClass }: { A: AttentionLine; w: readonly number[]; className: string; numClass?: string }) {
  return (
    <g className={className}>
      {A.slots.map((_, s) => (
        <DecimalNumber key={s} className={numClass} data-slot={s} x={A.P.xs[s]} y={A.weightY} value={w[s] ?? 0} digits={3} size={NUM_SIZE} color={theme.text} />
      ))}
    </g>
  );
}

/** Bars standing on a baseline: rect in a group whose y axis points up, so `attr: {height}` grows upward. */
export function Bars({ A, cls, heights }: { A: AttentionLine; cls: string; heights: readonly number[] }) {
  return (
    <g className={cls}>
      {A.P.xs.map((x, s) => (A.slots[s].kind === "gap" && cls.includes("mb") ? null : (
        <g key={s} transform={`translate(${r3(x)} ${r3(A.baseline)}) scale(1 -1)`}>
          <rect className={`${cls}-bar`} data-slot={s} x={-A.barW / 2} y={0} width={A.barW} height={r3(heights[s] ?? 0)} fill={role.base} fillOpacity={BAR_OPACITY} />
        </g>
      )))}
    </g>
  );
}

/** Axis of the "how far has each vector moved" meter (baseline = cos 1, unchanged) and what a bar measures. */
export function MeterAxis({ A, className }: { A: AttentionLine; className: string }) {
  return (
    <g className={className}>
      <line x1={A.bx0} x2={A.bx1} y1={A.baseline} y2={A.baseline} stroke={theme.gridStrong} strokeWidth={2} />
      <Label x={A.bx0} y={A.legendY} text="bar = 1 − cos(table row, now)" anchor="start" size={15} color={theme.textDim} />
    </g>
  );
}

/** Each meter bar's value, 1 − cos, printed under it. */
export function MeterValues({ A, cos, className }: { A: AttentionLine; cos: readonly number[]; className: string }) {
  return (
    <g className={className}>
      {A.slots.map((sl, s) => (sl.kind === "gap" ? null : (
        <DecimalNumber key={s} className="s5-mv" data-slot={s} x={A.P.xs[s]} y={A.valueY} value={1 - cos[s]} digits={3} size={NUM_SIZE} color={theme.text} />
      )))}
    </g>
  );
}

/** The right panel at the end: x, the <s> vector after the last layer (scene 6 moves it to the centre). */
export function ClosingColumn({ trace, A, className }: { trace: Trace; A: AttentionLine; className: string }) {
  const lay = vectorColumnLayout({ values: A.closing.out, cellH: COL_CELL, digits: 3, ellipsis: true, size: COL_SIZE });
  return (
    <VectorColumn
      className={className}
      x={COL_CX - lay.w / 2}
      y={COL_TOP}
      values={A.closing.out}
      cellH={COL_CELL}
      size={COL_SIZE}
      digits={3}
      ellipsis
      color={role.base}
      label="<s>"
    />
  );
}

// ------------------------------------------------------------------ helpers

type TL = Parameters<TimelineBuilder>[0];

const qs = <T extends Element = SVGGraphicsElement>(root: Element, sel: string) => root.querySelector(sel) as T;
const qsa = <T extends Element = SVGGraphicsElement>(root: Element, sel: string) => Array.from(root.querySelectorAll(sel)) as T[];

/** Swap an element's text at a timeline position (scrub-safe: seeking back restores `before`). */
function swapText(tl: TL, el: Element | null, before: string, after: string, pos: number) {
  if (!el) return;
  tweenValue(tl, 0, 1, (v) => { el.textContent = v < 1 ? before : after; }, { dur: 0.01, pos });
}

/** Swap a number at a timeline position, no interpolation (scrub-safe). */
function swapNumber(tl: TL, el: Element | null | undefined, before: number, after: number, pos: number) {
  if (!el) return;
  const digits = parseInt(el.getAttribute("data-digits") ?? "3", 10);
  tweenValue(tl, 0, 1, (v) => setNumber(el, v < 1 ? before : after, digits), { dur: 0.01, pos });
}

/** Crossfade from one caption to the next. */
function nextCaption(tl: TL, prev: Element | null, next: Element, pos: number) {
  if (prev) fadeOut(tl, prev, 0.3, pos);
  fadeIn(tl, next, 0.45, pos + (prev ? 0.25 : 0));
}

/** Instant show / hide at a timeline position (scrub-safe). */
const showAt = (tl: TL, els: Element | Element[], pos: number) => fadeIn(tl, els, 0.01, pos);
const hideAt = (tl: TL, els: Element | Element[], pos: number) => fadeOut(tl, els, 0.01, pos);

const TRANSLATE = /translate\(\s*([-\d.e]+)[\s,]+([-\d.e]+)\s*\)/;
function parseTranslate(el: Element): [number, number] {
  const m = TRANSLATE.exec(el.getAttribute("transform") ?? "");
  return m ? [parseFloat(m[1]), parseFloat(m[2])] : [0, 0];
}

/**
 * tweenValue for attribute writes, with the start state written at build time too: a rebuild on the
 * same DOM (hot reload, new data) then starts from the right frame instead of the last one written.
 */
export function driveAttr(tl: TL, from: number, to: number, render: (v: number) => void, opts: { dur: number; pos: number; ease?: string }) {
  render(from);
  tweenValue(tl, from, to, render, opts);
}

/** The transform an element had when this scene first read it (kept on the element, so rebuilds see the original). */
export function originalTransform(el: SVGElement): string {
  if (el.dataset.t0 === undefined) el.dataset.t0 = el.getAttribute("transform") ?? "";
  return el.dataset.t0;
}

/** Wrapper transform that maps the line chip of slot s (centre xs[s], LINE_Y) onto point (x, y) at scale k. */
function mapTo(A: AttentionLine, s: number, x: number, y: number, k: number): string {
  return `translate(${r3(x - k * A.P.xs[s])} ${r3(y - k * LINE_Y)}) scale(${r3(k)})`;
}

const slotOf = (el: Element) => Number(el.getAttribute("data-slot"));

// ------------------------------------------------------------------ scene

export default function S05Attention({ trace, controls }: SceneProps) {
  const A = useMemo(() => attentionLine(trace), [trace]);
  const { q, slots, qSlot, layers, l0, lastL, P, row, closing } = A;
  const nLayers = trace.layers.length;
  const nHeads = trace.model.heads;
  const dHead = trace.model.hidden / nHeads;
  const qName = tokName(trace, q);
  const E = trace.embedding;
  const zeros = slots.map(() => 0);

  // where each line slot comes from in scene 4's chip row
  const rowK = new Map(row.shown.map((i, k) => [i, k] as const));
  const ell = row.chip.ellipsisX ?? (L.W / 2);
  const chipS = row.chip.size / P.size; // chip-row size relative to line size
  const emerging = (s: number) => slots[s].kind === "gap" || !rowK.has((slots[s] as { i: number }).i);
  const startOf = (s: number) => (emerging(s) ? mapTo(A, s, ell, L.chipRowY, 0.3 * chipS) : undefined);
  // chip-row tokens that the line folds away: where they go
  const slotOfToken = (i: number) => slots.findIndex((sl) => (sl.kind === "tok" ? sl.i === i : i >= sl.from && i <= sl.to));

  // weights of the walk-through layer; the arcs start from these and are re-weighted per layer
  const w0 = layers[l0].w ?? zeros;
  const wLast = layers[lastL].w ?? zeros;
  const wS = closing.w ?? zeros;
  const sum0 = w0.reduce((a, b) => a + b, 0);
  const wH = (w: number) => (Math.max(0, w) / A.wTop) * BAND_H;

  // step 2: the weights stack into one bar at the right; where each lands
  const cum: number[] = [];
  w0.reduce((acc, w, s) => { cum[s] = acc; return acc + Math.max(0, w); }, 0);
  const stackOne = A.baseline - A.stackH;                       // height of a row that sums to exactly 1
  const sumY = A.baseline - A.stackH * Math.max(1, sum0) - 30;
  const stackX = COL_CX - A.barW / 2;

  // query column: what enters the walk-through layer, then what leaves it
  const colIn = l0 === 0 ? E.out[q].first : layers[l0 - 1].out;
  const colLayout = vectorColumnLayout({ values: colIn, cellH: COL_CELL, digits: 3, ellipsis: true, size: COL_SIZE });
  const colX = COL_CX - colLayout.w / 2;
  const statusY = A.statusY;
  const F2_Y = L.formulaY + 50;

  const headClause = `Each layer has ${nHeads} heads (${nHeads} sets of weights); we show the one that spreads its weights most.`;
  const captions: (string | string[])[] = [
    "These are the vectors that enter layer 1.", // scene 4's last caption, still on screen
    l0 === 0
      ? [`Every token gives a weight to every token. Follow ${qName}.`, headClause]
      : [`Layer ${l0 + 1} is the first with a spread-out head. Follow ${qName}.`, headClause],
    [
      "Each pair of tokens gets a score: a dot product (multiply matching numbers, add them up),",
      `divided by √${dHead}. Softmax turns those scores into weights that add up to 1.`,
    ],
    ["Each token adds this weighted mix to its old vector,", "then passes it through a small network (FFN)."],
    `Every layer repeats this with its own weights. The bars show how far each vector has moved.`,
    payoffCaption(trace, A),
    finalCaption(trace, A),
  ];

  const build: TimelineBuilder = (tl, root) => {
    const cap = qsa(root, ".s5-cap");
    const units = qsa<SVGGElement>(root, ".unit");
    const wraps = qsa<SVGGElement>(root, ".s5-lcw");
    const arcGroup = qs(root, ".s5-arcs");
    const arcs = qsa<SVGPathElement>(root, ".s5-arcs .s5-arc");
    const flowGroup = qs(root, ".s5-flow");
    const flows = qsa<SVGPathElement>(root, ".s5-flow .s5-arc");
    const sArcs = qsa<SVGPathElement>(root, ".s5-sarcs .s5-arc");
    const wNums = qsa(root, ".s5-w");
    const wBars = qsa(root, ".s5-wb-bar");
    const segs = qsa<SVGRectElement>(root, ".s5-seg");
    const mBars = qsa(root, ".s5-mb-bar");
    const mVals = qsa(root, ".s5-mv");
    const col = qs(root, ".s5-col");
    const cells = qsa(root, ".s5-col .vc-cell");
    const header = qs(root, ".s5-header");
    const layerNum = qs(root, ".s5-layer-num");
    const headLbl = qs(root, ".s5-head");
    const outName = qs(root, ".s5-out-name");
    const band = qs<SVGRectElement>(root, ".s5-qhl");
    const sumNum = qs(root, ".s5-sum-num");

    // ---- 0. scene 4's last frame: columns fold up into their chips, the chips slide down onto one line
    fadeOut(tl, qs(root, ".s5-ln"), 0.4, 0.3);
    const COLLAPSE = 0.35;
    const MOVE = 1.05;
    units.forEach((u) => {
      const k = Number(u.dataset.k);
      const i = row.shown[k];
      const colEl = u.querySelector<SVGGElement>(".col")!;
      const chip = u.querySelector<SVGGElement>(".chip")!;
      const base = originalTransform(colEl);
      fadeOut(tl, [u.querySelector(".norm"), chip.querySelector(".chip-id")].filter(Boolean) as Element[], 0.3, COLLAPSE);
      driveAttr(tl, 1, 0.001, (v) => colEl.setAttribute("transform", `${base} scale(1 ${r3(Math.max(0.001, v))})`), { dur: 0.6, pos: COLLAPSE, ease: theme.ease.in });
      hideAt(tl, colEl, COLLAPSE + 0.6);
      // the chip itself travels: from its place in the row to its slot on the line, shrinking to the line's size
      chip.setAttribute("transform", originalTransform(chip));
      const [x0, y0] = parseTranslate(chip);
      const s = slotOfToken(i);
      const onLine = s >= 0 && slots[s].kind === "tok";
      const x1 = onLine ? P.lefts[s] : P.xs[Math.max(0, s)] - (row.chip.size * MONO_EM) / 2;
      const k1 = P.size / row.chip.size;
      driveAttr(tl, 0, 1, (r) => {
        const kk = 1 + (k1 - 1) * r;
        chip.setAttribute("transform", `translate(${r3(x0 + (x1 - x0) * r)} ${r3(y0 + (LINE_Y - y0) * r)}) scale(${r3(kk)})`);
      }, { dur: MOVE, pos: COLLAPSE + 0.5 });
      if (onLine) {
        // hand over to the line's own chip where it lands (same text, same place, same size)
        hideAt(tl, chip, COLLAPSE + 0.5 + MOVE);
        showAt(tl, wraps[s], COLLAPSE + 0.5 + MOVE);
      } else fadeOut(tl, chip, 0.4, COLLAPSE + 0.5 + MOVE - 0.4);
    });
    // tokens the chip row had folded come out of its "…"
    const ellEl = qs(root, ".row-ellipsis");
    if (ellEl) fadeOut(tl, ellEl, 0.4, COLLAPSE + 0.6);
    wraps.forEach((w, s) => {
      if (!emerging(s)) return;
      fadeIn(tl, w, 0.5, COLLAPSE + 0.5 + MOVE * 0.3);
      driveAttr(tl, 0, 1, (r) => {
        const k = 0.3 * chipS + (1 - 0.3 * chipS) * r;
        w.setAttribute("transform", mapTo(A, s, ell + (P.xs[s] - ell) * r, L.chipRowY + (LINE_Y - L.chipRowY) * r, k));
      }, { dur: MOVE, pos: COLLAPSE + 0.5 });
    });
    let t = COLLAPSE + 0.5 + MOVE; // 1.9
    fadeIn(tl, header, 0.4, t - 0.3);
    fadeIn(tl, qs(root, ".s5-gapnotes"), 0.4, t);
    nextCaption(tl, cap[0], cap[1], t - 0.5);
    const cap1At = t - 0.25;

    // ---- 1. the focus query (yellow band), its arcs and the weights directly under the keys
    fadeIn(tl, band, 0.35, t + 0.1);
    pulse(tl, wraps[qSlot]?.firstElementChild, t + 0.1); // the chip inside: its wrapper's transform is driven above
    arcs.forEach((a) => drawPath(tl, a, 0.7, t + 0.4 + Math.abs(Number(a.getAttribute("data-k")) - qSlot) * 0.03));
    fadeIn(tl, wNums, 0.35, t + 0.9, 0.02);
    fadeIn(tl, qs(root, ".s5-f1"), 0.6, t + 1.2);
    t = cap1At + 3.4; // caption 1 (two lines) stays up 3.4 s

    // ---- 2. the row as bars; each bar slides onto one stack at the right, which reaches 1
    nextCaption(tl, cap[1], cap[2], t);
    const cap2At = t + 0.25;
    fadeIn(tl, qsa(root, ".s5-wb-axis"), 0.3, t);
    wBars.forEach((b) => tl.to(b, { attr: { height: r3(wH(w0[slotOf(b)])) }, duration: 0.5, ease: theme.ease.out }, t + 0.2 + slotOf(b) * 0.02));
    fadeIn(tl, [qs(root, ".s5-stackaxis"), ...qsa(root, ".s5-sum")], 0.4, t + 0.3);
    const live = slots.map((_, s) => s).filter((s) => w0[s] > 0);
    const step = Math.min(0.1, 1.4 / Math.max(1, live.length));
    const FLY = 0.5;
    const launch0 = t + 0.8;
    let acc = 0;
    live.forEach((s, k) => {
      const seg = segs.find((g) => slotOf(g) === s);
      if (!seg) return;
      const at = launch0 + k * step;
      const h0 = wH(w0[s]);
      const h1 = A.stackH * w0[s];
      const xa = P.xs[s] - A.barW / 2;
      const ya = A.baseline - h0;
      const yb = A.baseline - A.stackH * (cum[s] + w0[s]);
      showAt(tl, seg, at);
      // along the band past the end of the line, then up onto the stack (a clear lane: no numbers on the way)
      driveAttr(tl, 0, 1, (r) => {
        const p = Math.min(1, r / 0.7);
        const ex = 1 - (1 - p) * (1 - p);
        const v = Math.max(0, (r - 0.55) / 0.45);
        const ey = v * v * (3 - 2 * v);
        seg.setAttribute("x", String(r3(xa + (stackX - xa) * ex)));
        seg.setAttribute("y", String(r3(ya + (yb - ya) * ey)));
        seg.setAttribute("height", String(r3(h0 + (h1 - h0) * ey)));
      }, { dur: FLY, pos: at, ease: "none" });
      // the running sum changes the instant a bar lands, by exactly that bar's weight
      swapNumber(tl, sumNum, acc, acc + w0[s], at + FLY);
      acc += w0[s];
    });
    const lastLand = launch0 + Math.max(0, live.length - 1) * step + FLY;
    if (Math.abs(sum0 - 1) > 5e-4) fadeIn(tl, qs(root, ".s5-round"), 0.4, lastLand + 0.1);
    t = Math.max(lastLand + 0.6, cap2At + 3.1);

    // ---- 3. mixing: the weights flow from every key into the query, whose column becomes the layer's output
    fadeOut(tl, [...qsa(root, ".s5-sum"), qs(root, ".s5-round"), ...qsa(root, ".s5-wb-axis"), qs(root, ".s5-stackaxis"), ...segs].filter(Boolean), 0.4, t);
    tl.to(wBars, { attr: { height: 0 }, duration: 0.4, ease: theme.ease.in }, t);
    tl.to(arcGroup, { opacity: 0.25, duration: 0.4, ease: theme.ease.smooth }, t);
    nextCaption(tl, cap[2], cap[3], t);
    const cap3At = t + 0.25;
    fadeIn(tl, qs(root, ".s5-vlabel"), 0.4, t + 0.3);
    fadeIn(tl, col, 0.5, t + 0.4);
    fadeIn(tl, qs(root, ".s5-status-in"), 0.4, t + 0.6);
    fadeIn(tl, qs(root, ".s5-f2"), 0.6, t + 0.6);
    const flowAt = t + 0.8;
    flows.forEach((a) => drawPath(tl, a, 0.8, flowAt));
    pulse(tl, wraps[qSlot]?.firstElementChild, flowAt + 0.75);
    const countAt = flowAt + 0.9;
    // the column and its label change together, at one instant: never a half-way vector under an output label
    cells.forEach((c, r) => swapNumber(tl, c, colIn[r], layers[l0].out[r], countAt));
    hideAt(tl, qs(root, ".s5-status-in"), countAt);
    showAt(tl, qs(root, ".s5-status-out"), countAt);
    pulse(tl, col, countAt, 1.04);
    t = Math.max(countAt + 1.4, cap3At + 3.1);

    // ---- 4. the remaining layers: arcs re-weight, the meter under every token grows to 1 − cos
    fadeOut(tl, [qs(root, ".s5-vlabel"), qs(root, ".s5-f2"), flowGroup], 0.4, t);
    tl.to(arcGroup, { opacity: 1, duration: 0.4, ease: theme.ease.smooth }, t);
    nextCaption(tl, cap[3], cap[4], t);
    fadeIn(tl, qsa(root, ".s5-meter"), 0.4, t + 0.2);
    mBars.forEach((b) => {
      tl.to(b, { attr: { height: r3(A.meterH(layers[l0].cos[slotOf(b)])) }, duration: 0.5, ease: theme.ease.out }, t + 0.2);
    });
    fadeIn(tl, mVals, 0.25, t + 0.6); // each value appears as its bar reaches it
    t += 1.0;
    for (let l = l0 + 1; l < nLayers; l++) {
      // every number of layer l replaces layer l − 1's at the same instant; only arcs and bars move
      const at = t + (l - l0 - 1) * LAYER_DT;
      const dur = LAYER_DT * 0.85;
      const Pv = layers[l - 1];
      const C = layers[l];
      swapText(tl, layerNum, layerText(l - 1), layerText(l), at);
      swapText(tl, headLbl, headText(trace, Pv.head), headText(trace, C.head), at);
      swapText(tl, outName, `layer-${l} output`, `layer-${l + 1} output`, at);
      if (C.w) {
        const rowMax = Math.max(...C.w);
        arcs.forEach((a) => {
          const s = Number(a.getAttribute("data-k"));
          tl.to(a, { attr: { "stroke-width": arcWidth(A, C.w![s]), "stroke-opacity": arcOpacity(C.w![s], rowMax) }, duration: dur, ease: theme.ease.inOut }, at);
        });
        wNums.forEach((el) => swapNumber(tl, el, (Pv.w ?? C.w!)[slotOf(el)], C.w![slotOf(el)], at));
      }
      mBars.forEach((b) => {
        tl.to(b, { attr: { height: r3(A.meterH(C.cos[slotOf(b)])) }, duration: dur, ease: theme.ease.inOut }, at);
      });
      mVals.forEach((el) => swapNumber(tl, el, 1 - Pv.cos[slotOf(el)], 1 - C.cos[slotOf(el)], at));
      cells.forEach((c, r) => swapNumber(tl, c, Pv.out[r], C.out[r], at));
    }
    t += Math.max(0, nLayers - l0 - 1) * LAYER_DT;

    // ---- 5. the payoff: what the focus token reads most at the last layer (its column stays on screen)
    nextCaption(tl, cap[4], cap[5], t);
    const cap5At = t + 0.25;
    A.focusTop.forEach((i, j) => {
      const s = slots.findIndex((sl) => sl.kind === "tok" && sl.i === i);
      if (s < 0) return;
      const el = wNums.find((n) => slotOf(n) === s);
      pulse(tl, el, cap5At + 0.4 + j * 0.25, 1.3);
      pulse(tl, wraps[s]?.firstElementChild, cap5At + 0.4 + j * 0.25);
    });
    t = cap5At + 4.0;

    // ---- 6. the query switches to <s>: the vector the emotion head reads
    nextCaption(tl, cap[5], cap[6], t);
    const cap6At = t + 0.25;
    fadeOut(tl, arcGroup, 0.35, t);
    fadeOut(tl, wNums, 0.3, t);
    fadeOut(tl, [col, qs(root, ".s5-status-out"), qs(root, ".s5-f1")], 0.35, t);
    const g0 = focusBandGeom(A, qSlot);
    const g1 = focusBandGeom(A, closing.qSlot);
    driveAttr(tl, 0, 1, (r) => {
      band.setAttribute("x", String(r3(g0.x + (g1.x - g0.x) * r)));
      band.setAttribute("width", String(r3(g0.w + (g1.w - g0.w) * r)));
    }, { dur: 0.7, pos: t, ease: theme.ease.inOut });
    const sw = t + 0.4;
    swapText(tl, headLbl, headText(trace, layers[lastL].head), headText(trace, closing.head), sw);
    wNums.forEach((el) => swapNumber(tl, el, wLast[slotOf(el)], wS[slotOf(el)], sw));
    sArcs.forEach((a) => drawPath(tl, a, 0.8, sw + 0.1 + Math.abs(Number(a.getAttribute("data-k")) - closing.qSlot) * 0.02));
    fadeIn(tl, wNums, 0.35, sw + 0.5);
    fadeIn(tl, qs(root, ".s5-scol"), 0.5, sw + 0.1);
    const END = cap6At + 3.1;
    holdBeat(tl, Math.max(0.01, END - tl.duration()));
  };

  const ref = useSceneTimeline(build, [A], controls);

  return (
    <Scene ref={ref} aria-label="Attention">
      {/* scene 4's last frame */}
      <Tex className="s5-ln" x={L.W - L.marginX} y={L.formulaY} tex={LN_TEX} anchor="end" size={22} display />
      {row.shown.map((i, k) => (
        <TokenUnit key={k} trace={trace} row={row as TokenRow} k={k} values={E.out[i].first} norm={E.out[i].norm} prefixes={[NORM_PREFIX.ehat]} />
      ))}
      <RowEllipsis row={row} />

      <LayerHeader trace={trace} A={A} l={l0} className="s5-header" />

      <Tex className="s5-f1" x={PANEL_R} y={L.formulaY} anchor="end" size={20} tex={`a_{ij} = \\mathrm{softmax}_j\\!\\left(\\frac{q_i \\cdot k_j}{\\sqrt{${dHead}}}\\right)`} />
      <g className="s5-f2">
        <Tex
          x={PANEL_R}
          y={F2_Y}
          anchor="end"
          size={20}
          tex={`u_i = x_i + \\textstyle\\sum_j a_{ij}\\,W_O\\, v_j,\\quad x_i^{(${l0 + 1})} \\approx u_i + \\mathrm{FFN}(u_i)`}
        />
      </g>
      <g className="s5-vlabel">
        <Tex x={L.marginX} y={F2_Y + 2} anchor="start" size={16} color={theme.textDim} tex={`v_j = W_V\\, x_j\\!:\\;\\text{${dHead} numbers each in this head, not shown}`} />
        <Label x={L.marginX} y={F2_Y + 24} anchor="start" size={15} color={theme.textDim} text="LayerNorms and biases omitted" />
      </g>

      {/* the line */}
      <FocusBand A={A} className="s5-qhl" />
      <LineArcs A={A} w={w0} className="s5-arcs" />
      <LineArcs A={A} w={w0} reverse className="s5-flow" />
      <LineArcs A={A} w={wS} qSlot={closing.qSlot} className="s5-sarcs" />
      <LineChips trace={trace} A={A} start={startOf} />
      <GapNotes A={A} className="s5-gapnotes" />
      <WeightRow A={A} w={w0} className="s5-wrow" numClass="s5-w" />

      {/* step 2: bars of the weight row, stacked into one bar that reaches the row total */}
      <g className="s5-wb-axis">
        <line x1={A.bx0} x2={A.bx1} y1={A.baseline} y2={A.baseline} stroke={theme.gridStrong} strokeWidth={2} />
      </g>
      <Bars A={A} cls="s5-wb" heights={zeros} />
      <g className="s5-stackaxis">
        <line x1={stackX - 12} x2={stackX + A.barW + 12} y1={A.baseline} y2={A.baseline} stroke={theme.gridStrong} strokeWidth={2} />
        <line x1={stackX - 12} x2={stackX + A.barW + 12} y1={stackOne} y2={stackOne} stroke={theme.textDim} strokeWidth={1.5} strokeDasharray="4 4" />
        <Label x={stackX + A.barW + 18} y={stackOne} text="1" anchor="start" size={15} color={theme.textDim} />
      </g>
      <g className="s5-stack">
        {slots.map((_, s) => (w0[s] > 0 ? (
          <rect key={s} className="s5-seg" data-slot={s} x={r3(P.xs[s] - A.barW / 2)} y={r3(A.baseline - wH(w0[s]))} width={A.barW} height={r3(wH(w0[s]))} fill={role.base} fillOpacity={BAR_OPACITY} stroke={theme.bg} strokeWidth={1} />
        ) : null))}
      </g>
      <Tex className="s5-sum" x={COL_CX + 2} y={sumY} anchor="end" size={20} tex={"\\textstyle\\sum_j a_{ij} ="} />
      <DecimalNumber className="s5-sum s5-sum-num" x={COL_CX + 12} y={sumY} value={0} digits={3} size={24} anchor="start" color={theme.text} />
      {Math.abs(sum0 - 1) > 5e-4 && (
        // under the stack, clear of the arcs and of the sum
        <g className="s5-round">
          <Label x={COL_CX} y={A.valueY} text="each weight" size={15} color={theme.textDim} />
          <Label x={COL_CX} y={A.valueY + 18} text="rounded to 3 decimals" size={15} color={theme.textDim} />
        </g>
      )}

      {/* the focus token's column (the right panel) */}
      <VectorColumn
        className="s5-col"
        x={colX}
        y={COL_TOP}
        values={colIn}
        cellH={COL_CELL}
        size={COL_SIZE}
        digits={3}
        ellipsis
        color={theme.text}
        label={tokenDisplay(trace, q)}
      />
      <Label className="s5-status-in" x={COL_CX} y={statusY} text={`input to layer ${l0 + 1}`} size={17} color={theme.textDim} />
      <g className="s5-status-out">
        <Label className="s5-out-name" x={COL_CX} y={statusY} text={`layer-${l0 + 1} output`} size={17} color={theme.text} />
      </g>

      {/* step 4: how far each vector has moved from its table row, 1 − cos(table row, now) */}
      <MeterAxis A={A} className="s5-meter" />
      <Bars A={A} cls="s5-mb" heights={zeros} />
      <MeterValues A={A} cos={layers[l0].cos} className="s5-mvals" />

      {/* step 6: x, the <s> vector after the last layer */}
      <ClosingColumn trace={trace} A={A} className="s5-scol" />

      {captions.map((c, i) => (
        <CaptionBlock key={i} className="s5-cap" text={c} />
      ))}
    </Scene>
  );
}
