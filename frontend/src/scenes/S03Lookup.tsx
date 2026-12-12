// Scene 3 · Embedding lookup. Starts from scene 2's chip row; ends with a column (first components of
// E[id]) under every visible chip at L.columnTopY, with a norm readout.
//
// The settled row (where scene 3 ends, scene 4 starts and ends, and scene 5 starts) is drawn in plain
// coordinates: units (chip + column + readout) packed so neighbouring columns never touch. Scene 2's
// chips sit closer than columns can, so scene 3 opens with the units transformed onto scene 2's chips
// and moves them to the settled row. The table E lives under the columns, so the row never has to make
// room for it; scene 4's table P stands at the right edge and the row squeezes left for it (`pq`).
// The number size is the largest (up to COL_MAX) at which every layout still renders numbers at MIN_NUMBER_SIZE.
import { useMemo } from "react";
import type { Trace } from "../types/trace";
import { fadeIn, fadeOut, holdBeat, moveTo, tweenValue } from "../viz/anim";
import {
  Bracket, Caption, DecimalNumber, Dots, Highlight, KNOCKOUT, Label, MONO, MONO_EM, monoWidth, NUM_STYLE, numberChars, RowVector,
  rowVectorLayout, Scene, Tex, TokenChip, tokenChipLayout,
} from "../viz/primitives";
import { fmt, MIN_NOTE_SIZE, MIN_NUMBER_SIZE, role, SPACE_MARK, theme, tokenColor } from "../viz/theme";
import { useSceneTimeline } from "../viz/timeline";
import { L, visibleTokenIndices } from "./layout";
import { pieceView } from "./pieces";
import { firstReadableShown } from "./shared";
import { chipRow, s02CountLabel, s02LastCaption } from "./S02Tokenize";
import type { SceneProps } from "./types";

// ------------------------------------------------------------------ shared token-row geometry (scenes 3, 4, 5)

const DIGITS = 3;
/** clear space between neighbouring columns (and readouts) */
const UNIT_GAP = 8;
/** clear space between neighbouring chips (a little over 8, so it stays over 8 when scene 4 squeezes) */
const CHIP_GAP = 9;
/** inner padding of a column between bracket and numbers */
const COL_PAD = 3;
/** half the bracket stroke: the ink reaches this far outside the column box */
const BRACKET_INK = 1;
/** components a column shows; long rows (LONG_ROW tokens or more) drop to FEW_DIMS when FULL_DIMS do not fit */
const FULL_DIMS = 8;
const FEW_DIMS = 6;
const LONG_ROW = 14;
/** largest number size tried for the columns */
const COL_MAX = 20;
/** row pitch of a column = number size + this */
const CELL_EXTRA = 7;
/** the settled row keeps this far from the frame edges */
const F_MARGIN = 16;
/** the settled row never spreads its units further apart than this beyond the clear gaps */
const F_MAX_EXTRA = 40;

/** The table P (scene 4) at the right edge: wide enough for "P[513]" at 15. */
export const PBOX = { x0: 1196, x1: 1262, y0: L.columnTopY, y1: 522 };
/** Scene 4's worked addition starts here; the squeezed row must end above it. */
export const LANE_TOP = 503;

/** Raw byte-level piece ("ĠAustralian") as shown on screen ("␣Australian"). */
export function pieceText(piece: string): string {
  return piece.startsWith("Ġ") ? SPACE_MARK + piece.slice(1) : piece;
}

/** Geometry of one token's column in its local coordinates (origin = top-left of the brackets). */
export interface ColGeo {
  w: number;
  h: number;
  rows: number;
  cellH: number;
  textRight: number;
  cx: number;
  cellY: (i: number) => number;
}

function colGeo(values: readonly number[], dims: number, size: number): ColGeo {
  const cellH = Math.round(size + CELL_EXTRA);
  const w = Math.ceil(numberChars(values, DIGITS) * MONO_EM * size + 2 * COL_PAD);
  const rows = dims + 1;
  return { w, h: rows * cellH, rows, cellH, textRight: w - COL_PAD, cx: w / 2, cellY: (i) => (i + 0.5) * cellH };
}

export interface Squeeze {
  s: number;
  c: number[];
  /** where the "…" for the folded middle goes */
  ex: number | null;
}

type ChipRow = ReturnType<typeof chipRow>;

export interface TokenRow {
  /** the chip row as the units draw it (settled layout): size, centres `xs`, `left` edges, `ellipsisX` */
  chip: ChipRow;
  /** scene 2's last chip row (where scene 3 picks the chips up) */
  chip2: ChipRow;
  shown: number[];
  n: number;
  /** position in `shown` after which the folded tokens' "…" sits (null: nothing folded) */
  gapAfter: number | null;
  /** settled centres (= chip.xs) */
  cx: number[];
  dims: number;
  colSize: number;
  col: ColGeo;
  /** bottom of the column (the readouts sit under it) */
  footY: number;
  /** centre line of the norm prefix ("‖x‖ =") and, under it, of the norm number */
  normY: number;
  normNumY: number;
  /** bottom of the norm readout */
  normBottom: number;
  normSize: number;
  prefixSize: number;
  noteSize: number;
  /** characters reserved for the norm number */
  normChars: number;
  /** scene 2's chips (scene 3's first frame) as a layout of the units */
  hand: Squeeze;
  /** scene 4: the row left of P */
  pq: Squeeze;
  /** smallest size a column number is drawn at in any layout */
  numberSize: number;
  /** the settled row keeps its clear gaps inside the frame */
  fits: boolean;
}

interface Extents {
  /** half-width of a unit's column and readout */
  colHalf: number;
  /** chip extents left / right of each unit's centre */
  cl: number[];
  cr: number[];
  ellW: number;
}

function chipExtents(trace: Trace, shown: number[], size: number, showIds: boolean) {
  return shown.map((i) => {
    const t = trace.tokens[i];
    const c = tokenChipLayout({ ...pieceView(trace, i), size, id: showIds ? t.id : undefined });
    return { w: c.w, l: c.w / 2 - c.left, r: c.right - c.w / 2 };
  });
}

/** Unscaled distances between neighbouring centres, and the extents beyond the first and last centre. */
function spacing(e: Extents, gapAfter: number | null) {
  const n = e.cl.length;
  const d: number[] = [];
  for (let k = 0; k + 1 < n; k++) {
    const need = Math.max(2 * e.colHalf + UNIT_GAP, e.cr[k] + e.cl[k + 1] + CHIP_GAP);
    d.push(need + (k === gapAfter ? e.ellW + CHIP_GAP : 0));
  }
  const e0 = Math.max(e.colHalf, e.cl[0]);
  const en = Math.max(e.colHalf, e.cr[n - 1]);
  return { d, e0, en, total: e0 + en + d.reduce((a, b) => a + b, 0) };
}

/** Units at scale s inside [a, b]: packed, slack shared between the gaps up to `maxExtra` each, centred. */
function pack(e: Extents, gapAfter: number | null, s: number, a: number, b: number, maxExtra: number): Squeeze {
  const { d, e0, total } = spacing(e, gapAfter);
  const n = e.cl.length;
  const slack = b - a - s * total;
  const extra = n > 1 ? Math.min(slack / (n - 1), maxExtra) : 0;
  const c = [a + (slack - extra * (n - 1)) / 2 + s * e0];
  for (let k = 0; k + 1 < n; k++) c.push(c[k] + s * d[k] + extra);
  let ex: number | null = null;
  if (gapAfter !== null && gapAfter + 1 < n) {
    const g = gapAfter;
    ex = (c[g] + s * e.cr[g] + c[g + 1] - s * e.cl[g + 1]) / 2;
  }
  return { s, c, ex };
}

function rowAt(trace: Trace, colSize: number, maxDims: number): TokenRow {
  const chip2 = chipRow(trace);
  const { shown } = chip2;
  const n = shown.length;
  const gapAfter = chip2.gapAfter ?? visibleTokenIndices(trace.tokens.length).gapAfter;
  const E = trace.embedding;
  const dims = Math.min(maxDims, E.word[shown[0]]?.first.length ?? FULL_DIMS);
  // every value a column will ever show (word, sum, out) so widths never change between scenes
  const values = shown.flatMap((i) => [E.word[i], E.sum[i], E.out[i]].flatMap((v) => v.first.slice(0, dims)));
  const col = colGeo(values, dims, colSize);
  const k = colSize / MIN_NUMBER_SIZE;
  const noteSize = MIN_NOTE_SIZE * k;
  const prefixSize = MIN_NOTE_SIZE * k;
  const normSize = colSize;
  const norms = shown.flatMap((i) => [E.word[i].norm, E.sum[i].norm, E.out[i].norm]);
  const normChars = Math.max(...norms.map((v) => fmt(v, 2).length));
  // the readout is stacked (prefix over number) so it is never wider than its column
  const prefixW = Math.max(...Object.values(NORM_PREFIX).map((p) => monoWidth(p, prefixSize)));
  const colHalf = Math.max(col.w + 2 * BRACKET_INK, prefixW, normChars * MONO_EM * normSize) / 2;
  const colBottom = L.columnTopY + col.h;
  // no per-column footnote: the caption gives the size once ("the first 8 of its 768 numbers")
  const footY = colBottom;
  const normY = colBottom + 8 + prefixSize / 2;
  const normNumY = normY + prefixSize / 2 + 3 + normSize / 2;
  const normBottom = normNumY + normSize * 0.55;

  const ext = (z: number): Extents => {
    const ce = chipExtents(trace, shown, z, chip2.showIds);
    return { colHalf, cl: ce.map((c) => c.l), cr: ce.map((c) => c.r), ellW: MONO_EM * z };
  };
  const a = F_MARGIN;
  const b = L.W - F_MARGIN;
  // scene 4's row, left of P
  const pa = 14;
  const pb = PBOX.x0 - 18;
  // settled row: scene 2's own chip positions when the columns fit under them, else packed, chips as large as fit
  let z = chip2.size;
  let F: Squeeze | null = null;
  {
    const sp = spacing(ext(z), gapAfter);
    const xs = chip2.xs;
    const fits = xs[0] - sp.e0 >= a && xs[n - 1] + sp.en <= b && sp.d.every((d, j) => xs[j + 1] - xs[j] >= d - 1e-6);
    if (fits) F = { s: 1, c: [...xs], ex: chip2.ellipsisX };
  }
  let fits = true;
  if (!F) {
    // chips as large as fit beside P too (scene 4 then moves the units without shrinking them, so the
    // numbers stay at colSize), as long as the chips stay readable; else as large as fit the frame
    const largest = (w: number, floor: number) => {
      for (let zz = chip2.size; zz >= floor; zz -= 0.5) if (spacing(ext(zz), gapAfter).total <= w) return zz;
      return null;
    };
    const zp = largest(Math.min(b - a, pb - pa), MIN_NOTE_SIZE);
    if (zp !== null) z = zp;
    else {
      for (z = chip2.size; z > 6; z -= 0.5) if (spacing(ext(z), gapAfter).total <= b - a) break;
    }
    fits = spacing(ext(z), gapAfter).total <= b - a;
    F = pack(ext(z), gapAfter, 1, a, b, F_MAX_EXTRA);
  }
  const ez = ext(z);
  const lays = chipExtents(trace, shown, z, chip2.showIds);
  const chip: ChipRow = { ...chip2, size: z, xs: F.c, left: F.c.map((c, j) => c - lays[j].w / 2), ellipsisX: F.ex };
  const hand: Squeeze = { s: chip2.size / z, c: [...chip2.xs], ex: chip2.ellipsisX };
  // scene 4: left of P, at most as tall as leaves room for the worked addition under the row
  const pMaxS = Math.min(1, (LANE_TOP - 16 - L.chipRowY) / (normBottom - L.chipRowY));
  const pS = Math.min(pMaxS, (pb - pa) / spacing(ez, gapAfter).total);
  // as compact as the settled row: making room for P is a short move left, not a spread across the frame
  const pq = pack(ez, gapAfter, pS, pa, pb, F_MAX_EXTRA);
  return {
    chip, chip2, shown, n, gapAfter, cx: F.c, dims, colSize, col, footY, normY, normNumY, normBottom, normSize, prefixSize, noteSize, normChars,
    hand, pq, numberSize: colSize * Math.min(1, pq.s), fits,
  };
}

/**
 * Geometry of the row of token units scenes 3 to 5 draw. The column number size is the largest (up to
 * COL_MAX) at which scene 4's squeezed row still renders numbers at MIN_NUMBER_SIZE. A row of
 * LONG_ROW tokens or more whose FULL_DIMS-high columns do not fit (settled gaps, or numbers at
 * MIN_NUMBER_SIZE beside P) shows FEW_DIMS components instead. Columns show `row.dims` components:
 * every scene slices its values to that (TokenUnit does it for its column).
 */
export function tokenRow(trace: Trace): TokenRow {
  const ok = (r: TokenRow) => r.fits && r.numberSize >= MIN_NUMBER_SIZE - 1e-6;
  const search = (maxDims: number) => {
    let best: TokenRow | null = null;
    // the largest size that works: short inputs get comfortable numbers, long ones fall to the floor
    for (let size = COL_MAX; size >= MIN_NUMBER_SIZE - 1e-6; size -= 0.5) {
      const row = rowAt(trace, size, maxDims);
      if (ok(row)) return row;
      if (!best || (row.fits && !best.fits) || (row.fits === best.fits && row.numberSize > best.numberSize)) best = row;
    }
    return best!;
  };
  const full = search(FULL_DIMS);
  if (ok(full) || full.n < LONG_ROW) return full;
  const few = search(FEW_DIMS);
  return ok(few) || (few.fits && !full.fits) ? few : full;
}

const r3 = (v: number) => Math.round(v * 1000) / 1000;

/** Transform of a unit drawn at its settled centre `ox`, moved to centre `tx` and scaled by `s`, at progress k. */
export function unitTransform(ox: number, tx: number, s: number, k: number): string {
  const sk = 1 + (s - 1) * k;
  const x = ox + (tx - ox) * k;
  return `translate(${r3(x - sk * ox)} ${r3(L.chipRowY * (1 - sk))}) scale(${r3(sk)})`;
}

/** Where a point drawn in the settled layout of unit k lands in a squeezed layout. */
export function mapPoint(row: TokenRow, sq: Squeeze, k: number, x: number, y: number): [number, number] {
  return [sq.c[k] + sq.s * (x - row.cx[k]), L.chipRowY + sq.s * (y - L.chipRowY)];
}

/** The settled layout as a Squeeze. */
export function fullLayout(row: TokenRow): Squeeze {
  return { s: 1, c: row.cx, ex: row.chip.ellipsisX };
}

/** Move every unit and the ellipsis from layout A (k = 0) to layout B (k = 1). */
export function applyLayout(root: Element, row: TokenRow, A: Squeeze, B: Squeeze, k: number) {
  const s = A.s + (B.s - A.s) * k;
  root.querySelectorAll<SVGGElement>(".unit").forEach((g) => {
    const j = Number(g.dataset.k);
    g.setAttribute("transform", unitTransform(row.cx[j], A.c[j] + (B.c[j] - A.c[j]) * k, s, 1));
  });
  const ell = root.querySelector(".row-ellipsis");
  const ox = row.chip.ellipsisX;
  if (ell && ox !== null && A.ex !== null && B.ex !== null) ell.setAttribute("transform", unitTransform(ox, A.ex + (B.ex - A.ex) * k, s, 1));
}

/** the readout row's name, printed once over the first unit's number (a row header, so no "=") */
export const NORM_PREFIX = { x: "‖x‖", e: "‖e‖", ehat: "‖ê‖" } as const;

/** Settled-layout position of the right edge and centre line of unit k's column cell r. */
export function cellAnchor(row: TokenRow, k: number, r: number): [number, number] {
  return [row.cx[k] - row.col.w / 2 + row.col.textRight, L.columnTopY + row.col.cellY(r)];
}

/**
 * One token: chip (with id when scene 2 kept ids), its column (values = first components) and, unless
 * `prefixes` is empty, a length readout under it. The readout's name ("‖ê‖ =") is printed once per row,
 * over the first unit's number, not under every column.
 */
export function TokenUnit({
  trace, row, k, values, norm, prefixes,
}: {
  trace: Trace;
  row: TokenRow;
  k: number;
  values: readonly number[];
  norm: number;
  prefixes: readonly string[];
}) {
  const i = row.shown[k];
  const t = trace.tokens[i];
  const color = tokenColor(i, t.is_special);
  const cx = row.cx[k];
  const { col, colSize } = row;
  // the column shows the first row.dims components (scenes 3, 4 and 5 all pass the full `first`)
  const shownValues = values.slice(0, row.dims);
  return (
    <g className="unit" data-k={k} data-t={i} data-index={i}>
      <TokenChip
        x={row.chip.left[k]}
        y={L.chipRowY}
        {...pieceView(trace, i)}
        color={color}
        special={t.is_special}
        size={row.chip.size}
        id={row.chip.showIds ? t.id : undefined}
      />
      <g className="col" transform={`translate(${r3(cx - col.w / 2)} ${L.columnTopY})`}>
        <Bracket className="vc-bracket" x={0} y={0} h={col.h} side="left" color={color} tick={6} />
        <Bracket className="vc-bracket" x={col.w} y={0} h={col.h} side="right" color={color} tick={6} />
        {shownValues.map((v, r) => (
          <text
            key={r}
            className="vc-cell"
            data-row={r}
            data-value={v}
            data-digits={DIGITS}
            data-signed={0}
            x={col.textRight}
            y={col.cellY(r)}
            textAnchor="end"
            dominantBaseline="central"
            fontFamily={MONO}
            fontSize={colSize}
            fill={color}
            style={NUM_STYLE}
          >
            {fmt(v, DIGITS)}
          </text>
        ))}
        <Dots className="vc-ellipsis" kind="v" cx={col.cx} cy={col.cellY(shownValues.length)} size={colSize} color={color} />
      </g>
      {prefixes.length > 0 && (
        <g className="norm">
          {k === 0 && prefixes.map((p, j) => (
            <Label key={j} className="norm-prefix" data-j={j} x={cx} y={row.normY} text={p} mono size={row.prefixSize} color={theme.textDim} />
          ))}
          <DecimalNumber className="norm-num" x={cx} y={row.normNumY} value={norm} digits={2} size={row.normSize} color={theme.textDim} />
        </g>
      )}
    </g>
  );
}

/** The "…" standing for the folded tokens, in the settled row. */
export function RowEllipsis({ row }: { row: TokenRow }) {
  if (row.chip.ellipsisX === null) return null;
  return (
    <g className="row-ellipsis">
      <Label x={row.chip.ellipsisX} y={L.chipRowY} text="…" mono size={row.chip.size} color={theme.textDim} />
    </g>
  );
}

export function q<T extends Element = SVGGraphicsElement>(root: ParentNode, sel: string): T | null {
  return root.querySelector(sel) as T | null;
}
export function qa<T extends Element = SVGGraphicsElement>(root: ParentNode, sel: string): T[] {
  return Array.from(root.querySelectorAll(sel)) as T[];
}

/** `pos` shifted later by `dt` (a number or "label" / "label+=n"). */
function later(pos: gsap.Position, dt: number): gsap.Position {
  if (typeof pos === "number") return pos + dt;
  const m = /^([^+=-]+)(?:\+=([\d.]+))?$/.exec(String(pos));
  return m ? `${m[1]}+=${(m[2] ? parseFloat(m[2]) : 0) + dt}` : pos;
}

/**
 * Caption switcher: fades the previous caption out, then the next one in (no two sentences overlap).
 * `carried` is the key of a caption already up at t = 0 (the previous scene's last one).
 */
export function captionSwitcher(tl: gsap.core.Timeline, root: Element, carried?: string) {
  let prev: Element | null = carried ? root.querySelector(`.cap[data-key="${carried}"]`) : null;
  return (key: string, pos: gsap.Position) => {
    const el = root.querySelector(`.cap[data-key="${key}"]`);
    if (prev) {
      fadeOut(tl, prev, 0.3, pos);
      fadeIn(tl, el, 0.5, later(pos, 0.25));
    } else fadeIn(tl, el, 0.5, pos);
    prev = el;
  };
}

/** The caption scene 3 ends on (scene 4 starts with it up). */
export function s03LastCaption(trace: Trace): string {
  const hidden = trace.embedding.E_shape[1];
  const dims = tokenRow(trace).dims;
  return `All lookups are done. Each column shows the first ${dims} of its ${hidden} numbers.`;
}

// ------------------------------------------------------------------ flights (scenes 3 and 4)
//
// A number that travels is drawn by a scene-owned <text class="flyer"> anchored at its right edge, so
// source and target (both right-aligned numbers) line up exactly. Its route is a polyline with rounded
// corners through clear bands; planFlights() staggers the departures until no two flyers (nor a flyer
// and a number already landed or still waiting) overlap at any instant.

export type XY = readonly [number, number];

/** Arc-length sampler of a polyline whose corners are rounded with radius r. */
export function route(points: readonly XY[], r = 14) {
  const pts: [number, number][] = [[points[0][0], points[0][1]]];
  for (let i = 1; i < points.length; i++) {
    const [px, py] = points[i - 1];
    const [x, y] = points[i];
    if (i < points.length - 1) {
      const [nx, ny] = points[i + 1];
      const l1 = Math.hypot(x - px, y - py);
      const l2 = Math.hypot(nx - x, ny - y);
      const rr = Math.min(r, l1 / 2, l2 / 2);
      if (rr > 0.5) {
        const a: XY = [x - ((x - px) / l1) * rr, y - ((y - py) / l1) * rr];
        const b: XY = [x + ((nx - x) / l2) * rr, y + ((ny - y) / l2) * rr];
        pts.push([a[0], a[1]]);
        for (let s = 1; s < 8; s++) {
          const t = s / 8;
          const u = 1 - t;
          pts.push([u * u * a[0] + 2 * u * t * x + t * t * b[0], u * u * a[1] + 2 * u * t * y + t * t * b[1]]);
        }
        pts.push([b[0], b[1]]);
        continue;
      }
    }
    pts.push([x, y]);
  }
  const cum = [0];
  for (let i = 1; i < pts.length; i++) cum.push(cum[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]));
  const len = cum[cum.length - 1];
  const at = (u: number): XY => {
    const d = Math.min(Math.max(u, 0), 1) * len;
    let i = 1;
    while (i < cum.length - 1 && cum[i] < d) i++;
    const seg = cum[i] - cum[i - 1] || 1;
    const f = (d - cum[i - 1]) / seg;
    return [pts[i - 1][0] + (pts[i][0] - pts[i - 1][0]) * f, pts[i - 1][1] + (pts[i][1] - pts[i - 1][1]) * f];
  };
  return { len, at };
}
export type Route = ReturnType<typeof route>;

/** power2.inOut, as GSAP eases the flights */
const easeInOut = (r: number) => (r < 0.5 ? 4 * r * r * r : 1 - Math.pow(-2 * r + 2, 3) / 2);

export interface FlightPlan {
  route: Route;
  /** box of the travelling number (right-anchored at the route point) */
  w: number;
  h: number;
}
export interface FlightTiming {
  start: number;
  dur: number;
}

/**
 * Departure times (from 0) for flights taken in the given order. Each starts at least `stagger` after
 * the previous; with `inOrder` it also lands after the previous one. A flyer occupies its start before
 * it departs when `waitsVisible` (the number itself travels) and its end after it lands. A clash pushes
 * the departure back 0.04 s at a time, at most `maxTries` times (then the last try is accepted), so a
 * clash that waiting cannot clear never stalls the scene.
 */
export function planFlights(
  plans: FlightPlan[],
  { speed = 900, minDur = 0.55, maxDur = 1.1, stagger = 0.06, inOrder = true, waitsVisible = true, maxTries = 200 } = {},
): FlightTiming[] {
  const out: FlightTiming[] = [];
  const posAt = (j: number, t: number): XY | null => {
    const { start, dur } = out[j];
    const p = plans[j];
    if (t < start) return waitsVisible ? p.route.at(0) : null;
    if (t >= start + dur) return p.route.at(1);
    return p.route.at(easeInOut((t - start) / dur));
  };
  const clash = (i: number, j: number, t: number) => {
    const a = posAt(i, t);
    const b = posAt(j, t);
    if (!a || !b) return false;
    const ax = a[0] - plans[i].w / 2;
    const bx = b[0] - plans[j].w / 2;
    return Math.abs(ax - bx) < (plans[i].w + plans[j].w) / 2 && Math.abs(a[1] - b[1]) < (plans[i].h + plans[j].h) / 2;
  };
  plans.forEach((p, i) => {
    const dur = Math.min(maxDur, Math.max(minDur, p.route.len / speed));
    let start = i === 0 ? 0 : out[i - 1].start + stagger;
    if (inOrder && i > 0) start = Math.max(start, out[i - 1].start + out[i - 1].dur - dur + 0.03);
    out.push({ start, dur });
    for (let tries = 0; tries < maxTries; tries++) {
      out[i].start = start;
      let bad = false;
      const t0 = Math.min(start, ...out.slice(0, i).map((o) => o.start));
      const t1 = Math.max(start + dur, ...out.slice(0, i).map((o) => o.start + o.dur));
      for (let j = 0; j < i && !bad; j++) {
        for (let t = t0; t <= t1 + 1e-6; t += 1 / 60) {
          const moving = (t > start && t < start + dur) || (t > out[j].start && t < out[j].start + out[j].dur);
          if (moving && clash(i, j, t)) {
            bad = true;
            break;
          }
        }
      }
      if (!bad) break;
      start += 0.04;
    }
  });
  return out;
}

/**
 * Fly a scene-owned flyer <text> along a route: visible only in flight, font size from `size0` to `size1`.
 * `texts` [departure, arrival]: the number is re-printed half-way (e.g. 4 decimals leave the lane, 3 land
 * in a column), so it matches its source as it leaves and its target as it arrives.
 */
export function runFlight(
  tl: gsap.core.Timeline, el: SVGTextElement, r: Route, dur: number, pos: gsap.Position, size0: number, size1: number,
  texts?: readonly [string, string],
) {
  tweenValue(
    tl, 0, 1,
    (u) => {
      if (u <= 0 || u >= 1) {
        el.style.visibility = "hidden";
        return;
      }
      if (texts) el.textContent = u < 0.5 ? texts[0] : texts[1];
      const [x, y] = r.at(u);
      el.setAttribute("transform", `translate(${r3(x)} ${r3(y)})`);
      el.setAttribute("font-size", String(r3(size0 + (size1 - size0) * u)));
      el.style.visibility = "visible";
    },
    { dur, pos, ease: "power2.inOut" },
  );
}

/** The <text> a flight moves (right-anchored, hidden until it flies). */
export function Flyer({ className, text, color }: { className: string; text: string; color: string }) {
  return (
    <text className={className} x={0} y={0} textAnchor="end" dominantBaseline="central" fontFamily={MONO} fontSize={MIN_NUMBER_SIZE} fill={color} style={{ ...NUM_STYLE, visibility: "hidden" }}>
      {text}
    </text>
  );
}

/** Width of a flying number for planFlights. */
export const flyerW = (text: string, size: number) => monoWidth(text, size) + 6;

// ------------------------------------------------------------------ scene 3

const SAMPLE_SIZE = MIN_NOTE_SIZE;
const SAMPLE_MAX = 5;
const RULE_PITCH = 5;
const SWEEP_H = 9;
/** the looked-up row, drawn at the band's height just right of E */
const LANE = { cellW: 66, cellH: 30, size: MIN_NUMBER_SIZE, labelSize: MIN_NUMBER_SIZE };

/** E sits under the columns, at the left. */
function eBox(row: TokenRow) {
  // the name "E" sits 26 left of the box: keep it a full margin from the frame edge
  const x0 = L.marginX;
  const x1 = L.marginX + 194;
  const y0 = Math.round(row.footY + row.noteSize / 2 + 34);
  const y1 = 626;
  return { x0, x1, y0, y1 };
}

export default function S03Lookup({ trace, controls }: SceneProps) {
  const E = trace.embedding;
  const geo = useMemo(() => {
    const row = tokenRow(trace);
    const F = fullLayout(row);
    const V = E.E_shape[0];
    const EB = eBox(row);
    const eRowY = (id: number) => EB.y0 + 4 + (id / V) * (EB.y1 - EB.y0 - 8);
    const focusK = firstReadableShown(trace, row.shown);
    const fi = row.shown[focusK];
    const bandY = eRowY(trace.tokens[fi].id);
    const laneLabel = `E[${trace.tokens[fi].id}] =`;
    const labelW = monoWidth(laneLabel, LANE.labelSize);
    // the focus row as the columns show it: its first row.dims components
    const wf = E.word[fi].first.slice(0, row.dims);
    const rv = rowVectorLayout({ values: wf, cellW: LANE.cellW, cellH: LANE.cellH, digits: DIGITS, ellipsis: true, size: LANE.size });
    const laneX0 = EB.x1 + 12;
    const laneX = laneX0 + labelW + 10;
    const laneCy = Math.min(EB.y1 - LANE.cellH / 2, Math.max(EB.y0 + LANE.cellH / 2, bandY));
    // the row's numbers rise from the lane, run left in the clear band under the columns, and climb into
    // the focus column from below (top entry first, so nothing passes a number that has landed)
    const half = (numberChars(wf, DIGITS) * MONO_EM * LANE.size) / 2;
    const bandFly = (L.columnTopY + row.col.h + laneCy - LANE.cellH / 2) / 2;
    const plans: FlightPlan[] = wf.map((v, j) => {
      const sx = laneX + rv.cellX(j) + half;
      const [tx, ty] = cellAnchor(row, focusK, j);
      const text = fmt(v, DIGITS);
      return {
        route: route([[sx, laneCy], [sx, bandFly], [tx, bandFly], [tx, ty]]),
        w: Math.max(flyerW(text, LANE.size), flyerW(text, row.colSize)),
        h: Math.max(LANE.size, row.colSize) + 3,
      };
    });
    // A number waiting in the lane is not an obstacle: the flyers leave in order, left to right, and each
    // rises from its own cell to the band above the lane before running, so no flyer crosses a waiting
    // number. (Counting the waiting ones made every flight wait out all its retries: a flyer's box is
    // measured at the larger column size, wider than the lane's pitch, so a neighbour that has only begun
    // to rise "clashed" with the next number in its cell, and stage 3 took 45 s.) The retry cap bounds
    // what is left: at most 0.4 s of extra stagger per flight.
    const timing = planFlights(plans, { speed: 1000, minDur: 0.5, maxDur: 1.0, inOrder: true, waitsVisible: false, maxTries: 10 });
    // a few labelled sample rows, clear of each other and of the looked-up row's band
    const inner = EB.x1 - EB.x0 - 12;
    const samples: { id: number; label: string; y: number }[] = [];
    [...E.sample_rows]
      .sort((a, b) => a.id - b.id)
      .forEach((r) => {
        const label = `E[${r.id}] ${pieceText(r.piece)}`;
        const y = eRowY(r.id);
        if (samples.length >= SAMPLE_MAX || monoWidth(label, SAMPLE_SIZE) > inner) return;
        if (Math.abs(y - bandY) < 16) return;
        if (y < EB.y0 + 9 || y > EB.y1 - 9) return;
        if (samples.some((s) => Math.abs(s.y - y) < 18)) return;
        samples.push({ id: r.id, label, y });
      });
    const rules: number[] = [];
    for (let y = EB.y0 + RULE_PITCH / 2; y < EB.y1; y += RULE_PITCH) rules.push(r3(y));
    return { row, F, EB, eRowY, focusK, fi, wf, bandY, laneLabel, laneX0, laneX, laneCy, rv, plans, timing, samples, rules };
  }, [trace, E]);
  const { row, F, EB, eRowY, focusK, fi, wf, bandY, laneLabel, laneX0, laneX, laneCy, rv, plans, timing, samples, rules } = geo;
  const hidden = E.E_shape[1];
  const fTok = trace.tokens[fi];
  const fColor = tokenColor(fi, fTok.is_special);

  const caps = [
    { key: "table", text: `The model keeps a table (E): one row of ${hidden} numbers for every piece in its list.` },
    { key: "select", text: `Id ${fTok.id} picks row ${fTok.id} of E: a list of ${hidden} numbers (a vector).` },
    { key: "every", text: "Every token, the start and end markers <s> and </s> included, gets its row from E." },
    { key: "first8", text: s03LastCaption(trace) },
  ];

  const ref = useSceneTimeline(
    (tl, root) => {
      // Each element's first fadeIn hides it from t = 0, so columns, readouts and E start hidden.
      const say = captionSwitcher(tl, root, "s02");
      const unit = (k: number) => q<SVGGElement>(root, `.unit[data-k="${k}"]`)!;
      const colFrame = (k: number) => qa(unit(k), ".col .vc-bracket");
      // the dots sit under the cells, where the numbers climb in: they appear after
      const foot = (k: number) => qa(unit(k), ".col .vc-ellipsis");
      const cells = (k: number) => qa<SVGGraphicsElement>(unit(k), ".col .vc-cell");
      const sweep = q<SVGRectElement>(root, ".e-sweep")!;
      const eg = q<SVGGElement>(root, ".e-table")!;
      const ticks = qa<SVGLineElement>(root, ".e-tick");
      const layout = (A: typeof F, B: typeof F) => (k: number) => applyLayout(root, row, A, B, k);
      // first frame: the units sit on scene 2's chips
      layout(row.hand, row.hand)(0);
      if (row.hand.s !== 1) {
        // ids keep their size floor, so they do not scale with the chips: scene 2's ids leave before the
        // move and the settled ones appear after it (never two copies of an id on screen)
        fadeOut(tl, qa(root, ".s02-id"), 0.25, 0.1);
        fadeIn(tl, qa(root, ".unit .chip-id"), 0.3, 1.3);
      }

      // ---- beat 1: the table slides in under the row; the chips move to where their columns will fit
      fadeIn(tl, eg, 0.8, 0.3);
      tl.fromTo(eg, { x: -80 }, { x: 0, duration: 1.0, ease: theme.ease.out, immediateRender: false }, 0.3);
      tweenValue(tl, 0, 1, layout(row.hand, F), { dur: 1.0, pos: 0.3 });
      fadeOut(tl, q(root, ".s02-count-copy"), 0.4, 0.3);
      fadeIn(tl, q(root, ".tex-E"), 0.6, 0.9);
      say("table", 0.3);
      fadeIn(tl, qa(root, ".e-sample"), 0.4, 1.3, 0.1);
      tl.addLabel("detail", 3.6);

      // ---- beat 2: one row in detail. The band finds row id, the row slides out of E at the band's
      // height, then each number travels into its place in the column under the chip.
      const fk = focusK;
      say("select", "detail");
      fadeIn(tl, sweep, 0.3, "detail");
      moveTo(tl, sweep, { x: EB.x0 + 1, y: bandY - SWEEP_H / 2 }, 0.6, "detail");
      fadeIn(tl, ticks[fk], 0.2, "detail+=0.55");
      const lane = q<SVGGElement>(root, ".lane")!;
      const lw = laneX + rv.w - laneX0;
      const s0 = (EB.x1 - EB.x0 - 8) / lw;
      const ax0 = EB.x0 + 4;
      fadeIn(tl, lane, 0.2, "detail+=0.7");
      tweenValue(
        tl, 0, 1,
        (k) => {
          const s = s0 + (1 - s0) * k;
          const x = ax0 + (laneX0 - ax0) * k;
          const y = bandY + (laneCy - bandY) * k;
          lane.setAttribute("transform", `translate(${r3(x - s * laneX0)} ${r3(y - s * laneCy)}) scale(${r3(s)})`);
        },
        { dur: 0.9, pos: "detail+=0.7" },
      );
      // the row has left E: the band's job is done (the tick keeps the place)
      fadeOut(tl, sweep, 0.25, "detail+=1.45");
      tl.addLabel("fly", "detail+=1.8");
      fadeIn(tl, colFrame(fk), 0.3, "fly");
      fadeOut(tl, qa(lane, ".lane-label"), 0.3, "fly");
      const src = qa<SVGGraphicsElement>(lane, ".rv-cell");
      const dst = cells(fk);
      const flyers = qa<SVGTextElement>(root, ".flyer3");
      let flyEnd = 0;
      plans.forEach((p, j) => {
        if (!src[j] || !dst[j]) return;
        const { start, dur } = timing[j];
        const t = 0.3 + start;
        fadeOut(tl, src[j], 0, `fly+=${t}`);
        runFlight(tl, flyers[j], p.route, dur, `fly+=${t}`, LANE.size, row.colSize);
        fadeIn(tl, dst[j], 0.01, `fly+=${t + dur}`);
        flyEnd = Math.max(flyEnd, t + dur);
      });
      const lastStart = 0.3 + Math.max(...timing.map((m) => m.start));
      fadeOut(tl, qa(lane, ".rv-bracket, .rv-ellipsis"), 0.3, `fly+=${lastStart + 0.1}`);
      fadeIn(tl, foot(fk), 0.3, `fly+=${flyEnd}`);
      tl.addLabel("rest", `fly+=${flyEnd + 0.3}`);

      // ---- beat 3: every other visible token's row leaves E as a slab, runs right under the columns and
      // rises into its own column (it never passes over another column); the slab is gone when the numbers show
      say("every", "rest");
      fadeOut(tl, qa(root, ".e-sample"), 0.3, "rest");
      const others = row.shown.map((_, k) => k).filter((k) => k !== fk);
      const RISE = 0.35;
      let lastLand = 0;
      others.forEach((k, m) => {
        const slab = q<SVGRectElement>(root, `.slab[data-k="${k}"]`)!;
        const y = eRowY(trace.tokens[row.shown[k]].id) - SWEEP_H / 2;
        const xa = EB.x0 + 1;
        const wa = EB.x1 - EB.x0 - 2;
        const xb = row.cx[k] - row.col.w / 2;
        const run = Math.min(0.6, Math.max(0.3, Math.abs(xb - xa) / 1800));
        const t = 0.15 + (m < 3 ? m * 0.35 : 0.7 + (m - 2) * 0.15);
        fadeIn(tl, ticks[k], 0.15, `rest+=${t}`);
        fadeIn(tl, slab, 0.1, `rest+=${t}`);
        tweenValue(tl, 0, 1, (u) => {
          slab.setAttribute("x", String(r3(xa + (xb - xa) * u)));
          slab.setAttribute("width", String(r3(wa + (row.col.w - wa) * u)));
          slab.setAttribute("y", String(r3(y)));
          slab.setAttribute("height", String(SWEEP_H));
        }, { dur: run, pos: `rest+=${t + 0.05}`, ease: theme.ease.inOut });
        tweenValue(tl, 0, 1, (u) => {
          slab.setAttribute("x", String(r3(xb)));
          slab.setAttribute("width", String(r3(row.col.w)));
          slab.setAttribute("y", String(r3(y + (L.columnTopY - y) * u)));
          slab.setAttribute("height", String(r3(SWEEP_H + (row.col.h - SWEEP_H) * u)));
        }, { dur: RISE, pos: `rest+=${t + 0.05 + run}`, ease: theme.ease.out });
        const land = t + 0.05 + run + RISE;
        fadeOut(tl, slab, 0.12, `rest+=${land}`);
        fadeIn(tl, [...colFrame(k), ...foot(k)], 0.2, `rest+=${land}`);
        fadeIn(tl, cells(k), 0.2, `rest+=${land}`);
        lastLand = Math.max(lastLand, land);
      });
      tl.addLabel("settle", `rest+=${Math.max(lastLand + 0.3, 3.3)}`);

      // ---- beat 4: the table leaves (the caption says why); the rule and the sizes
      say("first8", "settle");
      fadeOut(tl, eg, 0.6, "settle");
      tl.to(eg, { x: -120, duration: 0.8, ease: theme.ease.in }, "settle");
      fadeOut(tl, q(root, ".tex-E"), 0.4, "settle+=0.3");
      fadeIn(tl, q(root, ".tex-rule"), 0.6, "settle+=0.6");
      holdBeat(tl, 1.6);
    },
    [trace],
    controls,
  );

  return (
    <Scene ref={ref} aria-label="Embedding lookup">
      {/* scene 2's last frame: its token count, which gives way to the formula */}
      {s02CountLabel(trace) && (
        <Label className="s02-count-copy" x={L.W - L.marginX} y={L.formulaY} text={s02CountLabel(trace)!} anchor="end" size={Math.max(MIN_NOTE_SIZE, 17)} color={theme.textDim} />
      )}
      <Tex className="tex-E" x={L.W - L.marginX} y={L.formulaY} tex={`E \\in \\mathbb{R}^{${E.E_shape[0]} \\times ${E.E_shape[1]}}`} anchor="end" size={22} />
      <Tex className="tex-rule" x={L.W - L.marginX} y={L.formulaY} tex={`x_t = E[\\mathrm{id}_t]`} anchor="end" size={22} />

      <g className="e-table">
        <Tex className="e-name" x={EB.x0 - 26} y={(EB.y0 + EB.y1) / 2} tex="E" size={22} />
        {/* one faint rule every few units: a table far too tall to print, 50,265 rows */}
        <path
          d={rules.map((y) => `M ${EB.x0} ${y} H ${EB.x1}`).join(" ")}
          stroke={theme.textDim}
          strokeOpacity={0.2}
          strokeWidth={1}
          fill="none"
        />
        <rect className="e-frame" x={EB.x0} y={EB.y0} width={EB.x1 - EB.x0} height={EB.y1 - EB.y0} fill="none" stroke={theme.textDim} strokeWidth={2} />
        {samples.map((r) => (
          <text
            key={r.id}
            className="e-sample"
            x={EB.x0 + 6}
            y={r.y}
            dominantBaseline="central"
            fontFamily={MONO}
            fontSize={SAMPLE_SIZE}
            fill={theme.textDim}
            style={{ ...NUM_STYLE, ...KNOCKOUT, whiteSpace: "pre" }}
          >
            {r.label}
          </text>
        ))}
        <Highlight className="e-sweep" x={EB.x0 + 1} y={EB.y0 + 1} w={EB.x1 - EB.x0 - 2} h={SWEEP_H} color={role.follow} opacity={0.3} />
        {row.shown.map((i, k) => {
          const y = r3(eRowY(trace.tokens[i].id));
          return (
            <line key={k} className="e-tick" data-k={k} x1={EB.x0 - 12} x2={EB.x0 - 3} y1={y} y2={y} stroke={tokenColor(i, trace.tokens[i].is_special)} strokeWidth={2} />
          );
        })}
      </g>

      {row.shown.map((i, k) => (
        <TokenUnit key={k} trace={trace} row={row} k={k} values={E.word[i].first} norm={E.word[i].norm} prefixes={[]} />
      ))}
      <RowEllipsis row={row} />
      {row.hand.s !== 1 && row.chip2.showIds &&
        row.shown.map((i, k) => {
          const t = trace.tokens[i];
          const c = tokenChipLayout({ ...pieceView(trace, i), size: row.chip2.size, id: t.id });
          return (
            <text key={k} className="s02-id" x={r3(row.chip2.left[k] + c.w / 2)} y={r3(L.chipRowY + c.idY)} textAnchor="middle" dominantBaseline="central" fontFamily={MONO} fontSize={c.idSize} fill={theme.textDim} style={NUM_STYLE}>
              {fmt(t.id, 0)}
            </text>
          );
        })}

      {row.shown.map((i, k) => {
        if (k === focusK) return null;
        const y = eRowY(trace.tokens[i].id);
        const c = tokenColor(i, trace.tokens[i].is_special);
        return (
          <rect key={k} className="slab" data-k={k} x={EB.x0 + 1} y={r3(y - SWEEP_H / 2)} width={EB.x1 - EB.x0 - 2} height={SWEEP_H} fill={c} fillOpacity={0.18} stroke={c} strokeWidth={1.5} />
        );
      })}

      <g className="lane">
        <Label className="lane-label" x={laneX0} y={laneCy} text={laneLabel} anchor="start" mono size={LANE.labelSize} color={fColor} />
        <RowVector x={laneX} y={laneCy - LANE.cellH / 2} values={wf} cellW={LANE.cellW} cellH={LANE.cellH} size={LANE.size} digits={DIGITS} ellipsis color={fColor} />
      </g>
      {wf.map((v, j) => (
        <Flyer key={j} className="flyer3" text={fmt(v, DIGITS)} color={fColor} />
      ))}

      {/* scene 2's last caption is up in the first frame and gives way to the first caption here */}
      <Caption className="cap" data-key="s02" text={s02LastCaption(trace)} y={L.captionY} />
      {caps.map((c) => (
        <Caption key={c.key} className="cap" data-key={c.key} text={c.text} y={L.captionY} />
      ))}
    </Scene>
  );
}
