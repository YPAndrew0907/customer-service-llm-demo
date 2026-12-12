// Scene 8: the emotion head. x (768) -> dense + tanh -> h -> one row of W2 per label -> z (28)
// -> sigmoid per label -> p (28) -> threshold. Choreography: docs/SCENES.md, section 8.
import gsap from "gsap";
import { useMemo } from "react";
import type { Trace } from "../types/trace";
import { drawPath, fadeIn, fadeOut, flyClone, holdBeat, moveTo, recolor, setNumber, tweenNumber, tweenValue } from "../viz/anim";
import {
  Bracket, Caption, cls, KNOCKOUT, Curve, DecimalNumber, GuideLines, Highlight, Label, Matrix, matrixLayout, MONO, MONO_EM,
  monoWidth, NUM_STYLE, numberChars, NumberPlane, planeMapper, Scene, setGuideLines, Tex, translate, UI, uiWidthEstimate,
  VectorColumn, vectorColumnLayout, type PlaneSpec,
} from "../viz/primitives";
import { Dots } from "../viz/primitives/Dots";
import { fmt, role, theme } from "../viz/theme";
import { useSceneTimeline } from "../viz/timeline";
import { L } from "./layout";
import { looksEnglish } from "./pieces";
import { sigmoid } from "./shared";
import type { SceneProps } from "./types";

// ------------------------------------------------------------------ local primitive: matrix with interior ⋮ rows

/** Row centres for a subset of matrix rows (model indices `idx`, ascending), with a short ⋮ row wherever indices skip. */
function gapLayout(idx: readonly number[], cellH: number, gapH: number) {
  const ys: number[] = [];
  const gaps: number[] = [];
  let y = 0;
  idx.forEach((r, i) => {
    if (i > 0 && r - idx[i - 1] > 1) {
      gaps.push(y + gapH / 2);
      y += gapH;
    }
    ys.push(y + cellH / 2);
    y += cellH;
  });
  return { ys, gaps, h: y };
}

interface GappedMatrixProps {
  x: number;
  y: number;
  rows: readonly (readonly number[])[];
  /** model row index of each shown row; a ⋮ row is drawn between non-consecutive indices */
  idx: readonly number[];
  rowLabels?: readonly string[];
  labelSide?: "left" | "right";
  highlightRow?: number;
  cellW?: number;
  cellH: number;
  gapH: number;
  digits: number;
  size: number;
  color?: string;
  ellipsisCols?: boolean;
  labelTex?: string;
  footnote?: string;
  className?: string;
}

/**
 * Like Matrix, but shows chosen rows of a tall matrix with ⋮ rows between the gaps (slide-8b style:
 * the first row, the rows that matter, the last row). Root `<g class="gm">` at translate(x, y).
 * Parts: `.gm-cell[data-row][data-col]`, `.gm-rowlabel[data-row]`, `.gm-gap`, `.gm-hdots`,
 * `.gm-bracket`, `.gm-label`, `.gm-footnote`.
 */
function GappedMatrix({
  x, y, rows, idx, rowLabels, labelSide = "left", highlightRow, cellW = 60, cellH, gapH, digits, size, color = theme.text,
  ellipsisCols = false, labelTex, footnote, className,
}: GappedMatrixProps) {
  const ML = matrixLayout({ rows, cellW, cellH, digits, ellipsisCols, size });
  const G = gapLayout(idx, cellH, gapH);
  const half = (numberChars(rows.flat(), digits) * MONO_EM * size) / 2;
  const nCols = ML.nCols + (ellipsisCols ? 1 : 0);
  return (
    <g className={cls("gm", className)} transform={translate(x, y)}>
      <Bracket className="gm-bracket" x={0} y={0} h={G.h} side="left" color={color} />
      <Bracket className="gm-bracket" x={ML.w} y={0} h={G.h} side="right" color={color} />
      {rows.map((row, i) =>
        row.map((v, j) => (
          <text
            key={`${i}-${j}`}
            className="gm-cell"
            data-row={i}
            data-col={j}
            data-value={v}
            data-digits={digits}
            data-signed={0}
            x={ML.cellX(j) + half}
            y={G.ys[i]}
            textAnchor="end"
            dominantBaseline="central"
            fontFamily={MONO}
            fontSize={size}
            fill={color}
            style={NUM_STYLE}
          >
            {fmt(v, digits)}
          </text>
        )),
      )}
      {ellipsisCols &&
        rows.map((_, i) => <Dots key={i} className="gm-hdots" kind="h" cx={ML.cellX(ML.nCols)} cy={G.ys[i]} size={size} color={color} />)}
      {G.gaps.map((gy, g) => (
        <g key={g} className="gm-gap">
          {Array.from({ length: nCols }, (_, j) => (
            <Dots key={j} kind={j === ML.nCols ? "d" : "v"} cx={ML.cellX(j)} cy={gy} size={size * 0.8} color={color} />
          ))}
        </g>
      ))}
      {rowLabels?.map((t, i) => (
        <Label
          key={i}
          className="gm-rowlabel"
          data-row={i}
          x={labelSide === "left" ? -14 : ML.w + 14}
          y={G.ys[i]}
          text={t}
          anchor={labelSide === "left" ? "end" : "start"}
          mono
          size={theme.size.small}
          color={i === highlightRow ? role.follow : theme.textDim}
        />
      ))}
      {labelTex && <Tex className="gm-label" x={ML.w / 2} y={-26} tex={labelTex} color={color} />}
      {footnote && <Label className="gm-footnote" x={ML.w / 2} y={G.h + 22} text={footnote} size={theme.size.small} color={theme.textDim} />}
    </g>
  );
}

// ------------------------------------------------------------------ local primitive: the 28 probabilities

interface ChartGeom {
  x0: number;
  x1: number;
  top: number;
  base: number;
  pMax: number;
  nTop: number;
  stagger: boolean;
  cx: (rank: number) => number;
  barW: (rank: number) => number;
  y: (p: number) => number;
  ticks: number[];
  tailX0: number;
  tailX1: number;
}

/** Bars sorted by p: the first `nTop` wide with horizontal names, the rest narrow under one dim note. */
function chartGeom(order: readonly { p: number }[], nTopMax: number, labels: readonly string[]): ChartGeom {
  const x0 = 150;
  const x1 = 1160;
  const top = 160;
  const base = 440;
  const n = order.length;
  const nTop = Math.min(nTopMax, n);
  const maxP = Math.max(...order.map((o) => o.p));
  const pMax = Math.max(0.6, Math.ceil(maxP * 10) / 10);
  const tailSlot = 10;
  const groupGap = n > nTop ? 28 : 0;
  const slot = (x1 - x0 - (n - nTop) * tailSlot - groupGap) / nTop;
  const cx = (r: number) => (r < nTop ? x0 + (r + 0.5) * slot : x0 + nTop * slot + groupGap + (r - nTop + 0.5) * tailSlot);
  const widths = labels.slice(0, nTop).map((t) => uiWidthEstimate(t, LABEL_SIZE));
  const stagger = widths.some((w, i) => i > 0 && (w + widths[i - 1]) / 2 > slot - 8);
  const ticks: number[] = [];
  for (let v = 0; v <= pMax + 1e-9; v += 0.25) ticks.push(Math.round(v * 100) / 100);
  return {
    x0, x1, top, base, pMax, nTop, stagger, cx, ticks,
    barW: (r) => (r < nTop ? 44 : 6),
    y: (p) => base - (p / pMax) * (base - top),
    tailX0: cx(nTop) - tailSlot / 2,
    tailX1: cx(n - 1) + tailSlot / 2,
  };
}

const LABEL_SIZE = 16;

// ------------------------------------------------------------------ data + layout (all numbers from the trace)

const CH = 26; // row height of every matrix / column in this scene
const GAP_H = 18; // height of an interior ⋮ row
const SM = 15; // matrix number size
const SV = 16; // column number size
const Y2 = 214; // top of the dense-step row
const Y3 = 196; // top of the out_proj row
/** The number as the screen prints it, so worked arithmetic uses the printed factors. */
const shown = (v: number, d: number) => Number(fmt(v, d).replace("−", "-"));
const NTOP = 8; // bars named in the chart
const W4 = 4; // decimals of the worked dot-product row (it must add up digit by digit)

const round4 = (v: number) => Math.round(v * 1e4) / 1e4;

// the verdict caption (c5b), carried onto the first beat of stage 9 (exported so S09Prompt can import it and the two cannot drift)
export function emotionVerdict(e: Trace["emotion"]): string {
  const one = e.selected.length === 1;
  return e.selected.length === 0
    ? `None reaches the ${e.threshold} line, so no label is selected; the strongest one still picks the tone.`
    : `${e.selected.join(", ")} ${one ? "reaches" : "reach"} the ${e.threshold} line; the strongest emotion picks the tone rule.`;
}

function model(trace: Trace) {
  const e = trace.emotion;
  const n = e.labels.length;
  const dims = e.dense.W_first.length;
  const hidden = e.out_proj.W_shape[1];
  const ps = e.partial_sums[0];
  const k = e.labels.indexOf(ps.label);
  const top3 = e.top.slice(0, 3).map((t) => ({ ...t, idx: e.labels.indexOf(t.label) }));
  const idx = Array.from(new Set([0, k, ...top3.map((t) => t.idx), n - 1])).sort((a, b) => a - b);
  const rk = idx.indexOf(k);
  // each product is the product of the factors as printed (W and h at 3 decimals), rounded to the 4
  // decimals the row prints, so a viewer can check every line; the "760 more" is what is left of z
  // after those terms and the bias, and absorbs the rounding
  const terms = ps.terms.map((_, j) => round4(shown(e.out_proj.W_first[k][j], 3) * shown(e.dense.out.first[j], 3)));
  const cum: number[] = [];
  let s = 0;
  for (const t of terms) cum.push((s = round4(s + t)));
  const rest = round4(ps.z - ps.bias - s);
  const afterRest = round4(s + rest);

  // dense step: W1 × x + b1 = pre -> tanh -> h
  const xv = e.cls.first;
  const pre = e.dense.pre_first;
  const hv = e.dense.out.first;
  const M1 = matrixLayout({ rows: e.dense.W_first, cellW: 60, cellH: CH, digits: 3, ellipsisRows: true, ellipsisCols: true, size: SM });
  const VX = vectorColumnLayout({ values: xv, cellH: CH, digits: 3, ellipsis: true, size: SV });
  const VB = vectorColumnLayout({ values: e.dense.b_first, cellH: CH, digits: 3, ellipsis: true, size: SV });
  const VH = vectorColumnLayout({ values: pre, cellH: CH, digits: 3, ellipsis: true, size: SV });
  const OP = 40;
  const w1X = L.marginX + 40;
  const x2X = w1X + M1.w + OP;
  const b1X = x2X + VX.w + OP;
  const h2X = b1X + VB.w + OP;

  // out_proj step: W2 rows (first, top 3, last); h lies down as a row under W2's columns, the products
  // appear under their two factors and run into the sum on the right, which then rises into z
  const w2Rows = idx.map((i) => e.out_proj.W_first[i]);
  const M2 = matrixLayout({ rows: w2Rows, cellW: 60, cellH: CH, digits: 3, ellipsisCols: true, size: SM });
  const G2 = gapLayout(idx, CH, GAP_H);
  const labelW = Math.max(...idx.map((i) => monoWidth(e.labels[i], theme.size.small)));
  const w2X = L.marginX + labelW + 14;
  const z3X = w2X + M2.w + 28 + VH.w + 48;
  const zRows = idx.map((i) => [e.z[i]]);
  const MZ = matrixLayout({ rows: zRows, cellW: 60, cellH: CH, digits: 3, size: SV });
  const HY = Y3 + G2.h + 62; // the h row
  const PY = HY + 40; // the products row
  const colX = (j: number) => w2X + M2.cellX(j); // centre of W2's column j (and of h_j, product j)
  const pitch = M2.cellX(1) - M2.cellX(0);
  const hRight = (j: number) => colX(j) + (numberChars(hv, 3) * MONO_EM * SM) / 2; // right edge of h_j in the row
  const restX = colX(dims);
  const zCx = z3X + MZ.w / 2;
  const biasX = (restX + zCx) / 2;

  // sigmoid plane; the z column moves to w2X with its names on the left, so z values leave it to the right
  const R = Math.max(8, Math.ceil(Math.max(...top3.map((t) => Math.abs(t.z)))));
  const plane: PlaneSpec = { x: 384, y: 152, w: 816, h: 372, xRange: [-R, R], yRange: [0, 1] };
  const z4X = w2X;

  // all 28 probabilities, sorted by p
  const order = e.p.map((p, i) => ({ p, i })).sort((a, b) => b.p - a.p);
  const C = chartGeom(order, NTOP, order.map((o) => e.labels[o.i]));
  const sumP = e.p.reduce((a, b) => a + b, 0);

  const caps = {
    // c1, c3, c4: one caption on two lines each
    c1: ["A hidden layer multiplies x (the <s> vector) by W₁, adds b₁,", "and squashes each number into (−1, 1): that is h."],
    c3: ["For each emotion, multiply its row of W₂ by h,", "add the terms and a bias, and you have its score z."],
    c4: ["The S-curve, a sigmoid, turns each score into its own probability;", "they need not add up to 1."],
    c5a: top3.map((t) => `${t.label} ${fmt(t.p, 3)}`).join(" · "),
    // under the top three, for a message the English-trained model cannot really read
    c5note: looksEnglish(trace) ? null : "The model was trained on English, so these scores say little about a message in another language.",
    c5b: emotionVerdict(e),
  };

  return {
    e, n, dims, hidden, ps, k, top3, idx, rk, terms, cum, rest, afterRest, xv, pre, hv, M1, VX, VB, VH, w1X, x2X, b1X, h2X,
    w2Rows, M2, G2, w2X, z3X, zRows, MZ, HY, PY, colX, pitch, hRight, restX, zCx, biasX, plane, z4X, order, C, sumP, caps,
    layers: trace.layers.length,
  };
}

type Model = ReturnType<typeof model>;

// ------------------------------------------------------------------ timeline

function q<T extends Element = SVGGraphicsElement>(root: ParentNode, sel: string): T {
  const el = root.querySelector(sel);
  if (!el) throw new Error(`S08Emotion: no element matches ${sel}`);
  return el as T;
}
function qa<T extends Element = SVGGraphicsElement>(root: ParentNode, sel: string): T[] {
  return Array.from(root.querySelectorAll(sel)) as T[];
}

/** Show `el` the instant a flying clone of its value lands on it (never two copies at once). */
function land(tl: gsap.core.Timeline, el: Element | Element[], at: gsap.Position) {
  fadeIn(tl, el, 0.01, at);
}

const quad = (a: number, c: number, b: number, s: number) => (1 - s) * (1 - s) * a + 2 * s * (1 - s) * c + s * s * b;
const cubic = (a: number, b: number, c: number, d: number, s: number) =>
  (1 - s) ** 3 * a + 3 * (1 - s) ** 2 * s * b + 3 * (1 - s) * s * s * c + s ** 3 * d;

/**
 * A worked-row term merging into the running sum. `fly` is a hidden copy drawn at the term's slot.
 * The slot stays empty until the copy has cleared it (never two copies overlapping); the copy travels
 * in the band just above the row and dissolves before it reaches the sum (it is gone 72 units short,
 * so it never prints over the sum); in the landing frame the sum shows its new value.
 */
function mergeInto(
  tl: gsap.core.Timeline, fly: SVGGraphicsElement, slot: SVGElement, total: Element,
  from: [number, number], to: [number, number], before: number, after: number, dur: number, at: number,
) {
  const lift = 26;
  const cx = (from[0] + to[0]) / 2;
  const cy = from[1] - lift;
  const CLEAR = 72; // a 4-decimal number is about 63 units wide
  const render = (s: number) => {
    const flying = s > 0 && s < 1;
    const x = quad(from[0], cx, to[0], s);
    const y = quad(from[1], cy, to[1], s);
    const left = Math.hypot(to[0] - x, to[1] - y);
    slot.style.visibility = flying && Math.hypot(x - from[0], y - from[1]) < CLEAR ? "hidden" : "visible";
    // the sum takes the term in the frame the copy dissolves (never an in-between number)
    setNumber(total, s >= 1 || (flying && left < CLEAR) ? after : before, W4);
    if (!flying || left < CLEAR) {
      fly.style.visibility = "hidden";
      return;
    }
    fly.setAttribute("transform", `translate(${(x - from[0]).toFixed(2)} ${(y - from[1]).toFixed(2)})`);
    fly.style.opacity = String(Math.min(1, (left - CLEAR) / 60));
    fly.style.visibility = "visible";
  };
  fly.style.visibility = "hidden"; // state before the flight, also after a rebuild
  slot.style.visibility = "visible";
  tweenValue(tl, 0, 1, render, { dur, pos: at });
}

function build(tl: gsap.core.Timeline, root: SVGSVGElement, m: Model) {
  const { rk, cum, afterRest, plane, C } = m;
  const map = planeMapper(plane);
  const drawBrackets = (g: Element, dur: number, pos?: gsap.Position) =>
    qa<SVGGeometryElement>(g, ".vc-bracket, .mx-bracket, .gm-bracket").forEach((b, i) => drawPath(tl, b, dur, i === 0 ? pos : "<"));

  // ---------------- beats 1-2, brisk: x, then W1 × x + b1 = pre (held), then tanh
  const xg = q(root, ".xgroup");
  drawBrackets(xg, 0.4, 0.1);
  fadeIn(tl, qa(xg, ".vc-cell, .vc-ellipsis"), 0.25, 0.2, 0.03);
  fadeIn(tl, qa(xg, ".vc-label, .vc-footnote, .xsub"), 0.35, 0.3);
  fadeIn(tl, q(root, ".c1"), 0.45, 0.3);
  fadeIn(tl, q(root, ".f2"), 0.4, 0.3);
  tl.addLabel("dense", 0.35);
  const w1 = q(root, ".w1");
  drawBrackets(w1, 0.4, "dense");
  fadeIn(tl, qa(w1, ".mx-cell"), 0.25, "dense+=0.1", 0.004);
  fadeIn(tl, qa(w1, ".mx-ellipsis, .mx-label, .mx-footnote"), 0.3, "dense+=0.25");
  fadeIn(tl, q(root, ".op-times"), 0.3, "dense+=0.2");
  const b1 = q(root, ".b1group");
  fadeIn(tl, q(root, ".op-plus"), 0.3, "dense+=0.3");
  drawBrackets(b1, 0.35, "dense+=0.3");
  fadeIn(tl, qa(b1, ".vc-cell, .vc-ellipsis, .vc-label, .vc-footnote"), 0.3, "dense+=0.35", 0.02);
  const hg = q(root, ".hgroup");
  fadeIn(tl, q(root, ".op-eq2"), 0.3, "dense+=0.45");
  drawBrackets(hg, 0.35, "dense+=0.45");
  fadeIn(tl, qa(hg, ".prelabel, .vc-footnote"), 0.3, "dense+=0.55");
  // row i of W1 meets all of x, adds b1[i], and gives pre[i]
  const band1 = q(root, ".band-w1");
  const band2 = q(root, ".band-bh");
  const xhl = q(root, ".xhl");
  tl.addLabel("sweep", "dense+=0.7");
  fadeIn(tl, [band1, band2, xhl], 0.2, "sweep");
  const hcells = qa(hg, ".vc-cell");
  const ROW = 0.085;
  hcells.forEach((c, i) => {
    if (i > 0) {
      moveTo(tl, band1, { x: m.w1X + m.M1.rowBand(i).x, y: Y2 + i * CH }, 0.07, `sweep+=${0.2 + i * ROW}`);
      moveTo(tl, band2, { x: m.b1X - 4, y: Y2 + i * CH }, 0.07, `sweep+=${0.2 + i * ROW}`);
    }
    fadeIn(tl, c, 0.1, `sweep+=${0.27 + i * ROW}`);
  });
  fadeIn(tl, q(hg, ".vc-ellipsis"), 0.2, ">");
  fadeOut(tl, [band1, band2, xhl], 0.3, "<");
  // the pre column is held for a beat, then tanh squashes each entry in place
  tl.addLabel("tanh", ">+=0.6");
  const icon = q(root, ".tanh-icon");
  fadeIn(tl, qa(icon, ".np, .tanh-label"), 0.3, "tanh");
  drawPath(tl, q<SVGGeometryElement>(icon, ".curve"), 0.4, "tanh+=0.05");
  hcells.forEach((c, i) => tweenNumber(tl, c, m.pre[i], m.hv[i], { digits: 3, dur: 0.65, pos: "tanh+=0.35" }));
  recolor(tl, [...hcells, ...qa(hg, ".vc-bracket, .vc-ellipsis")], role.base, 0.65, "tanh+=0.35");
  fadeOut(tl, q(hg, ".prelabel"), 0.25, "tanh+=0.6");
  fadeIn(tl, q(hg, ".hlabel"), 0.3, "tanh+=0.8");

  // ---------------- beat 3: z_k = W2[k] · h + b_k, accumulated term by term
  tl.addLabel("proj", "tanh+=1.2");
  fadeOut(tl, [q(root, ".c1"), q(root, ".f2")], 0.3, "proj");
  fadeOut(tl, [w1, xg, b1, icon, ...qa(root, ".op2")], 0.4, "proj");
  // h lies down: its column turns into a row under W2's columns (rotating while its spacing opens up,
  // so no two numbers ever overlap on the way)
  fadeOut(tl, qa(hg, ".vc-bracket, .vc-ellipsis, .vc-footnote, .hlabel"), 0.25, "proj");
  const c0: [number, number] = [m.h2X + m.VH.textRight, Y2 + m.VH.cellY(0)];
  const r0: [number, number] = [m.hRight(0), m.HY];
  const transpose = (f: number) => {
    const th = (f * Math.PI) / 2;
    const d = CH + (m.pitch - CH) * Math.min(1, f / 0.6);
    const px = c0[0] + (r0[0] - c0[0]) * f;
    const py = c0[1] + (r0[1] - c0[1]) * f;
    hcells.forEach((c, j) => {
      const x = px + j * d * Math.sin(th) - (m.h2X + m.VH.textRight);
      const y = py + j * d * Math.cos(th) - (Y2 + m.VH.cellY(j));
      c.setAttribute("transform", f <= 0 ? "" : `translate(${x.toFixed(2)} ${y.toFixed(2)})`);
      c.setAttribute("font-size", String(SV + (SM - SV) * f));
    });
  };
  transpose(0);
  tweenValue(tl, 0, 1, transpose, { dur: 1.0, pos: "proj+=0.25" });
  fadeIn(tl, qa(root, ".hrow-label, .hrow-dots"), 0.3, "proj+=1.1");
  fadeIn(tl, q(root, ".f3"), 0.4, "proj+=0.5");
  fadeIn(tl, q(root, ".c3"), 0.45, "proj+=0.6");
  const w2 = q(root, ".w2");
  drawBrackets(w2, 0.45, "proj+=0.9");
  fadeIn(tl, qa(w2, ".gm-cell"), 0.25, "proj+=1.0", 0.006);
  fadeIn(tl, qa(w2, ".gm-rowlabel, .gm-gap, .gm-hdots, .gm-label, .gm-footnote"), 0.3, "proj+=1.15");
  const zc = q(root, ".zcol");
  drawBrackets(zc, 0.35, "proj+=1.2");
  fadeIn(tl, q(zc, ".gm-label"), 0.3, "proj+=1.3");
  // the followed label's row lights up; the other rows step back
  tl.addLabel("row", "proj+=1.45");
  const wrow = qa(w2, `.gm-cell[data-row="${rk}"]`);
  fadeIn(tl, q(root, ".band-w2"), 0.3, "row");
  tl.to([...wrow, q(w2, `.gm-rowlabel[data-row="${rk}"]`)], { fill: role.follow, duration: 0.3 }, "row");
  tl.to(qa(w2, `.gm-cell:not([data-row="${rk}"]), .gm-rowlabel:not([data-row="${rk}"])`), { opacity: 0.3, duration: 0.3 }, "row");
  const total = q(root, ".total");
  setNumber(total, 0, W4);
  fadeIn(tl, [total, q(root, ".total-label"), q(root, ".prod-label")], 0.3, "row+=0.2");
  // column j: W2[k, j] above h_j; their product appears under them, then runs into the sum
  const band = q(root, ".band-col");
  const bandY = Y3 + m.G2.ys[rk] - CH / 2;
  const flyers = qa(root, ".fly");
  let t = 0.4;
  m.terms.forEach((_, j) => {
    const slow = j < 2;
    const hc = hcells[j];
    const prod = q<SVGElement>(root, `.prod[data-j="${j}"]`);
    if (j === 0) fadeIn(tl, band, 0.25, `row+=${t}`);
    else moveTo(tl, band, { x: m.colX(j) - m.pitch / 2 + 3, y: bandY }, 0.2, `row+=${t}`);
    tl.to(hc, { fill: theme.white, duration: 0.12 }, `row+=${t + 0.1}`);
    fadeIn(tl, prod, 0.2, `row+=${t + (slow ? 0.35 : 0.15)}`);
    tl.to(hc, { fill: role.base, duration: 0.2 }, `row+=${t + (slow ? 0.7 : 0.35)}`);
    const fd = slow ? 0.6 : 0.4;
    const fs = t + (slow ? 0.7 : 0.3);
    const at = tl.labels.row + fs;
    mergeInto(tl, flyers[j], prod, total, [m.colX(j), m.PY], [m.zCx, m.PY], j === 0 ? 0 : cum[j - 1], cum[j], fd, at);
    t += slow ? 0.9 : 0.4; // the next product appears only once this copy is well past its slot
  });
  t += 0.45;
  fadeOut(tl, band, 0.3, `row+=${t - 0.35}`);
  // the other 760 products, then the bias
  const rest = q<SVGElement>(root, ".rest");
  fadeIn(tl, [rest, q(root, ".rest-label")], 0.25, `row+=${t}`);
  mergeInto(tl, flyers[m.dims], rest, total, [m.restX, m.PY], [m.zCx, m.PY], cum[cum.length - 1], afterRest, 0.5, tl.labels.row + t + 0.35);
  t += 0.9;
  const bias = q<SVGElement>(root, ".bias");
  fadeIn(tl, [bias, q(root, ".bias-label")], 0.25, `row+=${t}`);
  mergeInto(tl, flyers[m.dims + 1], bias, total, [m.biasX, m.PY], [m.zCx, m.PY], afterRest, m.ps.z, 0.45, tl.labels.row + t + 0.35);
  t += 0.95;
  // the score itself rises into z (the cells below it are still empty); the running sum is gone when it leaves
  const zcells = qa(zc, ".gm-cell");
  tl.to(total, { fill: role.follow, duration: 0.2 }, `row+=${t}`);
  flyClone(tl, total, zcells[rk], root, 0.6, `row+=${t + 0.2}`);
  tl.set(total, { opacity: 0 }, `row+=${t + 0.2}`);
  fadeOut(tl, q(root, ".total-label"), 0.3, `row+=${t + 0.2}`);
  tl.set(zcells[rk], { fill: role.follow }, `row+=${t + 0.8}`);
  land(tl, zcells[rk], `row+=${t + 0.8}`);
  fadeIn(tl, zcells.filter((_, i) => i !== rk), 0.25, `row+=${t + 0.95}`, 0.08);
  fadeIn(tl, qa(zc, ".gm-gap, .gm-footnote"), 0.3, `row+=${t + 0.95}`);
  holdBeat(tl, 0.4);

  // ---------------- beat 4: sigmoid, one per label
  tl.addLabel("sig");
  fadeOut(tl, [q(root, ".c3"), q(root, ".f3")], 0.3, "sig");
  fadeOut(tl, [w2, hg, q(root, ".band-w2"), ...qa(root, ".acc")], 0.4, "sig");
  moveTo(tl, zc, { x: m.z4X, y: Y3 }, 0.8, "sig+=0.3");
  fadeIn(tl, qa(zc, ".gm-rowlabel"), 0.4, "sig+=0.9");
  const np = q(root, ".sig-plane");
  fadeIn(tl, q(np, ".np-grid"), 0.4, "sig+=0.9");
  qa<SVGGeometryElement>(np, ".np-axis").forEach((a) => drawPath(tl, a, 0.5, "sig+=0.9"));
  fadeIn(tl, qa(np, ".np-tick, .np-label"), 0.4, "sig+=1.1");
  drawPath(tl, q<SVGGeometryElement>(root, ".sig-curve"), 0.8, "sig+=1.1");
  fadeIn(tl, q(root, ".f4"), 0.4, "sig+=0.6");
  fadeIn(tl, q(root, ".c4"), 0.45, "sig+=0.7");
  // each z leaves its cell for its place on the z axis (a mark); then a dot rises straight up from
  // that mark to the curve. The legend prints the trace's own z (when the mark lands) and p (when the
  // dot reaches the curve), so every stage shows the same stored numbers
  const s0 = 1.6;
  m.top3.forEach((tp, i) => {
    const slow = i === 0;
    const zcell = zcells[m.idx.indexOf(tp.idx)];
    const g = q(root, `.guides[data-i="${i}"]`);
    const zk = m.e.z[tp.idx];
    const pk = m.e.p[tp.idx];
    if (!slow) gsap.set(q(g, ".guide-y"), { opacity: 0 }); // only the followed label draws its p guide
    // the other two: both copies fly (0.25 s apart), then both dots ride (0.3 s apart), so a dot never
    // shares the lane with a flying number
    let at = slow ? s0 : s0 + 1.9 + (i - 1) * 0.25;
    const fly = slow ? 0.8 : 0.6;
    const slide = slow ? 1.1 : 0.8;
    fadeIn(tl, q(root, `.tab-name[data-i="${i}"]`), 0.25, `sig+=${at}`);
    tl.set(zcell, { visibility: "hidden" }, `sig+=${at}`);
    // the copy leaves its cell to the right, drops down the free strip between the z column and the
    // plane, and runs in just above the z axis to its place, so it never crosses another number
    const p0: [number, number] = [m.z4X + m.MZ.cellX(0), Y3 + m.G2.ys[m.idx.indexOf(tp.idx)]];
    const [mx, axisY] = map(tp.z, 0);
    const p3: [number, number] = [mx, axisY - 16]; // just above the axis, clear of the tick labels under it
    const lane = (m.z4X + m.MZ.w + plane.x) / 2;
    const zfly = q<SVGGraphicsElement>(root, `.zfly[data-i="${i}"]`);
    const ride = (u: number) => {
      if (u <= 0 || u >= 1) {
        zfly.style.visibility = "hidden";
        return;
      }
      const x = cubic(p0[0], lane, lane, p3[0], u) - p0[0];
      const y = cubic(p0[1], p0[1], p3[1], p3[1], u) - p0[1];
      zfly.setAttribute("transform", `translate(${x.toFixed(2)} ${y.toFixed(2)})`);
      zfly.style.visibility = "visible";
    };
    ride(0);
    tweenValue(tl, 0, 1, ride, { dur: fly, pos: `sig+=${at}` });
    at += fly;
    tl.set(zcell, { visibility: "visible" }, `sig+=${at}`);
    land(tl, [q(root, `.zmark[data-i="${i}"]`), ...qa(root, `.tab-zpart[data-i="${i}"]`)], `sig+=${at}`);
    at = slow ? at + 0.1 : s0 + 1.9 + 0.25 + fly + 0.1 + (i - 1) * 0.3;
    setGuideLines(g, plane, [zk, 0]);
    fadeIn(tl, g, 0.01, `sig+=${at}`);
    tweenValue(tl, 0, pk, (p) => setGuideLines(g, plane, [zk, p]), { dur: slide, pos: `sig+=${at}` });
    at += slide;
    land(tl, qa(root, `.tab-ppart[data-i="${i}"]`), `sig+=${at - 0.01}`);
    if (slow) drawPath(tl, q<SVGGeometryElement>(g, ".guide-y"), 0.4, `sig+=${at}`);
  });
  holdBeat(tl, 0.6);

  // ---------------- beat 5: all 28 probabilities against the threshold
  tl.addLabel("dist");
  fadeOut(tl, [q(root, ".c4"), q(root, ".f4")], 0.3, "dist");
  fadeOut(tl, [np, q(root, ".sig-curve"), zc, ...qa(root, ".guides, .tab, .zmark")], 0.4, "dist");
  const ch = q(root, ".chart");
  fadeIn(tl, qa(ch, ".ch-axis, .ch-tick"), 0.3, "dist+=0.4");
  drawPath(tl, q<SVGGeometryElement>(ch, ".ch-threshold"), 0.5, "dist+=0.5");
  fadeIn(tl, q(ch, ".ch-threshold-label"), 0.3, "dist+=0.8");
  // every bar and the three printed values are driven by one ratio, so a value always sits on its bar's top
  const bars = qa(ch, ".ch-bar");
  const vals = qa(ch, ".ch-val");
  fadeIn(tl, [...bars, ...vals], 0.01, "dist+=0.7");
  tweenValue(
    tl,
    0,
    1,
    (r) => {
      bars.forEach((b, rank) => {
        const p = m.order[rank].p * r;
        b.setAttribute("y", String(C.y(p)));
        b.setAttribute("height", String(C.base - C.y(p)));
      });
      vals.forEach((v, rank) => {
        const p = m.order[rank].p * r;
        v.setAttribute("y", String(C.y(p) - 14));
        setNumber(v, p, 3);
      });
    },
    { dur: 1.0, pos: "dist+=0.7", ease: theme.ease.out },
  );
  fadeIn(tl, qa(ch, ".ch-label, .ch-tail"), 0.4, "dist+=0.8", 0.02);
  fadeIn(tl, q(ch, ".ch-sum"), 0.4, "dist+=1.8");
  fadeIn(tl, q(root, ".f5"), 0.4, "dist+=0.5");
  // c5a is up for 3.1 s, c5b for 3.1 s
  fadeIn(tl, q(root, ".c5a"), 0.45, "dist+=0.9");
  fadeOut(tl, q(root, ".c5a"), 0.3, "dist+=4.0");
  fadeIn(tl, q(root, ".c5b"), 0.45, "dist+=4.3");
  holdBeat(tl, 2.65);
}

// ------------------------------------------------------------------ scene

export default function S08Emotion({ trace, controls }: SceneProps) {
  const m = useMemo(() => model(trace), [trace]);
  const ref = useSceneTimeline((tl, root) => build(tl, root, m), [m], controls);
  const { e, M1, VX, VH, M2, G2, plane, C } = m;
  const midY2 = Y2 + VH.h / 2;
  const opX = (left: number) => left - 20;
  const shape = (s: readonly number[]) => `${s[0]} × ${s[1]}`;
  const band1 = M1.rowBand(0);
  const tanhPlane: PlaneSpec = { x: m.h2X + VH.cx - 30, y: Y2 - 98, w: 60, h: 40, xRange: [-3, 3], yRange: [-1.2, 1.2] };
  const tabX = plane.x + 24;
  const tabY = plane.y + 22;
  const nameW = Math.max(...m.top3.map((t) => monoWidth(t.label, theme.size.small)));
  const topColors = [role.follow, role.base, role.base];
  const ty = C.y(e.threshold);
  const nTail = m.n - C.nTop;
  const axisY = map0(plane);
  const zNumX = tabX + nameW + 20 + monoWidth("z = ", theme.size.small);
  const pLabX = zNumX + monoWidth("−0.000", theme.size.small) + 24;
  const bandTop = Y3 + G2.ys[m.rk] - CH / 2;
  // flying copies of the worked-row terms (products, the rest, the bias), hidden until they fly
  const flyers: { x: number; v: number }[] = [
    ...m.terms.map((v, j) => ({ x: m.colX(j), v })),
    { x: m.restX, v: m.rest },
    { x: m.biasX, v: m.ps.bias },
  ];

  return (
    <Scene ref={ref} aria-label="Emotion head">
      {/* formulas */}
      <Tex className="f f2" x={640} y={L.formulaY} tex="\mathbf{h} = \tanh(W_1\mathbf{x} + \mathbf{b}_1)" size={24} />
      <Tex className="f f3" x={640} y={L.formulaY} tex="z_k = W_2[k] \cdot \mathbf{h} + b_k" size={24} />
      <Tex className="f f4" x={640} y={L.formulaY} tex="p_k = \sigma(z_k) = \frac{1}{1 + e^{-z_k}}" size={22} display />
      <Tex className="f f5" x={640} y={L.formulaY} tex={`\\text{selected} = \\{\\,k : p_k \\ge ${e.threshold}\\,\\}`} size={24} />

      {/* beats 1-2: dense step */}
      <Highlight className="xhl" x={m.x2X + 4} y={Y2} w={VX.w - 8} h={VX.h} color={role.base} opacity={0.12} />
      <Highlight className="band-w1" x={m.w1X + band1.x} y={Y2} w={band1.w} h={CH} color={role.base} opacity={0.14} />
      <Highlight className="band-bh" x={m.b1X - 4} y={Y2} w={m.h2X + VH.w + 4 - (m.b1X - 4)} h={CH} color={role.base} opacity={0.14} />
      <Matrix
        className="w1" x={m.w1X} y={Y2} rows={e.dense.W_first} cellW={60} cellH={CH} digits={3} size={SM}
        ellipsisRows ellipsisCols labelTex="W_1" footnote={shape(e.dense.W_shape)}
      />
      <Label className="op2 op-times" x={opX(m.x2X)} y={midY2} text="×" size={24} />
      <Label className="op2 op-plus" x={opX(m.b1X)} y={midY2} text="+" size={24} />
      <Label className="op2 op-eq2" x={opX(m.h2X)} y={midY2} text="=" size={24} />
      <g className="b1group">
        <VectorColumn x={m.b1X} y={Y2} values={e.dense.b_first} cellH={CH} digits={3} size={SV} ellipsis labelTex="\mathbf{b}_1" footnote={`${e.dense.W_shape[0]} × 1`} />
      </g>
      <g className="tanh-icon">
        <NumberPlane {...tanhPlane} showGrid={false} showTicks={false} />
        <Curve className="tanh-curve" plane={tanhPlane} fn={Math.tanh} width={2} color={role.base} />
        <Label className="tanh-label" x={tanhPlane.x - 10} y={tanhPlane.y + tanhPlane.h / 2} text="tanh" anchor="end" size={theme.size.label} color={theme.text} />
      </g>
      <g className="xgroup" transform={translate(m.x2X, Y2)}>
        <VectorColumn x={0} y={0} values={m.xv} cellH={CH} digits={3} size={SV} ellipsis labelTex="\mathbf{x}" footnote={`${e.cls.full.length} × 1`} color={role.base} />
        <Label className="xsub" x={VX.cx} y={-58} text={`<s> after ${m.layers} layers`} size={theme.size.small} color={theme.textDim} />
      </g>

      {/* beat 3: one row of W2 against h, laid down as a row under W2's columns */}
      <Highlight className="band-w2" x={m.w2X + 2} y={bandTop} w={M2.w - 4} h={CH} color={role.follow} opacity={0.14} />
      <Highlight className="acc band-col" x={m.colX(0) - m.pitch / 2 + 3} y={bandTop} w={m.pitch - 6} h={m.PY + 15 - bandTop} color={role.base} opacity={0.1} />
      <GappedMatrix
        className="w2" x={m.w2X} y={Y3} rows={m.w2Rows} idx={m.idx} rowLabels={m.idx.map((i) => e.labels[i])} cellH={CH} gapH={GAP_H}
        digits={3} size={SM} ellipsisCols labelTex="W_2" footnote={shape(e.out_proj.W_shape)}
      />
      <g className="hgroup" transform={translate(m.h2X, Y2)}>
        <VectorColumn x={0} y={0} values={m.pre} cellH={CH} digits={3} size={SV} ellipsis footnote={`${e.dense.W_shape[0]} × 1`} />
        <Tex className="prelabel" x={VH.cx} y={-26} tex="W_1\mathbf{x} + \mathbf{b}_1" size={17} />
        <Tex className="hlabel" x={VH.cx} y={-26} tex="\mathbf{h}" color={role.base} />
      </g>
      <Tex className="acc hrow-label" x={m.w2X - 14} y={m.HY} tex="\mathbf{h}^{\top}" anchor="end" size={18} color={role.base} />
      <g className="acc hrow-dots">
        <Dots kind="h" cx={m.restX} cy={m.HY} size={SM} color={role.base} />
      </g>
      {m.terms.map((v, j) => (
        <DecimalNumber key={j} className="acc prod" data-j={j} x={m.colX(j)} y={m.PY} value={v} digits={W4} signed size={SM} color={theme.text} />
      ))}
      <Tex className="acc prod-label" x={m.w2X - 14} y={m.PY} tex="W_2[k,j]\, h_j" anchor="end" size={16} color={theme.textDim} />
      <DecimalNumber className="acc rest" x={m.restX} y={m.PY} value={m.rest} digits={W4} signed size={SM} />
      <Label className="acc rest-label" x={m.restX} y={m.PY + 26} text={`+ ${m.hidden - m.dims} more`} size={theme.size.small} color={theme.textDim} />
      <DecimalNumber className="acc bias" x={m.biasX} y={m.PY} value={m.ps.bias} digits={W4} signed size={SM} />
      <Tex className="acc bias-label" x={m.biasX} y={m.PY + 26} tex="+\,b_k" size={16} color={theme.textDim} />
      <DecimalNumber className="acc total" x={m.zCx} y={m.PY} value={0} digits={W4} size={18} />
      <Label className="acc total-label" x={m.zCx} y={m.PY + 26} text="running sum" size={theme.size.small} color={theme.textDim} />
      {flyers.map((f, i) => (
        <g key={i} className="fly" style={{ visibility: "hidden" }}>
          <DecimalNumber x={f.x} y={m.PY} value={f.v} digits={W4} signed size={SM} color={theme.text} />
        </g>
      ))}
      <GappedMatrix
        className="zcol" x={m.z3X} y={Y3} rows={m.zRows} idx={m.idx} rowLabels={m.idx.map((i) => e.labels[i])} labelSide="left"
        highlightRow={m.rk} cellH={CH} gapH={GAP_H} digits={3} size={SV} labelTex="\mathbf{z}" footnote={`${e.labels.length} × 1`}
      />

      {/* beat 4: sigmoid */}
      <g className="sig-plane">
        <NumberPlane {...plane} step={[2, 0.25]} tickSize={15} xLabelTex="z" yLabelTex="p" />
      </g>
      <Curve className="sig-curve" plane={plane} fn={sigmoid} color={role.base} />
      {m.top3.map((tp, i) => {
        const [mx] = planeMapper(plane)(tp.z, 0);
        const zk = e.z[tp.idx];
        const pk = e.p[tp.idx];
        return (
          <g key={i}>
            <g className="zfly" data-i={i} style={{ visibility: "hidden" }}>
              <DecimalNumber x={m.z4X + m.MZ.cellX(0)} y={Y3 + G2.ys[m.idx.indexOf(tp.idx)]} value={tp.z} digits={3} size={SV} color={i === 0 ? role.follow : theme.text} />
            </g>
            <line className="zmark" data-i={i} x1={mx} x2={mx} y1={axisY - 8} y2={axisY + 8} stroke={topColors[i]} strokeWidth={3} />
            <GuideLines className="guides" data-i={i} plane={plane} point={[zk, pk]} color={topColors[i]} dotRadius={i === 0 ? 6 : 5} />
            <Label className="tab tab-name" data-i={i} x={tabX} y={tabY + i * 28} text={tp.label} anchor="start" mono size={theme.size.small} color={topColors[i]} />
            <Label className="tab tab-zpart" data-i={i} x={tabX + nameW + 20} y={tabY + i * 28} text="z =" anchor="start" mono size={theme.size.small} />
            <DecimalNumber className="tab tab-zpart" data-i={i} x={zNumX} y={tabY + i * 28} value={zk} digits={3} size={theme.size.small} anchor="start" />
            <Label className="tab tab-ppart" data-i={i} x={pLabX} y={tabY + i * 28} text="p =" anchor="start" mono size={theme.size.small} />
            <DecimalNumber className="tab tab-ppart" data-i={i} x={pLabX + monoWidth("p = ", theme.size.small)} y={tabY + i * 28} value={pk} digits={3} size={theme.size.small} anchor="start" color={topColors[i]} />
          </g>
        );
      })}

      {/* beat 5: the probabilities, sorted; bars at or above the threshold are the selected ones */}
      <g className="chart">
        <line className="ch-axis" x1={C.x0} x2={C.x1} y1={C.base} y2={C.base} stroke={theme.gridStrong} strokeWidth={2} />
        <line className="ch-axis" x1={C.x0 - 12} x2={C.x0 - 12} y1={C.base} y2={C.top} stroke={theme.gridStrong} strokeWidth={2} />
        {C.ticks.map((v) => (
          <g key={v} className="ch-tick">
            <line x1={C.x0 - 18} x2={C.x0 - 12} y1={C.y(v)} y2={C.y(v)} stroke={theme.gridStrong} strokeWidth={2} />
            <text x={C.x0 - 24} y={C.y(v)} textAnchor="end" dominantBaseline="central" fontFamily={MONO} fontSize={15} fill={theme.textDim} style={NUM_STYLE}>
              {fmt(v, 2)}
            </text>
          </g>
        ))}
        {m.order.map((o, rank) => (
          <rect
            key={rank} className="ch-bar" data-rank={rank} x={C.cx(rank) - C.barW(rank) / 2} y={C.base} width={C.barW(rank)} height={0}
            fill={rank === 0 || o.p >= e.threshold ? role.follow : role.base}
          />
        ))}
        <line className="ch-threshold" x1={C.x0} x2={C.x1} y1={ty} y2={ty} stroke={theme.textDim} strokeWidth={2} strokeDasharray="6 6" />
        <text className="ch-threshold-label" x={C.x1} y={ty - 14} textAnchor="end" dominantBaseline="central" fontFamily={UI} fontSize={15} fill={theme.textDim} style={KNOCKOUT}>
          {`threshold ${e.threshold}`}
        </text>
        {m.top3.map((_, rank) => (
          <text
            key={rank} className="ch-val" data-rank={rank} x={C.cx(rank)} y={C.base - 14} textAnchor="middle" dominantBaseline="central"
            fontFamily={MONO} fontSize={16} fill={theme.text} style={{ ...NUM_STYLE, ...KNOCKOUT }}
          >
            {fmt(0, 3)}
          </text>
        ))}
        {m.order.slice(0, C.nTop).map((o, rank) => (
          <text
            key={rank} className="ch-label" x={C.cx(rank)} y={C.base + 20 + (C.stagger && rank % 2 === 1 ? 22 : 0)} textAnchor="middle"
            dominantBaseline="central" fontFamily={UI} fontSize={LABEL_SIZE} fill={rank === 0 ? role.follow : rank < 3 ? theme.text : theme.textDim}
          >
            {e.labels[o.i]}
          </text>
        ))}
        {nTail > 0 && (
          <g className="ch-tail">
            <path d={`M ${C.tailX0} ${C.base + 8} v 6 H ${C.tailX1} v -6`} fill="none" stroke={theme.textFaint} strokeWidth={1.5} />
            <text x={(C.tailX0 + C.tailX1) / 2} y={C.base + 32} textAnchor="middle" dominantBaseline="central" fontFamily={UI} fontSize={15} fill={theme.textDim}>
              {`other ${nTail} labels`}
            </text>
          </g>
        )}
        <text className="ch-sum" x={C.x1} y={C.top + 6} textAnchor="end" dominantBaseline="central" fontFamily={MONO} fontSize={15} fill={theme.textDim} style={NUM_STYLE}>
          {`Σ p = ${fmt(m.sumP, 2)}`}
        </text>
      </g>

      {/* captions */}
      {(["c1", "c3", "c4"] as const).map((c) => (
        <g key={c} className={`cap ${c}`}>
          <Caption text={m.caps[c][0]} y={L.captionY - 16} />
          <Caption text={m.caps[c][1]} y={L.captionY + 16} />
        </g>
      ))}
      <Caption className="cap c5b" text={m.caps.c5b} y={L.captionY} />
      <g className="cap c5a">
        <Caption text={m.caps.c5a} y={m.caps.c5note ? L.captionY - 16 : L.captionY} />
        {m.caps.c5note && <Caption text={m.caps.c5note} y={L.captionY + 16} color={theme.textDim} />}
      </g>
    </Scene>
  );
}

/** viewBox y of the z axis (p = 0) of the sigmoid plane. */
function map0(plane: PlaneSpec): number {
  return planeMapper(plane)(0, 0)[1];
}
