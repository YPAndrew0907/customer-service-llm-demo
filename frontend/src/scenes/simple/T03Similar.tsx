// Simple mode, stage 3: similarity (slide 10's picture). It opens on stage 2's last frame (the yellow
// sentence vector a). a becomes the first row of a worksheet; on a plane, a (yellow) and the closest
// FAQ question b (teal) are drawn at their true angle θ = arccos(cos) and true lengths ‖a‖, ‖b‖.
// The worksheet multiplies matching components, adds the products term by term (the other 764 in one
// term), divides by both lengths and arrives at cos θ. Then the cosine and b's question fly into the first row of
// the closest FAQ questions, one row per topic (the closest phrasing of each of the first 3 topics, so the
// rows are entries [1] to [3] of stage 6; the closest in teal). Nobody declares a match here: the closing
// caption says that the closest 48 phrasings cover N topics and that the closest phrasing of each topic
// (N entries) goes to the reply model as reference when the best cosine reaches the gate
// (similarity.reference_gate, 0.5 in older traces), or that nothing is close enough when it does not.
// When the message is an FAQ question word for word (cos ≥ 0.9995), b is a dashed teal stroke on the solid yellow a.
// Numbers: similarity.query (norm), similarity.references (the first of each group: text, cos; [0]: first, norm, dot, terms),
// sentence.mean_static.first (a), similarity.n_references, references.length, n_topics, reference_gate.
import gsap from "gsap";
import { useMemo } from "react";
import type { Trace } from "../../types/trace";
import { drawPath, fadeIn, fadeOut, moveTo, pulse, tweenNumber } from "../../viz/anim";
import {
  AngleArc, Arrow, DecimalNumber, Highlight, Label, MONO_EM, NumberPlane, planeAxes, planeMapper, Scene, Tex, uiWidthEstimate, VectorArrow, type PlaneSpec,
} from "../../viz/primitives";
import { fmt, role, theme } from "../../viz/theme";
import { useSceneTimeline } from "../../viz/timeline";
import { L } from "../layout";
import type { SceneProps } from "../types";
import { CELL_W, Captions, capSwap, CW, DIMS, hide, holdUntil, moreText, NumRow, numRowLayout, q, qa, show, SZ } from "./common";
import { SentenceVector, sentenceVectorGeom } from "./T02Vector";

type P2 = [number, number];

// ------------------------------------------------------------------ layout (viewBox units)

const PB = { x: 64, y: 92, w: 480, h: 500 }; // the plane's box
const PM = { l: 110, r: 60, t: 80, b: 40 }; // room inside it for labels
const LABEL_MAX_X = 560; // plane labels end here; the worksheet starts right of it
const WS = { aY: 150, bY: 204, pY: 268, ruleY: 298, sumY: 332, fracY: 440, thetaY: 520 } as const;
const LIST = { headY: 200, top: 256, pitch: 62, text: SZ.text, maxTextW: 620, gap: 56 } as const;
const RESULT = SZ.text; // the cosine, in the fraction and in the list
const TINY_DEG = 4; // below this the angle is too small to draw an arc
const IDENTICAL_COS = 0.9995; // the message is an FAQ question word for word

const r4 = (v: number) => Math.round(v * 1e4) / 1e4;
const r3 = (v: number) => Math.round(v * 1e3) / 1e3;
const unit = (a: P2, b: P2): P2 => {
  const d = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
  return [(b[0] - a[0]) / d, (b[1] - a[1]) / d];
};

function truncate(s: string, n: number): string {
  return s.length <= n ? s : s.slice(0, Math.max(1, n - 1)).trimEnd() + "…";
}
/** `text` shortened with "…" until it fits `maxW` at `size`. */
function fitText(text: string, size: number, maxW: number): string {
  let n = text.length;
  while (n > 4 && uiWidthEstimate(truncate(text, n), size) > maxW) n--;
  return truncate(text, n);
}

/** A readable grid step giving about `target` divisions. */
function niceStep(span: number, target: number): number {
  const raw = span / target;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const f = raw / mag;
  return (f < 1.5 ? 1 : f < 2.25 ? 2 : f < 3.5 ? 2.5 : f < 7.5 ? 5 : 10) * mag;
}

// ------------------------------------------------------------------ the last frame (stage 4's builder can redraw it from this)

/**
 * The closest phrasing of each of the first 3 topics among the references (in cosine order; a reference
 * without a group is its own topic), i.e. the entries the reply model receives first. A topic that has
 * several phrasings among the closest 48 shows once, so these rows are entries [1] to [3] of stage 6.
 */
export function closestPerTopic(trace: Trace, k = 3) {
  const seen = new Set<string>();
  const out: Trace["similarity"]["references"] = [];
  for (const r of trace.similarity.references) {
    const g = r.group ?? r.id;
    if (seen.has(g)) continue;
    seen.add(g);
    out.push(r);
    if (out.length === k) break;
  }
  return out;
}

/**
 * The 3 rows as this stage leaves them: a dim header at headY ("Closest of 1,264 FAQ questions, one per
 * topic": the bank's size, n_references or else the number of references, at listX, anchor start;
 * "cos θ" centred over the values), then one row per question at rowY[k]: its text (UI font, size text,
 * anchor start at listX, truncated with "…") and its cosine (mono, size value, 3 decimals, anchor start at
 * valueAt(cos)). Row 0 is teal (role.best), the others textDim. The block is centred horizontally.
 */
export function closestListGeom(trace: Trace) {
  const top = closestPerTopic(trace);
  const valueW = 6 * MONO_EM * RESULT;
  const texts = top.map((r) => fitText(r.text, LIST.text, LIST.maxTextW));
  // t03.listHead
  const nRefs = trace.similarity.n_references ?? trace.similarity.references.length;
  const headText = `Closest of ${nRefs.toLocaleString("en-US")} FAQ questions, one per topic`;
  const textW = Math.max(...texts.map((t) => uiWidthEstimate(t, LIST.text)), uiWidthEstimate(headText, SZ.note));
  const listX = Math.round(L.W / 2 - (textW + LIST.gap + valueW) / 2);
  const valueX = listX + textW + LIST.gap;
  // values: anchor start, one character further left when negative, so the decimal points line up
  const valueAt = (v: number) => valueX + (v < 0 ? 0 : MONO_EM * RESULT);
  const cosHeadX = valueX + 3 * MONO_EM * RESULT;
  return {
    top, texts, listX, valueX, valueAt,
    headY: LIST.headY, headText, cosHeadX,
    rowY: top.map((_, k) => LIST.top + k * LIST.pitch),
    size: { head: SZ.note, text: LIST.text, value: RESULT },
    color: (k: number) => (k === 0 ? role.best : theme.textDim),
    valueColor: (k: number) => (k === 0 ? role.best : theme.textDim),
  };
}

/** The list as this stage leaves it (stage 4 opens on it). Parts: `.<prefix>-list-head`, `.<prefix>-list-row`. */
export function ClosestList({ trace, prefix, firstValue = true }: { trace: Trace; prefix: string; firstValue?: boolean }) {
  const g = closestListGeom(trace);
  return (
    <g className={`${prefix}-list`}>
      <Label className={`${prefix}-list-head`} x={g.listX} y={g.headY} text={g.headText} size={g.size.head} color={theme.textDim} anchor="start" />
      <Label className={`${prefix}-list-head`} x={g.cosHeadX} y={g.headY} text="cos θ" size={g.size.head} color={theme.textDim} />
      {g.top.map((r, k) => (
        <g key={r.id} className={`${prefix}-list-row`}>
          <Label x={g.listX} y={g.rowY[k]} text={g.texts[k]} size={g.size.text} color={g.color(k)} anchor="start" />
          {(k > 0 || firstValue) && <DecimalNumber x={g.valueAt(r.cos)} y={g.rowY[k]} value={r.cos} digits={3} size={g.size.value} anchor="start" color={g.valueColor(k)} />}
        </g>
      ))}
    </g>
  );
}

// ------------------------------------------------------------------ model

function model(trace: Trace) {
  const sim = trace.similarity;
  const best = sim.references[0];
  const sv = sentenceVectorGeom(trace);
  const more = moreText(trace);
  const row = numRowLayout(more);
  const wsX = L.W - L.marginX - row.w;
  const fc = wsX + row.w / 2; // centre of the fraction

  // ---- the plane: a and b at their true angle and lengths, the pair turned to sit around 45°
  const nA = sim.query.norm;
  const nB = best.norm;
  const theta = Math.acos(Math.max(-1, Math.min(1, best.cos)));
  const deg = (theta * 180) / Math.PI;
  const phi = Math.max(0, Math.PI / 4 - theta / 2);
  const av: P2 = [nA * Math.cos(phi), nA * Math.sin(phi)];
  const bv: P2 = [nB * Math.cos(phi + theta), nB * Math.sin(phi + theta)];
  const xmin = Math.min(0, bv[0]);
  const xmax = Math.max(av[0], bv[0]);
  const ymax = Math.max(av[1], bv[1]);
  const W = PB.w - PM.l - PM.r;
  const H = PB.h - PM.t - PM.b;
  const s = Math.min(W / Math.max(xmax - xmin, 1e-6), H / Math.max(ymax, 1e-6));
  const slackX = (W - (xmax - xmin) * s) / 2;
  const slackY = (H - ymax * s) / 2;
  const x0 = xmin - (PM.l + slackX) / s;
  const y0 = -(PM.b + slackY) / s;
  const plane: PlaneSpec = { ...PB, xRange: [x0, x0 + PB.w / s], yRange: [y0, y0 + PB.h / s] };
  const map = planeMapper(plane);
  const { origin } = planeAxes(plane);
  const O = map(0, 0) as P2;
  const tipA = map(av[0], av[1]) as P2;
  const tipB = map(bv[0], bv[1]) as P2;
  const ua = unit(O, tipA);
  const ub = unit(O, tipB);
  const perpA: P2 = [-ua[1], ua[0]]; // a's labels sit on its clockwise side (away from b)
  const perpB: P2 = [ub[1], -ub[0]]; // b's on its counter-clockwise side
  const tiny = deg < TINY_DEG;
  const identical = best.cos >= IDENTICAL_COS;
  // apart: each label on its own side of its arrow; tiny (the tips coincide): stacked beyond the tips, b above a
  const tipFar: P2 = [Math.max(tipA[0], tipB[0]) + ua[0] * 22, Math.min(tipA[1], tipB[1]) + ua[1] * 22];
  const aLabel: P2 = tiny ? [tipFar[0] + 6, tipFar[1] + 15] : [tipA[0] + ua[0] * 20 + perpA[0] * 14, tipA[1] + ua[1] * 20 + perpA[1] * 14];
  const bLabel: P2 = tiny ? [tipFar[0] + 6, tipFar[1] - 17] : [tipB[0] + ub[0] * 20 + perpB[0] * 14, tipB[1] + ub[1] * 20 + perpB[1] * 14];
  // the question's text beside b: to its right when there is room, else to its left, else above it.
  // Always drawn anchor start (it later flies into the list's first row, which is anchor start).
  const quoteSize = SZ.note;
  const quoteRight = bLabel[0] + 18;
  const quote = `“${best.text}”`;
  const rightRoom = LABEL_MAX_X - quoteRight;
  const leftRoom = bLabel[0] - 18 - PB.x;
  const quotePos = rightRoom >= 160
    ? { x: quoteRight, y: bLabel[1], anchor: "start" as const, text: fitText(quote, quoteSize, rightRoom) }
    : leftRoom >= 160
      ? { x: bLabel[0] - 18, y: bLabel[1], anchor: "end" as const, text: fitText(quote, quoteSize, leftRoom) }
      : { x: bLabel[0], y: bLabel[1] - 30, anchor: "middle" as const, text: fitText(quote, quoteSize, 2 * Math.min(bLabel[0] - PB.x, LABEL_MAX_X - bLabel[0])) };
  const quoteW = uiWidthEstimate(quotePos.text, quoteSize) * 0.96;
  const quoteX = quotePos.anchor === "start" ? quotePos.x : quotePos.anchor === "end" ? quotePos.x - quoteW : quotePos.x - quoteW / 2;
  // the lengths, beside the middle of each shaft (kept inside the plane's box)
  // x is where "‖v‖ =" ends and the number begins. On a shaft's right side "‖v‖ =" faces the shaft
  // (the 64 px term clears it); on its left side the number faces it, so the number's right end is
  // put at the base gap from the shaft and the pair grows leftward from there. If that pushes
  // "‖v‖ =" (about 46 px) out of the plane's box, the pair goes to the shaft's right side instead.
  const normLabel = (tip: P2, perp: P2, norm: number): P2 => {
    const mid: P2 = [(O[0] + tip[0]) / 2, (O[1] + tip[1]) / 2];
    const gap = 22 + Math.abs(perp[1]) * 10;
    const off = gap + Math.abs(perp[0]) * 64;
    const minX = PB.x + 50;
    const left = mid[0] + perp[0] * gap - 4 - fmt(norm, 3).length * CW;
    const side = perp[0] < 0 && left < minX ? -1 : 1;
    const raw = perp[0] < 0 && side > 0 ? left : mid[0] + side * perp[0] * off;
    const x = Math.min(LABEL_MAX_X - 70, Math.max(minX, raw));
    return [x, mid[1] + side * perp[1] * off];
  };
  const normA = normLabel(tipA, perpA, sim.query.norm);
  const normB = normLabel(tipB, perpB, best.norm);
  const step = niceStep(Math.max(plane.xRange[1] - plane.xRange[0], plane.yRange[1] - plane.yRange[0]), 7);

  // ---- the worksheet: products of the first 4 components (4 decimals), the other 764 in one term
  const aVals = sim.query.first.slice(0, DIMS);
  const bVals = best.first.slice(0, DIMS);
  // each product is computed from a and b as printed (3 decimals), so a viewer can check it; `rest` absorbs the rounding
  const prods = best.terms.slice(0, DIMS).map((t) => r4(r3(t[0]) * r3(t[1])));
  const partial: number[] = [];
  prods.reduce((acc, v) => (partial.push(r4(acc + v)), acc + v), 0);
  const rest = r4(best.dot - partial[partial.length - 1]);
  // the band that covers a_j, b_j and their product
  const bandY = WS.aY - 24;
  const bandH = WS.pY + 20 - bandY;
  const bandX = (j: number) => wsX + row.cellCx(j) - CELL_W / 2 + 4;
  const restBand = { x: wsX + row.moreX - 6, w: row.moreW + 8 };

  // ---- the list: the closest FAQ question of each of the first 3 topics
  const list = closestListGeom(trace);
  const { top, texts, listX, valueX, valueAt } = list;

  // where a · b and the lengths land in the fraction (their own anchors are "start")
  const fy = WS.fracY;
  const numAt = { x: fc - (fmt(best.dot, 4).length * CW) / 2, y: fy - 24 };
  const denAAt = { x: fc - 16 - fmt(sim.query.norm, 3).length * CW, y: fy + 24 };
  const denBAt = { x: fc + 16, y: fy + 24 };

  const cosTxt = fmt(best.cos, 3);
  // the shortlist that goes on to the reply model: the closest phrasings (48) and the topics among them,
  // when the best cosine reaches the gate (older traces lack the gate and the topic count)
  const gate = sim.reference_gate ?? 0.5;
  const nRefs = sim.n_references ?? sim.references.length;
  const nClose = sim.references.length;
  const nTopics = sim.n_topics ?? new Set(sim.references.map((r) => r.group ?? r.id)).size;
  const sent = best.cos >= gate;
  // t03.c3Sent / t03.c3NotSent: two lines each. One entry per topic goes on (its closest phrasing), so the
  // number sent is the topic count, not the 48 phrasings.
  const c3 = sent
    ? [
      `The closest ${nClose} of the ${nRefs.toLocaleString("en-US")} FAQ questions cover ${nTopics} topic${nTopics === 1 ? "" : "s"}; the best scores ${cosTxt}.`,
      nTopics === 1
        ? "That topic keeps only its closest question, so 1 entry goes to the reply model as reference."
        : `Each topic keeps only its closest question, so ${nTopics} entries go to the reply model as reference.`,
    ]
    : [
      `The closest of the ${nRefs.toLocaleString("en-US")} FAQ questions scores only ${cosTxt}.`,
      `Below ${fmt(gate, 2)} nothing counts as close, so no FAQ entries go to the reply model.`,
    ];
  return {
    best, sv, more, row, wsX, fc, nA, nB, deg, av, bv, plane, origin, O, tipA, tipB, aLabel, bLabel, quotePos, quoteX, quoteSize, normA, normB, tiny, identical, step,
    numAt, denAAt, denBAt, list, aVals, bVals, prods, partial, rest, bandX, bandY, bandH, restBand, top, texts, listX, valueX, valueAt,
    caps: {
      c1: "To compare two sentences, compare their vectors: look at the angle between them.",
      // t03.c2Identical when the message is an FAQ question word for word
      c2: identical
        ? `cos θ is 1 when two vectors point the same way, 0 at a right angle. Here it is ${cosTxt}: this exact question is in the FAQ.`
        : `cos θ is 1 when two vectors point the same way, 0 at a right angle. Here it is ${cosTxt}.`,
      c3,
    },
  };
}

type Model = ReturnType<typeof model>;

// ------------------------------------------------------------------ timeline

function build(tl: gsap.core.Timeline, root: SVGSVGElement, m: Model) {
  const ws = m.wsX;

  // ---- 0. a leaves the middle and becomes the worksheet's first row; the plane appears
  fadeOut(tl, q(root, ".t3-sv-label"), 0.3, 0.3);
  moveTo(tl, q(root, ".t3-arow"), { x: ws, y: WS.aY }, 0.9, 0.3);
  fadeIn(tl, q(root, ".t3-ws-a"), 0.4, 1.1);
  fadeIn(tl, q(root, ".np-grid"), 0.5, 0.4);
  const axes = qa<SVGGeometryElement>(root, ".np-axis");
  fadeIn(tl, axes, 0.05, 0.4);
  axes.forEach((a) => drawPath(tl, a, 0.6, 0.4));

  // ---- 1. two arrows: a, then the closest FAQ question b; the angle between them
  const arrowA = q<SVGGeometryElement>(root, ".t3-vec-a .vec-arrow");
  const arrowB = q<SVGGeometryElement>(root, ".t3-vec-b .vec-arrow");
  drawPath(tl, arrowA, 0.6, 0.9);
  fadeIn(tl, q(root, ".t3-pl-a"), 0.3, 1.4);
  capSwap(tl, null, q(root, ".c1"), 1.2);
  drawPath(tl, arrowB, 0.6, 1.5);
  fadeIn(tl, qa(root, ".t3-pl-b"), 0.3, 2.0);
  const brow = q(root, ".t3-brow");
  tl.fromTo(brow, { x: ws - 40, y: WS.bY }, { x: ws, y: WS.bY, duration: 0.6, ease: theme.ease.out, immediateRender: false }, 1.8);
  fadeIn(tl, brow, 0.5, 1.8);
  fadeIn(tl, q(root, ".t3-ws-b"), 0.4, 2.1);
  if (!m.tiny) {
    drawPath(tl, q<SVGGeometryElement>(root, ".angle-arc"), 0.5, 2.4);
    fadeIn(tl, q(root, ".angle-label"), 0.3, 2.8);
  }

  // ---- 2. a · b, term by term: a band covers one pair at a time, their product appears under it
  //         and joins the running sum; the last term is the other 764 products together
  const P0 = 3.2;
  const pStep = 0.6;
  const sumEl = q(root, ".t3-sum");
  const band = q(root, ".t3-band");
  fadeIn(tl, q(root, ".t3-ws-p"), 0.3, P0);
  drawPath(tl, q<SVGGeometryElement>(root, ".t3-rule"), 0.4, P0);
  fadeIn(tl, q(root, ".t3-sum-label"), 0.3, P0 + 0.2);
  const prodEls = qa(root, ".t3-prod");
  for (let j = 0; j < DIMS; j++) {
    const at = P0 + j * pStep;
    if (j === 0) fadeIn(tl, band, 0.3, at);
    else moveTo(tl, band, { x: m.bandX(j), y: m.bandY }, 0.3, at);
    fadeIn(tl, prodEls[j], 0.25, at + 0.3);
    const add = at + 0.55;
    if (j === 0) {
      tweenNumber(tl, sumEl, m.partial[0], m.partial[0], { digits: 4, dur: 0.01, pos: add });
      show(tl, sumEl, add);
    } else tweenNumber(tl, sumEl, m.partial[j - 1], m.partial[j], { digits: 4, dur: 0.01, pos: add });
  }
  const R = P0 + DIMS * pStep;
  moveTo(tl, band, { x: m.restBand.x, y: m.bandY }, 0.3, R);
  tl.to(band, { attr: { width: m.restBand.w }, duration: 0.3, ease: theme.ease.inOut }, R);
  fadeIn(tl, q(root, ".t3-rest"), 0.3, R + 0.3);
  tweenNumber(tl, sumEl, m.partial[DIMS - 1], m.best.dot, { digits: 4, dur: 0.01, pos: R + 0.65 });
  fadeOut(tl, band, 0.3, R + 1.0);

  // ---- 3. divide by both lengths: cos θ. a · b and the two lengths move into the fraction
  //         (one value, one place: they leave where they were)
  const F = R + 1.3;
  fadeIn(tl, qa(root, ".t3-frac-static"), 0.4, F);
  drawPath(tl, q<SVGGeometryElement>(root, ".t3-frac-line"), 0.4, F);
  const num = q(root, ".t3-num");
  fadeOut(tl, q(root, ".t3-sum-label"), 0.3, F + 0.2);
  moveTo(tl, sumEl, m.numAt, 0.7, F + 0.2);
  hide(tl, sumEl, F + 0.9);
  show(tl, num, F + 0.9);
  fadeIn(tl, qa(root, ".t3-norm"), 0.4, F + 0.2);
  const denA = q(root, ".t3-den-a");
  const denB = q(root, ".t3-den-b");
  const normA = q(root, ".t3-norm-a-num");
  const normB = q(root, ".t3-norm-b-num");
  fadeOut(tl, qa(root, ".t3-norm-label"), 0.3, F + 1.0);
  moveTo(tl, normA, m.denAAt, 0.7, F + 1.0);
  moveTo(tl, normB, m.denBAt, 0.7, F + 1.0);
  hide(tl, [normA, normB], F + 1.7);
  show(tl, [denA, denB], F + 1.7);
  const res = F + 1.9;
  fadeIn(tl, qa(root, ".t3-eq, .t3-result"), 0.3, res);
  capSwap(tl, q(root, ".c1"), q(root, ".c2"), res - 0.2);
  fadeIn(tl, q(root, ".t3-theta"), 0.4, res + 0.5);
  if (!m.tiny) pulse(tl, q(root, ".angle"), res + 0.5, 1.08);

  // ---- 4. every FAQ question goes through the same formula: the closest of 3 topics, the best in teal.
  //         The cosine and b's question fly into the first row (the question grows to the list's size,
  //         and is swapped for the row's own text when it lands); then the header and rows 2 and 3 fade in.
  const Lt = res + (m.identical ? 5.2 : 4.8); // the cosine caption is fully shown at least 4 s
  capSwap(tl, q(root, ".c2"), q(root, ".c3"), Lt);
  fadeOut(tl, qa(root, ".t3-plane, .t3-ws, .t3-frac"), 0.5, Lt);
  const fly = Lt + 0.2;
  const flyDur = 0.9;
  const result = q(root, ".t3-result");
  moveTo(tl, result, { x: m.valueAt(m.best.cos), y: m.list.rowY[0] }, flyDur, fly);
  const quote = q(root, ".t3-pl-quote");
  tl.to(quote, { x: m.listX, y: m.list.rowY[0], attr: { "font-size": m.list.size.text }, duration: flyDur, ease: theme.ease.inOut }, fly);
  const land = fly + flyDur;
  const rows = qa(root, ".t3-list-row");
  hide(tl, quote, land);
  show(tl, rows[0], land);
  fadeIn(tl, qa(root, ".t3-list-head"), 0.4, land);
  rows.slice(1).forEach((rowEl, k) => fadeIn(tl, rowEl, 0.4, land + 0.3 + k * 0.2));
  holdUntil(tl, Lt + 0.7 + 4.5); // the closing caption is fully shown 4.5 s
}

// ------------------------------------------------------------------ scene

export default function T03Similar({ trace, controls }: SceneProps) {
  const m = useMemo(() => model(trace), [trace]);
  const ref = useSceneTimeline((tl, root) => build(tl, root, m), [m], controls);
  const ws = m.wsX;
  const sim = trace.similarity;
  const prodRight = ws + m.row.moreX + m.row.moreW; // the other 764 products' term ends under "… 764 more"
  const fc = m.fc;
  const fy = WS.fracY;
  return (
    <Scene ref={ref} aria-label="Similarity">
      {/* ------------------------------------------------ the plane */}
      <g className="t3-plane">
        <NumberPlane {...m.plane} step={m.step} showTicks={false} axisColor={theme.grid} gridColor={theme.grid} />
        {m.tiny ? (
          <>
            {/* b lies on a: the solid yellow a, b as a dashed teal stroke on top (no blend into a third colour) */}
            <VectorArrow className="t3-vec-a" plane={m.plane} v={m.av} color={role.follow} width={3} />
            <g className="t3-vec-b">
              <Arrow className="vec-arrow" from={m.O} to={m.tipB} color={role.best} width={3} head={false} dashed />
            </g>
          </>
        ) : (
          <>
            <VectorArrow className="t3-vec-b" plane={m.plane} v={m.bv} color={role.best} width={3} />
            <VectorArrow className="t3-vec-a" plane={m.plane} v={m.av} color={role.follow} width={3} />
            <AngleArc plane={m.plane} a={m.av} b={m.bv} radius={56} color={theme.text} labelTex="\theta" labelSize={SZ.tex} />
          </>
        )}
        <Tex className="t3-pl-a" x={m.aLabel[0]} y={m.aLabel[1]} tex="a" size={SZ.tex} color={role.follow} />
        <Tex className="t3-pl-b" x={m.bLabel[0]} y={m.bLabel[1]} tex="b" size={SZ.tex} color={role.best} />
        <g className="t3-norm">
          <Tex className="t3-norm-label" x={m.normA[0] - 4} y={m.normA[1]} tex="\lVert a \rVert =" anchor="end" size={SZ.texNote} color={theme.textDim} />
          <DecimalNumber className="t3-norm-a-num" x={m.normA[0] + 4} y={m.normA[1]} value={sim.query.norm} digits={3} size={SZ.text} anchor="start" color={role.follow} />
        </g>
        <g className="t3-norm">
          <Tex className="t3-norm-label" x={m.normB[0] - 4} y={m.normB[1]} tex="\lVert b \rVert =" anchor="end" size={SZ.texNote} color={theme.textDim} />
          <DecimalNumber className="t3-norm-b-num" x={m.normB[0] + 4} y={m.normB[1]} value={m.best.norm} digits={3} size={SZ.text} anchor="start" color={role.best} />
        </g>
      </g>

      {/* ------------------------------------------------ the worksheet */}
      <g className="t3-ws">
        <Highlight className="t3-band" x={m.bandX(0)} y={m.bandY} w={CELL_W - 8} h={m.bandH} color={theme.white} opacity={0.07} />
        <Tex className="t3-ws-a" x={ws - 24} y={WS.aY} tex="a" size={SZ.tex} color={role.follow} />
        <Tex className="t3-ws-b" x={ws - 24} y={WS.bY} tex="b" size={SZ.tex} color={role.best} />
        <NumRow className="t3-brow" x={ws} y={WS.bY} values={m.bVals} digits={3} color={role.best} more={m.more} />
        <Tex className="t3-ws-p" x={ws - 24} y={WS.pY} tex="a_i b_i" size={SZ.tex} color={theme.textDim} />
        {m.prods.map((v, j) => (
          <DecimalNumber key={j} className="t3-prod" x={ws + m.row.endX(j, 4)} y={WS.pY} value={v} digits={4} size={SZ.text} anchor="end" color={theme.text} />
        ))}
        <DecimalNumber className="t3-rest" x={prodRight} y={WS.pY} value={m.rest} digits={4} size={SZ.text} anchor="end" color={theme.text} />
        <line className="t3-rule" x1={ws} x2={ws + m.row.w} y1={WS.ruleY} y2={WS.ruleY} stroke={theme.textDim} strokeWidth={2} />
        <Tex className="t3-sum-label" x={fc - 6} y={WS.sumY} tex="a \cdot b =" anchor="end" size={SZ.tex} />
        <DecimalNumber className="t3-sum" x={fc + 6} y={WS.sumY} value={m.partial[0]} digits={4} size={SZ.text} anchor="start" />
      </g>
      {/* a itself: stage 2's vector, which moves into the worksheet */}
      <SentenceVector trace={trace} className="t3-arow t3-ws" labelClass="t3-sv-label" />

      {/* ------------------------------------------------ cos θ = a · b / (‖a‖ ‖b‖) */}
      <g className="t3-frac">
        <Tex className="t3-frac-static" x={fc - 106} y={fy} tex="\cos\theta =" anchor="end" size={SZ.tex} />
        <line className="t3-frac-line" x1={fc - 94} x2={fc + 94} y1={fy} y2={fy} stroke={theme.text} strokeWidth={2} />
        <DecimalNumber className="t3-num" x={fc} y={fy - 24} value={m.best.dot} digits={4} size={SZ.text} />
        <DecimalNumber className="t3-den-a" x={fc - 16} y={fy + 24} value={sim.query.norm} digits={3} size={SZ.text} anchor="end" color={role.follow} />
        <Label className="t3-frac-static" x={fc} y={fy + 24} text="×" size={SZ.text} color={theme.textDim} />
        <DecimalNumber className="t3-den-b" x={fc + 16} y={fy + 24} value={m.best.norm} digits={3} size={SZ.text} anchor="start" color={role.best} />
        <Label className="t3-eq" x={fc + 112} y={fy} text="=" size={SZ.text} />
        <Tex className="t3-theta" x={fc} y={WS.thetaY} tex={String.raw`\theta = ${m.deg.toFixed(1)}^\circ`} size={SZ.tex} />
      </g>
      <DecimalNumber className="t3-result" x={fc + 130} y={fy} value={m.best.cos} digits={3} size={RESULT} anchor="start" color={role.best} />
      {/* b's question beside its arrow; outside .t3-plane because it flies into the list's first row */}
      <Label className="t3-pl-b t3-pl-quote" x={m.quoteX} y={m.quotePos.y} text={m.quotePos.text} anchor="start" size={m.quoteSize} color={role.best} />

      {/* ------------------------------------------------ the closest question of 3 topics (row 0's value is .t3-result, moved there; row 0's text replaces the flown quote) */}
      <ClosestList trace={trace} prefix="t3" firstValue={false} />

      <Captions className="c1" text={m.caps.c1} />
      <Captions className="c2" text={m.caps.c2} />
      <Captions className="c3" text={m.caps.c3} />
    </Scene>
  );
}
