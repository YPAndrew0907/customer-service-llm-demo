// Simple mode, stage 5: emotion. x goes through a hidden layer (not shown) and comes out as h;
// the top feeling's weights times h, line by line, plus the other 764 products and a bias, add up to
// a score z; a sigmoid turns z into a probability p; the top 5 probabilities as bars (stage 6 starts there).
import gsap from "gsap";
import { useMemo } from "react";
import type { Trace } from "../../types/trace";
import { drawPath, fadeIn, fadeOut, moveTo, setNumber, tweenValue } from "../../viz/anim";
import {
  Arrow, Curve, Distribution, distributionLayout, GuideLines, Highlight, KNOCKOUT, Label, MONO, MONO_EM, NUM_STYLE, NumberPlane,
  numberChars, planeMapper, Scene, setGuideLines, Tex, UI_EM, VectorColumn, vectorColumnLayout, type PlaneSpec,
} from "../../viz/primitives";
import { fmt, role, theme } from "../../viz/theme";
import { useSceneTimeline } from "../../viz/timeline";
import { L } from "../layout";
import { looksEnglish } from "../pieces";
import { sigmoid } from "../shared";
import type { SceneProps } from "../types";
import { Captions, COL, DIMS, holdUntil, q, qa, SIDE, swap, SZ } from "./common";
import { xColumnGeom } from "./T04Context";

// ------------------------------------------------------------------ shared with stage 6: the bars

/** The top-5 probability bars: the last frame of stage 5 and the first of stage 6. */
export const BARS = { x: 190, y: 200, w: 800, h: 280, n: 5 } as const;

export function barsModel(trace: Trace) {
  const e = trace.emotion;
  const top = e.top.slice(0, BARS.n);
  const items = top.map((t, i) => ({ label: t.label, value: t.p, color: i === 0 ? role.follow : role.base }));
  const dl = distributionLayout(BARS.w, BARS.h, items.length);
  const vChars = Math.max(1, ...items.map((it) => fmt(it.value, 3).length));
  const vSize = Math.min(SZ.text, (dl.slot * 0.94) / (MONO_EM * vChars));
  // labels shrink (never rotate) when a long feeling name would not fit its slot
  const maxChars = Math.max(1, ...items.map((it) => Array.from(it.label).length));
  const labelSize = Math.min(SZ.text, Math.floor((dl.slot * 0.94) / (UI_EM * maxChars)));
  const thr = e.threshold;
  const thrY = BARS.y + BARS.h - dl.barH(thr);
  return {
    items, dl, vSize, labelSize, thr, thrY,
    more: e.labels.length - items.length,
    /** centre of bar i's printed value, in viewBox units */
    valueAt: (i: number) => ({ x: BARS.x + dl.cx(i), y: BARS.y + BARS.h - dl.barH(items[i]?.value ?? 0) - 6 - vSize * 0.6 }),
    labelY: BARS.y + BARS.h + 8 + labelSize * 0.6,
  };
}

/** The bars with the 0.5 line and the "23 more" note. Parts: .eb-dist (Distribution), .eb-thr, .eb-thr-label, .eb-more. */
export function EmotionBars({ trace, className }: { trace: Trace; className?: string }) {
  const b = barsModel(trace);
  return (
    <g className={className}>
      {/* drawn first, so bars cover it and the values' knockout cuts it */}
      <line className="eb-thr" x1={BARS.x} x2={BARS.x + BARS.w} y1={b.thrY} y2={b.thrY} stroke={theme.textDim} strokeWidth={2} strokeDasharray="6 6" />
      <Distribution className="eb-dist" x={BARS.x} y={BARS.y} w={BARS.w} h={BARS.h} items={b.items} labelSize={b.labelSize} valueSize={SZ.text} />
      <Label className="eb-thr-label" x={BARS.x + BARS.w + 16} y={b.thrY} text={fmt(b.thr, 1)} anchor="start" size={SZ.note} mono color={theme.textDim} />
      <Label className="eb-more" x={BARS.x + BARS.w + 16} y={b.labelY} text={`${b.more} more`} anchor="start" size={SZ.note} color={theme.textDim} />
    </g>
  );
}

// ------------------------------------------------------------------ model

const round4 = (v: number) => Math.round(v * 1e4) / 1e4;
const W4 = 4;
/** the worked sum: weights column, h column, products; rows share COL's grid */
const SUM = { wX: 250, gap: 64 } as const;

function model(trace: Trace) {
  const e = trace.emotion;
  const xg = xColumnGeom(trace);
  const top = e.top[0];
  const k = Math.max(0, e.labels.indexOf(top.label));
  const ps = e.partial_sums.find((p) => p.label === top.label) ?? e.partial_sums[0];
  const hidden = e.out_proj.W_shape[1];
  const more = hidden - DIMS;
  const colLay = (values: number[], digits: number) => vectorColumnLayout({ values, cellH: COL.cellH, digits, ellipsis: true, size: SZ.text });
  const rowY = (i: number) => COL.y + (i + 0.5) * COL.cellH;

  // beat 1: x -> (hidden layer) -> h
  const hv = e.dense.out.first.slice(0, DIMS);
  const HC = colLay(hv, COL.digits);
  const xLeft = SIDE;
  const hLeft = L.W - SIDE - HC.w;
  const midY = rowY(2) - COL.cellH / 2;
  const arrow = { from: [xLeft + xg.lay.w + 24, midY] as [number, number], to: [hLeft - 24, midY] as [number, number] };

  // beat 2: weights column beside h, each line's product on the same line. Products are printed at 4
  // decimals; "the other 764" is what is left of z after them and the bias, so the column adds up digit
  // by digit (it equals partial_sums.rest plus the products 5..8 of the trace up to rounding).
  const w = e.out_proj.W_first[k].slice(0, DIMS);
  const WC = colLay(w, W4);
  // each product is computed from the factors as printed (w at 4 decimals, h at 3), so a viewer can check it
  const terms = ps.terms.slice(0, DIMS).map((t) => round4(round4(t[0]) * (Math.round(t[1] * 1e3) / 1e3)));
  const s4 = round4(terms.reduce((a, b) => a + b, 0));
  const bias = round4(ps.bias);
  const z4 = round4(ps.z);
  const rest = round4(z4 - bias - s4);
  const hX = SUM.wX + WC.w + SUM.gap;
  const timesX = SUM.wX + WC.w + SUM.gap / 2;
  const eqX = hX + HC.w + SUM.gap / 2;
  const sumRows = [...terms, rest, bias];
  const numW = numberChars([...sumRows, z4], W4) * MONO_EM * SZ.text;
  const prodRight = eqX + 44 + numW;
  const plusX = prodRight - numW - 6;
  const ruleY = rowY(DIMS + 1) + COL.cellH / 2 + 2;
  const zY = rowY(DIMS + 2) + 6;

  // beat 3: the sigmoid
  const R = Math.max(6, Math.ceil(Math.abs(top.z)) + 2);
  const plane: PlaneSpec = { x: 130, y: 210, w: 560, h: 260, xRange: [-R, R], yRange: [0, 1] };
  const map = planeMapper(plane);
  const zAxis = map(top.z, 0);
  const dot = map(top.z, top.p);
  const zHalf = (fmt(top.z, 3).length * MONO_EM * SZ.text) / 2;
  const pHalf = (fmt(top.p, 3).length * MONO_EM * SZ.text) / 2;
  // p is read off the vertical axis, like a tick label (on its right when z < 0, where the guide comes from the left)
  const [ox] = map(0, 0);
  const pAt = { x: top.z >= 0 ? ox - 14 - pHalf : ox + 14 + pHalf, y: dot[1] };
  const yTicks = [0.5, 1].map((v) => ({ v, y: map(0, v)[1] })).filter((t) => Math.abs(t.y - dot[1]) >= 28);

  const bars = barsModel(trace);
  const thr = e.threshold;
  const sure = top.p >= thr;
  return {
    xg, top, ps, more, hv, HC, WC, xLeft, hLeft, midY, arrow, w, terms, bias, z4, rest, hX, timesX, eqX, sumRows, numW, plusX, ruleY, zY, rowY,
    R, plane, map, zAxis, dot, zHalf, pHalf, pAt, ox, yTicks, prodRight, bars, hiddenSize: hidden,
    zExpo: top.z < 0 ? `-(-${fmt(-top.z, 3)})` : `-${fmt(top.z, 3)}`,
    caps: {
      c1: `First, x passes through a hidden layer and comes out as h, a new list of ${hidden} numbers.`,
      c2: "Each feeling has its own list of weights. Multiply them by h, add everything up, add a bias: a score.",
      c3: "This S-curve, a sigmoid, turns any score into a probability between 0 and 1.",
      c4: (sure
        ? `“${top.label}” ${fmt(top.p, 3)}: above the ${fmt(thr, 1)} line, so the model counts it.`
        : `“${top.label}” ${fmt(top.p, 3)}: the model is unsure (below ${fmt(thr, 1)}).`) +
        (looksEnglish(trace) ? "" : " It was trained on English, so this score says little about a message in another language."),
    },
  };
}

type Model = ReturnType<typeof model>;


// ------------------------------------------------------------------ timeline

function build(tl: gsap.core.Timeline, root: SVGSVGElement, m: Model) {
  const xcol = q(root, ".t5-x");
  const hcol = q(root, ".t5-h");
  const hLabel = q(root, ".t5-h-label");

  // ---- beat 1: x -> hidden layer -> h
  fadeIn(tl, q(root, ".c1"), 0.4, 0.3);
  moveTo(tl, xcol, { x: m.xLeft, y: COL.y }, 0.9, 0.3);
  moveTo(tl, q(root, ".t5-x-label"), { x: m.xLeft + m.xg.lay.w / 2, y: m.xg.labelY }, 0.9, 0.3);
  fadeOut(tl, q(root, ".t5-x-note"), 0.4, 0.3);
  drawPath(tl, q<SVGGeometryElement>(root, ".t5-arrow"), 0.6, 1.2);
  fadeIn(tl, q(root, ".t5-hidden"), 0.4, 1.4);
  tl.fromTo(hcol, { x: m.arrow.to[0] - m.HC.w, y: COL.y }, { x: m.hLeft, y: COL.y, duration: 0.8, ease: theme.ease.out, immediateRender: true }, 1.8);
  fadeIn(tl, hcol, 0.4, 1.8);
  fadeIn(tl, hLabel, 0.4, 2.3);

  // ---- beat 2: the top feeling's weights beside h; multiply line by line, add up
  tl.addLabel("row", 4.7); // c1 stays 4 s after its fade-in
  fadeOut(tl, q(root, ".c1"), 0.3, "row");
  fadeIn(tl, q(root, ".c2"), 0.4, "row+=0.3");
  fadeOut(tl, [xcol, q(root, ".t5-x-label"), q(root, ".t5-arrow"), q(root, ".t5-hidden")], 0.4, "row");
  moveTo(tl, hcol, { x: m.hX, y: COL.y }, 0.9, "row+=0.2");
  moveTo(tl, hLabel, { x: m.hX + m.HC.w / 2, y: m.xg.labelY }, 0.9, "row+=0.2");
  const wcol = q(root, ".t5-w");
  tl.fromTo(wcol, { x: SUM.wX - 40, y: COL.y }, { x: SUM.wX, y: COL.y, duration: 0.7, ease: theme.ease.out, immediateRender: true }, "row+=0.7");
  fadeIn(tl, [wcol, q(root, ".t5-w-label")], 0.4, "row+=0.7");

  // line j: band, ×, =, product
  const band = q(root, ".t5-band");
  let t = 1.4;
  m.terms.forEach((_, j) => {
    const slow = j < 2;
    const y = m.rowY(j) - COL.cellH / 2 + 3;
    if (j === 0) {
      tl.set(band, { x: SUM.wX - 14, y }, `row+=${t}`);
      fadeIn(tl, band, 0.25, `row+=${t}`);
    } else moveTo(tl, band, { x: SUM.wX - 14, y }, 0.25, `row+=${t}`);
    fadeIn(tl, qa(root, `.t5-sign[data-j="${j}"]`), 0.25, `row+=${t + 0.1}`);
    fadeIn(tl, qa(root, `.t5-prod[data-j="${j}"], .t5-op[data-j="${j}"]`), 0.3, `row+=${t + (slow ? 0.35 : 0.2)}`);
    t += slow ? 0.75 : 0.45;
  });
  fadeOut(tl, band, 0.3, `row+=${t}`);
  fadeIn(tl, q(root, ".t5-rest"), 0.35, `row+=${t + 0.1}`);
  fadeIn(tl, q(root, ".t5-bias"), 0.35, `row+=${t + 0.45}`);
  drawPath(tl, q<SVGGeometryElement>(root, ".t5-rule"), 0.3, `row+=${t + 0.8}`);
  fadeIn(tl, qa(root, ".t5-z, .t5-z-label"), 0.4, `row+=${t + 1.05}`);
  tl.addLabel("sig", `row+=${Math.max(t + 1.9, 4.3)}`); // c2 stays at least 4 s

  // ---- beat 3: the sigmoid turns z into p
  fadeOut(tl, q(root, ".c2"), 0.3, "sig");
  fadeIn(tl, q(root, ".c3"), 0.4, "sig+=0.3");
  fadeOut(tl, [wcol, hcol, hLabel, ...qa(root, ".t5-w-label, .t5-sign, .t5-prod, .t5-op, .t5-rest, .t5-bias, .t5-rule, .t5-z-label")], 0.4, "sig");
  const np = q(root, ".t5-plane");
  qa<SVGGeometryElement>(np, ".np-axis").forEach((a) => drawPath(tl, a, 0.5, "sig+=0.3"));
  fadeIn(tl, qa(root, ".t5-ytick, .t5-zname"), 0.4, "sig+=0.5");
  drawPath(tl, q<SVGGeometryElement>(root, ".t5-curve"), 0.8, "sig+=0.7");
  fadeIn(tl, q(root, ".t5-f1"), 0.4, "sig+=0.8");
  // z (now at 3 decimals) moves to its place under the axis
  const z = q(root, ".t5-z");
  const zText = z.querySelector("text") ?? z;
  swap(tl, "sig+=0.4", (on) => setNumber(zText, m.top.z, on ? 3 : W4));
  moveTo(tl, z, { x: m.zAxis[0] + m.zHalf, y: m.zAxis[1] + 30 }, 0.9, "sig+=0.4");
  // a dot rises from z on the axis to the curve: its height is p
  const g = q(root, ".t5-guides");
  const gy = q(g, ".guide-y");
  setGuideLines(g, m.plane, [m.top.z, 0]);
  fadeIn(tl, g, 0.2, "sig+=1.5");
  tweenValue(tl, 0, m.top.p, (p) => setGuideLines(g, m.plane, [m.top.z, p]), { dur: 0.9, pos: "sig+=1.6" });
  // the dot's height read off the vertical axis: that is p
  fadeIn(tl, gy, 0.3, "sig+=2.5");
  fadeIn(tl, q(root, ".t5-p"), 0.3, "sig+=2.6");
  fadeIn(tl, q(root, ".t5-f2"), 0.4, "sig+=2.7");
  tl.addLabel("bars", "sig+=4.4"); // c3 stays 4.1 s

  // ---- beat 4: the top 5 probabilities as bars; p becomes the first bar's value
  fadeOut(tl, q(root, ".c3"), 0.3, "bars");
  fadeIn(tl, q(root, ".c4"), 0.4, "bars+=0.3");
  fadeOut(tl, [np, q(root, ".t5-curve"), g, z, ...qa(root, ".t5-ytick, .t5-zname, .t5-f1, .t5-f2")], 0.4, "bars");
  const pLabel = q(root, ".t5-p");
  const v0 = m.bars.valueAt(0);
  moveTo(tl, pLabel, { x: v0.x, y: v0.y }, 0.9, "bars+=0.1");
  const eb = q(root, ".t5-bars");
  const bars = qa(eb, ".dist-bar");
  const vals = qa(eb, ".dist-value");
  fadeIn(tl, qa(eb, ".dist-axis"), 0.3, "bars+=0.1");
  tl.fromTo(bars[0], { scaleY: 0 }, { scaleY: 1, duration: 0.9, ease: theme.ease.inOut, immediateRender: true }, "bars+=0.1");
  // one value, one place: the moving p becomes the bar's own value when it lands
  tl.set(pLabel, { opacity: 0 }, "bars+=1.0");
  fadeIn(tl, vals[0], 0.01, "bars+=1.0");
  fadeIn(tl, qa(eb, ".dist-label"), 0.4, "bars+=0.5", 0.06);
  tl.fromTo(bars.slice(1), { scaleY: 0 }, { scaleY: 1, duration: 0.5, ease: theme.ease.out, stagger: 0.08, immediateRender: true }, "bars+=1.0");
  fadeIn(tl, vals.slice(1), 0.3, "bars+=1.3", 0.08);
  drawPath(tl, q<SVGGeometryElement>(eb, ".eb-thr"), 0.5, "bars+=1.8");
  fadeIn(tl, qa(eb, ".eb-thr-label, .eb-more"), 0.4, "bars+=2.1");
  holdUntil(tl, "bars+=4.4"); // c4 stays at least 4 s
}

// ------------------------------------------------------------------ scene

export default function T05Feeling({ trace, controls }: SceneProps) {
  const m = useMemo(() => model(trace), [trace]);
  const ref = useSceneTimeline((tl, root) => build(tl, root, m), [m], controls);
  const xCx = m.xg.x + m.xg.lay.w / 2;
  const hCx = m.hLeft + m.HC.w / 2;
  const fx = 780;
  const numText = (cls: string, j: number, v: number, y: number) => (
    <text key={`${cls}${j}`} className={cls} data-j={j} x={m.prodRight} y={y} textAnchor="end" dominantBaseline="central"
      fontFamily={MONO} fontSize={SZ.text} fill={theme.text} style={NUM_STYLE}>{fmt(v, W4)}</text>
  );
  return (
    <Scene ref={ref} aria-label="Emotion">
      {/* x, where stage 4 left it */}
      <VectorColumn className="t5-x" x={m.xg.x} y={COL.y} values={m.xg.values} cellH={COL.cellH} digits={COL.digits} size={SZ.text} ellipsis color={role.base} />
      <Tex className="t5-x-label" x={xCx} y={m.xg.labelY} tex="x" size={SZ.tex} color={role.base} />
      <Label className="t5-x-note" x={xCx} y={m.xg.noteY} text={m.xg.note} size={SZ.note} color={theme.textDim} />

      {/* the hidden layer and h */}
      <Arrow className="t5-arrow" from={m.arrow.from} to={m.arrow.to} color={theme.textDim} />
      <Label className="t5-hidden" x={(m.arrow.from[0] + m.arrow.to[0]) / 2} y={m.midY - 28} text="a hidden layer (not shown)" size={SZ.note} color={theme.textDim} />
      <VectorColumn className="t5-h" x={m.hLeft} y={COL.y} values={m.hv} cellH={COL.cellH} digits={COL.digits} size={SZ.text} ellipsis color={role.base} />
      <Tex className="t5-h-label" x={hCx} y={m.xg.labelY} tex="h" size={SZ.tex} color={role.base} />

      {/* the worked sum: weights × h = products, then the other 764, the bias, z */}
      <Highlight className="t5-band" x={0} y={0} w={m.prodRight - SUM.wX + 28} h={COL.cellH - 6} color={theme.text} opacity={0.07} />
      <VectorColumn className="t5-w" x={SUM.wX} y={COL.y} values={m.w} cellH={COL.cellH} digits={W4} size={SZ.text} ellipsis color={role.base} />
      <g className="t5-w-label">
        <Label x={SUM.wX + m.WC.w / 2} y={m.xg.labelY - 30} text="weights for" size={SZ.note} color={theme.textDim} />
        <Label x={SUM.wX + m.WC.w / 2} y={m.xg.labelY} text={`“${m.top.label}”`} size={SZ.text} />
      </g>
      {m.terms.map((_, j) => (
        <g key={j} className="t5-sign" data-j={j}>
          <Label x={m.timesX} y={m.rowY(j)} text="×" size={SZ.text} color={theme.textDim} />
          <Label x={m.eqX} y={m.rowY(j)} text="=" size={SZ.text} color={theme.textDim} />
        </g>
      ))}
      {m.terms.map((v, j) => numText("t5-prod", j, v, m.rowY(j)))}
      {m.terms.map((v, j) => (j > 0 && v >= 0 ? (
        <Label key={j} className="t5-op" data-j={j} x={m.plusX} y={m.rowY(j)} text="+" size={SZ.text} mono color={theme.textDim} />
      ) : <g key={j} className="t5-op" data-j={j} />))}
      <g className="t5-rest">
        {m.rest >= 0 && <Label x={m.plusX} y={m.rowY(DIMS)} text="+" size={SZ.text} mono color={theme.textDim} />}
        {numText("t5-rest-n", 0, m.rest, m.rowY(DIMS))}
        <Label x={m.prodRight + 20} y={m.rowY(DIMS)} text={`the other ${m.more} products`} anchor="start" size={SZ.note} color={theme.textDim} />
      </g>
      <g className="t5-bias">
        {m.bias >= 0 && <Label x={m.plusX} y={m.rowY(DIMS + 1)} text="+" size={SZ.text} mono color={theme.textDim} />}
        {numText("t5-bias-n", 0, m.bias, m.rowY(DIMS + 1))}
        <Label x={m.prodRight + 20} y={m.rowY(DIMS + 1)} text="bias" anchor="start" size={SZ.note} color={theme.textDim} />
      </g>
      <line className="t5-rule" x1={m.plusX - 14} x2={m.prodRight + 4} y1={m.ruleY} y2={m.ruleY} stroke={theme.textDim} strokeWidth={2} />
      <g className="t5-z" transform={`translate(${m.prodRight} ${m.zY})`}>
        <text x={0} y={0} textAnchor="end" dominantBaseline="central" fontFamily={MONO} fontSize={SZ.text} fill={role.follow}
          data-value={m.top.z} style={{ ...NUM_STYLE, ...KNOCKOUT }}>{fmt(m.z4, W4)}</text>
      </g>
      <Label className="t5-z-label" x={m.prodRight + 20} y={m.zY} text="the score z" anchor="start" size={SZ.text} color={role.follow} />

      {/* the sigmoid: no x tick labels, the only number on that axis is z */}
      <NumberPlane className="t5-plane" {...m.plane} showGrid={false} showTicks={false} />
      {m.yTicks.map((t) => <Label key={t.v} className="t5-ytick" x={m.ox - 14} y={t.y} text={fmt(t.v, t.v === 1 ? 0 : 1)} anchor="end" size={SZ.note} mono color={theme.textDim} />)}
      {m.yTicks.length === 0 && <g className="t5-ytick" />}
      <Label className="t5-zname" x={m.plane.x + m.plane.w + 14} y={m.zAxis[1]} text="z" anchor="start" size={SZ.note} color={theme.textDim} />
      <Curve className="t5-curve" plane={m.plane} fn={sigmoid} color={role.base} />
      <GuideLines className="t5-guides" plane={m.plane} point={[m.top.z, m.top.p]} color={role.follow} />
      <text className="t5-p" transform={`translate(${m.pAt.x} ${m.pAt.y})`} textAnchor="middle" dominantBaseline="central"
        fontFamily={MONO} fontSize={m.bars.vSize} fill={role.follow} style={{ ...NUM_STYLE, ...KNOCKOUT }}>{fmt(m.top.p, 3)}</text>
      <Tex className="t5-f1" x={fx} y={280} tex={String.raw`p = \dfrac{1}{1 + e^{-z}}`} size={SZ.tex} anchor="start" />
      <Tex className="t5-f2" x={fx} y={390} tex={String.raw`= \dfrac{1}{1 + e^{${m.zExpo}}} = ${fmt(m.top.p, 3)}`} size={SZ.tex} anchor="start" />

      {/* the bars */}
      <EmotionBars trace={trace} className="t5-bars" />

      <Captions className="c1" text={m.caps.c1} />
      <Captions className="c2" text={m.caps.c2} />
      <Captions className="c3" text={m.caps.c3} />
      <Captions className="c4" text={m.caps.c4} />
    </Scene>
  );
}
