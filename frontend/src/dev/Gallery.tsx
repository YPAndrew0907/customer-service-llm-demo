// Primitives gallery (?gallery=1). Every card is a 1280 x 720 Scene driven by one looping timeline
// built with useSceneTimeline, demonstrating a primitive the way a scene would use it. All numbers
// are copied from the real fixtures (fixtures/struggling.json etc.).
// URL options: &paused=1, &seek=0..1 (progress of every card), &card=<id>, &cols=1.
import gsap from "gsap";
import { createContext, useContext, useMemo, useState, type CSSProperties, type ReactNode } from "react";
import type { SceneControls } from "../scenes/types";
import { drawPath, fadeIn, fadeOut, flyClone, holdBeat, moveTo, pulse, recolor, setNumber, tweenNumber, tweenValue } from "../viz/anim";
import {
  AngleArc, Arrow, AttentionArcs, attentionLayout, Caption, Curve, DecimalNumber, Distribution, GuideLines, Highlight, Label,
  Matrix, matrixLayout, monoWidth, NumberPlane, RowVector, rowVectorLayout, Scene, setGuideLines, Tex, TokenChip, tokenChipWidth,
  VectorArrow, VectorColumn, type PlaneSpec,
} from "../viz/primitives";
import { theme, tokenColor } from "../viz/theme";
import { useSceneTimeline, type TimelineBuilder } from "../viz/timeline";

// ------------------------------------------------------------------ data (real fixture values)

type Tok = { id: number; text: string; space: boolean; special: boolean };

// fixtures/struggling.json: "I'm really struggling with my calculus homework and the exam is tomorrow."
const STRUGGLING_TOKENS: Tok[] = [
  { id: 0, text: "<s>", space: false, special: true }, { id: 100, text: "I", space: false, special: false },
  { id: 437, text: "'m", space: false, special: false }, { id: 269, text: "really", space: true, special: false },
  { id: 3306, text: "struggling", space: true, special: false }, { id: 19, text: "with", space: true, special: false },
  { id: 127, text: "my", space: true, special: false }, { id: 41454, text: "calculus", space: true, special: false },
  { id: 19122, text: "homework", space: true, special: false }, { id: 8, text: "and", space: true, special: false },
  { id: 5, text: "the", space: true, special: false }, { id: 10743, text: "exam", space: true, special: false },
  { id: 16, text: "is", space: true, special: false }, { id: 3859, text: "tomorrow", space: true, special: false },
  { id: 4, text: ".", space: false, special: false }, { id: 2, text: "</s>", space: false, special: true },
];

// layers[5].attention[3] (layer 6, head 4), rows = query, cols = key, rounded to 3 decimals
const ATTN_L6_H4 = [
  [0.89, 0.001, 0.001, 0, 0, 0.001, 0.002, 0.004, 0.001, 0.001, 0.002, 0.002, 0.001, 0.001, 0.093, 0.001],
  [0.073, 0.002, 0.059, 0.029, 0.514, 0.18, 0.008, 0.018, 0.067, 0.006, 0.001, 0.001, 0, 0.001, 0.039, 0.001],
  [0.001, 0, 0.002, 0.008, 0.955, 0.026, 0.002, 0, 0.001, 0.001, 0, 0, 0, 0, 0.003, 0],
  [0.006, 0, 0.002, 0.005, 0.952, 0.016, 0.001, 0, 0.002, 0.001, 0, 0, 0, 0.001, 0.012, 0],
  [0.324, 0.003, 0.001, 0.014, 0.036, 0.456, 0.011, 0.015, 0.013, 0.01, 0.002, 0, 0, 0, 0.114, 0.001],
  [0.025, 0.004, 0.001, 0.003, 0.011, 0.009, 0.014, 0.052, 0.781, 0.041, 0.001, 0.004, 0.001, 0, 0.049, 0.003],
  [0.088, 0, 0.001, 0, 0.003, 0.006, 0.001, 0.087, 0.731, 0.002, 0, 0.021, 0, 0, 0.057, 0.001],
  [0.686, 0.001, 0.001, 0.001, 0, 0.001, 0.001, 0.168, 0.001, 0.007, 0, 0.001, 0.002, 0, 0.126, 0.003],
  [0.696, 0.001, 0.002, 0.001, 0.001, 0.002, 0.014, 0.056, 0.012, 0.005, 0.001, 0.014, 0.001, 0.023, 0.169, 0.001],
  [0.103, 0.008, 0.011, 0.016, 0.059, 0.006, 0.002, 0, 0.005, 0.055, 0.041, 0.126, 0.208, 0.133, 0.221, 0.007],
  [0.026, 0, 0, 0, 0.001, 0, 0, 0.01, 0.017, 0.002, 0.001, 0.866, 0.008, 0.004, 0.054, 0.01],
  [0.57, 0, 0, 0, 0.001, 0.001, 0.001, 0.038, 0.002, 0.004, 0.002, 0.134, 0.013, 0.068, 0.16, 0.005],
  [0.02, 0.001, 0, 0, 0.001, 0, 0, 0, 0, 0.013, 0.022, 0.17, 0.218, 0.479, 0.064, 0.012],
  [0.257, 0.002, 0.001, 0.001, 0, 0, 0, 0, 0, 0.004, 0.004, 0.048, 0.025, 0.609, 0.047, 0.002],
  [0.837, 0.003, 0.002, 0.002, 0.002, 0.003, 0.002, 0.002, 0.003, 0.001, 0.001, 0.004, 0.001, 0.005, 0.13, 0.002],
  [0.76, 0.004, 0.007, 0.002, 0.006, 0.001, 0.001, 0.004, 0.001, 0.005, 0.003, 0.003, 0.007, 0.006, 0.186, 0.003],
];

// rows of E (first 8 of 768 components): embedding.word for the message's ids, embedding.sample_rows for the rest
const E_ROWS: { id: number; first: number[] }[] = [
  { id: 2059, first: [0.0301, -0.049, -0.2078, -0.0657, -0.0894, 0.046, -0.1694, 0.2074] },
  { id: 3306, first: [-0.0978, -0.1278, -0.0879, 0.0835, 0.0865, 0.0851, -0.0776, 0.0795] },
  { id: 13560, first: [-0.051, -0.3865, 0.1107, -0.0114, -0.0605, -0.0883, 0.0031, 0.2] },
  { id: 15472, first: [-0.1372, -0.2572, 0.0329, -0.2469, 0.142, -0.2726, 0.078, -0.0879] },
  { id: 25690, first: [-0.209, 0.0023, 0.0301, -0.231, -0.0029, 0.0182, 0.0344, -0.2577] },
  { id: 41454, first: [-0.0069, 0.007, 0.0231, 0.4363, 0.1158, -0.0474, -0.0057, 0.1345] },
];
const E_3306 = E_ROWS[1].first; // ␣struggling, token 4
const E_41454 = E_ROWS[5].first; // ␣calculus, token 7
const E_100 = [-0.0267, 0.0894, 0.0135, -0.0597, 0.0197, -0.0312, -0.0214, -0.0658]; // "I", token 1, |E[100]| = 2.5648

// emotion.top (struggling): p = sigmoid(z)
const EMOTION_TOP = [
  { label: "disappointment", z: -0.2287, p: 0.4431 }, { label: "neutral", z: -1.1335, p: 0.2435 },
  { label: "sadness", z: -1.8679, p: 0.1338 }, { label: "annoyance", z: -2.7348, p: 0.061 },
  { label: "realization", z: -3.2998, p: 0.0356 }, { label: "nervousness", z: -3.4773, p: 0.03 },
];
const LOVE_Z = 2.9001; // fixtures/i-love-dessert.json, emotion "love", p = 0.9479

// similarity.projection (2-D PCA shadow): the query and the best reference "I'm scared about my exam tomorrow." (cos 0.748 in 768-D)
const PROJ_QUERY = [0.1741, 0.0983] as const;
const PROJ_BEST = [0.1045, 0.382] as const;

// fixtures/i-am-not-afraid.json
const AFRAID_TOKENS: Tok[] = [
  { id: 0, text: "<s>", space: false, special: true }, { id: 100, text: "I", space: false, special: false },
  { id: 524, text: "am", space: true, special: false }, { id: 45, text: "not", space: true, special: false },
  { id: 6023, text: "afraid", space: true, special: false }, { id: 4, text: ".", space: false, special: false },
  { id: 2, text: "</s>", space: false, special: true },
];

// ------------------------------------------------------------------ plumbing

const params = new URLSearchParams(window.location.search);
const SEEK = params.get("seek") === null ? null : Number(params.get("seek"));
const PAUSED = params.get("paused") === "1";
const ONLY = params.get("card");
const COLS = Math.max(1, Number(params.get("cols") ?? 2) || 2);

const ControlsCtx = createContext<SceneControls>({ playing: true, speed: 1 });

function q<T extends Element = SVGGraphicsElement>(root: ParentNode, sel: string): T {
  const el = root.querySelector(sel);
  if (!el) throw new Error(`gallery: no element matches ${sel}`);
  return el as T;
}
function qa<T extends Element = SVGGraphicsElement>(root: ParentNode, sel: string): T[] {
  return Array.from(root.querySelectorAll(sel)) as T[];
}

function Card({ id, title, note, build, children }: { id: string; title: string; note: string; build: TimelineBuilder; children: ReactNode }) {
  const controls = useContext(ControlsCtx);
  const ref = useSceneTimeline(
    (tl, root) => {
      build(tl, root);
      tl.repeat(-1).repeatDelay(0.6);
    },
    [],
    controls,
  );
  return (
    <figure data-card={id} style={{ margin: 0, border: `1px solid ${theme.grid}`, borderRadius: 6, overflow: "hidden", background: theme.bgPanel }}>
      <figcaption style={{ padding: "9px 12px 8px", fontSize: 13, lineHeight: 1.35 }}>
        <span style={{ fontWeight: 600, fontSize: 14, color: theme.text }}>{title}</span>
        <span style={{ color: theme.textDim }}> {note}</span>
      </figcaption>
      <div style={{ aspectRatio: "16 / 9" }}>
        <Scene ref={ref} aria-label={title}>
          {children}
        </Scene>
      </div>
    </figure>
  );
}

const DIM = theme.textDim;

// ------------------------------------------------------------------ cards

function ArrowCard() {
  const C = [370, 360] as const;
  const hues = [theme.blue, theme.teal, theme.yellow, theme.red, theme.green, theme.purple, theme.orange, theme.white];
  const build: TimelineBuilder = (tl, root) => {
    qa<SVGGeometryElement>(root, ".radial .arrow").forEach((el, i) => drawPath(tl, el, 0.6, 0.1 + i * 0.12));
    const side = qa<SVGGeometryElement>(root, ".side .arrow");
    side.forEach((el, i) => drawPath(tl, el, 0.7, 1.3 + i * 0.45));
    fadeIn(tl, qa(root, ".side .label"), 0.4, 1.3, 0.45);
    holdBeat(tl, 1.4);
    fadeOut(tl, qa(root, ".arrow, .side .label"), 0.4);
  };
  return (
    <Card id="arrow" title="Scene · Arrow" note="Scene's defs hold a marker per theme hue; drawPath grows each shaft and the head rides on the tip. Widths 2 and 3, curve, dashed." build={build}>
      <g className="radial">
        {hues.map((c, k) => {
          const a = (k * Math.PI) / 4;
          return <Arrow key={k} from={C} to={[C[0] + 230 * Math.cos(a), C[1] - 230 * Math.sin(a)]} color={c} width={3} />;
        })}
      </g>
      <circle cx={C[0]} cy={C[1]} r={5} fill={DIM} />
      <g className="side">
        <Label x={760} y={128} text="width 2" anchor="start" size={26} color={DIM} />
        <Arrow from={[760, 172]} to={[1190, 172]} width={2} />
        <Label x={760} y={258} text="width 3" anchor="start" size={26} color={DIM} />
        <Arrow from={[760, 302]} to={[1190, 302]} width={3} color={theme.yellow} />
        <Label x={760} y={388} text="curve 90" anchor="start" size={26} color={DIM} />
        <Arrow from={[760, 500]} to={[1190, 500]} width={3} color={theme.blue} curve={90} />
        <Label x={760} y={582} text="dashed" anchor="start" size={26} color={DIM} />
        <Arrow from={[760, 626]} to={[1190, 626]} width={2} color={theme.teal} dashed />
      </g>
    </Card>
  );
}

function LabelCard() {
  const build: TimelineBuilder = (tl, root) => {
    fadeIn(tl, q(root, ".guide"), 0.4, 0);
    fadeIn(tl, qa(root, ".anchors > *:not(.guide)"), 0.5, 0.2, 0.12);
    fadeIn(tl, qa(root, ".weights .label"), 0.5, 0.5, 0.15);
    fadeIn(tl, q(root, ".cap-a"), 0.6, 1.4);
    holdBeat(tl, 1.8);
    fadeOut(tl, q(root, ".cap-a"), 0.4);
    fadeIn(tl, q(root, ".cap-b"), 0.6);
    holdBeat(tl, 1.4);
    fadeOut(tl, qa(root, ".cap-b, .anchors, .weights"), 0.4);
  };
  return (
    <Card id="label" title="Label · Caption" note="Anchors start / middle / end sit on the dots; weights 400 / 500 / 600, mono, opacity; the caption line with inline Tex." build={build}>
      <g className="anchors">
        <line className="guide" x1={380} x2={380} y1={110} y2={450} stroke={theme.gridStrong} strokeWidth={2} />
        <Label x={380} y={160} text="anchor start" anchor="start" size={32} />
        <circle cx={380} cy={160} r={5} fill={theme.yellow} />
        <Label x={380} y={280} text="anchor middle" size={32} />
        <circle cx={380} cy={280} r={5} fill={theme.yellow} />
        <Label x={380} y={400} text="anchor end" anchor="end" size={32} />
        <circle cx={380} cy={400} r={5} fill={theme.yellow} />
      </g>
      <g className="weights">
        <Label x={760} y={140} text="Regular 400" anchor="start" size={32} />
        <Label x={760} y={200} text="Medium 500" anchor="start" size={32} weight={500} />
        <Label x={760} y={260} text="Semibold 600" anchor="start" size={32} weight={600} />
        <Label x={760} y={330} text="E[657]  768 × 1" anchor="start" size={30} mono color={theme.blue} />
        <Label x={760} y={400} text="opacity 0.45 de-emphasises" anchor="start" size={30} opacity={0.45} />
      </g>
      <Caption className="cap-a" text="Each id selects one row of" tex="E \in \mathbb{R}^{50265 \times 768}" size={30} />
      <Caption className="cap-b" text="One idea on screen at a time; the caption says it in one sentence." size={30} />
    </Card>
  );
}

function TexCard() {
  const build: TimelineBuilder = (tl, root) => {
    qa(root, ".row").forEach((row, i) => fadeIn(tl, row, 0.7, 0.2 + i * 0.9));
    holdBeat(tl, 1.6);
    fadeOut(tl, qa(root, ".row"), 0.4);
  };
  const rows = [
    { name: "sigmoid", tex: "\\sigma(z) = \\frac{1}{1 + e^{-z}}" },
    { name: "cosine", tex: "\\cos\\theta = \\frac{\\mathbf{a}\\cdot\\mathbf{b}}{\\lVert\\mathbf{a}\\rVert\\,\\lVert\\mathbf{b}\\rVert}" },
    { name: "softmax", tex: "p_i = \\frac{e^{z_i/T}}{\\sum_j e^{z_j/T}}" },
  ];
  return (
    <Card id="tex" title="Tex" note="KaTeX in a foreignObject, display style, anchored without measuring; each formula fades in." build={build}>
      {rows.map((r, i) => (
        <g className="row" key={r.name}>
          <Label x={150} y={150 + i * 200} text={r.name} anchor="start" size={28} color={DIM} />
          <Tex x={720} y={150 + i * 200} tex={r.tex} size={40} display />
        </g>
      ))}
    </Card>
  );
}

function NumberCard() {
  const build: TimelineBuilder = (tl, root) => {
    const [a, b, c] = qa(root, ".num");
    tweenNumber(tl, a, 0, 2.5648, { dur: 1.4, pos: 0.3 });
    tweenNumber(tl, b, 0, -0.2287, { dur: 1.2, pos: 0.8 });
    tweenNumber(tl, c, 0, 0.4431, { dur: 1.2, pos: 1.3 });
    fadeIn(tl, qa(root, ".what"), 0.4, 0.3, 0.5);
    holdBeat(tl, 1.6);
    tl.addLabel("back");
    tweenNumber(tl, a, 2.5648, 0, { dur: 0.7, pos: "back" });
    tweenNumber(tl, b, -0.2287, 0, { dur: 0.7, pos: "back" });
    tweenNumber(tl, c, 0.4431, 0, { dur: 0.7, pos: "back" });
    fadeOut(tl, qa(root, ".what"), 0.4, "back");
  };
  const rows = [
    { tex: "\\lVert E_{100} \\rVert =", what: "norm of the row of “I”", value: 2.5648, signed: false },
    { tex: "z =", what: "logit of disappointment, signed", value: -0.2287, signed: true },
    { tex: "p = \\sigma(z) =", what: "its probability", value: 0.4431, signed: false },
  ];
  return (
    <Card id="number" title="DecimalNumber · tweenNumber" note="fmt() with a true minus sign in tabular figures; tweenNumber counts real values up and back down." build={build}>
      {rows.map((r, i) => (
        <g key={i}>
          <Tex x={560} y={170 + i * 170} tex={r.tex} size={40} anchor="end" />
          <DecimalNumber x={580} y={170 + i * 170} value={0} signed={r.signed} size={52} anchor="start" />
          <Label className="what" x={580} y={222 + i * 170} text={r.what} anchor="start" size={24} color={DIM} />
        </g>
      ))}
    </Card>
  );
}

function ColumnCard() {
  const build: TimelineBuilder = (tl, root) => {
    qa(root, ".vc").forEach((col, c) => {
      const t0 = 0.2 + c * 0.55;
      qa<SVGGeometryElement>(col, ".vc-bracket").forEach((b) => drawPath(tl, b, 0.5, t0));
      fadeIn(tl, qa(col, ".vc-cell, .vc-ellipsis"), 0.3, t0 + 0.3, 0.05);
      fadeIn(tl, qa(col, ".vc-label, .vc-footnote"), 0.4, t0 + 0.3);
    });
    fadeIn(tl, qa(root, ".variant"), 0.4, 1.8, 0.12);
    const cell = q(root, '.first .vc-cell[data-row="3"]');
    tl.to(cell, { fill: theme.yellow, duration: 0.3 }, 2.9);
    pulse(tl, cell, 2.9);
    holdBeat(tl, 1.6);
    fadeOut(tl, qa(root, ".vc, .variant"), 0.4);
  };
  return (
    <Card id="column" title="Bracket · VectorColumn" note="Brackets drawn with drawPath span exactly the rows; mono label or labelTex, ⋮ row, footnote, highlight; width follows digits." build={build}>
      <VectorColumn className="first" x={190} y={150} values={E_3306} label="E[3306]" ellipsis footnote="768 × 1" color={tokenColor(4)} />
      <VectorColumn x={520} y={150} values={E_3306} digits={4} signed labelTex="\mathbf{x}" ellipsis footnote="768 × 1" highlight={[3]} />
      <VectorColumn x={860} y={150} values={E_100} digits={2} cellH={28} label="E[100]" ellipsis footnote="768 × 1" color={tokenColor(1)} />
      <Label className="variant" x={240} y={530} text="digits 3" size={24} color={DIM} />
      <Label className="variant" x={576} y={530} text="digits 4, signed" size={24} color={DIM} />
      <Label className="variant" x={898} y={530} text="digits 2, cellH 28" size={24} color={DIM} />
    </Card>
  );
}

function RowCard() {
  const X = 104;
  const Y = 300;
  const L = rowVectorLayout({ values: E_41454, cellW: 116, ellipsis: true });
  const at = (j: number) => ({ x: X + L.cellX(j) - L.cellW / 2, y: Y - 8 });
  const build: TimelineBuilder = (tl, root) => {
    fadeIn(tl, q(root, ".rv"), 0.5, 0.1);
    const hl = q(root, ".sweep");
    fadeIn(tl, hl, 0.3, 0.7);
    for (let j = 1; j <= 3; j++) moveTo(tl, hl, at(j), 0.35, "+=0.12");
    const c3 = q(root, '.rv-cell[data-col="3"]');
    tl.to(c3, { fill: theme.yellow, duration: 0.3 }, ">");
    pulse(tl, c3, "<");
    fadeIn(tl, q(root, ".note"), 0.4, "<");
    holdBeat(tl, 1.0);
    for (let j = 4; j <= 7; j++) moveTo(tl, hl, at(j), 0.35, "+=0.12");
    holdBeat(tl, 0.8);
    fadeOut(tl, qa(root, ".rv, .sweep, .note"), 0.4);
  };
  return (
    <Card id="row" title="RowVector · Highlight" note="A Highlight placed behind the cells and moved with moveTo sweeps E[41454] (␣calculus); the largest shown component lights up." build={build}>
      <Highlight className="sweep" {...at(0)} w={L.cellW} h={L.h + 16} />
      <RowVector x={X} y={Y} values={E_41454} cellW={116} ellipsis label="E[41454]" footnote="1 × 768" color={tokenColor(7)} />
      <Label className="note" x={X + L.cellX(3)} y={Y + 120} text="largest of the first 8" size={26} color={theme.yellow} />
    </Card>
  );
}

function MatrixCard() {
  // ids >= 3306 so the message's row (3306, ␣struggling) is the top row and its copies can arc out over the matrix
  const shown = E_ROWS.filter((r) => r.id >= 3306);
  const rows = shown.map((r) => r.first.slice(0, 4));
  const MX = 190;
  const MY = 250;
  const ML = matrixLayout({ rows, ellipsisRows: true, ellipsisCols: true });
  const band = ML.rowBand(0);
  const green = tokenColor(4);
  const build: TimelineBuilder = (tl, root) => {
    const cells = qa(root, '.mx-cell[data-row="0"]');
    const rowLabel = q(root, '.mx-rowlabel[data-row="0"]');
    const target = q(root, ".target");
    const dst = qa(target, ".vc-cell");
    fadeIn(tl, q(root, ".rowhl"), 0.4, 0.4);
    tl.to([...cells, rowLabel], { fill: green, duration: 0.4 }, 0.4);
    fadeIn(tl, qa(target, ".vc-bracket, .vc-label, .vc-footnote, .vc-ellipsis"), 0.5, 1.2);
    // bottom entry first, so no copy passes over one that has already landed
    [...cells].reverse().forEach((c, k) => {
      const j = cells.length - 1 - k;
      const t = 1.3 + k * 0.12;
      flyClone(tl, c, dst[j], root, 1.0, t, { arc: 130 });
      fadeIn(tl, dst[j], 0.02, t + 0.98);
    });
    holdBeat(tl, 1.6);
    tl.addLabel("out");
    fadeOut(tl, [target, q(root, ".rowhl")], 0.4, "out");
    tl.to(cells, { fill: theme.text, duration: 0.4 }, "out");
    tl.to(rowLabel, { fill: theme.textDim, duration: 0.4 }, "out");
  };
  return (
    <Card id="matrix" title="Matrix · VectorColumn · flyClone" note="Row 3306 (␣struggling) of E lights up in its token colour; flyClone copies arc out of the matrix and become a column vector." build={build}>
      <Highlight className="rowhl" x={MX + band.x} y={MY + band.y} w={band.w} h={band.h} color={green} />
      <Matrix x={MX} y={MY} rows={rows} rowLabels={shown.map((r) => String(r.id))} label="E" footnote="50265 × 768" ellipsisRows ellipsisCols />
      <VectorColumn className="target" x={900} y={160} values={rows[0]} ellipsis label="E[3306]" footnote="768 × 1" color={green} />
    </Card>
  );
}

function PlaneCard() {
  const plane: PlaneSpec = { x: 380, y: 70, w: 540, h: 540, xRange: [-0.1, 0.5], yRange: [-0.1, 0.5] };
  const build: TimelineBuilder = (tl, root) => {
    fadeIn(tl, q(root, ".np-grid"), 0.5, 0);
    qa<SVGGeometryElement>(root, ".np-axis").forEach((a) => drawPath(tl, a, 0.6, 0.1));
    fadeIn(tl, qa(root, ".np-tick"), 0.4, 0.4, 0.02);
    drawPath(tl, q<SVGGeometryElement>(root, ".va .arrow"), 0.8, 1.0);
    fadeIn(tl, q(root, ".va .vec-label"), 0.3, 1.6);
    drawPath(tl, q<SVGGeometryElement>(root, ".vb .arrow"), 0.8, 1.8);
    fadeIn(tl, q(root, ".vb .vec-label"), 0.3, 2.4);
    drawPath(tl, q<SVGGeometryElement>(root, ".angle-arc"), 0.6, 2.8);
    fadeIn(tl, q(root, ".angle-label"), 0.3, 3.2);
    fadeIn(tl, qa(root, ".note"), 0.4, 3.3, 0.15);
    // the nearest reference changes colour, head included
    recolor(tl, [q(root, ".vb .arrow"), q(root, ".vb .vec-label")], theme.teal, 0.5, 4.0);
    holdBeat(tl, 1.4);
    fadeOut(tl, qa(root, ".np, .vec, .angle, .note"), 0.4);
  };
  return (
    <Card id="plane" title="NumberPlane · VectorArrow · AngleArc" note="The query and its nearest reference in the 2-D PCA shadow; both vectors draw in, the angle arc and θ follow, and recolor turns b teal, head included." build={build}>
      <NumberPlane {...plane} step={0.1} tickSize={20} />
      <VectorArrow className="va" plane={plane} v={PROJ_QUERY} color={theme.blue} labelTex="\mathbf{a}" labelSize={34} />
      <VectorArrow className="vb" plane={plane} v={PROJ_BEST} color={theme.yellow} labelTex="\mathbf{b}" labelSize={34} />
      <AngleArc plane={plane} a={PROJ_QUERY} b={PROJ_BEST} radius={80} labelTex="\theta" labelSize={32} />
      <Label className="note" x={980} y={150} text="2-D PCA shadow" anchor="start" size={26} color={DIM} />
      <Tex className="note" x={980} y={210} tex="\cos\theta_{768} = 0.748" anchor="start" size={30} />
      <Label className="note" x={980} y={262} text="real angle, all 768 dims" anchor="start" size={22} color={DIM} />
    </Card>
  );
}

function AttentionCard() {
  const toks = STRUGGLING_TOKENS.map((t) => t.text);
  const colors = STRUGGLING_TOKENS.map((t, i) => tokenColor(i, t.special));
  const X0 = 70;
  const X1 = 1210;
  const Y = 586;
  const AL = attentionLayout(toks, X0, X1, Y, 22);
  const bandH = AL.size * 1.5;
  const band = (i: number) => {
    const w = monoWidth(toks[i], AL.size) + 14;
    return { x: AL.xs[i] - w / 2, y: AL.labelY(i) - bandH / 2, w };
  };
  const build: TimelineBuilder = (tl, root) => {
    fadeIn(tl, qa(root, ".att-token"), 0.4, 0, 0.03);
    const hl = q(root, ".qhl");
    fadeIn(tl, hl, 0.3, 0.5);
    let t = 0.5;
    toks.forEach((_, qi) => {
      const b = band(qi);
      moveTo(tl, hl, { x: b.x, y: b.y }, qi === 0 ? 0.01 : 0.25, t);
      tl.to(hl, { attr: { width: b.w }, duration: qi === 0 ? 0.01 : 0.25, ease: theme.ease.inOut }, t);
      const arcs = qa<SVGGeometryElement>(root, `.att-arc[data-q="${qi}"]`);
      arcs.forEach((a) => drawPath(tl, a, 0.4, t + 0.2));
      fadeOut(tl, arcs, 0.2, t + 0.9);
      t += 1.0;
    });
    fadeOut(tl, [hl, ...qa(root, ".att-token")], 0.4, t);
  };
  const b0 = band(0);
  return (
    <Card id="attention" title="AttentionArcs" note="Layer 6, head 4 of the struggling message; each query's arcs redraw in turn, width = weight. Labels stagger to two rows to fit 16 tokens." build={build}>
      <Highlight className="qhl" x={b0.x} y={b0.y} w={b0.w} h={bandH} color={theme.white} opacity={0.12} />
      <AttentionArcs tokens={toks} weights={ATTN_L6_H4} x0={X0} x1={X1} y={Y} tokenColors={colors} labelSize={22} />
      <Label x={70} y={70} text="layer 6 · head 4 · query → key" anchor="start" size={26} color={DIM} />
    </Card>
  );
}

function DistributionCard() {
  const items = EMOTION_TOP.map((e, i) => ({ label: e.label, value: e.p, color: i === 0 ? theme.yellow : theme.blue }));
  const build: TimelineBuilder = (tl, root) => {
    fadeIn(tl, q(root, ".dist-axis"), 0.3, 0);
    drawPath(tl, q<SVGGeometryElement>(root, ".dist-threshold"), 0.6, 0.2);
    fadeIn(tl, q(root, ".dist-threshold-label"), 0.3, 0.6);
    const bars = qa(root, ".dist-bar");
    tl.fromTo(bars, { scaleY: 0 }, { scaleY: 1, duration: 1.0, ease: theme.ease.out, stagger: 0.1 }, 0.5);
    qa(root, ".dist-value").forEach((v, i) => {
      fadeIn(tl, v, 0.2, 0.5 + i * 0.1);
      tweenNumber(tl, v, 0, items[i].value, { dur: 1.0, pos: 0.5 + i * 0.1, ease: theme.ease.out });
    });
    fadeIn(tl, qa(root, ".dist-label"), 0.4, 0.5, 0.1);
    fadeIn(tl, q(root, ".note"), 0.4, 0.3);
    holdBeat(tl, 1.8);
    tl.addLabel("out");
    tl.to(bars, { scaleY: 0, duration: 0.6, ease: theme.ease.in, stagger: 0.04 }, "out");
    fadeOut(tl, qa(root, ".dist-value, .dist-label, .dist-threshold, .dist-threshold-label, .dist-axis, .note"), 0.4, "out");
  };
  return (
    <Card id="distribution" title="Distribution" note="Top-6 emotion probabilities grow from the baseline (scaleY) while tweenNumber counts them up; dashed threshold 0.5." build={build}>
      <Label className="note" x={130} y={70} text="p = σ(z) for 6 of the 28 labels · none reaches 0.5" anchor="start" size={26} color={DIM} />
      <Distribution x={130} y={130} w={1020} h={430} items={items} threshold={0.5} labelSize={20} valueSize={24} />
    </Card>
  );
}

function CurveCard() {
  const plane: PlaneSpec = { x: 150, y: 90, w: 980, h: 450, xRange: [-6, 6], yRange: [-0.1, 1.1] };
  const sig = (z: number) => 1 / (1 + Math.exp(-z));
  const Z0 = -4.5;
  const build: TimelineBuilder = (tl, root) => {
    fadeIn(tl, q(root, ".np"), 0.5, 0);
    drawPath(tl, q<SVGGeometryElement>(root, ".curve"), 1.4, 0.3);
    fadeIn(tl, q(root, ".formula"), 0.5, 0.7);
    const g = q(root, ".guides");
    const zEl = q(root, ".zval");
    const pEl = q(root, ".pval");
    fadeIn(tl, [g, ...qa(root, ".readout")], 0.4, 1.7);
    const go = (from: number, to: number, dur: number, pos?: number) =>
      tweenValue(tl, from, to, (z) => {
        setGuideLines(g, plane, [z, sig(z)]);
        setNumber(zEl, z, 3, true);
        setNumber(pEl, sig(z), 3);
      }, { dur, pos });
    go(Z0, EMOTION_TOP[0].z, 1.6, 2.2);
    fadeIn(tl, q(root, ".n1"), 0.3);
    holdBeat(tl, 1.0);
    fadeOut(tl, q(root, ".n1"), 0.3);
    go(EMOTION_TOP[0].z, LOVE_Z, 1.4);
    fadeIn(tl, q(root, ".n2"), 0.3);
    holdBeat(tl, 1.0);
    fadeOut(tl, q(root, ".n2"), 0.3);
    go(LOVE_Z, Z0, 1.2);
    fadeOut(tl, qa(root, ".np, .curve, .guides, .readout, .formula"), 0.4);
  };
  return (
    <Card id="curve" title="Curve · GuideLines" note="A dot slides along σ(z) with the guides following (tweenValue + setGuideLines); the readouts track z and σ(z)." build={build}>
      <NumberPlane {...plane} step={[2, 0.25]} tickSize={20} />
      <Curve plane={plane} fn={sig} />
      <Tex className="formula" x={190} y={150} tex="\sigma(z) = \frac{1}{1 + e^{-z}}" size={30} anchor="start" display />
      <GuideLines plane={plane} point={[Z0, sig(Z0)]} />
      <g className="readout">
        <Tex x={300} y={640} tex="z =" size={34} anchor="end" />
        <DecimalNumber className="zval" x={312} y={640} value={Z0} signed size={40} anchor="start" />
        <Tex x={660} y={640} tex="\sigma(z) =" size={34} anchor="end" />
        <DecimalNumber className="pval" x={672} y={640} value={sig(Z0)} size={40} anchor="start" />
      </g>
      <Label className="n1" x={900} y={640} text="disappointment, struggling" anchor="start" size={24} color={DIM} />
      <Label className="n2" x={900} y={640} text="love, “I love dessert”" anchor="start" size={24} color={DIM} />
    </Card>
  );
}

function ChipCard() {
  const SIZE = 40;
  const GAP = 28;
  const Y = 320;
  const widths = AFRAID_TOKENS.map((t) => tokenChipWidth({ text: t.text, leadingSpace: t.space, size: SIZE }));
  const total = widths.reduce((a, b) => a + b, 0) + GAP * (widths.length - 1);
  const finalX: number[] = [];
  widths.reduce((x, w, i) => (finalX.push(x), x + w + (i < widths.length - 1 ? GAP : 0)), (1280 - total) / 2);
  // the sentence as typed: the non-special chips side by side, no gaps
  const textW = widths.reduce((a, w, i) => a + (AFRAID_TOKENS[i].special ? 0 : w), 0);
  const joinedX: number[] = [];
  widths.reduce((x, w, i) => (joinedX.push(x), x + (AFRAID_TOKENS[i].special ? 0 : w)), (1280 - textW) / 2);
  const build: TimelineBuilder = (tl, root) => {
    const chips = qa(root, ".chip");
    const words = chips.filter((_, i) => !AFRAID_TOKENS[i].special);
    const specials = chips.filter((_, i) => AFRAID_TOKENS[i].special);
    chips.forEach((c, i) => AFRAID_TOKENS[i].special || gsap.set(c, { x: joinedX[i], y: Y }));
    fadeIn(tl, specials, 0.5, 1.7);
    fadeIn(tl, qa(root, ".chip-space"), 0.5, 1.9, 0.1);
    qa<SVGGeometryElement>(root, ".chip-underline").forEach((u, i) => drawPath(tl, u, 0.4, 2.3 + i * 0.08));
    fadeIn(tl, qa(root, ".chip-id"), 0.4, 2.9, 0.08);
    fadeIn(tl, q(root, ".note"), 0.5, 3.1);
    words.forEach((c) => {
      const i = chips.indexOf(c);
      moveTo(tl, c, { x: finalX[i], y: Y }, 0.8, 0.8);
    });
    holdBeat(tl, 1.8);
    tl.addLabel("out");
    fadeOut(tl, [...specials, ...qa(root, ".chip-space, .chip-underline, .chip-id, .note")], 0.4, "out");
    words.forEach((c) => {
      const i = chips.indexOf(c);
      moveTo(tl, c, { x: joinedX[i], y: Y }, 0.8, "out+=0.3");
    });
    holdBeat(tl, 0.5);
  };
  return (
    <Card id="chips" title="TokenChip" note="“I am not afraid.” splits into byte-level BPE chips; ␣ marks a leading space, underlines draw, ids appear (mono, so the joined chips read as the typed text)." build={build}>
      {AFRAID_TOKENS.map((t, i) => (
        <TokenChip key={i} data-index={i} x={finalX[i]} y={Y} text={t.text} color={tokenColor(i, t.special)} leadingSpace={t.space} special={t.special} size={SIZE} id={t.id} />
      ))}
      <Label className="note" x={640} y={520} text="7 tokens: <s> and </s> mark the ends" size={26} color={DIM} />
    </Card>
  );
}

const CARDS: { id: string; C: () => ReactNode }[] = [
  { id: "arrow", C: ArrowCard },
  { id: "label", C: LabelCard },
  { id: "tex", C: TexCard },
  { id: "number", C: NumberCard },
  { id: "column", C: ColumnCard },
  { id: "row", C: RowCard },
  { id: "matrix", C: MatrixCard },
  { id: "plane", C: PlaneCard },
  { id: "attention", C: AttentionCard },
  { id: "distribution", C: DistributionCard },
  { id: "curve", C: CurveCard },
  { id: "chips", C: ChipCard },
];

const button: CSSProperties = {
  background: "none", border: `1px solid ${theme.gridStrong}`, color: theme.text, padding: "3px 10px", borderRadius: 4,
  font: "inherit", fontSize: 13, cursor: "pointer",
};

export default function Gallery() {
  const [playing, setPlaying] = useState(!PAUSED && SEEK === null);
  const [speed, setSpeed] = useState(1);
  const [seek, setSeek] = useState<number | null>(SEEK);
  const controls = useMemo<SceneControls>(() => ({ playing, speed, seek: seek == null ? null : { f: seek, n: Math.round(seek * 1e6) } }), [playing, speed, seek]);
  const shown = ONLY ? CARDS.filter((c) => c.id === ONLY) : CARDS;
  return (
    <div style={{ minHeight: "100%", background: theme.bg, color: theme.text, fontFamily: theme.font.ui, padding: "12px 14px 24px" }}>
      <header style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 12, fontSize: 13 }}>
        <strong style={{ fontSize: 16, fontWeight: 600 }}>Primitives</strong>
        <span style={{ color: theme.textDim }}>viz/primitives + viz/anim. Each card is a 1280 × 720 Scene driven by one looping timeline.</span>
        <span style={{ flex: 1 }} />
        <button style={button} onClick={() => setPlaying((p) => !p)}>{playing ? "Pause" : "Play"}</button>
        {[0.5, 1, 2].map((s) => (
          <button key={s} style={{ ...button, ...(speed === s ? { borderColor: theme.blue, color: theme.blue } : null) }} onClick={() => setSpeed(s)}>
            {s}×
          </button>
        ))}
        <input
          aria-label="scrub every card"
          type="range"
          min={0}
          max={1}
          step={0.001}
          value={seek ?? 0}
          onChange={(e) => {
            setPlaying(false);
            setSeek(Number(e.target.value));
          }}
        />
      </header>
      <ControlsCtx.Provider value={controls}>
        <div style={{ display: "grid", gridTemplateColumns: `repeat(${COLS}, minmax(0, 1fr))`, gap: 12 }}>
          {shown.map(({ id, C }) => (
            <C key={id} />
          ))}
        </div>
      </ControlsCtx.Provider>
    </div>
  );
}
