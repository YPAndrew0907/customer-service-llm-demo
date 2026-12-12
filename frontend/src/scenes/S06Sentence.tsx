// Scene 6 · Sentence vector. Starts on scene 5's last frame (the <s> query's arcs at the last layer, and x,
// the <s> vector, in the right panel). The line lets go: its tokens rise back into the chip row while x
// moves to the centre and grows; then the textbook mean of the input rows, ē, is built beside it.
import { useMemo } from "react";
import type { Trace } from "../types/trace";
import { fadeIn, fadeOut, holdBeat, pulse, recolor } from "../viz/anim";
import { DecimalNumber, Label, Scene, Tex, TokenChip, VectorColumn, vectorColumnLayout } from "../viz/primitives";
import { role, theme, tokenColor } from "../viz/theme";
import { useSceneTimeline, type TimelineBuilder } from "../viz/timeline";
import { L } from "./layout";
import { pieceView } from "./pieces";
import {
  attentionLine, Bars, CaptionBlock, ClosingColumn, driveAttr, finalCaption, FocusBand, GapNotes, LayerHeader, LineArcs, LineChips,
  MeterAxis, MeterValues, PANEL, WeightRow,
} from "./S05Attention";
import { chipRow } from "./S02Tokenize";
import type { SceneProps } from "./types";

// ------------------------------------------------------------------ layout (viewBox units)

const CLS_CX = 420;      // where the <s> column ends up (centre)
const MEAN_CX = 820;     // where the mean-of-input-rows column appears (centre)
const BIG_TOP = 262;     // top of the two final columns
const BIG_CELL = 34;
const BIG_SIZE = 20;
const LINE_Y = 420;      // scene 5's line (labels' centre line)

type Slot = { kind: "tok"; i: number } | { kind: "gap"; count: number };
type TL = Parameters<TimelineBuilder>[0];

const qs = <T extends Element = SVGGraphicsElement>(root: Element, sel: string) => root.querySelector(sel) as T;
const qsa = <T extends Element = SVGGraphicsElement>(root: Element, sel: string) => Array.from(root.querySelectorAll(sel)) as T[];
const r3 = (v: number) => Math.round(v * 1000) / 1000;

function nextCaption(tl: TL, prev: Element | null, next: Element, pos: number) {
  if (prev) fadeOut(tl, prev, 0.3, pos);
  fadeIn(tl, next, 0.45, pos + (prev ? 0.25 : 0));
}

const NUM_WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"];

function buildModel(trace: Trace) {
  // the chip row shared with scenes 2-4 (sizes, centres, left edges, the "…" for the folded middle)
  const chip = chipRow(trace);
  const { shown } = chip;
  const slots: Slot[] = shown.map((i) => ({ kind: "tok", i }));
  const xs = [...chip.xs];
  if (chip.gapAfter !== null && chip.ellipsisX !== null) {
    slots.splice(chip.gapAfter + 1, 0, { kind: "gap", count: chip.hiddenCount });
    xs.splice(chip.gapAfter + 1, 0, chip.ellipsisX);
  }
  const lefts = new Map(shown.map((i, k) => [i, chip.left[k]] as const));
  const pooled = new Set(trace.sentence.mean_static.pooled_token_indices);
  const hiddenPooled = trace.sentence.mean_static.pooled_token_indices.some((i) => !shown.includes(i));
  return { chip, slots, xs, lefts, pooled, hiddenPooled, A: attentionLine(trace) };
}

// the last caption, carried onto the first beat of stage 7 (export it so S07Similarity can import it and the two cannot drift)
export const S06_HANDOFF = "The average goes to FAQ matching (stage 7), and <s> goes to the emotion head (stage 8).";

export default function S06Sentence({ trace, controls }: SceneProps) {
  const M = useMemo(() => buildModel(trace), [trace]);
  const { chip, slots, xs, lefts, pooled, hiddenPooled, A } = M;
  const nLayers = trace.layers.length;
  const lastL = nLayers - 1;
  const hidden = trace.model.hidden;
  const cls = trace.sentence.cls;
  const mean = trace.sentence.mean_static;
  const nPooled = mean.pooled_token_indices.length;
  const nLeft = trace.tokens.length - nPooled;
  const lastView = A.layers[lastL];
  const zeros = A.slots.map(() => 0);

  // the two final columns
  const bigCls = vectorColumnLayout({ values: cls.first, cellH: BIG_CELL, digits: 3, ellipsis: true, size: BIG_SIZE });
  const bigMean = vectorColumnLayout({ values: mean.first, cellH: BIG_CELL, digits: 3, ellipsis: true, size: BIG_SIZE });
  const clsX = CLS_CX - bigCls.w / 2;
  const meanX = MEAN_CX - bigMean.w / 2;
  const normY = BIG_TOP + bigCls.h + 52;

  // x in scene 5's right panel, and the map that carries it onto the big column (same rows, larger cells)
  const pLay = vectorColumnLayout({ values: A.closing.out, cellH: PANEL.cell, digits: 3, ellipsis: true, size: PANEL.size });
  const pX = PANEL.cx - pLay.w / 2;
  const pY = PANEL.top;
  const sx = bigCls.w / pLay.w;
  const sy = bigCls.h / pLay.h;
  const moverAt = (r: number) => {
    const kx = 1 + (sx - 1) * r;
    const ky = 1 + (sy - 1) * r;
    const tx = pX + (clsX - pX) * r - kx * pX;
    const ty = pY + (BIG_TOP - pY) * r - ky * pY;
    return `translate(${r3(tx)} ${r3(ty)}) scale(${r3(kx)} ${r3(ky)})`;
  };

  const captions = [
    finalCaption(trace, A), // scene 5's last caption, still on screen
    `The emotion head (stage 8) reads <s>, which has had ${nLayers} layers to take in every token.`,
    `A simpler recipe averages the rows of E of the ${nPooled} pieces between the markers (stage 3) and skips all ${nLayers} layers.`,
    S06_HANDOFF,
  ];

  // where each line slot of scene 5 goes in the chip row
  const rowK = new Map(chip.shown.map((i, k) => [i, k] as const));
  const ell = chip.ellipsisX ?? L.W / 2;

  const build: TimelineBuilder = (tl, root) => {
    const cap = qsa(root, ".s6-cap");
    const chips = qsa(root, ".s6-chip");
    const mover = qs<SVGGElement>(root, ".s6-mover");
    const sChip = chips.find((c) => c.getAttribute("data-index") === "0");
    const wraps = qsa<SVGGElement>(root, ".s5-lcw");

    // ---- 0. scene 5's last frame: the line lets go of its arcs, numbers and meter
    fadeOut(
      tl,
      [qs(root, ".s6-header"), qs(root, ".s6-qhl"), qs(root, ".s6-arcs"), qs(root, ".s6-wrow"), qs(root, ".s6-meter"), qs(root, ".s6-mb"), qs(root, ".s6-mvals"), qs(root, ".s6-gapnotes")],
      0.4,
      0.15,
    );
    fadeOut(tl, qsa(root, ".s6-pcol .vc-label, .s6-pcol .vc-footnote"), 0.3, 0.15);
    nextCaption(tl, cap[0], cap[1], 0.3);
    const cap1At = 0.55;

    // the tokens rise into the chip row
    const RISE = 0.3;
    const MOVE = 0.8;
    wraps.forEach((w, s) => {
      const sl = A.slots[s];
      const k = sl.kind === "tok" ? rowK.get(sl.i) : undefined;
      const kk = chip.size / A.P.size;
      if (k !== undefined) {
        // the line chip maps onto its chip-row twin: left edge, centre line and size
        const tx = chip.left[k] - kk * A.P.lefts[s];
        const ty = L.chipRowY - kk * LINE_Y;
        driveAttr(tl, 0, 1, (r) => {
          const sc = 1 + (kk - 1) * r;
          w.setAttribute("transform", `translate(${r3(tx * r)} ${r3(ty * r)}) scale(${r3(sc)})`);
        }, { dur: MOVE, pos: RISE });
        fadeOut(tl, w, 0.01, RISE + MOVE);
      } else {
        // folded in the chip row: shrinks into its "…"
        driveAttr(tl, 0, 1, (r) => {
          const sc = 1 + (0.3 * kk - 1) * r;
          const x = A.P.xs[s] + (ell - A.P.xs[s]) * r;
          const y = LINE_Y + (L.chipRowY - LINE_Y) * r;
          w.setAttribute("transform", `translate(${r3(x - sc * A.P.xs[s])} ${r3(y - sc * LINE_Y)}) scale(${r3(sc)})`);
        }, { dur: MOVE, pos: RISE });
        fadeOut(tl, w, 0.45, RISE + 0.1);
      }
    });
    let t = RISE + MOVE; // 1.1
    fadeIn(tl, chips, 0.01, t);
    fadeIn(tl, qsa(root, ".s6-chip .chip-id"), 0.4, t + 0.05);
    fadeIn(tl, qsa(root, ".s6-gap"), 0.4, t - 0.4);

    // ---- 1. x leaves the panel for the centre and grows (same numbers, larger cells); its token turns blue
    const XMOVE = 1.3;
    driveAttr(tl, 0, 1, (r) => mover.setAttribute("transform", moverAt(r)), { dur: XMOVE, pos: 0.9, ease: theme.ease.inOut });
    if (sChip) {
      recolor(tl, sChip.querySelector(".chip-text"), role.base, 0.5, t + 0.1);
      pulse(tl, sChip, t + 0.1);
    }
    t = 0.9 + XMOVE; // 2.2
    // hand over to the crisp column at its final size (same numbers, same place)
    fadeOut(tl, mover, 0.3, t);
    fadeIn(tl, qs(root, ".s6-cls"), 0.3, t);
    fadeIn(tl, qsa(root, ".s6-cls-label"), 0.5, t + 0.2);
    fadeIn(tl, qsa(root, ".s6-cls-norm"), 0.5, t + 0.4);

    // ---- 2. the textbook recipe, built while x holds: average the input rows of the words
    t = cap1At + 3.2;
    nextCaption(tl, cap[1], cap[2], t);
    const cap2At = t + 0.25;
    const pooledChips = chips.filter((c) => pooled.has(Number(c.getAttribute("data-index"))));
    const sources = [...pooledChips, ...(hiddenPooled ? qsa(root, ".s6-gap") : [])];
    // the pooled words brighten to yellow and their underlines thicken (no scaling: neighbours and ids keep their slots)
    sources.forEach((c, j) => {
      recolor(tl, c.querySelector(".chip-text") ?? c, role.follow, 0.3, t + 0.6 + j * 0.05);
      const ul = c.querySelector(".chip-underline");
      if (ul) tl.to(ul, { attr: { "stroke-width": 4 }, duration: 0.3, ease: theme.ease.out }, t + 0.6 + j * 0.05);
    });
    const meanCol = qs(root, ".s6-mean");
    // ē fades in beside x once the words it averages are yellow (the colour ties them: ē is drawn in
    // yellow too); no copies fly, so nothing crosses x or the chip row
    t += 1.4;
    fadeIn(tl, meanCol, 0.6, t);
    fadeIn(tl, qsa(root, ".s6-formula"), 0.6, t + 0.1);
    fadeIn(tl, qsa(root, ".s6-mean-label"), 0.5, t + 0.2);
    fadeIn(tl, qsa(root, ".s6-mean-norm"), 0.5, t + 0.4);
    sources.forEach((c) => {
      recolor(tl, c.querySelector(".chip-text") ?? c, theme.text, 0.4, t + 0.6);
      const ul = c.querySelector(".chip-underline");
      if (ul) tl.to(ul, { attr: { "stroke-width": 2 }, duration: 0.4, ease: theme.ease.out }, t + 0.6);
    });
    t = Math.max(t + 1.2, cap2At + 4.4 - 0.25);

    // ---- 3. where each goes next
    nextCaption(tl, cap[2], cap[3], t);
    const END = t + 0.25 + 3.0;
    holdBeat(tl, Math.max(0.01, END - tl.duration()));
  };

  const ref = useSceneTimeline(build, [M], controls);

  return (
    <Scene ref={ref} aria-label="Sentence vector">
      {/* scene 5's last frame */}
      <LayerHeader trace={trace} A={A} l={lastL} head={A.closing.head} className="s6-header" />
      <FocusBand A={A} qSlot={A.closing.qSlot} className="s6-qhl" />
      <LineArcs A={A} w={A.closing.w ?? zeros} qSlot={A.closing.qSlot} className="s6-arcs" />
      <LineChips trace={trace} A={A} />
      <GapNotes A={A} className="s6-gapnotes" />
      <WeightRow A={A} w={A.closing.w ?? zeros} className="s6-wrow" />
      <MeterAxis A={A} className="s6-meter" />
      <Bars A={A} cls="s6-mb" heights={lastView.cos.map((c) => A.meterH(c))} />
      <MeterValues A={A} cos={lastView.cos} className="s6-mvals" />
      <g className="s6-mover">
        <ClosingColumn trace={trace} A={A} className="s6-pcol" />
      </g>

      <g className="s6-formula">
        <Tex
          x={L.W - L.marginX}
          y={L.formulaY - 10}
          anchor="end"
          size={20}
          tex={`\\bar e = \\frac{1}{n}\\sum_t E[\\mathrm{id}_t], \\quad n = ${nPooled}`}
        />
        <Label
          x={L.W - L.marginX}
          y={L.formulaY + 32}
          anchor="end"
          size={15}
          color={theme.textDim}
          text={`the ${NUM_WORDS[nLeft] ?? nLeft} markers are left out`}
        />
      </g>

      {/* chips */}
      {slots.map((s, k) => {
        if (s.kind === "gap") {
          return <Label key={k} className="s6-gap" x={xs[k]} y={L.chipRowY} text="…" mono size={chip.size} color={theme.textDim} />;
        }
        const tok = trace.tokens[s.i];
        return (
          <TokenChip
            key={k}
            className="s6-chip"
            data-index={s.i}
            x={lefts.get(s.i) ?? xs[k]}
            y={L.chipRowY}
            {...pieceView(trace, s.i)}
            special={tok.is_special}
            color={tokenColor(s.i, tok.is_special)}
            size={chip.size}
            id={chip.showIds ? tok.id : undefined}
          />
        );
      })}

      {/* x: the <s> vector at full size */}
      <VectorColumn className="s6-cls" x={clsX} y={BIG_TOP} values={cls.first} cellH={BIG_CELL} size={BIG_SIZE} digits={3} ellipsis color={role.base} footnote={`${hidden} × 1`} />
      <Label className="s6-cls-label" x={CLS_CX} y={BIG_TOP - 58} text={`<s> after ${nLayers} layers`} size={16} color={theme.textDim} />
      <Tex className="s6-cls-label" x={CLS_CX} y={BIG_TOP - 28} size={20} color={role.base} tex={`x = h^{(${nLayers})}_{\\langle s \\rangle}`} />
      <Label className="s6-cls-norm" x={CLS_CX + 6} y={normY} text="‖x‖ =" anchor="end" size={18} mono color={theme.textDim} />
      <DecimalNumber className="s6-cls-norm" x={CLS_CX + 14} y={normY} value={cls.norm} digits={2} size={18} anchor="start" color={role.base} />

      {/* ē: mean of the input rows of the words (the textbook recipe) */}
      <VectorColumn className="s6-mean" x={meanX} y={BIG_TOP} values={mean.first} cellH={BIG_CELL} size={BIG_SIZE} digits={3} ellipsis color={role.follow} footnote={`${hidden} × 1`} />
      <Label className="s6-mean-label" x={MEAN_CX} y={BIG_TOP - 58} text="mean of input rows" size={16} color={theme.textDim} />
      <Tex className="s6-mean-label" x={MEAN_CX} y={BIG_TOP - 28} size={20} color={role.follow} tex={"\\bar e"} />
      <Label className="s6-mean-norm" x={MEAN_CX + 6} y={normY} text="‖ē‖ =" anchor="end" size={18} mono color={theme.textDim} />
      <DecimalNumber className="s6-mean-norm" x={MEAN_CX + 14} y={normY} value={mean.norm} digits={2} size={18} anchor="start" color={role.follow} />

      {captions.map((c, i) => (
        <CaptionBlock key={i} className="s6-cap" text={c} />
      ))}
    </Scene>
  );
}
