// Simple mode, stage 4: context. The followed word's row from the table, the same word after the
// model has read the whole sentence, and how alike the two are (cos). Then the special piece <s>:
// its vector after reading the sentence is x, the vector the emotion score reads (stage 5's start).
import gsap from "gsap";
import { useMemo } from "react";
import type { Trace } from "../../types/trace";
import { drawPath, fadeIn, fadeOut, moveTo, recolor } from "../../viz/anim";
import { Arrow, DecimalNumber, Label, Scene, Tex, TokenChip, uiWidthEstimate, VectorColumn, vectorColumnLayout } from "../../viz/primitives";
import { role, theme, tokenColor } from "../../viz/theme";
import { useSceneTimeline } from "../../viz/timeline";
import { L, visibleTokenIndices } from "../layout";
import { pieceName, pieceView } from "../pieces";
import { pickFocusToken } from "../shared";
import type { SceneProps } from "../types";
import { Captions, COL, DIMS, FOLD_SIZE, foldText, holdUntil, q, qa, SIDE, SZ } from "./common";
import { pieceW } from "./T01Words";
import { ClosestList } from "./T03Similar";

// ------------------------------------------------------------------ shared with stage 5

/** Where x (the <s> vector after the last layer, first 4 numbers) sits at the end of stage 4 and the start of stage 5. */
export function xColumnGeom(trace: Trace) {
  const values = trace.sentence.cls.first.slice(0, DIMS);
  const lay = vectorColumnLayout({ values, cellH: COL.cellH, digits: COL.digits, ellipsis: true, size: SZ.text });
  const note = `the <s> vector, first ${DIMS} of ${trace.model.hidden}`;
  return { values, lay, x: L.W / 2 - lay.w / 2, y: COL.y, labelY: COL.y - 36, noteY: COL.y + lay.h + 30, note };
}

// ------------------------------------------------------------------ model

const HIDDEN = { opacity: 0 } as const;
const CHIP = { y: 128, size: SZ.text, gap: 30 } as const;
const BOX = { x: 465, w: 350, y: COL.y - 4, h: 4 * COL.cellH + 8 } as const;

function model(trace: Trace) {
  const T = trace.tokens.length;
  const focus = pickFocusToken(trace);
  const sIdx = trace.tokens.findIndex((t) => t.is_special && t.piece === "<s>");
  const sTok = sIdx >= 0 ? sIdx : 0;
  const last = trace.layers[trace.layers.length - 1];
  // the pieces stage 1 showed, plus the followed word when the fold hid it (a fold slot per hidden run)
  const shown = [...new Set([...visibleTokenIndices(T, 6).shown, focus])].sort((a, b) => a - b);
  const vis = { shown, hiddenCount: T - shown.length };

  // the chip row, centred, with one "… n more" slot where a run of the middle is folded
  type Slot = { kind: "chip"; i: number; w: number } | { kind: "fold"; n: number; w: number };
  const slots: Slot[] = [];
  shown.forEach((i, k) => {
    slots.push({ kind: "chip", i, w: pieceW(trace, i, CHIP.size) });
    const next = shown[k + 1];
    if (next !== undefined && next > i + 1) slots.push({ kind: "fold", n: next - i - 1, w: uiWidthEstimate(foldText(next - i - 1), FOLD_SIZE) });
  });
  const total = slots.reduce((s, sl) => s + sl.w, 0) + CHIP.gap * (slots.length - 1);
  let cx = L.W / 2 - total / 2;
  const placed = slots.map((sl) => {
    const x = cx;
    cx += sl.w + CHIP.gap;
    return { ...sl, x, cx: x + sl.w / 2 };
  });
  const chipCx = (i: number) => placed.find((p) => p.kind === "chip" && p.i === i)?.cx ?? L.W / 2;

  const before = trace.embedding.word[focus].first.slice(0, DIMS);
  const after = last.out[focus].first.slice(0, DIMS);
  const lay = (values: number[]) => vectorColumnLayout({ values, cellH: COL.cellH, digits: COL.digits, ellipsis: true, size: SZ.text });
  const LB = lay(before);
  const LA = lay(after);
  const leftX = SIDE;
  const rightX = L.W - SIDE - LA.w;
  const xg = xColumnGeom(trace);
  const xRightX = L.W - SIDE - xg.lay.w;
  const midY = COL.y + 2 * COL.cellH;

  // where the lines from the pieces meet the box's top edge
  const chips = placed.filter((p) => p.kind === "chip") as { kind: "chip"; i: number; x: number; cx: number; w: number }[];
  const inX = (k: number) => BOX.x + 40 + ((BOX.w - 80) * (chips.length === 1 ? 0.5 : k / (chips.length - 1)));

  const word = pieceName(trace, focus);
  return {
    vis, focus, sTok, placed, chips, chipCx, before, after, LB, LA, leftX, rightX, xg, xRightX, midY, inX, word,
    cos: last.cos_to_input[focus],
    layers: trace.layers.length,
    caps: {
      c1: "The same word always gets the same row from the table.",
      // one caption, two lines (the writer's split, never re-split)
      c2: ["After reading the whole sentence, the model has changed the word's vector:", "the words around it are now part of it."],
      c3: "The start marker, <s>, now stands for the whole sentence: the vector x.",
    },
  };
}

type Model = ReturnType<typeof model>;

// ------------------------------------------------------------------ timeline

function build(tl: gsap.core.Timeline, root: SVGSVGElement, m: Model) {
  const chip = (i: number) => q(root, `.t4-chip[data-index="${i}"]`);
  const fChip = chip(m.focus);
  const sChip = chip(m.sTok);
  const fHue = tokenColor(m.focus, false);
  const left = q(root, ".t4-before");
  const right = q(root, ".t4-after");
  const xcol = q(root, ".t4-x");

  // ---- beat 0: stage 3's list of closest messages leaves; the sentence's pieces return
  fadeOut(tl, q(root, ".t4-list"), 0.4, 0.2);
  fadeIn(tl, qa(root, ".t4-chip, .t4-fold"), 0.4, 0.5, 0.05);

  // ---- beat 1: the word's row comes out of the table, under the word
  recolor(tl, [q(fChip, ".chip-text"), q(fChip, ".chip-underline")], role.follow, 0.4, 0.9);
  fadeIn(tl, q(root, ".c1"), 0.4, 0.7);
  tl.fromTo(left, { x: m.chipCx(m.focus) - m.LB.w / 2, y: CHIP.y + 40 }, { x: m.leftX, y: COL.y, duration: 1.0, ease: theme.ease.inOut }, 1.2);
  fadeIn(tl, left, 0.4, 1.2);
  fadeIn(tl, qa(root, ".t4-before-label"), 0.4, 2.0);

  // ---- beat 2: the model reads every piece; the same word comes out changed
  tl.addLabel("read", 5.1); // c1 stays 4 s after its fade-in
  fadeOut(tl, q(root, ".c1"), 0.3, "read");
  drawPath(tl, q<SVGGeometryElement>(root, ".t4-box"), 0.6, "read");
  fadeIn(tl, q(root, ".t4-box-text"), 0.4, "read+=0.3");
  qa<SVGGeometryElement>(root, ".t4-line").forEach((ln, k) => drawPath(tl, ln, 0.6, `read+=${0.3 + k * 0.06}`));
  drawPath(tl, q<SVGGeometryElement>(root, ".t4-arrow-in"), 0.5, "read+=0.5");
  fadeIn(tl, q(root, ".c2"), 0.4, "read+=0.3");
  drawPath(tl, q<SVGGeometryElement>(root, ".t4-arrow-out"), 0.5, "read+=1.2");
  tl.fromTo(right, { x: BOX.x + BOX.w - m.LA.w, y: COL.y }, { x: m.rightX, y: COL.y, duration: 0.9, ease: theme.ease.out, immediateRender: true }, "read+=1.4");
  fadeIn(tl, right, 0.5, "read+=1.4");
  fadeIn(tl, qa(root, ".t4-after-label"), 0.4, "read+=2.0");
  fadeIn(tl, qa(root, ".t4-cos"), 0.5, "read+=2.5");

  // ---- beat 3: <s> holds the whole sentence; its vector is x
  tl.addLabel("cls", "read+=5.0"); // c2 (two lines) stays 4.7 s
  fadeOut(tl, q(root, ".c2"), 0.3, "cls");
  fadeOut(tl, [left, right, ...qa(root, ".t4-before-label, .t4-after-label, .t4-cos"), q(root, ".t4-arrow-in")], 0.5, "cls");
  recolor(tl, q(fChip, ".chip-text"), theme.text, 0.4, "cls");
  recolor(tl, q(fChip, ".chip-underline"), fHue, 0.4, "cls");
  recolor(tl, q(root, `.t4-line[data-index="${m.focus}"]`), theme.textFaint, 0.4, "cls");
  recolor(tl, [q(sChip, ".chip-text"), q(sChip, ".chip-underline"), q(root, `.t4-line[data-index="${m.sTok}"]`)], role.follow, 0.4, "cls+=0.5");
  fadeIn(tl, q(root, ".c3"), 0.4, "cls+=0.3");
  tl.fromTo(xcol, { x: BOX.x + BOX.w - m.xg.lay.w, y: COL.y }, { x: m.xRightX, y: COL.y, duration: 0.9, ease: theme.ease.out, immediateRender: true }, "cls+=0.9");
  fadeIn(tl, xcol, 0.5, "cls+=0.9");
  fadeIn(tl, q(root, ".t4-x-label"), 0.4, "cls+=1.5");
  fadeIn(tl, q(root, ".t4-x-note"), 0.4, "cls+=1.7");

  // x takes the middle of the frame: stage 5 starts here
  tl.addLabel("end", "cls+=2.6");
  fadeOut(tl, [q(root, ".t4-box"), q(root, ".t4-box-text"), q(root, ".t4-arrow-out"), ...qa(root, ".t4-line, .t4-chip, .t4-fold")], 0.5, "end");
  moveTo(tl, xcol, { x: m.xg.x, y: COL.y }, 1.0, "end+=0.2");
  // Label and Tex roots are anchored (translate(x y)), so these are absolute positions
  moveTo(tl, q(root, ".t4-x-label"), { x: L.W / 2, y: m.xg.labelY }, 1.0, "end+=0.2");
  moveTo(tl, q(root, ".t4-x-note"), { x: L.W / 2, y: m.xg.noteY }, 1.0, "end+=0.2");
  holdUntil(tl, "cls+=4.6"); // c3 stays at least 4.2 s
}

// ------------------------------------------------------------------ scene

export default function T04Context({ trace, controls }: SceneProps) {
  const m = useMemo(() => model(trace), [trace]);
  const ref = useSceneTimeline((tl, root) => build(tl, root, m), [m], controls);
  const boxCx = BOX.x + BOX.w / 2;
  const xCx = m.xRightX + m.xg.lay.w / 2;
  const colBottom = COL.y + 5 * COL.cellH;
  return (
    <Scene ref={ref} aria-label="Context">
      {/* stage 3's last frame */}
      <ClosestList trace={trace} prefix="t4" />

      {/* the pieces of the sentence */}
      {m.placed.map((p, k) => {
        if (p.kind === "fold") return (
          <g key={`f${k}`} className="t4-fold" style={HIDDEN}>
            <Label x={p.cx} y={CHIP.y} text={foldText(p.n)} size={FOLD_SIZE} color={theme.textDim} />
          </g>
        );
        const t = trace.tokens[p.i];
        return (
          <g key={p.i} className="t4-chip" data-index={p.i} style={HIDDEN}>
            <TokenChip x={p.x} y={CHIP.y} size={CHIP.size} {...pieceView(trace, p.i)} special={t.is_special} color={tokenColor(p.i, t.is_special)} />
          </g>
        );
      })}

      {/* every piece goes into the model */}
      {m.chips.map((p, k) => (
        <line key={p.i} className="t4-line" data-index={p.i} x1={p.cx} y1={CHIP.y + 30} x2={m.inX(k)} y2={BOX.y}
          stroke={p.i === m.focus ? role.follow : theme.textFaint} strokeWidth={2} />
      ))}
      <rect className="t4-box" x={BOX.x} y={BOX.y} width={BOX.w} height={BOX.h} rx={6} fill="none" stroke={theme.textDim} strokeWidth={2} />
      <g className="t4-box-text">
        <Label x={boxCx} y={BOX.y + BOX.h / 2 - 30} text="the model reads" size={SZ.text} />
        <Label x={boxCx} y={BOX.y + BOX.h / 2} text="the whole sentence" size={SZ.text} />
        <Label x={boxCx} y={BOX.y + BOX.h / 2 + 32} text={`(${m.layers} layers)`} size={SZ.note} color={theme.textDim} />
      </g>
      <Arrow className="t4-arrow-in" from={[m.leftX + m.LB.w + 16, m.midY]} to={[BOX.x - 10, m.midY]} color={theme.textDim} />
      <Arrow className="t4-arrow-out" from={[BOX.x + BOX.w + 10, m.midY]} to={[m.rightX - 16, m.midY]} color={theme.textDim} />

      {/* the word's row from the table */}
      <VectorColumn className="t4-before" x={m.leftX} y={COL.y} values={m.before} cellH={COL.cellH} digits={COL.digits} size={SZ.text} ellipsis color={role.base} />
      <Label className="t4-before-label" x={m.leftX + m.LB.w / 2} y={COL.y - 62} text={m.word} size={SZ.text} />
      <Label className="t4-before-label" x={m.leftX + m.LB.w / 2} y={COL.y - 30} text="from the table" size={SZ.note} color={theme.textDim} />

      {/* the same word after reading the sentence */}
      <VectorColumn className="t4-after" x={m.rightX} y={COL.y} values={m.after} cellH={COL.cellH} digits={COL.digits} size={SZ.text} ellipsis color={role.base} />
      <Label className="t4-after-label" x={m.rightX + m.LA.w / 2} y={COL.y - 62} text={m.word} size={SZ.text} />
      <Label className="t4-after-label" x={m.rightX + m.LA.w / 2} y={COL.y - 30} text="after reading the sentence" size={SZ.note} color={theme.textDim} />
      <g className="t4-cos">
        <Tex x={boxCx - 4} y={colBottom + 34} tex="\cos\theta =" anchor="end" size={SZ.tex} />
        <DecimalNumber x={boxCx + 4} y={colBottom + 34} value={m.cos} digits={3} size={SZ.text} anchor="start" />
        <Label x={boxCx} y={colBottom + 68} text="how alike the two are (1 = same direction)" size={SZ.note} color={theme.textDim} />
      </g>

      {/* x: the <s> vector after reading the sentence */}
      <VectorColumn className="t4-x" x={m.xRightX} y={COL.y} values={m.xg.values} cellH={COL.cellH} digits={COL.digits} size={SZ.text} ellipsis color={role.base} />
      <Tex className="t4-x-label" x={xCx} y={m.xg.labelY} tex="x" size={SZ.tex} color={role.base} />
      <Label className="t4-x-note" x={xCx} y={m.xg.noteY} text={m.xg.note} size={SZ.note} color={theme.textDim} />

      <Captions className="c1" text={m.caps.c1} />
      <Captions className="c2" text={m.caps.c2} />
      <Captions className="c3" text={m.caps.c3} />
    </Scene>
  );
}
