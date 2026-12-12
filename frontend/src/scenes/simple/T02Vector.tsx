// Simple mode, stage 2: one vector for the sentence (slide 4's picture). It opens on stage 1's last
// frame (the Word | id | row list). The two markers leave, the word rows show a 4th decimal, each
// column adds up into the sum row, the sum divided by n gives the sentence vector a, which turns
// yellow and takes the middle of the frame (stage 3's first frame).
// Numbers: embedding.word[t].first (the rows), sentence.mean_static (the vector and which rows it pools).
// The sum row is the sum of the pooled rows' printed 4-decimal values, so it adds up digit by digit.
import gsap from "gsap";
import { useMemo } from "react";
import type { Trace } from "../../types/trace";
import { drawPath, fadeIn, fadeOut, moveTo, recolor } from "../../viz/anim";
import { Highlight, Label, Scene } from "../../viz/primitives";
import { role, theme } from "../../viz/theme";
import { useSceneTimeline } from "../../viz/timeline";
import { L } from "../layout";
import { looksEnglish, spaceDelimited } from "../pieces";
import type { SceneProps } from "../types";
import { CELL_W, Captions, capSwap, DIMS, hide, holdUntil, moreText, NumRow, numRowLayout, q, qa, ROW_H, show, SZ } from "./common";
import { wordList, WordListFrame } from "./T01Words";

// ------------------------------------------------------------------ shared with stage 3

/** Where the sentence vector a sits at the end of stage 2 and the start of stage 3. */
export function sentenceVectorGeom(trace: Trace) {
  const more = moreText(trace);
  const lay = numRowLayout(more);
  const y = 330;
  return { values: trace.sentence.mean_static.first.slice(0, DIMS), more, lay, x: Math.round(L.W / 2 - lay.w / 2), y, labelY: y - 52, label: "sentence vector a" };
}

/** The sentence vector a as stage 2 leaves it: 3 decimals, yellow, centred, labelled. */
export function SentenceVector({ trace, className, labelClass }: { trace: Trace; className?: string; labelClass?: string }) {
  const g = sentenceVectorGeom(trace);
  return (
    <>
      <NumRow className={className} x={g.x} y={g.y} values={g.values} digits={3} color={role.follow} more={g.more} />
      <Label className={labelClass} x={L.W / 2} y={g.labelY} text={g.label} size={SZ.text} color={role.follow} />
    </>
  );
}

// ------------------------------------------------------------------ model

const NUM_WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"];
const r4 = (v: number) => Math.round(v * 1e4) / 1e4;

function model(trace: Trace) {
  const w = wordList(trace);
  const pooled = trace.sentence.mean_static.pooled_token_indices;
  const n = pooled.length;
  const shownPooled = w.vis.shown.filter((i) => pooled.includes(i));
  // the column sums of every pooled row (hidden ones too), from the printed 4-decimal values
  const sum = Array.from({ length: DIMS }, (_, j) => r4(pooled.reduce((s, i) => s + trace.embedding.word[i].first[j], 0)));
  const mean = trace.sentence.mean_static.first.slice(0, DIMS);
  const dropped = trace.tokens.length - n;
  const ruleY = w.bottom + 34;
  const sumY = ruleY + 38;
  const meanY = sumY + 54;
  const lastSpecial = [...w.lines].reverse().find((ln) => ln.kind === "tok" && trace.tokens[ln.i].is_special);
  const hiddenPooled = n - shownPooled.length;
  // the band that covers one column, from the first pooled row down to the sum row
  const firstPooled = w.lines.find((ln) => ln.kind === "tok" && pooled.includes(ln.i));
  const bandY = (firstPooled ? firstPooled.y : w.lines[0].y) - ROW_H / 2 - 6;
  const bandH = sumY + ROW_H / 2 + 6 - bandY;
  const bandX = (j: number) => w.rowX + w.row.cellCx(j) - CELL_W / 2 + 4;
  return {
    bandX, bandY, bandH,
    w, pooled, n, shownPooled, sum, mean, ruleY, sumY, meanY, hiddenPooled,
    noteY: lastSpecial ? lastSpecial.y : meanY + 50,
    note: `n = ${n}: the ${NUM_WORDS[dropped] ?? dropped} markers are left out`,
    // with a folded middle not every pooled row is on screen, so the label says how many are not
    sumLabel: `sum of ${n === 1 ? "1 row" : `${hiddenPooled ? "the " : ""}${n} rows`}${hiddenPooled ? ` (${hiddenPooled} not shown)` : ""}`,
    divLabel: `÷ ${n}`,
    sv: sentenceVectorGeom(trace),
    caps: {
      c1: looksEnglish(trace)
        ? "Add up the word vectors and divide by the number of words: one vector for the whole sentence."
        : "Add up the piece vectors and divide by the number of pieces: one vector for the whole sentence.",
      c2: `This average blends the ${n} ${spaceDelimited(trace) ? "words" : "pieces"} into one summary; it ignores their order.`,
    },
  };
}

type Model = ReturnType<typeof model>;

// ------------------------------------------------------------------ timeline

function build(tl: gsap.core.Timeline, root: SVGSVGElement, m: Model, trace: Trace) {
  const { w } = m;
  const line = (i: number) => q(root, `.t2-line[data-index="${i}"]`);
  const specials = w.lines.filter((ln) => ln.kind === "tok" && trace.tokens[ln.i].is_special).map((ln) => (ln.kind === "tok" ? line(ln.i) : null));

  // ---- 1. the markers leave, the ids have done their job; n is counted
  fadeOut(tl, specials.filter((e): e is SVGGraphicsElement => !!e), 0.5, 0.3);
  fadeOut(tl, qa(root, ".t2-id"), 0.5, 0.3);
  capSwap(tl, null, q(root, ".c1"), 0.5);
  fadeIn(tl, q(root, ".t2-note"), 0.4, 0.9);

  // ---- 2. the rows show a 4th decimal, so the columns add up digit by digit
  const p4 = 1.6;
  for (const i of m.shownPooled) {
    hide(tl, qa(line(i), ".t2-row .nr-cell"), p4);
    show(tl, qa(root, `.t2-line-4[data-index="${i}"] .nr-cell`), p4);
  }
  drawPath(tl, q<SVGGeometryElement>(root, ".t2-rule"), 0.5, 1.8);
  fadeIn(tl, q(root, ".t2-sum-frame"), 0.4, 2.0);
  fadeIn(tl, q(root, ".t2-sum-label"), 0.4, 2.0);

  // ---- 3. a band runs down each column in turn; the column's sum appears under it
  const colAt = 2.4;
  const colStep = 0.6;
  const band = q(root, ".t2-band");
  const sumCells = qa(root, ".t2-sum .nr-cell");
  for (let j = 0; j < DIMS; j++) {
    const at = colAt + j * colStep;
    if (j === 0) fadeIn(tl, band, 0.3, at);
    else moveTo(tl, band, { x: m.bandX(j), y: m.bandY }, 0.3, at);
    fadeIn(tl, sumCells[j], 0.3, at + 0.3);
  }
  const sumDone = colAt + (DIMS - 1) * colStep + 0.7;
  fadeOut(tl, band, 0.3, sumDone);

  // ---- 4. divided by n: the sum row slides down and becomes the sentence vector
  const div = sumDone + 0.4;
  fadeIn(tl, q(root, ".t2-div-label"), 0.4, div);
  const ghost = q(root, ".t2-ghost");
  show(tl, ghost, div + 0.3);
  tl.fromTo(ghost, { y: m.sumY }, { y: m.meanY, duration: 0.6, ease: theme.ease.inOut, immediateRender: false }, div + 0.3);
  hide(tl, ghost, div + 0.9);
  show(tl, q(root, ".t2-mean"), div + 0.9);

  // ---- 5. a is the one vector to follow: it turns yellow and takes the middle
  const c2 = Math.max(div + 2.0, 0.5 + 0.4 + 5.0); // the first caption stays at least 5 s
  capSwap(tl, q(root, ".c1"), q(root, ".c2"), c2);
  fadeOut(tl, qa(root, ".t2-list, .t2-line-4, .t2-rule, .t2-sum, .t2-sum-frame, .t2-sum-label, .t2-div-label, .t2-note"), 0.5, c2);
  const mean = q(root, ".t2-mean");
  const mean4 = qa(mean, ".t2-mean4 .nr-cell");
  recolor(tl, [...qa(mean, ".nr-bracket"), ...mean4], role.follow, 0.4, c2 + 0.3);
  moveTo(tl, mean, { x: m.sv.x, y: m.sv.y }, 1.0, c2 + 0.5);
  // back to 3 decimals once it has arrived; the label names it
  hide(tl, mean4, c2 + 1.6);
  show(tl, qa(mean, ".t2-mean3 .nr-cell"), c2 + 1.6);
  fadeIn(tl, q(root, ".t2-a-label"), 0.4, c2 + 1.6);
  holdUntil(tl, c2 + 0.3 + 4.4); // the closing caption stays at least 4.4 s
}

// ------------------------------------------------------------------ scene

export default function T02Vector({ trace, controls }: SceneProps) {
  const m = useMemo(() => model(trace), [trace]);
  const ref = useSceneTimeline((tl, root) => build(tl, root, m, trace), [m], controls);
  const { w } = m;
  const labelX = w.rowX - 20;
  return (
    <Scene ref={ref} aria-label="One vector">
      {/* behind everything: the band that runs down one column at a time */}
      <Highlight className="t2-band" x={m.bandX(0)} y={m.bandY} w={CELL_W - 8} h={m.bandH} color={theme.white} opacity={0.07} />
      {/* stage 1's last frame, plus a hidden 4-decimal copy of each pooled row's numbers */}
      <WordListFrame trace={trace} w={w} prefix="t2" />
      {m.shownPooled.map((i) => {
        const ln = w.lineOf(i);
        return (
          <g key={i} className="t2-line-4" data-index={i}>
            <NumRow className="t2-row4" x={w.rowX} y={ln.y} values={trace.embedding.word[i].first} digits={4} color={theme.blue} more={w.more} frame={false} />
          </g>
        );
      })}
      <Label className="t2-note" x={w.chipX} y={m.noteY} text={m.note} size={SZ.note} color={theme.textDim} anchor="start" />

      {/* the sum of the rows, then divided by n */}
      <line className="t2-rule" x1={w.rowX} x2={w.rowX + w.row.w} y1={m.ruleY} y2={m.ruleY} stroke={theme.textDim} strokeWidth={2} />
      <Label className="t2-sum-label" x={labelX} y={m.sumY} text={m.sumLabel} size={SZ.note} color={theme.textDim} anchor="end" />
      <g className="t2-sum-frame">
        <NumRow x={w.rowX} y={m.sumY} values={[]} digits={4} color={theme.blue} more={w.more} />
      </g>
      <g className="t2-sum">
        <NumRow x={w.rowX} y={m.sumY} values={m.sum} digits={4} color={theme.blue} more={w.more} frame={false} />
      </g>
      <Label className="t2-div-label" x={labelX} y={m.meanY} text={m.divLabel} size={SZ.text} anchor="end" />
      <g className="t2-ghost" transform={`translate(0 ${m.sumY})`}>
        <NumRow x={w.rowX} y={0} values={m.sum} digits={4} color={theme.blue} more={w.more} />
      </g>
      <g className="t2-mean" transform={`translate(${w.rowX} ${m.meanY})`}>
        <NumRow x={0} y={0} values={[]} digits={4} color={theme.blue} more={w.more} />
        <NumRow className="t2-mean4" x={0} y={0} values={m.mean} digits={4} color={theme.blue} more={w.more} frame={false} />
        <NumRow className="t2-mean3" x={0} y={0} values={m.mean} digits={3} color={role.follow} more={w.more} frame={false} />
      </g>
      <Label className="t2-a-label" x={L.W / 2} y={m.sv.labelY} text={m.sv.label} size={SZ.text} color={role.follow} />

      <Captions className="c1" text={m.caps.c1} />
      <Captions className="c2" text={m.caps.c2} />
    </Scene>
  );
}
