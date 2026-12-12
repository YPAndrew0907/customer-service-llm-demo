// Scene 4 · Position + LayerNorm. Starts where scene 3 ends (word columns under the chips) and ends
// with the same layout showing embedding.out, the vectors that enter layer 1.
//
// There is no room beside every column for a second column, so the arithmetic is shown once, in full,
// for one token in a lane under the row (long addition: E[id] + P[pos] + type = e): the column's own
// numbers travel down into the lane, the sum travels back up. Then the position rows of the other
// tokens leave P together and the columns update in place. Every travelling number runs through the
// clear band between the readouts and the lane, so it never crosses another number. The table P sits
// at the right edge; the row squeezes left to make room.
import { useMemo } from "react";
import { drawPath, fadeIn, fadeOut, holdBeat, moveTo, tweenNumber, tweenValue } from "../viz/anim";
import { Caption, DecimalNumber, Highlight, Label, MONO_EM, monoWidth, numberChars, RowVector, rowVectorLayout, Scene, Tex } from "../viz/primitives";
import { fmt, MIN_NOTE_SIZE, MIN_NUMBER_SIZE, role, theme, tokenColor } from "../viz/theme";
import { useSceneTimeline } from "../viz/timeline";
import { L } from "./layout";
import { pieceName } from "./pieces";
import {
  applyLayout, captionSwitcher, cellAnchor, Flyer, flyerW, fullLayout, LANE_TOP, mapPoint, NORM_PREFIX, PBOX, planFlights, q, qa, route,
  RowEllipsis, runFlight, s03LastCaption, tokenRow, TokenUnit, type FlightPlan,
} from "./S03Lookup";
import { firstReadableShown } from "./shared";
import type { SceneProps } from "./types";

/** the lane prints the trace's 4 decimals so its long addition checks out digit by digit */
const LANE_DIGITS = 4;
const P_ROW_SIZE = MIN_NOTE_SIZE;
const SWEEP_H = 9;
/** the lane under the row where one token's sum is written out */
const LANE = {
  labelX: 236,
  x: 250,
  cellW: 72,
  cellH: 26,
  size: MIN_NUMBER_SIZE,
  rows: [LANE_TOP, LANE_TOP + 32, LANE_TOP + 64, LANE_TOP + 104] as const,
  ruleY: LANE_TOP + 97,
};
const r3 = (v: number) => Math.round(v * 1000) / 1000;
const r4 = (v: number) => Math.round(v * 1e4) / 1e4;

export default function S04Position({ trace, controls }: SceneProps) {
  const E = trace.embedding;
  const geo = useMemo(() => {
    const row = tokenRow(trace);
    const F = fullLayout(row);
    const C = row.pq;
    const focusK = firstReadableShown(trace, row.shown);
    const fi0 = row.shown[focusK];
    // every row the lane prints holds the components the columns show (row.dims)
    const cut = (a: readonly number[]) => a.slice(0, row.dims);
    const lv = {
      word: cut(E.word[fi0].first),
      pos: cut(E.position[fi0].first),
      type: cut(E.type.first),
      gamma: cut(E.layer_norm.gamma_first),
      beta: cut(E.layer_norm.beta_first),
      out: cut(E.out[fi0].first),
    };
    // P rows drawn: every visible token's position, "⋮" where tokens are folded, then the last row
    const list: { kind: "row" | "dots" | "last"; k: number; pos: number }[] = [];
    row.shown.forEach((i, k) => {
      list.push({ kind: "row", k, pos: trace.tokens[i].position_id });
      if (row.gapAfter === k) list.push({ kind: "dots", k: -1, pos: -1 });
    });
    list.push({ kind: "dots", k: -1, pos: -1 });
    list.push({ kind: "last", k: -1, pos: E.P_shape[0] - 1 });
    const pitch = Math.min(17, (PBOX.y1 - PBOX.y0 - 12) / list.length);
    const prow = list.map((it, j) => ({ ...it, y: PBOX.y0 + 6 + pitch * (j + 0.5) }));
    // the box ends a little under its last row (short inputs leave no empty table below)
    const pY1 = Math.min(PBOX.y1, PBOX.y0 + 12 + pitch * list.length);
    // the lane's sum row is the sum of the addends it displays (4 decimals)
    const laneSum = lv.word.map((w, j) => r4(w + lv.pos[j] + lv.type[j]));
    // one cell width for every lane row (wide enough for the widest number any of them shows)
    const every = [lv.word, lv.pos, lv.type, lv.gamma, lv.beta, lv.out, laneSum, cut(E.sum[fi0].first)].flat();
    const cellW = rowVectorLayout({ values: every, cellW: LANE.cellW, digits: LANE_DIGITS, size: LANE.size }).cellW;
    const rv = rowVectorLayout({ values: lv.word, cellW, cellH: LANE.cellH, digits: LANE_DIGITS, ellipsis: true, size: LANE.size });

    // flights between the focus column (squeezed layout C) and the lane's top row, through the clear
    // band between the readouts and the lane
    const halfOf = (vals: readonly number[]) => (numberChars(vals, LANE_DIGITS) * MONO_EM * LANE.size) / 2;
    const laneCell = (vals: readonly number[], j: number): [number, number] => [LANE.x + rv.cellX(j) + halfOf(vals), LANE.rows[0] + LANE.cellH / 2];
    const colCell = (j: number) => {
      const [x, y] = cellAnchor(row, focusK, j);
      return mapPoint(row, C, focusK, x, y);
    };
    const band = (mapPoint(row, C, focusK, 0, row.normBottom)[1] + LANE.rows[0]) / 2;
    const colSz = row.colSize * C.s;
    const h = Math.max(colSz, LANE.size) + 3;
    const dims = lv.word.length;
    // down: bottom entry first, the column empties from below
    const downOrder = Array.from({ length: dims }, (_, j) => dims - 1 - j);
    const downPlans: FlightPlan[] = downOrder.map((j) => {
      const [sx, sy] = colCell(j);
      const [tx, ty] = laneCell(lv.word, j);
      const text = fmt(lv.word[j], 3);
      return { route: route([[sx, sy], [sx, band], [tx, band], [tx, ty]]), w: flyerW(text, Math.max(colSz, LANE.size)), h };
    });
    const fast = { speed: 1100, minDur: 0.45, maxDur: 0.9, stagger: 0.05 };
    const down = planFlights(downPlans, { ...fast, inOrder: false, waitsVisible: true });
    // up: the sum (now in the lane's top row) climbs into the empty column, top entry first
    const upPlans: FlightPlan[] = laneSum.map((v, j) => {
      const [sx, sy] = laneCell(laneSum, j);
      const [tx, ty] = colCell(j);
      const text = fmt(v, LANE_DIGITS);
      return { route: route([[sx, sy], [sx, band], [tx, band], [tx, ty]]), w: flyerW(text, Math.max(colSz, LANE.size)), h };
    });
    const up = planFlights(upPlans, { ...fast, inOrder: true, waitsVisible: false });
    // the other tokens' P rows: up out of the top of P, left along the gap between ids and columns, down into the column
    const chipLay = row.chip;
    const chipBottom = row.chip.showIds ? 0.62 * chipLay.size + 1 + 5 + Math.max(13, Math.round(chipLay.size * 0.6)) * 1.1 : 0.62 * chipLay.size + 3;
    const topBand = L.chipRowY + C.s * (chipBottom + (L.columnTopY - L.chipRowY - chipBottom) / 2);
    return { row, F, C, focusK, lv, prow, pY1, rv, laneSum, downOrder, downPlans, down, upPlans, up, colSz, topBand };
  }, [trace, E]);
  const { row, F, C, focusK, lv, prow, pY1, rv, laneSum, downOrder, downPlans, down, upPlans, up, colSz, topBand } = geo;
  const fi = row.shown[focusK];
  const fTok = trace.tokens[fi];
  const fName = pieceName(trace, fi, '""');
  const fColor = tokenColor(fi, fTok.is_special);
  const hidden = E.E_shape[1];
  const pRowY = (k: number) => prow.find((p) => p.kind === "row" && p.k === k)!.y;
  const stats = E.layer_norm.per_token[fi];
  // positions RoBERTa never uses for real tokens: rows 0 .. (first position id - 1)
  const firstPos = Math.min(...trace.tokens.map((t) => t.position_id));

  const caps: { key: string; text: string | readonly [string, string] }[] = [
    // a two-element text is one caption on two lines
    { key: "pos", text: ["The same word always gets the same row of E,", "so a second table, P, adds a row for its position."] },
    {
      key: "one",
      text: [`${fName} is at position ${fTok.position_id}: its row of E, plus P[${fTok.position_id}],`, "plus one type row that is the same for every token."],
    },
    { key: "all", text: "Every token adds the row of P for its own position." },
    {
      key: "ln",
      text: [
        "Subtract the mean μ, divide by the spread σ, then scale by γ and shift by β.",
        `The length of ${fName} goes from ${fmt(E.sum[fi].norm, 2)} to ${fmt(E.out[fi].norm, 2)}.`,
      ],
    },
    { key: "enter", text: "These are the vectors that enter layer 1." },
  ];

  const ref = useSceneTimeline(
    (tl, root) => {
      const say = captionSwitcher(tl, root, "s03");
      const unit = (k: number) => q<SVGGElement>(root, `.unit[data-k="${k}"]`)!;
      const cells = (k: number) => qa<SVGTextElement>(unit(k), ".col .vc-cell");
      const prefix = (k: number, j: number) => q(unit(k), `.norm-prefix[data-j="${j}"]`);
      const normNum = (k: number) => q(unit(k), ".norm-num")!;
      const layout = (A: typeof F, B: typeof F) => (k: number) => applyLayout(root, row, A, B, k);
      const pg = q<SVGGElement>(root, ".p-table")!;
      const sweep = q<SVGGraphicsElement>(root, ".p-sweep")!;
      const lane = (name: string) => q<SVGGElement>(root, `.lane-${name}`)!;
      const toSum = (k: number, pos: string, dur = 0.4) => {
        const i = row.shown[k];
        cells(k).forEach((c, j) => tweenNumber(tl, c, E.word[i].first[j], E.sum[i].first[j], { dur, pos }));
      };
      const colCells = cells(focusK);
      // claim the focus column's text with the value scene 3 left there (its later tweens start mid-scene)
      colCells.forEach((c, j) => tweenNumber(tl, c, E.word[fi].first[j], E.word[fi].first[j], { dur: 0.01, pos: 0 }));
      // the length readouts (‖e‖, then ‖ê‖) come in with LayerNorm, the beat whose caption talks about length
      const norms = qa(root, ".unit .norm");

      // ---- beat 1: P slides in at the right, the row makes room
      say("pos", 0);
      fadeIn(tl, pg, 0.8, 0.3);
      tl.fromTo(pg, { x: 80 }, { x: 0, duration: 1.0, ease: theme.ease.out, immediateRender: false }, 0.3);
      tweenValue(tl, 0, 1, layout(F, C), { dur: 1.0, pos: 0.3 });
      fadeOut(tl, q(root, ".tex-x"), 0.4, 1.8);
      fadeIn(tl, q(root, ".tex-e"), 0.6, 2.1);
      tl.addLabel("one", 3.3);

      // ---- beat 2: one token in full, as long addition
      say("one", "one");
      // E[id]: the column's own numbers leave it, bottom first, and run down into the lane's first row.
      // The column's dots step aside while the numbers pass them.
      const r0 = lane("word");
      const focusFoot = qa(unit(focusK), ".col .vc-ellipsis");
      fadeOut(tl, focusFoot, 0.2, "one");
      fadeIn(tl, qa(r0, ".lane-name, .rv-bracket, .rv-ellipsis"), 0.3, "one");
      const w0 = qa<SVGGraphicsElement>(r0, ".rv-cell");
      const flyD = qa<SVGTextElement>(root, ".flyer-down");
      let downEnd = 0;
      downPlans.forEach((p, m) => {
        const j = downOrder[m];
        const t = 0.25 + down[m].start;
        // the number leaves the column the instant its flyer departs (one node per value in flight)
        fadeOut(tl, colCells[j], 0, `one+=${t}`);
        runFlight(tl, flyD[m], p.route, down[m].dur, `one+=${t}`, colSz, LANE.size);
        fadeIn(tl, w0[j], 0.01, `one+=${t + down[m].dur}`);
        downEnd = Math.max(downEnd, t + down[m].dur);
      });
      // P[pos]: the band finds the row in P, the row slides out and grows into the lane
      const fy = pRowY(focusK);
      fadeIn(tl, sweep, 0.3, "one+=0.3");
      moveTo(tl, sweep, { x: PBOX.x0 + 1, y: fy - SWEEP_H / 2 }, 0.4, "one+=0.3");
      // the row leaves P to the right, runs down the margin and left into the lane, where its numbers appear
      const r1 = lane("pos");
      const pslab = q<SVGRectElement>(root, ".p-slab")!;
      const pAt = Math.max(0.75, downEnd - 0.75);
      const yR = LANE.rows[1];
      const xL = LANE.x;
      const wL = rv.w;
      const MX = PBOX.x1 + 4;
      const MW = 10;
      const setP = (x: number, y: number, w: number, hh: number) => {
        pslab.setAttribute("x", String(r3(x)));
        pslab.setAttribute("y", String(r3(y)));
        pslab.setAttribute("width", String(r3(w)));
        pslab.setAttribute("height", String(r3(hh)));
      };
      const py = fy - SWEEP_H / 2;
      fadeIn(tl, pslab, 0.1, `one+=${pAt}`);
      tweenValue(tl, 0, 1, (u) => setP(PBOX.x0 + 1 + (MX - PBOX.x0 - 1) * u, py, PBOX.x1 - PBOX.x0 - 2 + (MW - PBOX.x1 + PBOX.x0 + 2) * u, SWEEP_H), { dur: 0.3, pos: `one+=${pAt}`, ease: theme.ease.inOut });
      fadeOut(tl, sweep, 0.2, `one+=${pAt + 0.2}`);
      tweenValue(tl, 0, 1, (u) => setP(MX, py + (yR - py) * u, MW, SWEEP_H + (LANE.cellH - SWEEP_H) * u), { dur: 0.35, pos: `one+=${pAt + 0.3}`, ease: theme.ease.inOut });
      tweenValue(tl, 0, 1, (u) => setP(MX + (xL - MX) * u, yR, MW + (wL - MW) * u, LANE.cellH), { dur: 0.45, pos: `one+=${pAt + 0.65}`, ease: theme.ease.inOut });
      fadeIn(tl, r1, 0.25, `one+=${pAt + 1.05}`);
      fadeIn(tl, q(root, ".note-p"), 0.35, `one+=${pAt + 1.15}`);
      // P's size label sits where the row turns into the lane: it steps aside while the row passes
      fadeOut(tl, q(root, ".p-shape"), 0.15, `one+=${pAt + 0.35}`);
      fadeIn(tl, q(root, ".p-shape"), 0.3, `one+=${pAt + 1.1}`);
      fadeOut(tl, pslab, 0.2, `one+=${pAt + 1.1}`);
      // type: one row shared by every token
      const tAt = pAt + 1.1;
      fadeIn(tl, lane("type"), 0.35, `one+=${tAt}`);
      fadeIn(tl, q(root, ".note-type"), 0.35, `one+=${tAt + 0.1}`);
      // = e: column by column, the sum of the three numbers above it
      drawPath(tl, q<SVGGeometryElement>(root, ".lane-rule")!, 0.3, `one+=${tAt + 0.35}`);
      const r3g = lane("sum");
      fadeIn(tl, qa(r3g, ".lane-name, .rv-bracket, .rv-ellipsis"), 0.3, `one+=${tAt + 0.5}`);
      const sumCells = qa<SVGGraphicsElement>(r3g, ".rv-cell");
      fadeIn(tl, sumCells, 0.15, `one+=${tAt + 0.5}`, 0.07);
      // the addends have done their job; e moves up to the lane's first row and goes back up into the column
      tl.addLabel("up", `one+=${tAt + 1.35}`);
      fadeOut(tl, [lane("word"), lane("pos"), lane("type"), q(root, ".lane-rule")!, q(root, ".note-type")!, q(root, ".note-p")!], 0.35, "up");
      moveTo(tl, r3g, { x: 0, y: LANE.rows[0] - LANE.rows[3] }, 0.55, "up+=0.2");
      const flyU = qa<SVGTextElement>(root, ".flyer-up");
      let upEnd = 0;
      const sumCells0 = qa<SVGGraphicsElement>(r3g, ".rv-cell");
      upPlans.forEach((p, j) => {
        const t = 0.75 + up[j].start;
        // one node per value in flight: the e row's number is hidden from the instant its copy departs
        // until it has landed in the column; then e is back in the lane, where LayerNorm reads it
        fadeOut(tl, sumCells0[j], 0, `up+=${t}`);
        fadeIn(tl, sumCells0[j], 0.01, `up+=${t + up[j].dur}`);
        // the column cell is empty (its number left on the way down); it takes the new value while hidden
        // it lands as the lane's own sum at 3 decimals, so column and lane never disagree in a digit
        tweenNumber(tl, colCells[j], E.word[fi].first[j], laneSum[j], { dur: 0.01, pos: `up+=${t}` });
        runFlight(tl, flyU[j], p.route, up[j].dur, `up+=${t}`, LANE.size, colSz, [fmt(laneSum[j], LANE_DIGITS), fmt(laneSum[j], 3)]);
        fadeIn(tl, colCells[j], 0.01, `up+=${t + up[j].dur}`);
        upEnd = Math.max(upEnd, t + up[j].dur);
      });
      fadeIn(tl, focusFoot, 0.3, `up+=${upEnd + 0.05}`);
      tl.addLabel("all", `up+=${upEnd + 0.35}`);

      // ---- beat 3: every other token, its own position row, all at once: the rows rise out of the top of
      // P, fan out left in the gap above the columns, and drop onto their columns
      say("all", "all");
      const others = row.shown.map((_, k) => k).filter((k) => k !== focusK);
      const RISE = 0.45;
      const FAN = 0.65;
      const DROP = 0.35;
      const pw = PBOX.x1 - PBOX.x0 - 2;
      const yT = topBand - SWEEP_H / 2;
      // the rows leave through the top of P, where its name sits: the name steps aside meanwhile
      fadeOut(tl, q(root, ".p-name"), 0.2, "all");
      fadeIn(tl, q(root, ".p-name"), 0.3, `all+=${0.2 + RISE + FAN + DROP + others.length * 0.02}`);
      others.forEach((k, m) => {
        const slab = q<SVGRectElement>(root, `.slab[data-k="${k}"]`)!;
        const y0 = pRowY(k) - SWEEP_H / 2;
        const [xb, yb] = mapPoint(row, C, k, row.cx[k] - row.col.w / 2, L.columnTopY);
        const wb = row.col.w * C.s;
        const hb = row.col.h * C.s;
        const t = 0.1 + m * 0.02;
        const set = (x: number, y: number, w: number, hh: number) => {
          slab.setAttribute("x", String(r3(x)));
          slab.setAttribute("y", String(r3(y)));
          slab.setAttribute("width", String(r3(w)));
          slab.setAttribute("height", String(r3(hh)));
        };
        fadeIn(tl, slab, 0.1, `all+=${t}`);
        tweenValue(tl, 0, 1, (u) => set(PBOX.x0 + 1, y0 + (yT - y0) * u, pw, SWEEP_H), { dur: RISE, pos: `all+=${t}`, ease: theme.ease.inOut });
        tweenValue(tl, 0, 1, (u) => set(PBOX.x0 + 1 + (xb - PBOX.x0 - 1) * u, yT, pw + (wb - pw) * u, SWEEP_H), { dur: FAN, pos: `all+=${t + RISE}`, ease: theme.ease.inOut });
        tweenValue(tl, 0, 1, (u) => set(xb, yT + (yb - yT) * u, wb, SWEEP_H + (hb - SWEEP_H) * u), { dur: DROP, pos: `all+=${t + RISE + FAN}`, ease: theme.ease.out });
        const land = t + RISE + FAN + DROP;
        fadeOut(tl, slab, 0.15, `all+=${land}`);
        toSum(k, `all+=${land}`);
      });
      tl.addLabel("ln", "all+=3.3");

      // ---- beat 4: LayerNorm of e (already in the lane's first row): its mean and spread (over all
      // components) appear next to it, then gamma and beta, then the result row; then every column rescales.
      say("ln", "ln");
      fadeOut(tl, q(root, ".tex-e"), 0.4, "ln");
      fadeIn(tl, q(root, ".tex-ln"), 0.6, "ln+=0.3");
      const stat = q<SVGGElement>(root, ".ln-stats")!;
      const hl = q(root, ".ln-hl");
      fadeIn(tl, hl, 0.3, "ln+=0.2");
      fadeIn(tl, stat, 0.4, "ln+=0.6");
      fadeOut(tl, hl, 0.3, "ln+=1.4");
      fadeIn(tl, [lane("gamma"), lane("beta")], 0.35, "ln+=1.0", 0.15);
      fadeIn(tl, q(root, ".note-gb"), 0.35, "ln+=1.2");
      // every column's length, ‖e‖, under it: LayerNorm is about to rescale them all
      fadeIn(tl, norms, 0.4, "ln+=0.4");
      const hat = lane("hat");
      fadeIn(tl, qa(hat, ".lane-name, .rv-bracket, .rv-ellipsis"), 0.3, "ln+=1.4");
      fadeIn(tl, qa(hat, ".rv-cell"), 0.15, "ln+=1.5", 0.05);
      tl.addLabel("norm", "ln+=2.0");
      row.shown.forEach((i, k) => {
        const pos = `norm+=${k * 0.02}`;
        const from = k === focusK ? laneSum : E.sum[i].first;
        cells(k).forEach((c, j) => tweenNumber(tl, c, from[j], E.out[i].first[j], { dur: 0.9, pos }));
        tweenNumber(tl, normNum(k), E.sum[i].norm, E.out[i].norm, { dur: 0.9, pos, digits: 2 });
        fadeOut(tl, prefix(k, 0), 0.3, pos);
        fadeIn(tl, prefix(k, 1), 0.3, pos);
      });
      tl.addLabel("end", "norm+=1.3");

      // ---- end: P leaves, the row relaxes to the settled layout
      say("enter", "end");
      fadeOut(tl, [r3g, lane("gamma"), lane("beta"), hat, q(root, ".note-gb")!, stat], 0.5, "end");
      fadeOut(tl, pg, 0.6, "end+=0.2");
      tl.to(pg, { x: 120, duration: 0.8, ease: theme.ease.in }, "end+=0.2");
      tweenValue(tl, 0, 1, layout(C, F), { dur: 1.0, pos: "end+=0.3" });
      holdBeat(tl, 2.0);
    },
    [trace],
    controls,
  );

  const rows = (
    name: string,
    y: number,
    labelTex: string,
    values: readonly number[],
    color: string,
    labelColor: string = color,
  ) => (
    <g className={`lane-${name}`}>
      <Tex className="lane-name" x={LANE.labelX} y={y + LANE.cellH / 2} tex={labelTex} anchor="end" size={17} color={labelColor} />
      <RowVector x={LANE.x} y={y} values={values} cellW={rv.cellW} cellH={LANE.cellH} size={LANE.size} digits={LANE_DIGITS} ellipsis color={color} />
    </g>
  );
  const noteX = LANE.x + rv.w + 20;
  const statY = LANE.rows[0] + LANE.cellH / 2;
  const sigY = LANE.rows[1] + LANE.cellH / 2;
  const muX = noteX + 44;
  const overX = muX + monoWidth(fmt(-Math.abs(stats.mu) || -0.1, LANE_DIGITS), MIN_NUMBER_SIZE) + 10;

  return (
    <Scene ref={ref} aria-label="Position and LayerNorm">
      <Tex className="tex-x" x={L.W - L.marginX} y={L.formulaY} tex={`x_t = E[\\mathrm{id}_t]`} anchor="end" size={22} />
      <Tex className="tex-e" x={L.W - L.marginX} y={L.formulaY} tex={`e_t = E[\\mathrm{id}_t] + P[\\mathrm{pos}_t] + \\mathrm{type}`} anchor="end" size={22} />
      <Tex className="tex-ln" x={L.W - L.marginX} y={L.formulaY} tex={`\\hat e = \\gamma \\odot \\frac{e - \\mu}{\\sigma} + \\beta`} anchor="end" size={22} display />

      <g className="p-table">
        <Tex className="p-name" x={(PBOX.x0 + PBOX.x1) / 2} y={PBOX.y0 - 22} tex="P" size={22} />
        <rect x={PBOX.x0} y={PBOX.y0} width={PBOX.x1 - PBOX.x0} height={pY1 - PBOX.y0} fill="none" stroke={theme.textDim} strokeWidth={2} />
        {prow.map((p, j) => {
          if (p.kind === "dots") return <Label key={j} x={PBOX.x0 + 22} y={p.y} text="⋮" mono size={P_ROW_SIZE} color={theme.textFaint} />;
          return (
            <Label key={j} className="p-row" x={PBOX.x0 + 5} y={p.y} text={`P[${p.pos}]`} anchor="start" mono size={P_ROW_SIZE} color={p.kind === "last" ? theme.textFaint : theme.textDim} />
          );
        })}
        <Label className="p-shape" x={(PBOX.x0 + PBOX.x1) / 2} y={pY1 + 16} text={`${E.P_shape[0]} × ${E.P_shape[1]}`} size={MIN_NUMBER_SIZE} color={theme.textDim} />
        <Highlight className="p-sweep" x={PBOX.x0 + 1} y={PBOX.y0 + 1} w={PBOX.x1 - PBOX.x0 - 2} h={SWEEP_H} color={role.follow} opacity={0.3} />
      </g>
      <rect className="p-slab" x={PBOX.x0 + 1} y={0} width={PBOX.x1 - PBOX.x0 - 2} height={SWEEP_H} fill={role.base} fillOpacity={0.15} stroke={role.base} strokeWidth={1.5} />

      {row.shown.map((i, k) => (
        <TokenUnit
          key={k}
          trace={trace}
          row={row}
          k={k}
          values={E.word[i].first}
          norm={E.sum[i].norm}
          prefixes={[NORM_PREFIX.e, NORM_PREFIX.ehat]}
        />
      ))}
      <RowEllipsis row={row} />

      {row.shown.map((i, k) => {
        if (k === focusK) return null;
        const y = pRowY(k);
        return (
          <rect key={k} className="slab" data-k={k} x={PBOX.x0 + 1} y={r3(y - SWEEP_H / 2)} width={PBOX.x1 - PBOX.x0 - 2} height={SWEEP_H} fill={theme.textDim} fillOpacity={0.18} stroke={tokenColor(i, trace.tokens[i].is_special)} strokeWidth={1.5} />
        );
      })}

      {/* the lane: one token's sum written out, then its LayerNorm */}
      {rows("word", LANE.rows[0], `E[${fTok.id}]`, lv.word, fColor)}
      {rows("pos", LANE.rows[1], `+\\,P[${fTok.position_id}]`, lv.pos, role.base)}
      {rows("type", LANE.rows[2], `+\\,\\mathrm{type}`, lv.type, theme.textDim)}
      {/* why token 1 takes row 2 or 3 of P: RoBERTa never uses the first rows for a token */}
      <Label className="note-p" x={noteX} y={LANE.rows[1] + LANE.cellH / 2} text={`positions start at ${firstPos}`} anchor="start" size={MIN_NOTE_SIZE} color={theme.textDim} />
      <Label className="note-type" x={noteX} y={LANE.rows[2] + LANE.cellH / 2} text="same row for every token" anchor="start" size={MIN_NOTE_SIZE} color={theme.textDim} />
      <path className="lane-rule" d={`M ${LANE.labelX - 60} ${LANE.ruleY} H ${LANE.x + rv.w}`} stroke={theme.textDim} strokeWidth={1.5} fill="none" />
      {rows("sum", LANE.rows[3], `=\\,e_{${fi}}`, laneSum, fColor)}
      {rows("gamma", LANE.rows[1], `\\gamma`, lv.gamma, theme.textDim)}
      {rows("beta", LANE.rows[2], `\\beta`, lv.beta, theme.textDim)}
      <Label className="note-gb" x={noteX} y={LANE.rows[2] + LANE.cellH / 2} text="γ, β: learned, one per component" anchor="start" size={MIN_NOTE_SIZE} color={theme.textDim} />
      {rows("hat", LANE.rows[3], `\\hat e_{${fi}}`, lv.out, fColor)}

      {/* LayerNorm's two statistics of e (over all of its components), next to the row they summarise */}
      <Highlight className="ln-hl" x={LANE.x - 4} y={LANE.rows[0] - 3} w={rv.w + 8} h={LANE.cellH + 6} color={fColor} opacity={0.12} />
      <g className="ln-stats">
        <Tex x={muX - 6} y={statY} tex={`\\mu_{${fi}} =`} anchor="end" size={17} color={theme.text} />
        <DecimalNumber className="mu-num" x={muX} y={statY} value={stats.mu} digits={LANE_DIGITS} anchor="start" size={MIN_NUMBER_SIZE} color={theme.text} />
        <Tex x={muX - 6} y={sigY} tex={`\\sigma_{${fi}} =`} anchor="end" size={17} color={theme.text} />
        <DecimalNumber className="sigma-num" x={muX} y={sigY} value={stats.sigma} digits={LANE_DIGITS} anchor="start" size={MIN_NUMBER_SIZE} color={theme.text} />
        {/* μ and σ are taken over every component, not the 8 shown; the note sits on μ's line, clear of the length readouts above */}
        <Label x={overX} y={statY} text={`over all ${hidden}`} anchor="start" size={MIN_NOTE_SIZE} color={theme.textDim} />
      </g>

      {downOrder.map((j, m) => (
        <Flyer key={m} className="flyer-down" text={fmt(lv.word[j], 3)} color={fColor} />
      ))}
      {laneSum.map((v, j) => (
        <Flyer key={j} className="flyer-up" text={fmt(v, LANE_DIGITS)} color={fColor} />
      ))}

      <Caption className="cap" data-key="s03" text={s03LastCaption(trace)} y={L.captionY} />
      {caps.map((c) =>
        typeof c.text === "string" ? (
          <Caption key={c.key} className="cap" data-key={c.key} text={c.text} y={L.captionY} />
        ) : (
          <g key={c.key} className="cap" data-key={c.key}>
            <Caption text={c.text[0]} y={L.captionY - 16} />
            <Caption text={c.text[1]} y={L.captionY + 16} />
          </g>
        ),
      )}
    </Scene>
  );
}
