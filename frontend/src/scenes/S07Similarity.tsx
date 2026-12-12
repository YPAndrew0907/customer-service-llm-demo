// Scene 7: cosine similarity between the message vector a (= ē, the mean of its input rows, scene 6)
// and every reference message b. It opens on scene 6's last frame and folds the yellow ē column into
// the arrow a. Left: a fan drawn at true angles: a lies along the x axis and each reference k is drawn
// at arccos(cos_k) from it with its own length ‖b_k‖ (same units as a), ranked order outward, so every
// angle to a on screen is exact and the fan's order is the list's order. Right: the cosine of the
// closest pair computed in front of the viewer, then the ranked list.
// Every number comes from trace.similarity (and trace.sentence / trace.model for the opening frame).
import { S06_HANDOFF } from "./S06Sentence";
import { useMemo } from "react";
import type { Similarity, Trace } from "../types/trace";
import { drawPath, fadeIn, fadeOut, flyClone, holdBeat, moveTo, pulse, recolor, tweenNumber, tweenValue, type FlyOptions, type FlyTarget } from "../viz/anim";
import {
  AngleArc, Caption, DecimalNumber, decimalsOf, Highlight, KNOCKOUT, Label, NumberPlane, planeAxes, planeMapper, RowVector, rowVectorLayout,
  Scene, Tex, tipLabelPlacement, TokenChip, UI, uiWidthEstimate, VectorArrow, VectorColumn, vectorColumnLayout, type Anchor, type PlaneSpec,
} from "../viz/primitives";
import { fmt, role, theme, tokenColor } from "../viz/theme";
import { useSceneTimeline, type TimelineBuilder } from "../viz/timeline";
import { L } from "./layout";
import { pieceView } from "./pieces";
import { chipRow } from "./S02Tokenize";
import type { SceneProps } from "./types";

type P2 = [number, number];

// ------------------------------------------------------------------ layout constants (viewBox units)

const PLANE_BOX = { x: 80, y: 150, w: 540, h: 490 };
/** room kept inside the plane box around the arrows: tick labels left of / below the origin, tip labels */
const PM = { l: 52, r: 70, t: 40, b: 40 };
const RX0 = 680; // right half
const RX1 = 1216;
const RCX = (RX0 + RX1) / 2;
const N_DETAIL = 4; // components shown in the dot product
const N_LIST = 6; // references labelled on the fan and listed
const ROW_SIZE = 18;
const ROW_CELL_W = 92;
const COMP_DIGITS = 3; // vector components
const PROD_DIGITS = 4; // the worked products and their running sum add up digit by digit at 4 decimals
const SUM_DIGITS = 4;
const NORM_DIGITS = 4; // the fraction must evaluate to the printed cos (3 decimals gave 1.2887 / (1.198 × 1.343) = 0.801 ≠ 0.800)
const COS_DIGITS = 3;
const ROW_A_Y = 160;
/** The number as the screen prints it, so worked arithmetic uses the printed factors. */
const shown = (v: number, d: number) => Number(fmt(v, d).replace("−", "-"));

const ROW_B_Y = 206;
const ROW_H = 34;
const PROD_Y = 284;
const SUM_Y = 340;
const HL_Y = ROW_A_Y - 6; // the column band covers a_i, b_i and their product
const HL_H = PROD_Y + 16 - HL_Y;
const FRAC_Y = 450; // a·b drops into the numerator from above, the lengths rise into the denominator from below
const FRAC_UP_Y = 192;
const FRAC_X = 960; // the evaluated fraction ends here; the result starts just right of it
const THETA_X = FRAC_X + 112; // "θ = 41.6°" right of the result
const DEN_CX = FRAC_X - 104; // centre of the fraction's denominator (KaTeX layout at size 24)
const NORM_Y = 524; // the lengths, under the denominator, each close below its slot
const NA_LBL_X = DEN_CX - 96; // room for 4-decimal lengths
const NA_VAL_X = NA_LBL_X + 12;
const NB_LBL_X = DEN_CX + 96;
const NB_VAL_X = NB_LBL_X + 12;
// the ranked list uses the table style shared with stages 10 and 11 (S10Decode R): dim 15-unit column
// heads, rows 28 apart, words in the UI font and numbers in mono at 17, number columns right-aligned
const LIST_HEAD_Y = 266;
const LIST_FIRST = 30; // header centre to the first row's centre
const LIST_PITCH = 28; // row pitch
const LIST_NOTE = 22; // a row's dim sub-line sits this far under it
const LIST_SIZE = 17;
const NOTE_SIZE = 15;
const BAR_X0 = 1040;
const BAR_W = 100;
const VALUE_X = 1208;
const TEXT_X = RX0 + 36;
const TEXT_W = BAR_X0 - 12 - TEXT_X; // 312: "Something is missing from my order." fits whole
const PLANE_LABEL_SIZE = 16;
const A_LABEL_SIZE = 24;
const A_SUB_SIZE = 15;
const ROW_LABEL_SIZE = 24;
const THETA_SIZE = 20;
const TICK_SIZE = 15;
const MATH_FONT = "KaTeX_Math, 'Times New Roman', serif";
const COS_EPS = 5e-5; // cosines are rounded to 4 decimals: closer than this counts as a tie
const CAP_MAX_W = L.W - 2 * L.marginX;
const CAP_LINE = 31; // line pitch of a two-line caption
/**
 * uiWidthEstimate assumes a conservative 0.52 em per character; caption text in Source Sans 3 measures 0.39 to
 * 0.43 em (DOM getBBox on this scene's captions; at most 0.419 em over every closing line filled with each of
 * the 48 questions of the fixture bank). 0.83 × 0.52 = 0.4316 em sits just above that maximum. Used only to decide whether a
 * quoted question must be shortened, so no question (the longest is 43 characters) is cut on a line that has
 * room for it.
 */
const CAP_FIT = 0.83;

// scene 6's last frame (S06Sentence: CLS_CX, MEAN_CX, BIG_TOP, BIG_CELL, BIG_SIZE), redrawn so this scene
// starts where that one ends
const S6 = { clsCx: 420, meanCx: 820, top: 262, cell: 34, size: 20, digits: 3 } as const;
const NUM_WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]; // S06's "the two markers are left out"

/** On-screen strings of this scene. */
const CAP = {
  intro: "This message is compared with the ${n} questions in the shop's FAQ, each of which has an answer.",
  sorted: "Every FAQ question goes through the same formula, and the list is sorted by cosine.",
  listHead: "Closest ${k} of ${n} FAQ questions",
  matchLine: "Match line ${thr}",
  closingMatched: ["The closest FAQ question is ${q}, with a cosine of ${cos}.", "That clears the match line ${thr}, so its answer gives the reply its facts."],
  closingNotMatched: ["The closest question, ${q}, scores ${cos}, under the match line ${thr}.", "Nothing in the FAQ fits, so the reply gets no facts."],
  closingTiedMatched: ["Two FAQ questions tie at cosine ${cos}, starting with ${q}.", "That clears the match line ${thr}, so its answer gives the reply its facts."],
  // s07.c3 and s07.planeNote say "768": filled from trace.model.hidden
  c3: "Divide by both lengths (each uses all ${hidden} numbers) to get cos θ, which depends only on the angle.",
  planeNote: "Each arrow is drawn at its true ${hidden}-D angle to a",
  // not in the brief: shown under planeNote only when the trace lists fewer references than the bank holds
  fanNote: "The ${shown} closest of ${n} FAQ questions; ${named} named",
} as const;
const fill = (s: string, v: Record<string, string>) => s.replace(/\$\{(\w+)\}/g, (_, k: string) => v[k] ?? "");
const THR_DIGITS = 2;

// ------------------------------------------------------------------ small pure helpers

/** A readable step giving about `target` divisions (same rule as NumberPlane's default). */
function niceStep(span: number, target: number): number {
  const raw = span / target;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const f = raw / mag;
  return (f < 1.5 ? 1 : f < 2.25 ? 2 : f < 3.5 ? 2.5 : f < 7.5 ? 5 : 10) * mag;
}

/**
 * `text` whole if `fits` accepts it, else the longest run of its opening words that does, closed with "…"
 * (never cut mid-word).
 */
function fitWords(text: string, fits: (s: string) => boolean): string {
  const t = text.trim();
  if (fits(t)) return t;
  const words = t.split(/\s+/);
  for (let n = words.length - 1; n >= 1; n--) {
    const s = words.slice(0, n).join(" ").replace(/[.,!?;:]+$/, "") + "…";
    if (fits(s)) return s;
  }
  return words[0] + "…";
}

/** The first `n` words of a reference, e.g. "I'm scared about…". */
function shortLabel(text: string, n = 3): string {
  const words = text.trim().split(/\s+/);
  if (words.length <= n) return text.trim();
  return words.slice(0, n).join(" ").replace(/[.,!?;:]+$/, "") + "…";
}

/**
 * Short labels for the labelled tips, each starting at three words and lengthened one word at a time
 * while it equals another's ("Where is my…" twice becomes "Where is my refund?" / "Where is my package?").
 */
function uniqueLabels(texts: string[]): string[] {
  const n = texts.map(() => 3);
  for (let guard = 0; guard < 40; guard++) {
    const out = texts.map((t, i) => shortLabel(t, n[i]));
    let changed = false;
    out.forEach((s, i) => {
      if (out.some((o, j) => j !== i && o === s) && shortLabel(texts[i], n[i] + 1) !== s) {
        n[i]++;
        changed = true;
      }
    });
    if (!changed) return out;
  }
  return texts.map((t, i) => shortLabel(t, n[i]));
}

/** How many opening words two texts share (case and punctuation ignored). */
function sharedOpening(a: string, b: string): number {
  const words = (s: string) =>
    s.toLowerCase().replace(/[’‘]/g, "'").split(/\s+/).map((w) => w.replace(/^[^\p{L}\p{N}']+|[^\p{L}\p{N}']+$/gu, "")).filter(Boolean);
  const A = words(a);
  const B = words(b);
  let n = 0;
  while (n < A.length && n < B.length && A[n] === B[n]) n++;
  return n;
}

/** One caption line, or two when it would not fit (split at a sentence or clause end near the middle). */
function captionLines(text: string): string[] {
  if (uiWidthEstimate(text, theme.size.caption) <= CAP_MAX_W) return [text];
  let at = -1;
  let score = Infinity;
  for (let i = 1; i < text.length - 1; i++) {
    if (text[i] !== " ") continue;
    const before = text.slice(Math.max(0, i - 2), i);
    const weight = /[.!?;:]["”)]?$/.test(before) ? 0 : /[,)]$/.test(before) ? 0.15 : 0.35;
    const s = Math.abs(i - text.length / 2) / text.length + weight;
    if (s < score) {
      score = s;
      at = i;
    }
  }
  return at < 0 ? [text] : [text.slice(0, at), text.slice(at + 1)];
}

const wrapAngle = (a: number) => {
  while (a > Math.PI) a -= 2 * Math.PI;
  while (a <= -Math.PI) a += 2 * Math.PI;
  return a;
};

/**
 * The fan: a along +x with length ‖a‖; each reference at angle arccos(cos) above it with length ‖b‖.
 * Only cos and the norms are used, so every angle to a and every length is exact (the angles between two
 * references are not: they live in different planes with a).
 */
function fanPoints(sim: Similarity): { q: P2; refs: Map<string, P2> } {
  const refs = new Map<string, P2>();
  for (const r of sim.references) {
    const th = Math.acos(Math.max(-1, Math.min(1, r.cos)));
    refs.set(r.id, [r.norm * Math.cos(th), r.norm * Math.sin(th)]);
  }
  return { q: [sim.query.norm, 0], refs };
}

/** Window holding the origin and `pts` with equal px per unit on both axes (drawn angles are true angles). */
function fitWindow(pts: P2[]): PlaneSpec {
  let x0 = 0;
  let x1 = 0;
  let y0 = 0;
  let y1 = 0;
  for (const [x, y] of pts) {
    x0 = Math.min(x0, x);
    x1 = Math.max(x1, x);
    y0 = Math.min(y0, y);
    y1 = Math.max(y1, y);
  }
  const W = PLANE_BOX.w - PM.l - PM.r;
  const H = PLANE_BOX.h - PM.t - PM.b;
  const s = Math.min(W / Math.max(x1 - x0, 1e-6), H / Math.max(y1 - y0, 1e-6));
  const slackY = (H - (y1 - y0) * s) / 2;
  const xa = x0 - PM.l / s; // spare width goes to the right, where the reference labels stand in a column
  const ya = y0 - (PM.b + slackY) / s;
  return { ...PLANE_BOX, xRange: [xa, xa + PLANE_BOX.w / s], yRange: [ya, ya + PLANE_BOX.h / s] };
}

interface Box { x0: number; y0: number; x1: number; y1: number }

interface LabelItem {
  key: string;
  tip: P2;
  origin: P2;
  text: string;
  size: number;
  width: number;
  gap: number;
  /** box height; default 1.25 × size */
  h?: number;
}

interface PlacedLabel extends LabelItem {
  x: number;
  y: number;
  anchor: Anchor;
  box: Box;
  /** leader line from the tip to the label, when the label had to move away from the tip */
  leader: [P2, P2] | null;
}

function boxOf(x: number, y: number, anchor: Anchor, w: number, h: number): Box {
  const x0 = anchor === "start" ? x : anchor === "end" ? x - w : x - w / 2;
  return { x0, y0: y - h / 2, x1: x0 + w, y1: y + h / 2 };
}

function overlap(a: Box, b: Box): number {
  const w = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0);
  const h = Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0);
  return w > 0 && h > 0 ? w * h : 0;
}

/**
 * Greedy label placement in priority order: each label starts just beyond its arrow's tip
 * (tipLabelPlacement) and, if it would overlap an earlier label or leave the plane, steps up or down
 * (and tries the other side of the tip) until it is free; a moved label gets a thin leader line.
 */
function placeLabels(items: LabelItem[], bounds: Box, obstacles: Box[] = [], soft: Box[] = []): PlacedLabel[] {
  const placed: PlacedLabel[] = [];
  for (const it of items) {
    const base = tipLabelPlacement(it.origin, it.tip, it.gap);
    const h = it.h ?? it.size * 1.25;
    const anchors: Anchor[] = base.anchor === "middle" ? ["middle", "start", "end"] : [base.anchor, base.anchor === "start" ? "end" : "start"];
    type Cand = { x: number; y: number; anchor: Anchor; from: P2; moved: boolean };
    const cands: Cand[] = [];
    // 1. beyond the tip, stepping up and down, either side
    for (const k of [0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6]) {
      for (const [ai, anchor] of anchors.entries()) {
        const x = ai === 0 ? base.x : anchor === "start" ? it.tip[0] + it.gap * 0.6 : anchor === "end" ? it.tip[0] - it.gap * 0.6 : it.tip[0];
        const y = (ai === 0 ? base.y : it.tip[1]) + k * (Math.min(h, 22) + 2);
        cands.push({ x, y, anchor, from: it.tip, moved: k !== 0 || ai !== 0 });
      }
    }
    // 2. beside the shaft, further back from the tip, on either side (a leader runs from the shaft)
    const len = Math.hypot(it.tip[0] - it.origin[0], it.tip[1] - it.origin[1]) || 1;
    const ux = (it.tip[0] - it.origin[0]) / len;
    const uy = (it.tip[1] - it.origin[1]) / len;
    for (const back of [0.12, 0.25, 0.4, 0.55]) {
      for (const side of [1, -1]) {
        const nx = -uy * side;
        const ny = ux * side;
        const off = 14 + 0.5 * (Math.abs(nx) * it.width + Math.abs(ny) * h);
        const from: P2 = [it.tip[0] - ux * back * len, it.tip[1] - uy * back * len];
        cands.push({ x: from[0] + nx * off, y: from[1] + ny * off, anchor: "middle", from, moved: true });
      }
    }
    let best: (Cand & { box: Box; cost: number }) | null = null;
    for (const c of cands) {
      const box = boxOf(c.x, c.y, c.anchor, it.width, h);
      let cost = 0;
      for (const p of placed) cost += overlap(box, p.box);
      for (const o of obstacles) cost += overlap(box, o);
      for (const o of soft) cost += 0.3 * overlap(box, o); // other arrow shafts: avoid if there is room
      const out =
        Math.max(0, bounds.x0 - box.x0) + Math.max(0, box.x1 - bounds.x1) + Math.max(0, bounds.y0 - box.y0) + Math.max(0, box.y1 - bounds.y1);
      cost += out * 1000;
      if (!best || cost < best.cost) best = { ...c, box, cost };
      if (cost === 0) break;
    }
    const c = best!;
    let leader: [P2, P2] | null = null;
    // nearest point of the label box to where the label belongs on the arrow
    const [fx, fy] = c.from;
    const nx = Math.min(Math.max(fx, c.box.x0), c.box.x1);
    const ny = Math.min(Math.max(fy, c.box.y0), c.box.y1);
    const d = Math.hypot(nx - fx, ny - fy);
    if (c.moved && d > 10) {
      const lx = (nx - fx) / d;
      const ly = (ny - fy) / d;
      leader = [[fx + lx * 4, fy + ly * 4], [nx - lx * 3, ny - ly * 3]];
    }
    placed.push({ ...it, x: c.x, y: c.y, anchor: c.anchor, box: c.box, leader });
  }
  return placed;
}

/**
 * The reference labels stand in one column right of the fan, each as near its tip's height as the others
 * allow; a thin leader joins tip and label.
 */
function columnLabels(items: LabelItem[], x: number, yMin: number, yMax: number, pitch: number): PlacedLabel[] {
  // top to bottom in the order of the tips' heights, so no two leaders cross
  const sorted = [...items].sort((a, b) => a.tip[1] - b.tip[1]);
  // 1-D spreading: merge overlapping runs and centre each run on its tips' mean height
  type Run = { members: LabelItem[]; top: number };
  const runs: Run[] = [];
  for (const it of sorted) {
    runs.push({ members: [it], top: it.tip[1] });
    for (;;) {
      const n = runs.length;
      if (n < 2) break;
      const a = runs[n - 2];
      const b = runs[n - 1];
      if (a.top + a.members.length * pitch <= b.top) break;
      const members = [...a.members, ...b.members];
      const mean = members.reduce((s, m) => s + m.tip[1], 0) / members.length;
      runs.splice(n - 2, 2, { members, top: mean - ((members.length - 1) * pitch) / 2 });
    }
  }
  const ys: number[] = [];
  for (const r of runs) r.members.forEach((_, k) => ys.push(r.top + k * pitch));
  // keep the column inside [yMin, yMax]
  const lo = Math.max(0, yMin - ys[0]);
  const hi = Math.max(0, ys[ys.length - 1] - yMax);
  const shift = lo > 0 ? lo : -hi;
  const place = (it: LabelItem, y: number): PlacedLabel => {
    const h = it.h ?? it.size * 1.25;
    const box = boxOf(x, y, "start", it.width, h);
    const dx = x - 4 - (it.tip[0] + 6);
    const dy = y - it.tip[1];
    const d = Math.hypot(dx, dy) || 1;
    const leader: [P2, P2] = [[it.tip[0] + 6 * (dx / d) + 2, it.tip[1] + 6 * (dy / d)], [x - 4, y]];
    return { ...it, x, y, anchor: "start" as Anchor, box, leader };
  };
  // tips at different depths can still cross in tip-height order: swap the slots of any two crossing
  // leaders (each swap shortens the total leader length, so this ends)
  const slot = sorted.map((_, k) => ys[k] + shift);
  const out = sorted.map((it, k) => place(it, slot[k]));
  for (let pass = 0; pass < 30; pass++) {
    let swapped = false;
    for (let i = 0; i < out.length; i++) {
      for (let j = i + 1; j < out.length; j++) {
        if (!segmentsCross(out[i].leader!, out[j].leader!)) continue;
        const yi = out[i].y;
        out[i] = place(out[i], out[j].y);
        out[j] = place(out[j], yi);
        swapped = true;
      }
    }
    if (!swapped) break;
  }
  return out;
}

/** Whether two segments cross at a point inside both. */
function segmentsCross([p1, p2]: [P2, P2], [p3, p4]: [P2, P2]): boolean {
  const cross = (a: P2, b: P2, c: P2) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
  const d1 = cross(p3, p4, p1);
  const d2 = cross(p3, p4, p2);
  const d3 = cross(p1, p2, p3);
  const d4 = cross(p1, p2, p4);
  return d1 * d2 < 0 && d3 * d4 < 0;
}

/** Centres (viewBox units) of the numbers inside a KaTeX formula, in DOM order. */
function texNumberCentres(tex: Element, svg: SVGSVGElement): P2[] {
  const ctm = svg.getScreenCTM();
  if (!ctm) return [];
  const inv = ctm.inverse();
  const out: P2[] = [];
  tex.querySelectorAll("span").forEach((s) => {
    if (s.querySelector("span")) return; // leaves only
    if (!/\d\.\d/.test(s.textContent ?? "")) return;
    const r = s.getBoundingClientRect();
    const p = new DOMPoint(r.x + r.width / 2, r.y + r.height / 2).matrixTransform(inv);
    out.push([p.x, p.y]);
  });
  return out;
}

/**
 * flyClone whose copy shows only once it has cleared its source, so a departing copy never doubles the
 * number it leaves behind (the copy is hidden for the first 35% of the flight, then fades in quickly).
 */
function flyCopy(tl: Parameters<TimelineBuilder>[0], from: SVGGraphicsElement, to: FlyTarget, root: SVGSVGElement, dur: number, pos: number, opts: FlyOptions = {}) {
  flyClone(tl, from, to, root, dur, pos, opts);
  const wrap = root.lastElementChild;
  if (wrap?.classList.contains("fly-clone")) fadeIn(tl, wrap, 0.12 * dur, pos + 0.35 * dur);
}

const q = <T extends Element = SVGGraphicsElement>(root: ParentNode, sel: string) => root.querySelector(sel) as T | null;
const qa = <T extends Element = SVGGraphicsElement>(root: ParentNode, sel: string) => Array.from(root.querySelectorAll(sel)) as T[];

// ------------------------------------------------------------------ model

function buildModel(trace: Trace) {
  const sim = trace.similarity;
  const hidden = trace.model.hidden;
  const refs = sim.references; // the closest 48 (or the whole bank when smaller)
  const nRefs = sim.n_references ?? refs.length; // the size of the FAQ bank (s07 ${n})
  const nTxt = nRefs.toLocaleString("en-US");
  const best = refs[0];
  const top = refs.slice(0, N_LIST);
  const topIds = new Set(top.map((r) => r.id));

  // ---- the fan: true angle to a and true length for every reference, all of them inside the window
  const fan = fanPoints(sim);
  const qxy = fan.q;
  const tipById = fan.refs;
  const plane = fitWindow([qxy, ...tipById.values()]);
  const map = planeMapper(plane);
  const { origin } = planeAxes(plane);
  const tick = niceStep(Math.max(plane.xRange[1] - plane.xRange[0], plane.yRange[1] - plane.yRange[0]), 6);

  // arrows, back to front: unlabelled (dim, thin), labelled 6th..2nd, the best (then its teal overlay), the query on top
  const drawOrder = [...refs.slice(N_LIST).reverse(), ...top.slice(1).reverse(), ...(best ? [best] : [])].filter((r) => tipById.has(r.id));

  const qTip = map(qxy[0], qxy[1]) as P2;
  const bxy = best ? tipById.get(best.id) ?? null : null;
  // the angle between a and the best reference as drawn (exact: it is drawn at arccos(cos))
  let thetaBox: Box | null = null;
  let arc: { radius: number; tiny: boolean } | null = null;
  if (bxy) {
    const bTip = map(bxy[0], bxy[1]);
    const la = Math.hypot(qTip[0] - origin[0], qTip[1] - origin[1]);
    const lb = Math.hypot(bTip[0] - origin[0], bTip[1] - origin[1]);
    const ta = Math.atan2(qTip[1] - origin[1], qTip[0] - origin[0]);
    const tb = Math.atan2(bTip[1] - origin[1], bTip[0] - origin[0]);
    const delta = wrapAngle(tb - ta);
    const deg = (Math.abs(delta) * 180) / Math.PI;
    const radius = Math.max(14, Math.min(64, 0.45 * Math.min(la, lb)));
    // where AngleArc puts its θ (mid-angle, radius + 10 + 0.6 size); labels keep clear of it
    const lr = radius + 10 + THETA_SIZE * 0.6;
    const tx = origin[0] + lr * Math.cos(ta + delta / 2);
    const ty = origin[1] + lr * Math.sin(ta + delta / 2);
    if (deg >= 4) thetaBox = { x0: tx - 10, y0: ty - 13, x1: tx + 10, y1: ty + 13 };
    arc = { radius, tiny: deg < 4 };
  }
  // when the arc is too small to draw, a "θ = 0" note sits beside the middle of a's arrow
  const thetaNote = !arc?.tiny ? null : best && best.cos > 1 - COS_EPS ? String.raw`\theta = 0` : String.raw`\theta \approx 0`;

  // ---- labels: the query's "a = ē" first, then the best reference, θ note, the other top references
  const labelled = top.filter((r) => tipById.has(r.id));
  // the closest two in full, ranks 3 to 6 shortened (each still told apart from the others)
  const N_FULL = 2;
  const shortTexts = [...labelled.slice(0, N_FULL).map((r) => r.text.trim()), ...uniqueLabels(labelled.slice(N_FULL).map((r) => r.text))];
  const refItems: LabelItem[] = labelled.map((r, k) => {
    const xy = tipById.get(r.id)!;
    const text = shortTexts[k];
    return { key: r.id, tip: map(xy[0], xy[1]) as P2, origin, text, size: PLANE_LABEL_SIZE, width: uiWidthEstimate(text, PLANE_LABEL_SIZE), gap: 12 };
  });
  const aSub = "mean of input rows, stage 3";
  const qd = Math.hypot(qTip[0] - origin[0], qTip[1] - origin[1]) || 1;
  let pnx = (qTip[1] - origin[1]) / qd;
  let pny = -(qTip[0] - origin[0]) / qd;
  if (pny > 0) [pnx, pny] = [-pnx, -pny];
  const mid: P2 = [(origin[0] + qTip[0]) / 2, (origin[1] + qTip[1]) / 2];
  const items: LabelItem[] = [
    {
      key: "query", tip: qTip, origin, text: "a = ē", size: A_LABEL_SIZE, gap: 14,
      width: Math.max(A_LABEL_SIZE * 0.55 * 5, uiWidthEstimate(aSub, A_SUB_SIZE)), h: A_LABEL_SIZE * 1.15 + A_SUB_SIZE * 1.3,
    },
    ...(thetaNote ? [{ key: "theta-note", tip: mid, origin: [mid[0] - pnx, mid[1] - pny] as P2, text: thetaNote, size: 22, width: thetaNote.length > 12 ? 80 : 66, gap: 16 }] : []),
  ];
  // the reference labels: a column right of the labelled tips, above a's own label
  const labW = Math.max(0, ...refItems.map((r) => r.width));
  const colBottom = qTip[1] - 64;
  // tips below the column's range (one lying on a, θ ≈ 0) do not push the column right
  const colTips = refItems.filter((r) => r.tip[1] <= colBottom).map((r) => r.tip[0]);
  const colX = Math.min(Math.max(PLANE_BOX.x + 120, ...colTips) + 30, RX0 - 24 - labW);
  const refLabels = columnLabels(refItems, colX, PLANE_BOX.y + 10, colBottom, 24);
  // hard obstacles: θ and the tick labels; soft: every arrow shaft, sampled as small boxes
  const hard: Box[] = thetaBox ? [thetaBox] : [];
  const { xAxisY, yAxisX } = planeAxes(plane);
  const td = decimalsOf(tick);
  for (let k = Math.ceil(plane.xRange[0] / tick); k * tick <= plane.xRange[1] + 1e-9; k++) {
    const [px] = map(k * tick, 0);
    if (Math.abs(px - yAxisX) < 0.5) continue;
    const w = (fmt(k * tick, td).length + 0.5) * 0.6 * TICK_SIZE;
    const ty = xAxisY + 9 + TICK_SIZE * 0.55;
    hard.push({ x0: px - w / 2, y0: ty - TICK_SIZE * 0.6, x1: px + w / 2, y1: ty + TICK_SIZE * 0.6 });
  }
  for (let k = Math.ceil(plane.yRange[0] / tick); k * tick <= plane.yRange[1] + 1e-9; k++) {
    const [, py] = map(0, k * tick);
    if (Math.abs(py - xAxisY) < 0.5) continue;
    const w = (fmt(k * tick, td).length + 0.5) * 0.6 * TICK_SIZE;
    hard.push({ x0: yAxisX - 11 - w, y0: py - TICK_SIZE * 0.6, x1: yAxisX - 11, y1: py + TICK_SIZE * 0.6 });
  }
  // the heads of the query and the labelled arrows: no label may cover them
  for (const xy of [qxy, ...top.map((r) => tipById.get(r.id)).filter((p): p is P2 => !!p)]) {
    const [hx, hy] = map(xy[0], xy[1]);
    hard.push({ x0: hx - 14, y0: hy - 14, x1: hx + 14, y1: hy + 14 }); // the best arrow's head is ~20 units long
  }
  // arrow shafts sampled as small boxes: a's and the best's must stay uncovered, the others preferably
  const soft: Box[] = [];
  const shaft = (xy: P2, out: Box[], r: number) => {
    const tp = map(xy[0], xy[1]);
    const len = Math.hypot(tp[0] - origin[0], tp[1] - origin[1]);
    for (let d = 8; d < len; d += 6) {
      const x = origin[0] + ((tp[0] - origin[0]) * d) / len;
      const y = origin[1] + ((tp[1] - origin[1]) * d) / len;
      out.push({ x0: x - r, y0: y - r, x1: x + r, y1: y + r });
    }
  };
  shaft(qxy, hard, 4);
  if (bxy) shaft(bxy, hard, 4);
  for (const [id, t] of tipById) if (id !== best?.id) shaft(t, soft, 3);
  const labels = [
    ...refLabels,
    ...placeLabels(items, { x0: PLANE_BOX.x - 6, y0: PLANE_BOX.y - 4, x1: RX0 - 24, y1: PLANE_BOX.y + PLANE_BOX.h + 4 }, [...hard, ...refLabels.map((l) => l.box)], soft),
  ];

  // ---- ranks with ties (competition ranking on the 4-decimal cosines)
  const rank = (c: number) => 1 + refs.filter((r) => r.cos > c + COS_EPS).length;
  const tiedBest = best ? refs.filter((r) => Math.abs(r.cos - best.cos) <= COS_EPS).length > 1 : false;

  // ---- dot product worksheet
  const nd = best ? Math.min(N_DETAIL, sim.query.first.length, best.first.length, best.terms.length) : 0;
  const aVals = sim.query.first.slice(0, nd);
  const bVals = best ? best.first.slice(0, nd) : [];
  const rv = rowVectorLayout({ values: aVals, cellW: ROW_CELL_W, cellH: ROW_H, digits: COMP_DIGITS, ellipsis: true, size: ROW_SIZE });
  const rowX = RX1 - 12 - rv.w;
  // each product is the product of a_i and b_i as printed (3 decimals), so a viewer can check every term
  const terms = best ? aVals.map((a, i) => shown(shown(a, COMP_DIGITS) * shown(bVals[i], COMP_DIGITS), PROD_DIGITS)) : [];
  const partial: number[] = [];
  terms.reduce((s, v) => (partial.push(s + v), s + v), 0);
  const thetaDeg = best ? (Math.acos(Math.max(-1, Math.min(1, best.cos))) * 180) / Math.PI : 0;

  // ---- ranked list: bar scale [lo, 1], lo < 0 only if a listed cosine is negative
  const lo = Math.min(0, ...top.map((r) => r.cos));
  const hi = Math.max(1, ...top.map((r) => r.cos));
  const sx = BAR_W / (hi - lo);
  const zeroX = BAR_X0 + -lo * sx;
  // one line per example (the closing caption quotes the closest one in full)
  const opening = top.length >= 2 ? [sharedOpening(trace.input.text, top[0].text), sharedOpening(trace.input.text, top[1].text)] : [0, 0];
  const openingNote = opening[1] >= 2 && opening[1] > opening[0];
  let ly = LIST_HEAD_Y + LIST_FIRST;
  const rows = top.map((r, k) => {
    const note = k === 1 && openingNote ? "same opening words, but the average counts every word" : null;
    const cy = ly;
    ly += LIST_PITCH + (note ? LIST_NOTE : 0);
    return { r, text: fitWords(r.text, (t) => uiWidthEstimate(t, LIST_SIZE) <= TEXT_W), note, cy, noteY: cy + LIST_NOTE };
  });
  const listBottom = ly - LIST_PITCH + LIST_SIZE * 0.6;
  const scaleY = listBottom + 16;
  // the match line: dashed at cos = threshold, from the top row down to the scale, labelled on the header row
  // (kept left of the "cos" header)
  const matchX = zeroX + sim.threshold * sx;
  const matchText = fill(CAP.matchLine, { thr: fmt(sim.threshold, THR_DIGITS) });
  const matchW = uiWidthEstimate(matchText, NOTE_SIZE);
  const matchLabelX = Math.min(matchX, VALUE_X - uiWidthEstimate("cos", NOTE_SIZE) - 10 - matchW / 2);
  const matchLine = { x: matchX, y0: (rows[0]?.cy ?? LIST_HEAD_Y + LIST_FIRST) - 11, y1: scaleY - 9, text: matchText, labelX: matchLabelX };

  // ---- captions (each one or two lines, never shrunk)
  const thrTxt = fmt(sim.threshold, THR_DIGITS);
  const intro = captionLines(fill(CAP.intro, { n: nTxt }));
  let closing: string[] = [];
  if (best) {
    const cosTxt = fmt(best.cos, COS_DIGITS);
    // the question is quoted whole; only if its filled line would not fit the frame does it lose words
    // from the end (never cut mid-word)
    const fitQuote = (tpl: string) => {
      const line = (quoted: string) => fill(tpl, { q: `“${quoted}”`, cos: cosTxt, thr: thrTxt });
      return line(fitWords(best.text, (t) => uiWidthEstimate(line(t), theme.size.caption) * CAP_FIT <= CAP_MAX_W));
    };
    const tpl = !sim.matched ? CAP.closingNotMatched : tiedBest ? CAP.closingTiedMatched : CAP.closingMatched;
    closing = [fitQuote(tpl[0]), fill(tpl[1], { thr: thrTxt })];
  }
  const captions: string[][] = [
    [S06_HANDOFF], // scene 6's last caption, still on screen (one source: S06Sentence)
    intro,
    ["To compare two vectors, look at the angle between them."],
    ["cos θ is 1 when two vectors point the same way, 0 at a right angle, −1 when opposite."],
    captionLines("Multiply matching numbers and add up the products: that sum is the dot product a · b."),
    captionLines(fill(CAP.c3, { hidden: String(hidden) })),
    captionLines(CAP.sorted),
    closing,
  ];

  // the plot note: its closing "a" is set apart so it can be drawn as the yellow math symbol of a = ē
  const planeNote = fill(CAP.planeNote, { hidden: String(hidden) }).replace(/\s*a$/, "");
  // the fan draws the references the trace lists; when the bank is bigger, say how many of it are drawn
  const fanNote = nRefs > refs.length ? fill(CAP.fanNote, { shown: String(refs.length), n: nTxt, named: String(labelled.length) }) : null;

  // ---- scene 6's last frame
  const chip = chipRow(trace);
  const mean = trace.sentence.mean_static;
  const cls = trace.sentence.cls;
  const bigCls = vectorColumnLayout({ values: cls.first, cellH: S6.cell, digits: S6.digits, ellipsis: true, size: S6.size });
  const bigMean = vectorColumnLayout({ values: mean.first, cellH: S6.cell, digits: S6.digits, ellipsis: true, size: S6.size });
  const s6NormY = S6.top + bigCls.h + 52;
  // ē folds into the arrow a: pivot at the column's bottom centre, rotate its long axis onto a, squeeze its width
  const qdx = qTip[0] - origin[0];
  const qdy = qTip[1] - origin[1];
  const fold = {
    from: `translate(${S6.meanCx} ${S6.top + bigMean.h}) rotate(0) scale(1 1)`,
    to: `translate(${origin[0].toFixed(2)} ${origin[1].toFixed(2)}) rotate(${((Math.atan2(qdx, -qdy) * 180) / Math.PI).toFixed(2)}) scale(0.03 ${(Math.hypot(qdx, qdy) / bigMean.h).toFixed(4)})`,
  };

  return {
    refs, best, top, topIds, plane, origin, tick, qxy, tipById, drawOrder, bxy, arc, thetaNote, labels,
    rank, tiedBest, nd, aVals, bVals, rv, rowX, terms, partial, thetaDeg, lo, sx, zeroX, rows, scaleY, matchLine, captions, hidden, planeNote, fanNote, nTxt,
    chip, mean, cls, bigCls, bigMean, s6NormY, fold,
  };
}

// ------------------------------------------------------------------ scene

export default function S07Similarity({ trace, controls }: SceneProps) {
  const sim = trace.similarity;
  const m = useMemo(() => buildModel(trace), [trace]);
  const { refs, best, plane, origin, labels, arc, bxy, nd, rv, rowX, hidden, chip } = m;
  const labelById = new Map(labels.map((l) => [l.key, l]));

  const build: TimelineBuilder = (tl, root) => {
    const caps = qa(root, ".cap");
    let t = 0;
    const capSwap = (from: number, to: number, at: number) => {
      fadeOut(tl, caps[from], 0.3, at);
      fadeIn(tl, caps[to], 0.4, at + 0.3);
    };
    /** show `el` exactly when a clone lands on it (never two copies of a number at once) */
    const land = (el: Element | null, at: number) => fadeIn(tl, el, 0.05, at);
    /** swap in one instant (labels and the numbers they describe change together) */
    const show = (els: Element | Element[] | null, at: number) => fadeIn(tl, els, 0.01, at);
    const hide = (els: Element | Element[] | null, at: number) => fadeOut(tl, els, 0.01, at);

    // ---------------------------------------------------------------- 0. from scene 6: ē folds into the arrow a
    // scene 6 left the <s> chip's text blue (it became x); match that frame
    tl.set(qa(root, '.s6-end[data-index="0"] .chip-text'), { fill: role.base }, 0);
    capSwap(0, 1, 0.2); // scene 6's closing caption hands over to this scene's question
    fadeOut(tl, qa(root, ".s6-end"), 0.5, 0.2);
    fadeOut(tl, qa(root, ".s6-mean-label"), 0.4, 0.4);
    fadeIn(tl, q(root, ".np-grid"), 0.5, 0.5);
    const axes = qa<SVGGeometryElement>(root, ".np-axis");
    fadeIn(tl, axes, 0.1, 0.5); // a zero-length square cap would otherwise show before the draw starts
    axes.forEach((a) => drawPath(tl, a, 0.6, 0.5));
    fadeIn(tl, qa(root, ".np-tick"), 0.3, 0.9, 0.01);
    fadeIn(tl, qa(root, ".plane-title"), 0.4, 0.9, 0.15);
    const mover = q(root, ".s7-fold");
    if (mover) {
      tl.fromTo(mover, { attr: { transform: m.fold.from } }, { attr: { transform: m.fold.to }, duration: 1.1, ease: theme.ease.inOut, immediateRender: false }, 0.7);
      fadeOut(tl, mover, 0.35, 1.7);
    }
    fadeIn(tl, q(root, ".query-vec"), 0.35, 1.65);
    fadeIn(tl, qa(root, ".pl-query"), 0.3, 1.9);
    // the fan opens from a outward, closest first
    const refArrows = qa<SVGGeometryElement>(root, ".ref-vec .vec-arrow");
    const byRank = [...refArrows].reverse(); // drawn back to front, i.e. farthest first
    byRank.forEach((a, i) => drawPath(tl, a, 0.45, 2.1 + i * 0.03));
    t = 2.1 + refArrows.length * 0.03 + 0.4;
    fadeIn(tl, qa(root, ".pl-leader, .pl-ref"), 0.3, t, 0.05);
    fadeIn(tl, qa(root, ".fan-note"), 0.4, t);
    t = Math.max(3.6, t + 0.6);

    // ---------------------------------------------------------------- 1. the closest reference: teal, thicker; θ
    if (best) {
      capSwap(1, 2, t);
      const over = q<SVGGeometryElement>(root, ".best-over .vec-arrow");
      if (over) drawPath(tl, over, 0.6, t + 0.2);
      const bLabel = q(root, `.pl-ref[data-id="${CSS.escape(best.id)}"]`);
      if (bLabel) tl.to(bLabel, { fill: role.best, duration: 0.4, ease: theme.ease.inOut }, t + 0.2);
      const arcPath = q<SVGGeometryElement>(root, ".angle-arc");
      if (arcPath) drawPath(tl, arcPath, 0.5, t + 0.8);
      fadeIn(tl, qa(root, ".angle-label, .theta-note"), 0.3, t + 1.2);
      t += 3.3;
    }

    // ---------------------------------------------------------------- 2. compute cos θ for a and b
    if (best && nd > 0) {
      capSwap(2, 3, t);
      fadeIn(tl, q(root, ".formula"), 0.5, t);
      const plQ = q(root, ".pl-query-main");
      const rowALabel = q(root, ".row-a-label");
      const plB = q(root, `.pl-ref[data-id="${CSS.escape(best.id)}"]`);
      const rowBLabel = q(root, ".row-b-label");
      if (plQ && rowALabel) flyCopy(tl, plQ, rowALabel, root, 0.7, t + 0.4, { arc: 40 });
      land(rowALabel, t + 1.1);
      fadeIn(tl, q(root, ".row-a"), 0.4, t + 0.9);
      if (plB && rowBLabel) flyCopy(tl, plB, rowBLabel, root, 0.7, t + 0.6, { arc: 40 });
      land(rowBLabel, t + 1.3);
      fadeIn(tl, q(root, ".row-b"), 0.4, t + 1.1);
      fadeIn(tl, qa(root, ".prod-label, .sum-line"), 0.3, t + 1.6);
      t += 3.3;
      capSwap(3, 4, t);

      // each column: the band covers a_i, b_i and the slot under them; the product appears there, then
      // flies into the running sum, which shows each new partial only once its term has landed
      const hl = q(root, ".col-hl");
      const sumEl = q(root, ".sum-num");
      const prods = qa(root, ".prod");
      const hlX = (j: number) => rowX + rv.cellX(j) - rv.cellW / 2 + 3;
      const sumCx = rowX + 104 + 40;
      t += 0.2;
      for (let i = 0; i < nd; i++) {
        const f = i < 2 ? 0.9 : 0.5; // the first two products slowly, the rest quicker
        if (i === 0) fadeIn(tl, hl, 0.25, t);
        else if (hl) moveTo(tl, hl, { x: hlX(i), y: HL_Y }, 0.25 * f, t);
        const pAt = t + 0.3 * f;
        fadeIn(tl, prods[i], 0.2, pAt);
        const fly = pAt + 0.35 * f;
        const dur = 0.45 * f;
        if (prods[i] && sumEl) {
          const dx = sumCx - (rowX + rv.cellX(i));
          // always bow downward, away from the rows above
          flyCopy(tl, prods[i], sumEl, root, dur, fly, { arc: Math.abs(dx) < 20 ? 0 : dx > 0 ? -20 : 20 });
          if (i > 0) fadeOut(tl, sumEl, 0.1, fly);
          tweenNumber(tl, sumEl, i === 0 ? 0 : m.partial[i - 1], m.partial[i], { digits: SUM_DIGITS, dur: 0.01, pos: fly + dur });
          land(sumEl, fly + dur);
        }
        t = fly + dur - 0.05 * f;
      }
      t += 0.25;
      // the other components: the band moves to the ⋯ column, then label, value and note switch at once
      if (hl) moveTo(tl, hl, { x: hlX(nd), y: HL_Y }, 0.3, t);
      fadeIn(tl, q(root, ".more-terms"), 0.3, t + 0.2);
      const swap = t + 0.8;
      hide([q(root, ".sum-run"), q(root, ".more-terms")].filter((e): e is SVGGraphicsElement => !!e), swap);
      show([q(root, ".sum-full"), q(root, ".all-terms")].filter((e): e is SVGGraphicsElement => !!e), swap);
      if (sumEl) tweenNumber(tl, sumEl, m.partial[nd - 1], best.dot, { digits: SUM_DIGITS, dur: 0.01, pos: swap });
      t = swap + 0.5;
      fadeOut(tl, hl, 0.3, t);

      // the fraction: a·b drops into the numerator, then the lengths of the full vectors appear under it
      // (beside their labels, where they stay) and rise into the denominator; each slot shows its number
      // only when the copy lands, the result only after all three have
      capSwap(4, 5, t);
      const skel = q(root, ".frac-skel");
      const numOnly = q(root, ".frac-num");
      const full = q(root, ".frac-full");
      fadeIn(tl, skel, 0.3, t);
      const slots = qa<SVGCircleElement>(root, ".frac-slot");
      if (full) {
        // measured when the flight starts (fonts and layout are settled by then); idempotent on scrub
        tweenValue(tl, 0, 1, () => {
          const c = texNumberCentres(full, root);
          // KaTeX lays out the denominator (‖a‖, ‖b‖) before the numerator (a · b)
          const order = c.length >= 3 ? [c[c.length - 1], c[0], c[1]] : [];
          order.forEach((p, k) => {
            slots[k]?.setAttribute("cx", String(p[0]));
            slots[k]?.setAttribute("cy", String(p[1]));
          });
        }, { dur: 0.01, pos: t + 0.25 });
      }
      if (sumEl && slots[0]) flyCopy(tl, sumEl, slots[0], root, 0.7, t + 0.3);
      const landN = t + 1.0;
      land(numOnly, landN);
      hide(skel, landN);
      fadeIn(tl, qa(root, ".norms"), 0.4, t + 0.8, 0.1);
      const nA = q(root, ".norm-a");
      const nB = q(root, ".norm-b");
      if (nA && slots[1]) flyCopy(tl, nA, slots[1], root, 0.7, t + 1.5);
      if (nB && slots[2]) flyCopy(tl, nB, slots[2], root, 0.7, t + 1.5);
      const landF = t + 2.2;
      land(full, landF);
      hide(numOnly, landF);
      const res = q(root, ".cos-result");
      fadeIn(tl, res, 0.25, landF + 0.1);
      const thetaDeg = q(root, ".theta-deg");
      fadeIn(tl, thetaDeg, 0.35, landF + 0.6);
      if (arcPath(root)) pulse(tl, arcPath(root), landF + 0.6);
      t = landF + 1.3;

      // ---------------------------------------------------------------- 3. every reference, ranked
      capSwap(5, 6, t);
      fadeOut(tl, qa(root, ".worksheet"), 0.4, t);
      // the evaluated line moves up as one piece
      if (full) moveTo(tl, full, { x: FRAC_X, y: FRAC_UP_Y }, 0.7, t + 0.3);
      // (the result moves inside a wrapper, so the copy that later flies from it starts where it is drawn)
      const resMove = q(root, ".res-move");
      if (resMove) moveTo(tl, resMove, { x: 0, y: FRAC_UP_Y - FRAC_Y }, 0.7, t + 0.3);
      if (thetaDeg) moveTo(tl, thetaDeg, { x: THETA_X, y: FRAC_UP_Y }, 0.7, t + 0.3);
      t += 1.0;
      fadeIn(tl, qa(root, ".list-head"), 0.3, t, 0.05);
      t += 0.2;
      const rows = qa(root, ".list-row");
      rows.forEach((row, k) => {
        const tk = k === 0 ? t : t + 0.6 + (k - 1) * 0.15;
        fadeIn(tl, qa(row, ".list-text"), 0.3, tk);
        const pl = q(root, `.pl-ref[data-id="${CSS.escape(row.getAttribute("data-id") ?? "")}"]`);
        if (pl) pulse(tl, pl, tk, 1.2);
        const bar = q(row, ".list-bar");
        const val = q(row, ".list-value");
        const target = m.top[k];
        if (!bar || !target) return;
        const w = Math.abs(target.cos) * m.sx;
        const x1 = target.cos >= 0 ? m.zeroX : m.zeroX - w;
        if (k === 0 && res && val) {
          // the result itself travels to the top row (bowing down, clear of θ)
          flyCopy(tl, res, val, root, 0.6, tk + 0.1, { arc: -50 });
          land(val, tk + 0.7);
          tl.fromTo(bar, { attr: { x: m.zeroX, width: 0 } }, { attr: { x: x1, width: w }, duration: 0.4, ease: theme.ease.out }, tk + 0.7);
        } else {
          // the same formula's result, shown at its final value while its bar grows
          fadeIn(tl, val, 0.25, tk);
          tl.fromTo(bar, { attr: { x: m.zeroX, width: 0 } }, { attr: { x: x1, width: w }, duration: 0.4, ease: theme.ease.out }, tk + 0.05);
        }
      });
      const rowsEnd = t + 0.6 + Math.max(0, rows.length - 2) * 0.15;
      fadeIn(tl, qa(root, ".list-scale"), 0.4, rowsEnd + 0.2);
      t = rowsEnd + 1.1; // the ranked caption stays 3 s
      t = Math.max(t, tl.duration());
      capSwap(6, 7, t);
      if (!sim.matched) {
        // under the match line: as the verdict is read, the closest question steps down from teal ("used")
        // to the dim teal of the bars under the line, on the fan, in the list and in the result
        const dimmed = [q(root, ".best-over .vec-arrow"), ...qa(root, ".list-first"), res].filter((e): e is SVGGraphicsElement => !!e);
        recolor(tl, dimmed, theme.blueDim, 0.6, t + 0.3);
        // the fan label keeps its knockout stroke in the background colour: tween its fill only
        const bLabel = q(root, `.pl-ref[data-id="${CSS.escape(best.id)}"]`);
        if (bLabel) tl.to(bLabel, { fill: theme.blueDim, duration: 0.6, ease: theme.ease.inOut }, t + 0.3);
      }
      t += 0.7;
    }
    tl.to({}, { duration: Math.max(0, t - tl.duration()) }, tl.duration());
    holdBeat(tl, 3.3); // the two-line closing caption stays fully shown for 3.3 s
  };

  const ref = useSceneTimeline(build, [trace], controls);

  // ---------------------------------------------------------------- drawing
  const formulaTex = String.raw`\cos\theta = \dfrac{a \cdot b}{\lVert a \rVert\, \lVert b \rVert}`;
  const nums = best ? [fmt(best.dot, SUM_DIGITS), fmt(sim.query.norm, NORM_DIGITS), fmt(best.norm, NORM_DIGITS)].map((s) => s.replace("−", "-")) : [];
  const fracFull = best ? String.raw`\cos\theta = \dfrac{${nums[0]}}{\textcolor{${role.follow}}{${nums[1]}} \times \textcolor{${role.best}}{${nums[2]}}} =` : "";
  const fracNum = best ? String.raw`\cos\theta = \dfrac{${nums[0]}}{\phantom{${nums[1]}} \times \phantom{${nums[2]}}} =` : "";
  const fracSkel = best ? String.raw`\cos\theta = \dfrac{\phantom{${nums[0]}}}{\phantom{${nums[1]}} \times \phantom{${nums[2]}}} =` : "";
  const thetaTex = String.raw`\theta = ${m.thetaDeg.toFixed(1)}^\circ`;
  const qLabel = labelById.get("query");

  return (
    <Scene ref={ref} aria-label="Cosine similarity">
      {/* ------------------------------------------------ scene 6's last frame */}
      <Tex className="s6-end" x={L.W - L.marginX} y={L.formulaY - 10} anchor="end" size={20} tex={`\\bar e = \\frac{1}{n}\\sum_t E[\\mathrm{id}_t], \\quad n = ${m.mean.pooled_token_indices.length}`} />
      <Label className="s6-end" x={L.W - L.marginX} y={L.formulaY + 32} anchor="end" size={15} color={theme.textDim} text={`the ${NUM_WORDS[trace.tokens.length - m.mean.pooled_token_indices.length] ?? trace.tokens.length - m.mean.pooled_token_indices.length} markers are left out`} />
      {chip.shown.map((i, k) => {
        const tok = trace.tokens[i];
        return (
          <TokenChip key={i} className="s6-end" x={chip.left[k]} y={L.chipRowY} {...pieceView(trace, i)} special={tok.is_special} data-index={i} color={tokenColor(i, tok.is_special)} size={chip.size} id={chip.showIds ? tok.id : undefined} />
        );
      })}
      {chip.ellipsisX !== null && <Label className="s6-end" x={chip.ellipsisX} y={L.chipRowY} text="…" mono size={chip.size} color={theme.textDim} />}
      <VectorColumn className="s6-end" x={S6.clsCx - m.bigCls.w / 2} y={S6.top} values={m.cls.first} cellH={S6.cell} size={S6.size} digits={S6.digits} ellipsis color={role.base} footnote={`${hidden} × 1`} />
      <Label className="s6-end" x={S6.clsCx} y={S6.top - 58} text={`<s> after ${trace.layers.length} layers`} size={16} color={theme.textDim} />
      <Tex className="s6-end" x={S6.clsCx} y={S6.top - 28} size={20} color={role.base} tex={`x = h^{(${trace.layers.length})}_{\\langle s \\rangle}`} />
      <Label className="s6-end" x={S6.clsCx + 6} y={m.s6NormY} text="‖x‖ =" anchor="end" size={18} mono color={theme.textDim} />
      <DecimalNumber className="s6-end" x={S6.clsCx + 14} y={m.s6NormY} value={m.cls.norm} digits={2} size={18} anchor="start" color={role.base} />
      <Label className="s6-mean-label" x={S6.meanCx} y={S6.top - 58} text="mean of input rows" size={16} color={theme.textDim} />
      <Tex className="s6-mean-label" x={S6.meanCx} y={S6.top - 28} size={20} color={role.follow} tex={"\\bar e"} />
      <Label className="s6-mean-label" x={S6.meanCx + 6} y={m.s6NormY} text="‖ē‖ =" anchor="end" size={18} mono color={theme.textDim} />
      <DecimalNumber className="s6-mean-label" x={S6.meanCx + 14} y={m.s6NormY} value={m.mean.norm} digits={2} size={18} anchor="start" color={role.follow} />

      {/* ------------------------------------------------ left: the fan at true angles */}
      <text className="plane-title" x={PLANE_BOX.x} y={L.formulaY} textAnchor="start" dominantBaseline="central" fontFamily={UI} fontSize={18} fill={theme.textDim}>
        {m.planeNote}{" "}
        <tspan fontFamily={MATH_FONT} fontStyle="italic" fontSize={21} fill={role.follow}>a</tspan>
      </text>
      {m.fanNote && <Label className="fan-note" x={PLANE_BOX.x} y={L.formulaY + 26} text={m.fanNote} anchor="start" size={NOTE_SIZE} color={theme.textDim} />}
      <NumberPlane {...plane} step={m.tick} tickSize={TICK_SIZE} gridColor={theme.grid} />
      {m.drawOrder.map((r) => {
        const isBest = best && r.id === best.id;
        const labelled = m.topIds.has(r.id);
        return (
          <VectorArrow
            key={r.id}
            className={isBest ? "ref-vec best-vec" : "ref-vec"}
            data-id={r.id}
            plane={plane}
            v={m.tipById.get(r.id)!}
            color={labelled ? role.base : theme.blueDim}
            width={labelled ? 2 : 1.25}
          />
        );
      })}
      {bxy && <VectorArrow className="best-over" plane={plane} v={bxy} color={role.best} width={4.5} />}
      <g className="s7-fold" transform={m.fold.from}>
        <g transform={`translate(${-m.bigMean.w / 2} ${-m.bigMean.h})`}>
          <VectorColumn x={0} y={0} values={m.mean.first} cellH={S6.cell} size={S6.size} digits={S6.digits} ellipsis color={role.follow} footnote={`${hidden} × 1`} />
        </g>
      </g>
      <VectorArrow className="query-vec" plane={plane} v={m.qxy} color={role.follow} width={3} />
      {bxy && arc && !arc.tiny && (
        <AngleArc plane={plane} a={m.qxy} b={bxy} radius={arc.radius} color={theme.text} labelTex="\theta" labelSize={THETA_SIZE} />
      )}
      {m.thetaNote && (
        <Tex className="theta-note" x={labelById.get("theta-note")?.x ?? origin[0]} y={labelById.get("theta-note")?.y ?? origin[1]} anchor={labelById.get("theta-note")?.anchor} tex={m.thetaNote ?? ""} size={18} color={theme.text} />
      )}
      {labels.map((l) =>
        l.leader && l.key !== "theta-note" ? (
          <line key={`ld-${l.key}`} className={l.key === "query" ? "pl-query" : "pl-leader"} x1={l.leader[0][0]} y1={l.leader[0][1]} x2={l.leader[1][0]} y2={l.leader[1][1]} stroke={theme.textDim} strokeWidth={1} />
        ) : null,
      )}
      {labels.filter((l) => l.key !== "theta-note" && l.key !== "query").map((l) => (
        <text key={`lb-${l.key}`} className="pl-ref" data-id={l.key} x={l.x} y={l.y} textAnchor={l.anchor} dominantBaseline="central" fontFamily={UI} fontSize={l.size} fill={role.base} style={KNOCKOUT}>
          {l.text}
        </text>
      ))}
      {qLabel && (
        <>
          <text className="pl-query pl-query-main" x={qLabel.x} y={qLabel.box.y0 + (A_LABEL_SIZE * 1.15) / 2} textAnchor={qLabel.anchor} dominantBaseline="central" fontFamily={MATH_FONT} fontStyle="italic" fontSize={A_LABEL_SIZE} fill={role.follow} style={KNOCKOUT}>
            a = ē
          </text>
          <text className="pl-query" x={qLabel.x} y={qLabel.box.y1 - (A_SUB_SIZE * 1.3) / 2} textAnchor={qLabel.anchor} dominantBaseline="central" fontFamily={UI} fontSize={A_SUB_SIZE} fill={role.follow} style={KNOCKOUT}>
            mean of input rows, stage 3
          </text>
        </>
      )}

      {/* ------------------------------------------------ right: cos θ computed */}
      <Tex className="formula" x={RCX} y={L.formulaY} tex={formulaTex} size={24} display />
      {best && nd > 0 && (
        <>
          <g className="worksheet">
            <text className="row-a-label" x={rowX - 20} y={ROW_A_Y + ROW_H / 2} textAnchor="middle" dominantBaseline="central" fontFamily={MATH_FONT} fontStyle="italic" fontSize={ROW_LABEL_SIZE} fill={role.follow}>a</text>
            <text className="row-b-label" x={rowX - 20} y={ROW_B_Y + ROW_H / 2} textAnchor="middle" dominantBaseline="central" fontFamily={MATH_FONT} fontStyle="italic" fontSize={ROW_LABEL_SIZE} fill={role.best}>b</text>
            <Highlight className="col-hl" x={rowX + rv.cellX(0) - rv.cellW / 2 + 3} y={HL_Y} w={rv.cellW - 6} h={HL_H} color={role.base} opacity={0.1} />
            <RowVector className="row-a" x={rowX} y={ROW_A_Y} values={m.aVals} cellW={ROW_CELL_W} cellH={ROW_H} digits={COMP_DIGITS} ellipsis size={ROW_SIZE} color={role.follow} />
            <RowVector className="row-b" x={rowX} y={ROW_B_Y} values={m.bVals} cellW={ROW_CELL_W} cellH={ROW_H} digits={COMP_DIGITS} ellipsis size={ROW_SIZE} color={role.best} />
            <Tex className="prod-label" x={rowX - 8} y={PROD_Y} tex="a_i\, b_i" anchor="end" size={18} color={theme.textDim} />
            {m.terms.map((v, i) => (
              <DecimalNumber key={i} className="prod" x={rowX + rv.cellX(i)} y={PROD_Y} value={v} digits={PROD_DIGITS} size={16} color={theme.text} />
            ))}
            <g className="sum-line">
              <Label className="sum-run" x={rowX + 92} y={SUM_Y} text="running sum =" anchor="end" size={18} color={theme.text} />
              <Tex className="sum-full" x={rowX + 92} y={SUM_Y} tex="a \cdot b =" anchor="end" size={22} />
              <DecimalNumber className="sum-num" x={rowX + 104} y={SUM_Y} value={0} digits={SUM_DIGITS} size={22} anchor="start" />
            </g>
            <Label className="more-terms" x={rowX + 204} y={SUM_Y} text={`+ … ${hidden - nd} more terms`} anchor="start" size={17} color={theme.textDim} />
            <Label className="all-terms" x={rowX + 204} y={SUM_Y} text={`all ${hidden} products added`} anchor="start" size={17} color={theme.textDim} />
            <g className="norms">
              <Tex x={NA_LBL_X} y={NORM_Y} tex="\lVert a \rVert =" anchor="end" size={22} />
              <DecimalNumber className="norm-a" x={NA_VAL_X} y={NORM_Y} value={sim.query.norm} digits={NORM_DIGITS} size={22} anchor="start" color={role.follow} />
              <Tex x={NB_LBL_X} y={NORM_Y} tex="\lVert b \rVert =" anchor="end" size={22} />
              <DecimalNumber className="norm-b" x={NB_VAL_X} y={NORM_Y} value={best.norm} digits={NORM_DIGITS} size={22} anchor="start" color={role.best} />
            </g>
            <Tex className="frac-skel" x={FRAC_X} y={FRAC_Y} tex={fracSkel} anchor="end" size={24} display />
            <Tex className="frac-num" x={FRAC_X} y={FRAC_Y} tex={fracNum} anchor="end" size={24} display />
          </g>
          <Tex className="frac-full" x={FRAC_X} y={FRAC_Y} tex={fracFull} anchor="end" size={24} display />
          <g className="res-move">
            <DecimalNumber className="cos-result" x={FRAC_X + 12} y={FRAC_Y} value={best.cos} digits={COS_DIGITS} size={28} anchor="start" color={role.best} />
          </g>
          <Tex className="theta-deg" x={THETA_X} y={FRAC_Y} tex={thetaTex} anchor="start" size={20} color={theme.text} />
          {[0, 1, 2].map((k) => (
            <circle key={k} className="frac-slot" cx={FRAC_X - 100} cy={FRAC_Y} r={0} fill="none" />
          ))}

          {/* ranked list */}
          {/* ranked list: the table style of stages 10 and 11 */}
          <Label className="list-head" x={RX0 + 12} y={LIST_HEAD_Y} text={fill(CAP.listHead, { k: String(m.top.length), n: m.nTxt })} anchor="start" size={NOTE_SIZE} color={theme.textDim} />
          <Label className="list-head" x={VALUE_X} y={LIST_HEAD_Y} text="cos" anchor="end" size={NOTE_SIZE} color={theme.textDim} />
          {m.rows.map(({ r, text, note, cy, noteY }) => {
            const first = m.rank(r.cos) === 1;
            const color = first ? role.best : theme.text;
            // bars under the match line are dim; teal only for the closest when it clears the line
            const barColor = r.cos < sim.threshold ? theme.blueDim : first && sim.matched ? role.best : role.base;
            return (
              <g key={r.id} className="list-row" data-id={r.id}>
                <Label className={first ? "list-text list-first" : "list-text"} x={RX0 + 12} y={cy} text={String(m.rank(r.cos))} anchor="start" mono size={NOTE_SIZE} color={first ? role.best : theme.textDim} />
                <Label className={first ? "list-text list-first" : "list-text"} x={TEXT_X} y={cy} text={text} anchor="start" size={LIST_SIZE} color={color} />
                {note && <Label className="list-text" x={TEXT_X} y={noteY} text={note} anchor="start" size={NOTE_SIZE} color={theme.textDim} />}
                <rect className="list-bar" x={r.cos >= 0 ? m.zeroX : m.zeroX - Math.abs(r.cos) * m.sx} y={cy - 3} width={Math.abs(r.cos) * m.sx} height={6} fill={barColor} />
                <DecimalNumber className={first ? "list-value list-first" : "list-value"} x={VALUE_X} y={cy} value={r.cos} digits={COS_DIGITS} size={LIST_SIZE} anchor="end" color={color} />
              </g>
            );
          })}
          <line className="list-scale match-line" x1={m.matchLine.x} y1={m.matchLine.y0} x2={m.matchLine.x} y2={m.matchLine.y1} stroke={theme.textDim} strokeWidth={1} strokeDasharray="4 4" />
          <Label className="list-scale match-label" x={m.matchLine.labelX} y={LIST_HEAD_Y} text={m.matchLine.text} size={NOTE_SIZE} color={theme.textDim} />
          <Label className="list-scale" x={m.zeroX} y={m.scaleY} text="0" mono size={15} color={theme.textDim} />
          <Label className="list-scale" x={m.zeroX + m.sx} y={m.scaleY} text="1" mono size={15} color={theme.textDim} />
        </>
      )}

      {m.captions.map((lines, i) => {
        const y0 = L.captionY - ((lines.length - 1) * CAP_LINE) / 2;
        return (
          <g key={i} className="cap">
            {lines.map((s, k) => (
              <Caption key={k} text={s} y={y0 + k * CAP_LINE} />
            ))}
          </g>
        );
      })}
    </Scene>
  );
}

function arcPath(root: ParentNode): SVGGraphicsElement | null {
  return root.querySelector(".angle") as SVGGraphicsElement | null;
}
