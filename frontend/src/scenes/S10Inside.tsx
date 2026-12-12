// Scene 10: inside the reply model. The whole calculation behind the first reply token of the local
// model, from the generation's `step_trace` event: its own tokens and their rows of its own table E′,
// 24 layers seen from the last position (one head's attention row, the vector after each layer), the
// final RMSNorm giving h, the output rows (the same rows of E′: tied weights) times h giving the
// logits, softmax with temperature, the top-p cut and the draw. Choreography: docs/SCENES.md, section 10.
// It starts on scene 9's last frame (the chat template and its chip row) and ends on scene 11's first
// (the "<|im_start|>assistant" header at HEAD and the drawn token in the reply box, nothing else).
//
// Helpers copied from other scenes (not exported there): the chip-row geometry of S09Prompt
// (chipText / chipRow), S05Attention's arc width / opacity rule and its folded "…" slot, S08Emotion's
// mergeInto and its column-to-row transpose, S10Decode's tokenLabel, swap and htmlCentre.
import gsap from "gsap";
import { useMemo } from "react";
import type { GenArch, GenDoneData, GenPromptData, GenStepTraceData, Trace } from "../types/trace";
import { scaledScoreText } from "./numberFormat";
import { drawPath, fadeIn, fadeOut, flyClone, holdBeat, recolor, setNumber, tweenValue } from "../viz/anim";
import {
  arrowMarkerId, attentionArcPath, Bracket, Caption, DecimalNumber, Distribution, distributionLayout, Highlight, Label, Matrix, matrixLayout, MONO, MONO_EM,
  monoWidth, NUM_STYLE, numberChars, Scene, Tex, TokenChip, tokenChipLayout, UI,
} from "../viz/primitives";
import { Dots } from "../viz/primitives/Dots";
import { fmt, role, SPACE_MARK, theme, tokenColor } from "../viz/theme";
import { useSceneTimeline } from "../viz/timeline";
import { L, visibleTokenIndices } from "./layout";
import { genTokenText } from "./pieces";
import { CHIP as CHIP9, promptChipRow, promptChipText as chipText } from "./S09Prompt";
import {
  AssistantHeader, Captions, COL as TCOL, D, HEAD, htmlCentre, isStopToken, pieceText, piecesFromSteps, R as R11, ReplyBlock, replyTier, templateBlock,
  TemplateLines, noteLines, type ReplyPiece,
} from "./S10Decode";
import type { LegacyGenState as GenState, LegacySceneProps as SceneProps } from "./types";

type Timeline = gsap.core.Timeline;

// ------------------------------------------------------------------ geometry (viewBox units)

/** chip size from beat 1 on, and the id size under it */
const CS = 16;
const K9 = CS / CHIP9.size;
const ID_SIZE = 15;
const NS = 15; // every number in the columns, the matrix and the worked row
const CELL = 28; // row height of the columns
const DIMS_ROWS = 9; // 8 numbers + the ⋮ row
const COL_PAD = 7; // bracket to number

/** beat 1: the table E′ as a tall strip at the left, the chips and their columns to its right */
const STRIP = { x: 64, w: 48, top: L.columnTopY, h: DIMS_ROWS * CELL } as const;
const ROW = { x0: 140, x1: L.W - L.marginX, y: L.chipRowY, colTop: L.columnTopY, gap: 10 } as const;
const NOTE1_Y = ROW.colTop + DIMS_ROWS * CELL + 26;

/** beat 3: the line of tokens with the last position's arcs, and its vector at the right */
const LINE = { x0: 64, x1: 1044, y: 420, arcH: 220 } as const;
const W_Y = LINE.y + 36; // weights under the labels
const GAPNOTE_Y = LINE.y + 62;
const SUMNOTE_Y = LINE.y + 96;
const NUM_W = monoWidth("0.000", NS);
const ARC_PX = 14; // stroke width of a weight-1 arc
const MIN_ARC_OP = 0.08;
const GAP_ARC = { width: 1.5, opacity: 0.55, dash: "5 5" } as const; // the folded slot's arc: thin, dashed, fixed
const HEADLABEL = { x: 64, y: 222 } as const; // the head shown, next to the arcs (top-left of the arc field)
const PANEL = { cx: 1152, top: 250 } as const;

/** beat 4: x (left) → ÷ rms(x) → γ (middle) → h (right) */
const X4 = 330;
const H_CX = 960;
const GX = (X4 + H_CX) / 2;
const ARROW_Y = PANEL.top + 4 * CELL;

/** beat 5: the top-5 rows of E′ × h = z, accumulated for the top row */
const Y5 = PANEL.top;
const W4 = 4; // decimals of the worked row (it adds up digit by digit)

/** beats 6-7: the decode scene's layout (S10Decode D, R and its table columns), so scene 11 continues in the same places;
 * log Σ e^(z/T) sits where scene 11 writes its note on the pick, and the note on this pick replaces it there */
const BASE = D.y + D.h;
const R = R11;

const HIDDEN = { opacity: 0 } as const;

// ------------------------------------------------------------------ small helpers

function q<T extends Element = SVGGraphicsElement>(root: ParentNode, sel: string): T | null {
  return root.querySelector(sel) as T | null;
}
function qa<T extends Element = SVGGraphicsElement>(root: ParentNode, sel: string): T[] {
  return Array.from(root.querySelectorAll(sel)) as T[];
}
const all = (...xs: (Element | null | undefined)[]) => xs.filter((x): x is Element => !!x);
const r2 = (v: number) => Math.round(v * 100) / 100;
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const round4 = (v: number) => Math.round(v * 1e4) / 1e4;

/** A step on the timeline: `fn(true)` once the playhead is past `pos`, `fn(false)` before it (scrub-safe). (S10Decode) */
function swap(tl: Timeline, pos: number, fn: (on: boolean) => void) {
  tweenValue(tl, 0, 1, (v) => fn(v > 0), { dur: 0.001, pos, ease: "none" });
}
/** Instant show / hide (scrub-safe). */
const showAt = (tl: Timeline, els: Element | Element[] | null, pos: number) => fadeIn(tl, els, 0.01, pos);
const hideAt = (tl: Timeline, els: Element | Element[] | null, pos: number) => fadeOut(tl, els, 0.01, pos);

/** Crossfade from one caption to the next. */
function nextCaption(tl: Timeline, root: SVGSVGElement, prev: string | null, next: string, pos: number) {
  if (prev) fadeOut(tl, q(root, prev), 0.3, pos);
  fadeIn(tl, q(root, next), 0.45, pos + (prev ? 0.25 : 0));
}

interface Pose { x: number; y: number; k?: number; rot?: number; ox?: number; oy?: number }
/** translate(x y) rotate(rot) scale(k) translate(−ox −oy): (ox, oy) is the local point that lands on (x, y). */
function poseStr(p: Pose): string {
  const k = p.k ?? 1;
  const rot = p.rot ?? 0;
  const ox = p.ox ?? 0;
  const oy = p.oy ?? 0;
  let s = `translate(${r2(p.x)} ${r2(p.y)})`;
  if (rot) s += ` rotate(${r2(rot)})`;
  if (k !== 1) s += ` scale(${Math.round(k * 1000) / 1000})`;
  if (ox || oy) s += ` translate(${r2(-ox)} ${r2(-oy)})`;
  return s;
}
const lerpPose = (a: Pose, b: Pose, t: number): Pose => ({
  x: lerp(a.x, b.x, t), y: lerp(a.y, b.y, t), k: lerp(a.k ?? 1, b.k ?? 1, t), rot: lerp(a.rot ?? 0, b.rot ?? 0, t),
  ox: lerp(a.ox ?? 0, b.ox ?? 0, t), oy: lerp(a.oy ?? 0, b.oy ?? 0, t),
});
/** Move an element by rewriting its transform attribute (scrub-safe; the start pose is written by the caller at build). */
function move(tl: Timeline, el: Element | null, from: Pose, to: Pose, dur: number, pos: number, ease: string = theme.ease.inOut) {
  if (!el) return;
  tweenValue(tl, 0, 1, (t) => el.setAttribute("transform", poseStr(lerpPose(from, to, t))), { dur, pos, ease });
}

/** Token text as a label: visible space marker, ↵ for newlines, at most 12 characters. (S10Decode tokenLabel) */
function tokenLabel(t: string): string {
  let s = t.replace(/\r?\n/g, "↵").replace(/^ /, SPACE_MARK);
  if (Array.from(s).length > 12) s = Array.from(s).slice(0, 11).join("") + "…";
  return s;
}

const isSpecialTok = (tok: string) => /^<\|.*\|>$/.test(tok);



const colWidth = (values: readonly number[], digits = 3) => Math.ceil(numberChars(values, digits) * MONO_EM * NS + 2 * COL_PAD);

// ------------------------------------------------------------------ data + layout (every number from gen.trace / gen.prompt)


type Slot = { kind: "tok"; ti: number } | { kind: "gap"; from: number; to: number };

function insideModel(trace: Trace, p: GenPromptData, st: GenStepTraceData) {
  const toks = p.prompt_tokens ?? [];
  const T = toks.length;
  const last = T - 1;
  const nL = st.layers.length;
  const hidden = st.arch.hidden;
  const dims = st.dims_shown;
  const vocab = st.output.vocab;
  const vocabStr = vocab.toLocaleString("en-US");
  const E = st.embedding.E_shape;
  const out = st.output;
  const temp = out.temperature;
  const topP = out.top_p;
  const hasTopP = topP < 1;

  // ---- scene 9's last frame
  const block = templateBlock(trace, p);
  const s9r = promptChipRow(trace, p);
  const s9 = { ell: s9r.ell, chipRowY: s9r.chipRowY, chips: s9r.chips.map((c) => ({ ti: c.key, x: c.x, w: c.w, idY: c.idY })) };
  const headFrom = block.endsAtAssistant ? block.y(block.lines.length - 1) : null;

  // ---- the vector of the last position at every stage: its E′ row, then after each layer
  const lastVals: number[][] = [st.embedding.rows[last].first, ...st.layers.map((l) => l.last.first)];
  const lastNorms: number[] = [st.embedding.rows[last].norm, ...st.layers.map((l) => l.last.norm)];
  // 3 decimals through the layers; 4 in beat 4, where its numbers enter the worked RMSNorm component
  const lastColW = Math.max(colWidth(lastVals.flat()), colWidth(st.final_norm.pre.first, 4));

  // ---- beat 1: the row of chips with a short column under each (the most tokens that fit; the last always kept)
  const chipW = (ti: number) => {
    const { text, leadingSpace } = chipText(genTokenText(toks[ti]));
    return tokenChipLayout({ text, leadingSpace, size: CS }).w;
  };
  const idW = (ti: number) => String(toks[ti].id).length * MONO_EM * ID_SIZE;
  const rowFor = (max: number) => {
    const vis = visibleTokenIndices(T, max);
    const slots: Slot[] = [];
    vis.shown.forEach((ti, j) => {
      slots.push({ kind: "tok", ti });
      if (vis.gapAfter !== null && j === vis.gapAfter) slots.push({ kind: "gap", from: ti + 1, to: vis.shown[j + 1] - 1 });
    });
    const embW = colWidth(vis.shown.filter((ti) => ti !== last).flatMap((ti) => st.embedding.rows[ti].first));
    const widths = slots.map((s) => (s.kind === "gap" ? 40 : Math.max(chipW(s.ti), idW(s.ti), s.ti === last ? lastColW : embW)));
    const total = widths.reduce((a, b) => a + b, 0) + ROW.gap * (slots.length - 1);
    return { vis, slots, widths, total, embW };
  };
  let row1 = rowFor(L.maxDetailTokens);
  for (let max = L.maxDetailTokens - 2; row1.total > ROW.x1 - ROW.x0 && max >= 4; max -= 2) row1 = rowFor(max);
  const { slots, widths } = row1;
  const nS = slots.length;
  const extra = Math.max(0, ROW.x1 - ROW.x0 - row1.total);
  const gap1 = nS > 1 ? Math.min(36, ROW.gap + extra / (nS - 1)) : 0;
  const used = widths.reduce((a, b) => a + b, 0) + gap1 * (nS - 1);
  let acc = ROW.x0 + (ROW.x1 - ROW.x0 - used) / 2;
  const rowCx = widths.map((w) => {
    const c = acc + w / 2;
    acc += w + gap1;
    return c;
  });
  const lastSlot = slots.findIndex((s) => s.kind === "tok" && s.ti === last);
  const gapSlot = slots.findIndex((s) => s.kind === "gap");
  const hiddenCount = row1.vis.hiddenCount;

  // ---- beat 3: the same slots on one line (S05Attention place(): labels 12 apart, weights never touching)
  const lineW = slots.map((s) => (s.kind === "gap" ? MONO_EM * CS : chipW(s.ti)));
  const c = [0];
  for (let s = 1; s < nS; s++) c[s] = c[s - 1] + Math.max((lineW[s - 1] + lineW[s]) / 2 + 12, NUM_W + 12);
  const ext0 = Math.max(lineW[0] / 2, NUM_W / 2);
  const extN = Math.max(lineW[nS - 1] / 2, NUM_W / 2);
  const span = ext0 + c[nS - 1] + extN;
  const lineScale = span > LINE.x1 - LINE.x0 ? (LINE.x1 - LINE.x0 - ext0 - extN) / Math.max(1, c[nS - 1]) : 1;
  const lineExtra = Math.max(0, LINE.x1 - LINE.x0 - (ext0 + c[nS - 1] * lineScale + extN));
  const lineX = c.map((v, s) => LINE.x0 + ext0 + v * lineScale + (nS > 1 ? (lineExtra * s) / (nS - 1) : lineExtra / 2));
  const anchorY = LINE.y - CS * 0.85;

  // attention of the last position, folded onto the slots: a token slot carries its own weight, the "…" slot
  // what the row gives the hidden tokens (1 minus the shown weights, as printed, so the printed row adds to 1)
  const weightsOf = (l: number): number[] => {
    const layer = st.layers[l];
    const row = layer.attention_last[layer.spread_head];
    const shown = slots.map((s) => (s.kind === "tok" ? Number(fmt(row[s.ti] ?? 0, 3)) : 0));
    const rest = Math.max(0, 1 - shown.reduce((a, b) => a + b, 0));
    return slots.map((s, i) => (s.kind === "gap" ? Math.round(rest * 1000) / 1000 : shown[i]));
  };
  const W = st.layers.map((_, l) => weightsOf(l));
  const arcWidth = (w: number) => r2(Math.max(0.75, w * ARC_PX));
  const arcOpacity = (w: number, rowMax: number) => r2(MIN_ARC_OP + (1 - MIN_ARC_OP) * Math.min(1, w / Math.max(1e-9, rowMax)));
  /** the largest weight of a row among the token slots (the folded slot never sets the opacity scale) */
  const rowMaxOf = (ws: number[]) => Math.max(1e-9, ...ws.filter((_, k) => slots[k].kind === "tok"));
  const arcPaths = slots.map((_, s) => attentionArcPath(lineX[lastSlot], lineX[s], anchorY, LINE.arcH));
  // the folded slot's three heaviest keys at layer l (printed under it, so the reader sees what it hides)
  const gapS = slots.find((s) => s.kind === "gap");
  const gapNoteOf = (l: number): string => {
    if (!gapS || gapS.kind !== "gap") return "";
    const layer = st.layers[l];
    const row = layer.attention_last[layer.spread_head];
    const keys: { ti: number; w: number }[] = [];
    for (let ti = gapS.from; ti <= gapS.to; ti++) keys.push({ ti, w: row[ti] ?? 0 });
    keys.sort((a, b) => b.w - a.w);
    const top3 = keys.slice(0, 3).map((k) => `“${tokenLabel(genTokenText(toks[k.ti]))}” ${fmt(k.w, 3)}`);
    return `${gapS.to - gapS.from + 1} more: ${top3.join(" · ")}`;
  };
  const gapNotes = st.layers.map((_, l) => gapNoteOf(l));

  // ---- beat 4: final RMSNorm, h_j = γ_j x_j / rms(x); every number at 4 decimals (one component is worked)
  const h = st.final_norm.h;
  const hColW = colWidth(h.first, 4);
  const pre = st.final_norm.pre.first;
  const gamma = st.final_norm.gamma_first;
  const rms = st.final_norm.rms;
  const gColW = colWidth(gamma, 4);
  // the worked component: the first one whose printed 4-decimal factors (and the printed rms) give its printed h exactly; else component 0, with ≈
  const shown = (v: number) => Number(fmt(v, 4).replace("−", "-"));
  const workedOf = () => {
    for (let j = 0; j < Math.min(gamma.length, pre.length, h.first.length); j++) {
      if (fmt((shown(gamma[j]) * shown(pre[j])) / shown(rms), 4) === fmt(h.first[j], 4)) return { j, exact: true };
    }
    return { j: 0, exact: false };
  };
  const worked = workedOf();
  const sqrtHidden = Math.sqrt(hidden);

  // ---- beat 5: the top-5 rows of E′ (tied: the output rows are the embedding rows) times h, at 4 decimals
  const cands = out.candidates;
  const top5 = cands.slice(0, 5);
  const mRows = top5.map((cd) => cd.row_first);
  const MX = matrixLayout({ rows: mRows, cellW: 60, cellH: CELL, digits: W4, ellipsisCols: true, size: NS });
  const mX = H_CX - hColW / 2 - 44 - MX.w;
  const colX = (j: number) => mX + MX.cellX(j);
  const zRows = top5.map((cd) => [cd.logit]);
  const MZ = matrixLayout({ rows: zRows, cellW: 60, cellH: CELL, digits: W4, size: NS });
  const zX = H_CX + hColW / 2 + 44;
  const zCx = zX + MZ.w / 2;
  const HY = Y5 + MX.h + 46;
  const PY = HY + 40;
  const restX = colX(dims) + 24; // the rest (a wider number) clear of the last product
  const hTextW = numberChars(h.first, W4) * MONO_EM * NS;
  const hRight = (j: number) => colX(j) + hTextW / 2;
  const pitch = MX.cellX(1) - MX.cellX(0);
  const top = top5[0];
  const terms = top.terms.map((t) => round4(t[2]));
  const cum: number[] = [];
  let sAcc = 0;
  for (const t of terms) cum.push((sAcc = round4(sAcc + t)));
  const rest = round4(top.logit - sAcc);

  // ---- beats 6-7: the top-k as bars (plus the rest of the vocabulary), the decode scene's look
  const K = cands.length;
  const nBars = K + 1;
  const restP = Math.max(0, 1 - cands.reduce((a, cd) => a + cd.prob, 0));
  const barVals = [...cands.map((cd) => cd.prob), restP];
  const dl = distributionLayout(D.w, D.h, nBars);
  const vSize = Math.min(theme.size.small, (dl.slot * 0.94) / (MONO_EM * 5));
  const valueY = (v: number) => D.h - dl.barH(v) - 6 - vSize * 0.6;
  // the top-p cut: after the nucleus' last bar; when the nucleus reaches past the top K (its exact mass is
  // then not on screen) the line stands past every bar, nothing is dimmed, and the label says so (as scene 11)
  const pastTopK = hasTopP && out.nucleus.size > K;
  const cut = !hasTopP ? K : pastTopK ? nBars : out.nucleus.size; // bars kept (index of the first dimmed one)
  const cutX = pastTopK ? D.x + D.w : D.x + cut * dl.slot;
  const shownMass = 1 - restP;
  const cutLabel = pastTopK ? `top ${K}: Σ p = ${fmt(shownMass, 3)} < ${topP}` : `Σ p = ${fmt(out.nucleus.mass, 3)} ≥ ${topP}`;
  const cutNote = pastTopK ? `the ${topP} cutoff reaches past the top ${K}` : "";
  const chosenSlot = (() => {
    const j = cands.findIndex((cd) => cd.id === out.chosen.id);
    return j >= 0 ? j : K;
  })();
  // the draw, with the pick's p rescaled over the kept set, from the rounded values on screen (scene 11's rescaledOf)
  const pShown = fmt(out.chosen.prob, 3);
  const massShown = fmt(out.nucleus.mass, 3);
  const rescaled = hasTopP && !pastTopK && chosenSlot < cut && Number(massShown) > 0 ? Number(pShown) / Number(massShown) : null;
  const drewText = `draws “${pieceText(genTokenText(out.chosen))}” (rank ${out.chosen.rank}, p = ${pShown}${
    rescaled === null ? "" : `; ${pShown} / ${massShown} = ${fmt(rescaled, 3)} after rescaling`
  })`;
  const piece: ReplyPiece = isStopToken(out.chosen.token)
    ? { text: out.chosen.token, eos: true }
    : { text: out.chosen.token.replace(/\r?\n(\s*\n)+/g, "\n").replace(/^\s+/, ""), eos: false };

  const tClause = temp < 1 ? `; temperature T = ${temp} sharpens them` : temp > 1 ? `; temperature T = ${temp} flattens them` : "";
  const caps = {
    c1: `The reply model looks up its ${T} tokens in its own table (E′) of ${E[0].toLocaleString("en-US")} rows. Follow the last token.`,
    c2: "This model has no position table: attention rotates the query and key vectors by position (RoPE).",
    c3: `Each of the ${nL} layers repeats the same steps: normalize, attend, add; normalize, small network, add.`,
    c4: `One last normalization gives h: ${hidden} numbers that set the scores for the next token.`,
    c5: "The scores reuse the table E′ (tied weights): each row times h is that token's score (a logit).",
    c6: `Softmax turns all ${vocabStr} scores into probabilities${tClause}.${hasTopP ? ` Keep the most likely tokens up to a total of ${topP}, rescale, and draw one.` : " Then one token is drawn at random, in proportion to its probability."}`,
    c7: "That is one token. Everything runs again for the next one.",
  };

  return {
    embRows: st.embedding.rows.map((r) => r.first), spreadHeads: st.layers.map((l) => l.spread_head),
    toks, T, last, nL, hidden, dims, vocab, vocabStr, E, out, temp, topP, hasTopP, block, s9, headFrom,
    lastVals, lastNorms, lastColW, slots, nS, rowCx, lastSlot, gapSlot, hiddenCount, embW: row1.embW, lineX, anchorY, W, arcWidth, arcOpacity, rowMaxOf,
    arcPaths, gapNotes, h, hColW, pre, gamma, rms, gColW, worked, sqrtHidden, top5, mRows, MX, mX, colX, zRows, MZ, zX, zCx, HY, PY, restX, hRight, pitch, top, terms, cum, rest,
    K, nBars, barVals, dl, vSize, valueY, cut, cutX, pastTopK, cutLabel, cutNote, chosenSlot, drewText, piece, caps, heads: st.arch.heads, kvHeads: st.arch.kv_heads,
  };
}
type Model = ReturnType<typeof insideModel>;

/**
 * The stage's question answered: multiply-adds for one token. Per layer: the q and o projections
 * (hidden² each), k and v (hidden × kv_heads·head_dim each), the SwiGLU MLP (3 × hidden × intermediate);
 * then the output rows (vocab × hidden). The time is the run's own average (only once the run is done).
 * Kept out of the timeline's memo: `done` may arrive mid-scene, and only this text changes then.
 */
function costCaption(arch: GenArch, done: GenDoneData | undefined): string {
  const d = arch.hidden;
  const perLayer = 2 * d * d + 2 * d * arch.kv_heads * arch.head_dim + 3 * d * arch.intermediate;
  const outRows = arch.vocab * d;
  const M = (v: number) => (v / 1e6).toFixed(1);
  // the total re-adds the parts at 0.1 M: layers × perLayer + outRows (e.g. 24 × 14.9 M + 136.1 M for
  // 151,936 output rows ≈ 494 M); the caption prints only the total (the breakdown stays here)
  const total = Math.round(arch.layers * Number(M(perLayer)) + Number(M(outRows)));
  const ms = done && done.steps ? `, ${Math.round(done.elapsed_ms / done.steps)}\u00a0ms on this CPU` : "";
  return `One token costs about ${total}\u00a0million multiply-adds across the ${arch.layers}\u00a0layers and the output table${ms}.`;
}

// ------------------------------------------------------------------ entry

export default function S10Inside({ trace, gen, controls }: SceneProps) {
  if (!gen.trace || !gen.prompt?.prompt_tokens?.length) return <InsideWaiting gen={gen} />;
  return <InsideLocal trace={trace} gen={gen} controls={controls} />;
}

/** Before the reply model's step trace exists: a static frame, no timeline, never completes. */
function InsideWaiting({ gen }: { gen: GenState }) {
  const err = gen.status === "error";
  const msg = err ? `the reply model failed: ${gen.error ?? "unknown error"}` : gen.status === "idle" ? "the reply model has not started" : "waiting for the reply model…";
  return (
    <Scene aria-label="Inside the reply model">
      <Label x={L.W / 2} y={330} text={msg} color={err ? theme.red : theme.textDim} />
    </Scene>
  );
}


function InsideLocal({ trace, gen, controls }: SceneProps) {
  const p = gen.prompt!;
  const st = gen.trace!;
  const m = useMemo(() => insideModel(trace, p, st), [trace, p, st]);
  // the reply box uses the decode scene's type size for the reply as known so far (it only grows smaller)
  // the reply box as scene 11 opens it: all the pieces known so far (only the first is revealed here), sized by replyTier over all of them
  const pieces = gen.steps.length ? piecesFromSteps(gen.steps) : [m.piece];
  const tier = replyTier(pieces);
  const ref = useSceneTimeline((tl, root) => build(tl, root, m), [m], controls);
  const cost = costCaption(st.arch, gen.done);
  return (
    <Scene ref={ref} aria-label="Inside the reply model">
      <InsideBody m={m} pieces={pieces} replySize={tier.size} cost={cost} />
    </Scene>
  );
}

/** One column of numbers between brackets (compact, so a row of them fits under the chips). Local (0, 0) = top-left. */
function Col({ values, w, color, cellClass, dotsClass }: { values: readonly number[]; w: number; color: string; cellClass: string; dotsClass?: string }) {
  const h = DIMS_ROWS * CELL;
  return (
    <>
      <Bracket className="col-br" x={0} y={0} h={h} side="left" color={color} tick={6} />
      <Bracket className="col-br" x={w} y={0} h={h} side="right" color={color} tick={6} />
      {values.map((v, i) => (
        <text
          key={i} className={cellClass} data-row={i} data-digits={3} x={w - COL_PAD} y={(i + 0.5) * CELL} textAnchor="end" dominantBaseline="central"
          fontFamily={MONO} fontSize={NS} fill={color} style={NUM_STYLE}
        >
          {fmt(v, 3)}
        </text>
      ))}
      <g className={dotsClass}><Dots kind="v" cx={w / 2} cy={(values.length + 0.5) * CELL} size={NS} color={color} /></g>
    </>
  );
}

function InsideBody({ m, pieces, replySize, cost }: { m: Model; pieces: ReplyPiece[]; replySize: number; cost: string }) {
  const { toks, slots, s9, block } = m;
  const vocabTex = m.vocab.toLocaleString("en-US").replace(/,/g, "{,}");
  const tokSlot = (ti: number) => slots.findIndex((s) => s.kind === "tok" && s.ti === ti);
  // chips of scene 9's row that are not in this scene's row fold into the ellipsis
  const s9Index = new Map(s9.chips.map((c, j) => [c.ti, j]));
  const allTi = Array.from(new Set([...s9.chips.map((c) => c.ti), ...slots.flatMap((s) => (s.kind === "tok" ? [s.ti] : []))]));
  const hRows = Array.from({ length: m.h.first.length }, (_, i) => i);
  const flyers = [...m.terms.map((v, j) => ({ x: m.colX(j), v })), { x: m.restX, v: m.rest }];
  const yellowTok = role.follow;

  return (
    <>
      {/* chips: no stroke scaling, so underlines keep 2 px while the chips shrink */}
      <style>{".i-chip-body .chip-underline { vector-effect: non-scaling-stroke; }"}</style>

      {/* scene 9's last frame: the template (its header line is drawn separately and travels to HEAD) */}
      <TemplateLines block={block} lineClass="i-tpl" lastClass="i-tpl-last" withoutHeader />
      <AssistantHeader className="i-head" />

      {/* beat 1: the table E′ */}
      <g className="i-strip">
        <rect x={STRIP.x} y={STRIP.top} width={STRIP.w} height={STRIP.h} fill={theme.bgPanel} />
        <Bracket className="i-strip-br" x={STRIP.x} y={STRIP.top} h={STRIP.h} side="left" color={role.base} tick={8} />
        <Bracket className="i-strip-br" x={STRIP.x + STRIP.w} y={STRIP.top} h={STRIP.h} side="right" color={role.base} tick={8} />
      </g>
      <Tex className="i-strip-label" x={STRIP.x + STRIP.w / 2} y={STRIP.top - 26} tex="E'" color={role.base} />
      <Label className="i-strip-foot" x={STRIP.x} y={NOTE1_Y} text={`${m.E[0].toLocaleString("en-US")} × ${m.E[1]}`} anchor="start" size={theme.size.small} color={theme.textDim} />
      {slots.map((s, k) => (s.kind === "tok" ? (
        <rect key={k} className="i-band" data-k={k} x={STRIP.x + 3} y={r2(STRIP.top + 3 + (toks[s.ti].id / m.vocab) * (STRIP.h - 9))} width={STRIP.w - 6} height={3} fill={role.base} />
      ) : null))}
      <Label className="i-colnote" x={ROW.x1} y={NOTE1_Y} text={`the first ${m.dims} of the ${m.hidden} numbers in each row`} anchor="end" size={theme.size.small} color={theme.textDim} />
      <Tex className="i-f1" x={640} y={L.formulaY} tex={String.raw`x_t = E'[\mathrm{id}_t]`} size={24} />

      {/* beat 1: one column per visible token (the last token's column is drawn separately: it lives on) */}
      {slots.map((s, k) => (s.kind === "tok" && s.ti !== m.last ? (
        <g key={k} className="i-col" data-k={k} style={HIDDEN}>
          <Col values={m.embRows[s.ti]} w={m.embW} color={role.base} cellClass="i-cc" />
        </g>
      ) : null))}

      {slots.map((s, k) => (s.kind === "tok" ? (
        <rect
          key={k} className="i-ghost" data-k={k} x={0} y={0} width={s.ti === m.last ? m.lastColW : m.embW} height={DIMS_ROWS * CELL}
          fill={role.base} fillOpacity={0.12} stroke={role.base} strokeWidth={1.5} vectorEffect="non-scaling-stroke"
        />
      ) : null))}

      {/* the chips: the ones in scene 9's row start where scene 9 drew them */}
      {allTi.map((ti) => {
        const t = toks[ti];
        const { text, leadingSpace } = chipText(genTokenText(t));
        const special = isSpecialTok(t.token);
        const isLast = ti === m.last;
        const lay22 = tokenChipLayout({ text, leadingSpace, size: CHIP9.size });
        return (
          <g key={ti} className="i-chip" data-ti={ti} data-s9={s9Index.has(ti) ? 1 : 0} data-slot={tokSlot(ti)}>
            <g className="i-chip-body">
              {isLast && <rect className="i-focus" x={-5} y={-CHIP9.size * 0.85} width={lay22.w + 10} height={CHIP9.size * 1.7} rx={4} fill={yellowTok} fillOpacity={0.18} />}
              <TokenChip x={0} y={0} text={text} leadingSpace={leadingSpace} color={tokenColor(ti, special)} special={special} size={CHIP9.size} />
            </g>
            <text className="i-chip-id" textAnchor="middle" dominantBaseline="central" fontFamily={MONO} fontSize={ID_SIZE} fill={theme.textDim} style={NUM_STYLE}>
              {String(t.id)}
            </text>
          </g>
        );
      })}
      <text className="i-ell" dominantBaseline="central" textAnchor="middle" fontFamily={MONO} fontSize={CHIP9.size} fill={theme.textDim}>…</text>
      {m.gapSlot >= 0 && <Label className="i-gapnote" x={m.rowCx[m.gapSlot]} y={ROW.y + 25} text={`${m.hiddenCount} more`} size={theme.size.small} color={theme.textDim} />}

      {/* beat 3: the arcs of the last position (one head), drawn from it; weights under the labels */}
      <g className="i-arcs" fill="none" stroke={role.base} strokeLinecap="round">
        {slots.map((s, k) => {
          const w = m.W[0][k];
          return s.kind === "gap" ? (
            <path key={k} className="i-arc i-arc-gap" data-k={k} d={m.arcPaths[k]} strokeWidth={GAP_ARC.width} strokeOpacity={GAP_ARC.opacity} strokeDasharray={GAP_ARC.dash} strokeLinecap="butt" />
          ) : (
            <path key={k} className="i-arc" data-k={k} d={m.arcPaths[k]} strokeWidth={m.arcWidth(w)} strokeOpacity={m.arcOpacity(w, m.rowMaxOf(m.W[0]))} />
          );
        })}
      </g>
      {slots.map((_, k) => (
        <DecimalNumber key={k} className="i-w" data-k={k} x={m.lineX[k]} y={W_Y} value={m.W[0][k]} digits={3} size={NS} color={theme.text} />
      ))}
      {m.gapSlot >= 0 && (
        <text className="i-linegap" x={m.lineX[m.gapSlot]} y={GAPNOTE_Y} textAnchor="middle" dominantBaseline="central" fontFamily={UI} fontSize={theme.size.small} fill={theme.textDim} style={{ ...NUM_STYLE, whiteSpace: "pre" }}>
          {m.gapNotes[0]}
        </text>
      )}
      <Label className="i-sumnote" x={(LINE.x0 + LINE.x1) / 2} y={SUMNOTE_Y} text="how much the last token reads from each token; the weights add up to 1" size={theme.size.small} color={theme.textDim} />
      <Tex
        className="i-f3" x={640} y={L.formulaY + 6} size={20} display
        tex={String.raw`\begin{aligned} u &= x^{(l)} + \mathrm{Attn}(\mathrm{RMSNorm}\,x^{(l)}) \\ x^{(l+1)} &= u + \mathrm{MLP}(\mathrm{RMSNorm}\,u) \end{aligned}`}
      />
      <Label
        className="i-f3note" x={640} y={L.formulaY + 62} size={theme.size.small} color={theme.textDim}
        text={`${m.heads} query heads share ${m.kvHeads} key/value heads`}
      />
      <text className="i-headlabel" x={HEADLABEL.x} y={HEADLABEL.y} textAnchor="start" dominantBaseline="central" fontFamily={UI} fontSize={theme.size.small} fill={theme.textDim} style={{ ...NUM_STYLE, opacity: 0 }}>
        {""}
      </text>

      {/* the last position's vector: under its chip in beat 1, at the right in beat 3, the input of the final norm in beat 4 */}
      <g className="i-last" style={HIDDEN}>
        <Col values={m.lastVals[0]} w={m.lastColW} color={role.base} cellClass="i-lc" />
        <text className="i-last-title" x={m.lastColW / 2} y={-46} textAnchor="middle" dominantBaseline="central" fontFamily={UI} fontSize={17} fill={theme.text} style={{ ...NUM_STYLE, opacity: 0 }}>
          input (layer 0)
        </text>
        <text className="i-last-norm" x={m.lastColW / 2} y={DIMS_ROWS * CELL + 22} textAnchor="middle" dominantBaseline="central" fontFamily={MONO} fontSize={theme.size.small} fill={theme.textDim} style={{ ...NUM_STYLE, opacity: 0 }}>
          {`‖x‖ = ${fmt(m.lastNorms[0], 2)}`}
        </text>
      </g>

      {/* beat 4: final RMSNorm, x → (÷ rms(x)) → (× γ) → h; one component worked under it */}
      <Tex className="i-rms-tex" x={640} y={L.formulaY} tex={String.raw`h_j = \gamma_j\, \frac{x_j}{\mathrm{rms}(x)}`} size={22} display />
      <g className="i-band4">
        <Highlight x={X4 - m.lastColW / 2 + 2} y={PANEL.top} w={m.lastColW - 4} h={CELL} color={role.base} opacity={0.12} />
        <Highlight x={GX - m.gColW / 2 + 2} y={PANEL.top} w={m.gColW - 4} h={CELL} color={role.base} opacity={0.12} />
        <Highlight x={H_CX - m.hColW / 2 + 2} y={PANEL.top} w={m.hColW - 4} h={CELL} color={role.base} opacity={0.12} />
      </g>
      <line className="i-arrow4" x1={X4 + m.lastColW / 2 + 22} x2={GX - m.gColW / 2 - 26} y1={ARROW_Y} y2={ARROW_Y} stroke={theme.textDim} strokeWidth={2} markerEnd={`url(#${arrowMarkerId(theme.textDim)})`} />
      <line className="i-arrow4b" x1={GX + m.gColW / 2 + 22} x2={H_CX - m.hColW / 2 - 26} y1={ARROW_Y} y2={ARROW_Y} stroke={theme.textDim} strokeWidth={2} markerEnd={`url(#${arrowMarkerId(theme.textDim)})`} />
      <Label className="i-rms-label" x={(X4 + m.lastColW / 2 + GX - m.gColW / 2) / 2} y={ARROW_Y - 22} text="÷ rms(x)" size={theme.size.label} color={theme.text} />
      <Label className="i-rms-label" x={(GX + m.gColW / 2 + H_CX - m.hColW / 2) / 2} y={ARROW_Y - 22} text="× γ" size={theme.size.label} color={theme.text} />
      <text className="i-rms-note" x={(X4 + m.lastColW / 2 + GX - m.gColW / 2) / 2} y={ARROW_Y + 26} textAnchor="middle" dominantBaseline="central" fontFamily={MONO} fontSize={theme.size.small} fill={theme.textDim} style={NUM_STYLE}>
        <tspan x={(X4 + m.lastColW / 2 + GX - m.gColW / 2) / 2} dy={0}>{`rms(x) = ‖x‖ / √${m.hidden}`}</tspan>
        <tspan x={(X4 + m.lastColW / 2 + GX - m.gColW / 2) / 2} dy={21}>{`= ${fmt(m.rms, 4)}`}</tspan>
      </text>
      <g className="i-g" transform={`translate(${GX - m.gColW / 2} ${PANEL.top})`}>
        <Bracket className="i-g-br" x={0} y={0} h={DIMS_ROWS * CELL} side="left" color={theme.text} tick={6} />
        <Bracket className="i-g-br" x={m.gColW} y={0} h={DIMS_ROWS * CELL} side="right" color={theme.text} tick={6} />
        {m.gamma.map((v, i) => (
          <text
            key={i} className="i-gc" data-row={i} x={m.gColW - COL_PAD} y={(i + 0.5) * CELL} textAnchor="end" dominantBaseline="central"
            fontFamily={MONO} fontSize={NS} fill={theme.text} style={NUM_STYLE}
          >
            {fmt(v, 4)}
          </text>
        ))}
        <g className="i-g-dots"><Dots kind="v" cx={m.gColW / 2} cy={(m.gamma.length + 0.5) * CELL} size={NS} color={theme.text} /></g>
        <Tex className="i-g-label" x={m.gColW / 2} y={-26} tex={String.raw`\gamma`} color={theme.text} />
        <text className="i-g-foot" x={m.gColW / 2} y={DIMS_ROWS * CELL + 22} textAnchor="middle" dominantBaseline="central" fontFamily={UI} fontSize={theme.size.small} fill={theme.textDim}>
          learned
        </text>
      </g>
      <text className="i-worked" x={GX} y={PANEL.top + DIMS_ROWS * CELL + 62} textAnchor="middle" dominantBaseline="central" fontFamily={MONO} fontSize={theme.size.small} fill={theme.textDim} style={NUM_STYLE}>
        {`component ${m.worked.j + 1}: ${fmt(m.gamma[m.worked.j], 4)} × ${fmt(m.pre[m.worked.j], 4)} / ${fmt(m.rms, 4)} ${m.worked.exact ? "=" : "≈"} ${fmt(m.h.first[m.worked.j], 4)}`}
      </text>
      <g className="i-h" transform={`translate(${H_CX - m.hColW / 2} ${PANEL.top})`}>
        <Bracket className="i-h-br" x={0} y={0} h={DIMS_ROWS * CELL} side="left" color={role.base} tick={6} />
        <Bracket className="i-h-br" x={m.hColW} y={0} h={DIMS_ROWS * CELL} side="right" color={role.base} tick={6} />
        {m.h.first.map((v, i) => (
          <text
            key={i} className="i-hc" data-row={i} x={m.hColW - COL_PAD} y={(i + 0.5) * CELL} textAnchor="end" dominantBaseline="central"
            fontFamily={MONO} fontSize={NS} fill={role.base} style={NUM_STYLE}
          >
            {fmt(v, W4)}
          </text>
        ))}
        <g className="i-h-dots"><Dots kind="v" cx={m.hColW / 2} cy={(hRows.length + 0.5) * CELL} size={NS} color={role.base} /></g>
        <Tex className="i-h-label" x={m.hColW / 2} y={-26} tex="h" color={role.base} />
        <text className="i-h-foot" x={m.hColW / 2} y={DIMS_ROWS * CELL + 22} textAnchor="middle" dominantBaseline="central" fontFamily={MONO} fontSize={theme.size.small} fill={theme.textDim} style={NUM_STYLE}>
          {`${m.hidden} × 1 · ‖h‖ = ${fmt(m.h.norm, 2)}`}
        </text>
      </g>

      {/* beat 5: z_v = E′[v] · h for the top 5, worked out for the top one */}
      <Tex className="i-f5" x={640} y={L.formulaY} tex={String.raw`z_v = E'[v] \cdot h`} size={24} />
      <Highlight className="i-band-row" x={m.mX + 2} y={Y5} w={m.MX.w - 4} h={CELL} color={role.base} opacity={0.14} />
      <g className="i-band-col"><Highlight x={m.colX(0) - m.pitch / 2 + 3} y={Y5} w={m.pitch - 6} h={m.PY + 15 - Y5} color={role.base} opacity={0.1} /></g>
      <Matrix
        className="i-mx" x={m.mX} y={Y5} rows={m.mRows} cellW={60} cellH={CELL} digits={W4} size={NS} ellipsisCols labelTex="E'"
        rowLabels={m.top5.map((cd) => tokenLabel(genTokenText(cd)))} footnote={`${m.E[0].toLocaleString("en-US")} × ${m.E[1]}: the same table E′, top 5 rows by score`}
      />
      <Label className="i-times" x={m.mX + m.MX.w + 22} y={Y5 + m.MX.h / 2} text="×" size={24} />
      <Label className="i-eq" x={m.zX - 22} y={Y5 + m.MX.h / 2} text="=" size={24} />
      <Matrix className="i-zcol" x={m.zX} y={Y5} rows={m.zRows} cellW={60} cellH={CELL} digits={W4} size={NS} labelTex="z" />
      <Tex className="i-acc i-hrow-label" x={m.mX - 14} y={m.HY} tex={String.raw`h^{\top}`} anchor="end" size={18} color={role.base} />
      <g className="i-acc i-hrow-dots"><Dots kind="h" cx={m.colX(m.dims)} cy={m.HY} size={NS} color={role.base} /></g>
      {m.terms.map((v, j) => (
        <DecimalNumber key={j} className="i-acc i-prod" data-j={j} x={m.colX(j)} y={m.PY} value={v} digits={W4} signed size={NS} color={theme.text} />
      ))}
      <Tex className="i-acc i-prod-label" x={m.mX - 14} y={m.PY} tex={String.raw`E'[v]_j\, h_j`} anchor="end" size={16} color={theme.textDim} />
      <DecimalNumber className="i-acc i-rest" x={m.restX} y={m.PY} value={m.rest} digits={W4} signed size={NS} />
      <Label className="i-acc i-rest-label" x={m.restX} y={m.PY + 24} text={`+ ${m.hidden - m.dims} more`} size={theme.size.small} color={theme.textDim} />
      <DecimalNumber className="i-acc i-total" x={m.zCx} y={m.PY} value={0} digits={W4} size={18} />
      <Label className="i-acc i-total-label" x={m.zCx} y={m.PY + 24} text="running sum" size={theme.size.small} color={theme.textDim} />
      {flyers.map((f, i) => (
        <g key={i} className="i-fly" style={{ visibility: "hidden" }}>
          <DecimalNumber x={f.x} y={m.PY} value={f.v} digits={W4} signed size={NS} color={theme.text} />
        </g>
      ))}

      {/* beat 6: softmax with temperature; the top-k as bars, the top-p cut */}
      <g className="i-p6">
        <Tex className="i-f6" x={(R.x0 + R.x1) / 2} y={R.texY} tex={String.raw`p_v = \dfrac{e^{z_v/T}}{\sum_{u=1}^{${vocabTex}} e^{z_u/T}}`} size={21} />
        <g className="i-thead">
          <text x={TCOL.tok} y={R.headY} fontFamily={UI} fontSize={theme.size.small} fill={theme.textDim} dominantBaseline="central">token</text>
          <text x={TCOL.z} y={R.headY} fontFamily={UI} fontSize={theme.size.small} fill={theme.textDim} dominantBaseline="central" textAnchor="end">logit z</text>
          <text x={TCOL.zt} y={R.headY} fontFamily={UI} fontSize={theme.size.small} fill={theme.textDim} dominantBaseline="central" textAnchor="end">z / T</text>
          <text x={TCOL.p} y={R.headY} fontFamily={UI} fontSize={theme.size.small} fill={theme.textDim} dominantBaseline="central" textAnchor="end">p</text>
        </g>
        {m.top5.map((cd, r) =>
          (["tok", "z", "zt", "p"] as const).map((col) => (
            <text
              key={`${r}-${col}`} className={`i-tt i-tt-${col}`} data-row={r} x={TCOL[col]} y={R.row0 + r * R.rowH}
              textAnchor={col === "tok" ? "start" : "end"} dominantBaseline="central" fontFamily={MONO} fontSize={R.size}
              fill={cd.in_nucleus || !m.hasTopP ? theme.text : theme.textDim} style={{ ...NUM_STYLE, whiteSpace: "pre" }}
            >
              {col === "tok" ? tokenLabel(genTokenText(cd)) : col === "z" ? fmt(cd.logit, W4) : col === "zt" ? scaledScoreText(cd.scaled) : fmt(cd.prob, 3)}
            </text>
          )),
        )}
        <text className="i-tstat" x={TCOL.tok} y={R.statY} fontFamily={MONO} fontSize={theme.size.small} fill={theme.textDim} dominantBaseline="central" style={NUM_STYLE}>
          {`T = ${m.temp}${m.hasTopP ? ` · top_p = ${m.topP}` : ""}`}
        </text>
        <text className="i-lse" x={TCOL.tok} y={R.noteY} fontFamily={MONO} fontSize={theme.size.small} fill={theme.textDim} dominantBaseline="central" style={NUM_STYLE}>
          {`log Σ e^(z/T) = ${scaledScoreText(m.out.logsumexp)}   (all ${m.vocabStr} rows)`}
        </text>
        <Distribution className="i-dist" x={D.x} y={D.y} w={D.w} h={D.h} items={m.barVals.map((v) => ({ label: "", value: v }))} digits={3} />
        {m.barVals.map((_, j) => (
          <text
            key={j} className="i-dlabel" data-index={j} transform={`translate(${D.x + m.dl.cx(j) + D.labelSize * 0.3} ${BASE + 10}) rotate(-40)`}
            textAnchor="end" dominantBaseline="central" fontFamily={MONO} fontSize={D.labelSize} fill={j < m.K ? theme.text : theme.textDim}
            style={{ ...NUM_STYLE, whiteSpace: "pre" }}
          >
            {j < m.K ? tokenLabel(genTokenText(m.out.candidates[j])) : `other ${(m.vocab - m.K).toLocaleString("en-US")}`}
          </text>
        ))}
        {m.hasTopP && (
          <g className="i-cut" transform={`translate(${m.cutX} 0)`}>
            <line className="i-cut-line" x1={0} x2={0} y1={D.y - 24} y2={BASE} stroke={theme.textDim} strokeWidth={1.5} strokeDasharray="5 4" />
            <text
              className="i-cut-label" x={m.cutX > D.x + D.w - 180 ? -8 : 8} y={D.y - 30} textAnchor={m.cutX > D.x + D.w - 180 ? "end" : "start"}
              dominantBaseline="central" fontFamily={MONO} fontSize={15} fill={theme.textDim} style={NUM_STYLE}
            >
              {m.cutLabel}
            </text>
            {m.cutNote && (
              <text
                className="i-cut-label" x={m.cutX > D.x + D.w - 180 ? -8 : 8} y={D.y - 11} textAnchor={m.cutX > D.x + D.w - 180 ? "end" : "start"}
                dominantBaseline="central" fontFamily={UI} fontSize={15} fill={theme.textDim}
              >
                {m.cutNote}
              </text>
            )}
          </g>
        )}
      </g>

      {/* beat 7: the draw; the token flies into the reply */}
      <g className="i-drew" style={HIDDEN}>
        {noteLines(m.drewText, R.x1 - TCOL.tok, R.noteLines).map((line, i) => (
          <text key={i} x={TCOL.tok} y={R.noteY + i * R.noteLH} fontFamily={UI} fontSize={theme.size.small} fill={theme.textDim} dominantBaseline="central" style={NUM_STYLE}>
            {line}
          </text>
        ))}
      </g>
      <ReplyBlock pieces={pieces} size={replySize} hidden />
      <text
        className="i-flytok" x={D.x + m.dl.cx(m.chosenSlot)} y={D.y + m.valueY(m.barVals[m.chosenSlot]) - m.vSize * 0.6 - 18}
        textAnchor="middle" dominantBaseline="central" fontFamily={m.piece.eos ? MONO : UI} fill={yellowTok}
        style={{ whiteSpace: "pre", visibility: "hidden", fontSize: m.piece.eos ? Math.max(15, Math.round(replySize * 0.62)) : replySize }}
      >
        {m.piece.eos ? m.piece.text : m.piece.text.trim() || m.out.chosen.token}
      </text>
      <rect className="i-probe" x={0} y={0} width={1} height={1} fill="none" />

      {(["c1", "c2", "c3", "c4", "c5", "c6"] as const).map((c) => (
        <Captions key={c} className={`i-cap i-cap-${c}`} text={m.caps[c]} />
      ))}
      {/* beat 7: the stage's question answered (its time clause appears once the run is done), then the hand-over */}
      <Captions className="i-cap i-cap-c7a" text={cost} />
      <Captions className="i-cap i-cap-c7" text={m.caps.c7} />
    </>
  );
}

// ------------------------------------------------------------------ timeline

/**
 * One flight of a worked-row term toward the running sum (after S08Emotion mergeInto). `landed(t)` and the
 * flight's own render use the same geometry, so the sum (written by one tween, see sumWriter) takes the
 * term in exactly the frame its copy dissolves, whichever way the playhead moves.
 */
/** `below`: the copy drops into the empty band under the products row and travels there, so it never crosses
 * the products still waiting in the row; `arc`: a low arc (the rest, which has nothing between it and the sum). */
interface Flight { at: number; dur: number; from: [number, number]; to: [number, number]; route: "below" | "arc" }
const MERGE = { lift: 26, dip: 56, clear: 72 } as const;
const quad = (a: number, c: number, b: number, s: number) => (1 - s) * (1 - s) * a + 2 * s * (1 - s) * c + s * s * b;
const cubic = (a: number, c1: number, c2: number, b: number, s: number) =>
  (1 - s) ** 3 * a + 3 * (1 - s) ** 2 * s * c1 + 3 * (1 - s) * s * s * c2 + s ** 3 * b;
/** where the copy is at eased progress s, and how far it still has to go */
function flightAt(f: Flight, s: number) {
  let x: number, y: number;
  if (f.route === "below") {
    const yb = f.from[1] + MERGE.dip;
    x = cubic(f.from[0], f.from[0], f.to[0] - 60, f.to[0], s);
    y = cubic(f.from[1], yb, yb, f.to[1], s);
  } else {
    x = quad(f.from[0], (f.from[0] + f.to[0]) / 2, f.to[0], s);
    y = quad(f.from[1], f.from[1] - MERGE.lift, f.to[1], s);
  }
  return { x, y, left: Math.hypot(f.to[0] - x, f.to[1] - y) };
}
/** state of a flight at eased progress s: before it, travelling (copy visible, slot empty), or merged */
function flightState(f: Flight, s: number): "before" | "flying" | "merged" {
  if (s <= 0) return "before";
  if (s >= 1 || flightAt(f, s).left < MERGE.clear) return "merged";
  return "flying";
}
const mergeEase = gsap.parseEase(theme.ease.inOut);
/** the flight's state at absolute timeline time t (the same eased progress tweenValue gives its render) */
function flightStateAt(f: Flight, t: number) {
  const r = Math.min(1, Math.max(0, (t - f.at) / f.dur));
  return flightState(f, r <= 0 ? 0 : r >= 1 ? 1 : mergeEase(r));
}
/** Move the copy of a term from its slot toward the sum; the slot is empty while its copy travels. The sum is not touched here. */
function mergeInto(tl: Timeline, fly: SVGGraphicsElement, slot: SVGElement, f: Flight) {
  const render = (s: number) => {
    const state = flightState(f, s);
    slot.style.visibility = state === "flying" ? "hidden" : "visible";
    if (state !== "flying") {
      fly.style.visibility = "hidden";
      return;
    }
    const { x, y, left } = flightAt(f, s);
    fly.setAttribute("transform", `translate(${(x - f.from[0]).toFixed(2)} ${(y - f.from[1]).toFixed(2)})`);
    fly.style.opacity = String(Math.min(1, (left - MERGE.clear) / 60));
    fly.style.visibility = "visible";
  };
  fly.style.visibility = "hidden";
  slot.style.visibility = "visible";
  tweenValue(tl, 0, 1, render, { dur: f.dur, pos: f.at });
}
/** The only writer of the running sum: at time t it shows the partial sum after the last term whose copy has merged. */
function sumWriter(tl: Timeline, total: Element, flights: Flight[], sums: number[], start: number, end: number) {
  const write = (t: number) => {
    let v = 0;
    flights.forEach((f, j) => {
      if (flightStateAt(f, t) === "merged") v = sums[j];
    });
    setNumber(total, v, W4);
  };
  write(start);
  tweenValue(tl, start, end, write, { dur: end - start, pos: start, ease: "none" });
}

function build(tl: Timeline, root: SVGSVGElement, m: Model) {
  const { slots, toks, s9 } = m;
  const tokSlot = (ti: number) => slots.findIndex((s) => s.kind === "tok" && s.ti === ti);
  const ellX9 = s9.ell;
  const gapCx = m.gapSlot >= 0 ? m.rowCx[m.gapSlot] : null;

  // ================= first frame = scene 9's last: template lines, header on its line, the chip row
  const head = q(root, ".i-head");
  const headDy = m.headFrom !== null ? m.headFrom - HEAD.y : 0;
  if (head) head.setAttribute("transform", `translate(0 ${headDy})`);

  // where every chip is: scene 9's row (s9), this scene's row (row), the attention line (line)
  type ChipPlan = { el: SVGGElement; body: SVGGElement; id: SVGTextElement; ti: number; slot: number; w16: number; s9: { x: number; idX: number; idY: number } | null };
  const plans: ChipPlan[] = [];
  qa<SVGGElement>(root, ".i-chip").forEach((el) => {
    const ti = Number(el.getAttribute("data-ti"));
    const body = q<SVGGElement>(el, ".i-chip-body")!;
    const id = q<SVGTextElement>(el, ".i-chip-id")!;
    const t = toks[ti];
    const { text, leadingSpace } = chipText(genTokenText(t));
    const w16 = tokenChipLayout({ text, leadingSpace, size: CS }).w;
    const c9 = s9.chips.find((c) => c.ti === ti);
    plans.push({ el, body, id, ti, slot: tokSlot(ti), w16, s9: c9 ? { x: c9.x, idX: c9.x + c9.w / 2, idY: m.block.chipRowY + c9.idY } : null });
  });
  const idOff16 = tokenChipLayout({ text: "x", size: CS }).underlineY + 5 + ID_SIZE * 0.6;
  const rowPose = (pl: ChipPlan): Pose => ({ x: m.rowCx[pl.slot] - pl.w16 / 2, y: ROW.y, k: K9 });
  const rowIdPose = (pl: ChipPlan): Pose => ({ x: m.rowCx[pl.slot], y: ROW.y + idOff16 });
  const linePose = (pl: ChipPlan): Pose => ({ x: m.lineX[pl.slot] - pl.w16 / 2, y: LINE.y, k: K9 });
  const foldPose = (): Pose => ({ x: gapCx ?? ROW.x1, y: ROW.y, k: K9 * 0.4 });
  plans.forEach((pl) => {
    const start: Pose = pl.s9 ? { x: pl.s9.x, y: m.block.chipRowY } : pl.slot >= 0 ? rowPose(pl) : foldPose();
    pl.body.setAttribute("transform", poseStr(start));
    const idStart: Pose = pl.s9 ? { x: pl.s9.idX, y: pl.s9.idY } : pl.slot >= 0 ? rowIdPose(pl) : { x: gapCx ?? ROW.x1, y: ROW.y + idOff16 };
    pl.id.setAttribute("transform", poseStr(idStart));
  });
  const ell = q(root, ".i-ell");
  const ellStart: Pose = ellX9 !== null ? { x: ellX9 + CHIP9.size * MONO_EM * 0.5, y: m.block.chipRowY } : { x: gapCx ?? 0, y: ROW.y, k: K9 };
  ell?.setAttribute("transform", poseStr(ellStart));

  // ================= beat 1: the same arithmetic on its own tokens; its own table E′
  const t0 = 0;
  fadeOut(tl, qa(root, ".i-tpl"), 0.4, t0 + 0.1);
  if (head) move(tl, head, { x: 0, y: headDy }, { x: 0, y: 0 }, 0.8, t0 + 0.15);
  nextCaption(tl, root, null, ".i-cap-c1", t0 + 0.2);
  const MOVE1 = 0.4;
  plans.forEach((pl) => {
    const s0: Pose = pl.s9 ? { x: pl.s9.x, y: m.block.chipRowY } : rowPose(pl);
    if (pl.slot >= 0) {
      if (pl.s9) {
        move(tl, pl.body, s0, rowPose(pl), 0.8, MOVE1);
        move(tl, pl.id, { x: pl.s9.idX, y: pl.s9.idY }, rowIdPose(pl), 0.8, MOVE1);
      } else {
        fadeIn(tl, pl.el, 0.4, MOVE1 + 0.4);
      }
    } else {
      // a chip of scene 9's row that this row folds away: it slides into the ellipsis and fades
      move(tl, pl.body, s0, foldPose(), 0.8, MOVE1);
      move(tl, pl.id, { x: pl.s9!.idX, y: pl.s9!.idY }, { x: gapCx ?? ROW.x1, y: ROW.y + idOff16 }, 0.8, MOVE1);
      fadeOut(tl, pl.el, 0.5, MOVE1 + 0.1);
    }
  });
  if (ell && gapCx !== null) {
    if (ellX9 !== null) move(tl, ell, ellStart, { x: gapCx, y: ROW.y, k: K9 }, 0.8, MOVE1);
    else fadeIn(tl, ell, 0.3, MOVE1 + 0.5);
  } else if (ell && ellX9 !== null) fadeOut(tl, ell, 0.4, MOVE1);
  fadeIn(tl, q(root, ".i-gapnote"), 0.3, MOVE1 + 0.7);
  // the last token is the one followed: it turns yellow
  const lastPlan = plans.find((pl) => pl.ti === m.last)!;
  const lastChipParts = qa(lastPlan.body, ".chip-text, .chip-underline");
  recolor(tl, lastChipParts, role.follow, 0.4, MOVE1 + 0.8);
  fadeIn(tl, q(lastPlan.body, ".i-focus"), 0.4, MOVE1 + 0.8);

  // the table stands at the left; each visible token's row lights and slides out as a short column under its chip
  const TAB = 1.0;
  qa<SVGGeometryElement>(root, ".i-strip-br").forEach((b, i) => drawPath(tl, b, 0.4, TAB + i * 0.05));
  fadeIn(tl, q(root, ".i-strip rect"), 0.3, TAB);
  fadeIn(tl, all(q(root, ".i-strip-label"), q(root, ".i-strip-foot")), 0.3, TAB + 0.15);
  fadeIn(tl, q(root, ".i-f1"), 0.4, TAB + 0.2);
  const ROWS1 = TAB + 0.35;
  const STEP1 = 0.07;
  const FLY1 = 0.5;
  const colTop = ROW.colTop;
  const colH = DIMS_ROWS * CELL;
  let k1 = 0;
  slots.forEach((s, k) => {
    if (s.kind !== "tok") return;
    const at = ROWS1 + k1 * STEP1;
    k1++;
    const band = q(root, `.i-band[data-k="${k}"]`);
    fadeIn(tl, band, 0.1, at);
    const bandY = Number(band?.getAttribute("y") ?? STRIP.top) + 1.5;
    const isLast = s.ti === m.last;
    const g = isLast ? q(root, ".i-last") : q(root, `.i-col[data-k="${k}"]`);
    const ghost = q(root, `.i-ghost[data-k="${k}"]`);
    if (!g || !ghost) return;
    const w = isLast ? m.lastColW : m.embW;
    // the lit row turns (a quarter turn) and opens into the column's frame; its numbers appear once it is there
    g.setAttribute("transform", poseStr({ x: m.rowCx[k], y: colTop + colH / 2, ox: w / 2, oy: colH / 2 }));
    const x0 = STRIP.x + STRIP.w / 2;
    const ghostAt = (r: number) => {
      const th = -90 * (1 - r);
      const sx = lerp(3 / w, 1, r);
      const sy = lerp((STRIP.w - 6) / colH, 1, r);
      ghost.setAttribute(
        "transform",
        `translate(${r2(lerp(x0, m.rowCx[k], r))} ${r2(lerp(bandY, colTop + colH / 2, r))}) rotate(${r2(th)}) scale(${sx.toFixed(4)} ${sy.toFixed(4)}) translate(${r2(-w / 2)} ${r2(-colH / 2)})`,
      );
    };
    ghostAt(0);
    showAt(tl, ghost, at + 0.05);
    tweenValue(tl, 0, 1, ghostAt, { dur: FLY1, pos: at + 0.05 });
    hideAt(tl, ghost, at + 0.05 + FLY1);
    showAt(tl, g, at + 0.05 + FLY1);
  });
  const landed1 = ROWS1 + (k1 - 1) * STEP1 + 0.05 + FLY1;
  fadeIn(tl, q(root, ".i-colnote"), 0.4, landed1);
  fadeOut(tl, all(q(root, ".i-strip"), ...qa(root, ".i-band")), 0.5, landed1 + 0.5);

  // ================= beat 2: no position table (RoPE) — while the row turns into the attention line and the layer counter starts
  const C2 = 3.7;
  nextCaption(tl, root, ".i-cap-c1", ".i-cap-c2", C2);
  const LINE_AT = Math.max(C2 + 0.4, landed1 + 1.1);
  fadeOut(tl, all(...qa(root, ".i-col"), q(root, ".i-colnote"), q(root, ".i-f1"), q(root, ".i-strip-label"), q(root, ".i-strip-foot"), q(root, ".i-gapnote")), 0.4, LINE_AT);
  fadeOut(tl, plans.map((pl) => pl.id), 0.3, LINE_AT);
  plans.forEach((pl) => {
    if (pl.slot < 0) return;
    move(tl, pl.body, rowPose(pl), linePose(pl), 1.0, LINE_AT + 0.45);
  });
  if (ell && gapCx !== null) move(tl, ell, { x: gapCx, y: ROW.y, k: K9 }, { x: m.lineX[m.gapSlot], y: LINE.y, k: K9 }, 1.0, LINE_AT + 0.45);
  // the last column goes to the right: the vector that will travel through the layers
  const lastG = q(root, ".i-last");
  const colH2 = colH / 2;
  const lastRow: Pose = { x: m.rowCx[m.lastSlot], y: colTop + colH2, ox: m.lastColW / 2, oy: colH2 };
  const lastPanel: Pose = { x: PANEL.cx, y: PANEL.top + colH2, ox: m.lastColW / 2, oy: colH2 };
  move(tl, lastG, lastRow, lastPanel, 0.8, LINE_AT);
  const title = q(root, ".i-last-title");
  const norm = q(root, ".i-last-norm");
  // labelled "input (layer 0)" as it leaves for the right-hand slot, where the counter will run
  fadeIn(tl, all(title, norm), 0.4, LINE_AT + 0.4);

  // ================= beat 3: 24 layers, seen from the last position
  const L3 = LINE_AT + 1.2;
  fadeIn(tl, q(root, ".i-f3"), 0.5, L3);
  fadeIn(tl, q(root, ".i-f3note"), 0.5, L3 + 0.2);
  const arcs = qa<SVGPathElement>(root, ".i-arc");
  const wNums = qa(root, ".i-w");
  const lc = qa(root, ".i-lc");
  const headLabel = q(root, ".i-headlabel");
  const gapNote = q(root, ".i-linegap");
  const layerTitle = (l: number) => `after layer ${l + 1} of ${m.nL}`;
  const headSub = (l: number) => `head ${m.spreadHeads[l] + 1} of ${m.heads}, the most spread-out`;
  /** arc widths and opacities of one layer's row; the folded slot keeps its fixed dashed look and never sets the scale */
  const writeArcs = (ws: number[]) => {
    const mx = m.rowMaxOf(ws);
    arcs.forEach((p) => {
      const k = Number(p.getAttribute("data-k"));
      if (m.slots[k].kind === "gap") return;
      p.setAttribute("stroke-width", String(m.arcWidth(ws[k])));
      p.setAttribute("stroke-opacity", String(m.arcOpacity(ws[k], mx)));
    });
  };
  // write one stage of the last position (−1 = its E′ row, l = after layer l): counter, head, column, weights,
  // arcs and the folded keys all change in the same frame
  const writeStage = (l: number) => {
    const vals = m.lastVals[l + 1];
    lc.forEach((c, i) => setNumber(c, vals[i], 3));
    if (title) title.textContent = l < 0 ? "input (layer 0)" : layerTitle(l);
    if (headLabel) headLabel.textContent = l < 0 ? "" : headSub(l);
    if (norm) norm.textContent = `‖x‖ = ${fmt(m.lastNorms[l + 1], 2)}`;
    const ll = Math.max(0, l);
    wNums.forEach((el, k) => setNumber(el, m.W[ll][k], 3));
    writeArcs(m.W[ll]);
    if (gapNote) gapNote.textContent = m.gapNotes[ll];
  };
  writeArcs(m.W[0]);
  // layer 1: the arcs are drawn from the last position; every number of layer 1 replaces the input at that instant
  const LY1 = L3 + 0.3;
  swap(tl, LY1, (on) => writeStage(on ? 0 : -1));
  fadeIn(tl, headLabel, 0.3, LY1);
  arcs.forEach((a) => drawPath(tl, a, 0.6, LY1));
  fadeIn(tl, wNums, 0.3, LY1 + 0.45);
  fadeIn(tl, all(gapNote, q(root, ".i-sumnote")), 0.3, LY1 + 0.5);
  // the RoPE caption stays over the start of the counter
  const C3 = Math.max(LY1 + 0.2, C2 + 3.25);
  nextCaption(tl, root, ".i-cap-c2", ".i-cap-c3", C3);
  const LAYER_DT = 0.25;
  const SWEEP = LY1 + 0.9;
  for (let l = 1; l < m.nL; l++) {
    const at = SWEEP + (l - 1) * LAYER_DT;
    swap(tl, at, (on) => writeStage(on ? l : l - 1));
  }
  const sweepEnd = SWEEP + (m.nL - 1) * LAYER_DT;

  // ================= beat 4: final RMSNorm: ÷ rms(x), then × learned γ, giving h (one component worked)
  const B4 = Math.max(sweepEnd + 0.6, C3 + 0.25 + 3.2);
  nextCaption(tl, root, ".i-cap-c3", ".i-cap-c4", B4);
  const lineParts = [
    ...arcs, ...wNums, ...plans.map((pl) => pl.body), ell, gapNote, q(root, ".i-sumnote"), q(root, ".i-f3"), q(root, ".i-f3note"), headLabel,
  ].filter(Boolean) as Element[];
  fadeOut(tl, lineParts, 0.4, B4);
  const lastX4: Pose = { x: X4, y: PANEL.top + colH2, ox: m.lastColW / 2, oy: colH2 };
  move(tl, lastG, lastPanel, lastX4, 0.9, B4 + 0.2);
  // its numbers enter a worked component now: the same numbers, printed to 4 decimals from here on
  const xLast = m.lastVals[m.nL];
  const normEl = q(root, ".i-last-norm");
  swap(tl, B4 + 0.2, (on) => {
    lc.forEach((c, i) => setNumber(c, on ? m.pre[i] : xLast[i], on ? 4 : 3));
    if (normEl) normEl.textContent = `‖x‖ = ${fmt(m.lastNorms[m.nL], on ? 4 : 2)}`; // 4 decimals here, so rms = ‖x‖ / √896 checks
  });
  fadeIn(tl, q(root, ".i-rms-tex"), 0.4, B4 + 0.4);
  const rmsLabels = qa(root, ".i-rms-label");
  const arrow4 = q<SVGGeometryElement>(root, ".i-arrow4");
  const arrow4b = q<SVGGeometryElement>(root, ".i-arrow4b");
  if (arrow4) drawPath(tl, arrow4, 0.45, B4 + 1.0);
  fadeIn(tl, rmsLabels[0], 0.3, B4 + 1.0);
  fadeIn(tl, q(root, ".i-rms-note"), 0.35, B4 + 1.2);
  qa<SVGGeometryElement>(root, ".i-g-br").forEach((b, i) => drawPath(tl, b, 0.35, B4 + 1.3 + i * 0.03));
  fadeIn(tl, [...qa(root, ".i-gc"), q(root, ".i-g-label"), q(root, ".i-g-dots"), q(root, ".i-g-foot")].filter(Boolean) as Element[], 0.3, B4 + 1.4);
  if (arrow4b) drawPath(tl, arrow4b, 0.45, B4 + 1.6);
  fadeIn(tl, rmsLabels[1], 0.3, B4 + 1.6);
  qa<SVGGeometryElement>(root, ".i-h-br").forEach((b, i) => drawPath(tl, b, 0.35, B4 + 1.8 + i * 0.03));
  fadeIn(tl, q(root, ".i-h-label"), 0.3, B4 + 1.85);
  // row i of x, γ and h (h_i = γ_i x_i / rms(x)): a band sweeps the rows, each h value appears
  const band4 = q(root, ".i-band4");
  const hcells = qa(root, ".i-hc");
  const SW4 = B4 + 2.0;
  const ROW4 = 0.09;
  if (band4) band4.setAttribute("transform", "translate(0 0)");
  fadeIn(tl, band4, 0.15, SW4);
  hcells.forEach((cEl, i) => {
    if (i > 0 && band4) move(tl, band4, { x: 0, y: (i - 1) * CELL }, { x: 0, y: i * CELL }, 0.06, SW4 + i * ROW4);
    showAt(tl, cEl, SW4 + 0.05 + i * ROW4);
  });
  const sw4End = SW4 + hcells.length * ROW4 + 0.05;
  fadeIn(tl, all(q(root, ".i-h-dots"), q(root, ".i-h-foot")), 0.3, sw4End);
  // the band returns to the worked component, and its arithmetic is printed under γ
  const wj = m.worked.j;
  if (band4 && wj !== hcells.length - 1) move(tl, band4, { x: 0, y: (hcells.length - 1) * CELL }, { x: 0, y: wj * CELL }, 0.3, sw4End);
  fadeIn(tl, q(root, ".i-worked"), 0.35, sw4End + 0.2);

  // ================= beat 5: no second table: the top rows of E′ times h give the logits
  const B5 = Math.max(sw4End + 1.2, B4 + 0.25 + 3.2);
  nextCaption(tl, root, ".i-cap-c4", ".i-cap-c5", B5);
  fadeOut(
    tl,
    [lastG, arrow4, arrow4b, ...rmsLabels, q(root, ".i-rms-tex"), q(root, ".i-rms-note"), q(root, ".i-g"), q(root, ".i-worked"), band4].filter(Boolean) as Element[],
    0.4, B5,
  );
  fadeIn(tl, q(root, ".i-f5"), 0.4, B5 + 0.45); // after the RMSNorm formula has left the same slot
  const mx = q(root, ".i-mx");
  if (mx) {
    qa<SVGGeometryElement>(mx, ".mx-bracket").forEach((b, i) => drawPath(tl, b, 0.4, B5 + 0.3 + i * 0.03));
    fadeIn(tl, qa(mx, ".mx-cell"), 0.25, B5 + 0.35, 0.004);
    fadeIn(tl, qa(mx, ".mx-rowlabel, .mx-ellipsis, .mx-label, .mx-footnote"), 0.3, B5 + 0.45);
  }
  fadeIn(tl, all(q(root, ".i-times"), q(root, ".i-eq")), 0.3, B5 + 0.5);
  const zc = q(root, ".i-zcol");
  const zcells = zc ? qa(zc, ".mx-cell") : [];
  if (zc) {
    qa<SVGGeometryElement>(zc, ".mx-bracket").forEach((b, i) => drawPath(tl, b, 0.35, B5 + 0.55 + i * 0.03));
    fadeIn(tl, q(zc, ".mx-label"), 0.3, B5 + 0.6);
  }
  // h lies down: its column turns into a row under the matrix's columns (rotating while its spacing opens up)
  const TR = B5 + 0.6;
  fadeOut(tl, [...qa(root, ".i-h-br"), q(root, ".i-h-dots"), q(root, ".i-h-foot"), q(root, ".i-h-label")].filter(Boolean) as Element[], 0.25, TR);
  const hX0 = H_CX - m.hColW / 2;
  const c0: [number, number] = [hX0 + m.hColW - COL_PAD, PANEL.top + 0.5 * CELL];
  const r0: [number, number] = [m.hRight(0), m.HY];
  const transpose = (f: number) => {
    const th = (f * Math.PI) / 2;
    const d = CELL + (m.pitch - CELL) * Math.min(1, f / 0.6);
    const px = c0[0] + (r0[0] - c0[0]) * f;
    const py = c0[1] + (r0[1] - c0[1]) * f;
    hcells.forEach((cEl, j) => {
      const x = px + j * d * Math.sin(th) - (hX0 + m.hColW - COL_PAD);
      const y = py + j * d * Math.cos(th) - (PANEL.top + (j + 0.5) * CELL);
      cEl.setAttribute("transform", f <= 0 ? "" : `translate(${x.toFixed(2)} ${y.toFixed(2)})`);
    });
  };
  transpose(0);
  tweenValue(tl, 0, 1, transpose, { dur: 0.9, pos: TR + 0.1 });
  fadeIn(tl, qa(root, ".i-hrow-label, .i-hrow-dots"), 0.3, TR + 0.9);
  // the top row lights; the others step back
  const RW = TR + 0.95;
  fadeIn(tl, q(root, ".i-band-row"), 0.25, RW);
  if (mx) {
    tl.to(qa(mx, `.mx-cell:not([data-row="0"]), .mx-rowlabel:not([data-row="0"])`), { opacity: 0.3, duration: 0.3 }, RW);
    tl.to(qa(mx, `.mx-rowlabel[data-row="0"]`), { fill: theme.text, duration: 0.3 }, RW);
  }
  const total = q(root, ".i-total");
  if (total) setNumber(total, 0, W4);
  fadeIn(tl, [total, q(root, ".i-total-label"), q(root, ".i-prod-label")].filter(Boolean) as Element[], 0.3, RW + 0.1);
  const bandCol = q(root, ".i-band-col");
  const flyers = qa(root, ".i-fly");
  let t5 = RW + 0.35;
  const flights: Flight[] = [];
  const sums: number[] = [];
  m.terms.forEach((_, j) => {
    const pace = j === 0 ? 0.65 : j === 1 ? 0.45 : 0.24;
    const prod = q<SVGElement>(root, `.i-prod[data-j="${j}"]`)!;
    const hc = hcells[j];
    if (j === 0) {
      if (bandCol) bandCol.setAttribute("transform", "translate(0 0)");
      fadeIn(tl, bandCol, 0.2, t5);
    } else move(tl, bandCol, { x: (j - 1) * m.pitch, y: 0 }, { x: j * m.pitch, y: 0 }, 0.15, t5);
    tl.to(hc, { fill: theme.white, duration: 0.1 }, t5 + 0.05);
    showAt(tl, prod, t5 + (j < 2 ? 0.25 : 0.1));
    tl.to(hc, { fill: role.base, duration: 0.15 }, t5 + pace - 0.1);
    const f: Flight = { at: t5 + (j < 2 ? 0.45 : 0.2), dur: j < 2 ? 0.5 : 0.32, from: [m.colX(j), m.PY], to: [m.zCx, m.PY], route: "below" };
    mergeInto(tl, flyers[j] as SVGGraphicsElement, prod, f);
    flights.push(f);
    sums.push(m.cum[j]);
    t5 += pace;
  });
  t5 += 0.3;
  fadeOut(tl, bandCol, 0.25, t5 - 0.3);
  // the other 888 products, in one number
  const restEl = q<SVGElement>(root, ".i-rest")!;
  fadeIn(tl, [restEl, q(root, ".i-rest-label")].filter(Boolean) as Element[], 0.25, t5);
  const fRest: Flight = { at: t5 + 0.3, dur: 0.45, from: [m.restX, m.PY], to: [m.zCx, m.PY], route: "arc" };
  mergeInto(tl, flyers[m.dims] as SVGGraphicsElement, restEl, fRest);
  flights.push(fRest);
  sums.push(m.top.logit);
  // one writer for the running sum over the whole accumulation
  if (total) sumWriter(tl, total, flights, sums, flights[0].at, fRest.at + fRest.dur);
  t5 += 0.85;
  // the score rises into z; then the other candidates' scores fill in
  if (total && zcells[0]) {
    flyClone(tl, total, zcells[0], root, 0.55, t5);
    hideAt(tl, total, t5);
    fadeOut(tl, q(root, ".i-total-label"), 0.25, t5);
    showAt(tl, zcells[0], t5 + 0.55);
    fadeIn(tl, zcells.slice(1), 0.25, t5 + 0.65, 0.05);
  }
  const zDone = t5 + 0.65 + 0.25 + 0.05 * 4;

  // ================= beat 6: softmax over every row, with temperature; the top-p cut
  const B6 = Math.max(zDone + 0.1, B5 + 0.25 + 3.3);
  nextCaption(tl, root, ".i-cap-c5", ".i-cap-c6", B6);
  const beat5Parts = [
    q(root, ".i-f5"), mx, q(root, ".i-times"), q(root, ".i-eq"), q(root, ".i-band-row"), ...hcells, ...qa(root, ".i-acc"),
    zc ? q(zc, ".mx-label") : null, ...(zc ? qa(zc, ".mx-bracket") : []),
  ].filter(Boolean) as Element[];
  // the names and the scores travel into the table; everything else of beat 5 goes
  const rowLabels = mx ? qa(mx, ".mx-rowlabel") : [];
  const ttTok = qa(root, ".i-tt-tok");
  const ttZ = qa(root, ".i-tt-z");
  const ttZt = qa(root, ".i-tt-zt");
  const ttP = qa(root, ".i-tt-p");
  // they leave once the rest of beat 5 has gone (nothing under their path), all together so they keep their
  // row spacing in flight; the formula and the table head come up where the z column stood, once it has landed
  const FLY6 = B6 + 0.35;
  rowLabels.forEach((el, r) => {
    if (!ttTok[r]) return;
    flyClone(tl, el, ttTok[r], root, 0.7, FLY6, { arc: 10 });
    hideAt(tl, el, FLY6);
    showAt(tl, ttTok[r], FLY6 + 0.7);
  });
  zcells.forEach((el, r) => {
    if (!ttZ[r]) return;
    flyClone(tl, el, ttZ[r], root, 0.7, FLY6, { arc: -10 });
    hideAt(tl, el, FLY6);
    showAt(tl, ttZ[r], FLY6 + 0.7);
  });
  fadeOut(tl, beat5Parts.filter((e) => !rowLabels.includes(e as SVGGraphicsElement)), 0.3, B6);
  const LANDED6 = FLY6 + 0.7;
  fadeIn(tl, q(root, ".i-thead"), 0.3, LANDED6 - 0.05);
  fadeIn(tl, q(root, ".i-f6"), 0.4, LANDED6);
  fadeIn(tl, q(root, ".i-tstat"), 0.3, LANDED6 + 0.1);
  fadeIn(tl, q(root, ".i-lse"), 0.3, LANDED6 + 0.2);
  const ZT = LANDED6 + 0.35;
  fadeIn(tl, ttZt, 0.25, ZT, 0.05);
  fadeIn(tl, ttP, 0.25, ZT + 0.55, 0.05);
  // the bars: p of every candidate (and the rest of the vocabulary); values once the bars stand
  const dist = q(root, ".i-dist");
  const bars = dist ? qa(dist, ".dist-bar") : [];
  const vals = dist ? qa(dist, ".dist-value") : [];
  const BARS = ZT + 0.8;
  if (dist) {
    fadeIn(tl, q(dist, ".dist-axis"), 0.3, BARS - 0.2);
    fadeIn(tl, bars, 0.01, BARS);
    tl.fromTo(bars, { scaleY: 0 }, { scaleY: 1, duration: 0.6, ease: theme.ease.out, immediateRender: false }, BARS);
    gsap.set(bars, { scaleY: 0 });
    fadeIn(tl, [...vals, ...qa(root, ".i-dlabel")], 0.3, BARS + 0.55);
  }
  // the top-p cut: the kept bars to its left; past it dimmed
  const CUT = BARS + 0.8;
  const cutG = q(root, ".i-cut");
  if (cutG) {
    const line = q<SVGGeometryElement>(cutG, ".i-cut-line");
    if (line) drawPath(tl, line, 0.4, CUT);
    fadeIn(tl, qa(cutG, ".i-cut-label"), 0.3, CUT + 0.25);
    const past = bars.filter((_, j) => j >= m.cut);
    if (past.length) tl.to(past, { fill: theme.blueDim, duration: 0.3 }, CUT + 0.3);
    const pastText = [...vals.filter((_, j) => j >= m.cut), ...qa(root, ".i-dlabel").filter((_, j) => j >= m.cut)];
    if (pastText.length) tl.to(pastText, { fillOpacity: 0.45, duration: 0.3 }, CUT + 0.3);
  }
  const cutDone = CUT + 0.6;

  // ================= beat 7: the draw; what one token cost; then the hand-over to scene 11
  const B7 = Math.max(cutDone + 0.6, B6 + 0.25 + 3.3);
  nextCaption(tl, root, ".i-cap-c6", ".i-cap-c7a", B7);
  const chosenBar = bars[m.chosenSlot];
  const chosenLabel = q(root, `.i-dlabel[data-index="${m.chosenSlot}"]`);
  const chosenRow = m.chosenSlot < 5 ? qa(root, `.i-tt[data-row="${m.chosenSlot}"]`) : [];
  if (chosenBar) tl.to(chosenBar, { fill: role.follow, duration: 0.3 }, B7);
  if (chosenLabel || chosenRow.length) tl.to([chosenLabel, ...chosenRow].filter(Boolean), { fill: role.follow, duration: 0.3 }, B7);
  // the note on the pick takes the place of log Σ e^(z/T) (scene 11 writes its notes there)
  fadeOut(tl, q(root, ".i-lse"), 0.25, B7);
  fadeIn(tl, q(root, ".i-drew"), 0.3, B7 + 0.25);
  // the token leaves its bar for the reply box under the header (where scene 11 continues)
  const FLY7 = B7 + 1.25;
  const span = q<HTMLElement>(root, '.d-tok[data-step="0"]');
  const probe = q(root, ".i-probe");
  swap(tl, FLY7 - 0.02, (on) => {
    if (!on || !span || !probe) return;
    const cxy = htmlCentre(root, span);
    if (cxy) {
      probe.setAttribute("x", String(cxy[0] - 0.5));
      probe.setAttribute("y", String(cxy[1] - 0.5));
    }
  });
  const flySrc = q(root, ".i-flytok");
  if (flySrc && probe) flyClone(tl, flySrc, probe, root, 0.7, FLY7, { arc: 30 });
  swap(tl, FLY7 + 0.7, (on) => {
    if (span) {
      span.style.opacity = on ? "1" : "0";
      span.style.color = role.follow;
    }
  });
  // the panel goes; the header and the token stay (scene 11 opens on them)
  const OUT = FLY7 + 1.2;
  fadeOut(tl, [q(root, ".i-p6"), q(root, ".i-drew")].filter(Boolean) as Element[], 0.5, OUT);
  const C7 = Math.max(OUT + 0.3, B7 + 0.25 + 3.05);
  nextCaption(tl, root, ".i-cap-c7a", ".i-cap-c7", C7);
  fadeOut(tl, q(root, ".i-cap-c7"), 0.35, C7 + 0.25 + 2.85);
  holdBeat(tl, 0.15);
}
