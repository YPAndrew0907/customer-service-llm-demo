import { useMemo } from "react";
import gsap from "gsap";
import type { Trace } from "../types/trace";
import { drawPath, fadeIn, fadeOut, holdBeat, pulse, tweenValue } from "../viz/anim";
import { Caption, Label, Scene, TokenChip, MONO_EM, monoWidth, tokenChipLayout, uiWidthEstimate } from "../viz/primitives";
import { MIN_NOTE_SIZE, MIN_NUMBER_SIZE, theme, tokenColor } from "../viz/theme";
import { useSceneTimeline } from "../viz/timeline";
import { L, visibleTokenIndices } from "./layout";
import { isFragment, isReadable, pieceBytes, pieceName, pieceView } from "./pieces";
import { S01_CAPTIONS, S01_CARRY, SENTENCE, SentenceText, sentenceLines, sentenceRestY, type SentenceLine } from "./S01Input";
import type { SceneProps } from "./types";

// ------------------------------------------------------------------ chip row (the state scene 3 starts from)

const CHIP_MAX = 24;
/** chip text carries no number but is the smallest text we read in this row: same floor as numbers */
const CHIP_MIN = MIN_NUMBER_SIZE;
/** clear space between the footprints (chip or id, whichever is wider) of neighbouring chips; the second only if the first does not fit */
const CHIP_GAPS = [10, 8] as const;
/** last resort when even CHIP_MIN without ids overflows the margins: shrink below the floor rather than run off the frame */
const CHIP_ABS_MIN = 10;

/**
 * The final row: visible tokens (visibleTokenIndices) at L.chipRowY, packed left to right by their
 * footprints (tokenChipLayout().footprint: chip or id, whichever is wider) with one constant gap, the
 * whole row centred between the margins. One chip size for all: the largest <= 24 at which the packed
 * row fits, with ids, at a gap of 10 (else 8). If even CHIP_MIN does not fit with ids, the row drops
 * its ids (`showIds` false) and sizes the chips alone. A folded row reserves a slot for the "…"
 * (one mono cell plus a gap) after shown[gapAfter]. `xs[k]` is the centre of shown[k]'s chip (and of
 * its id), `left[k]` its TokenChip x (left edge), `ellipsisX` the centre of the "…" (null when
 * nothing is hidden). Scenes 3, 4 and 6 draw the same row from this.
 */
export function chipRow(trace: Trace) {
  const T = trace.tokens.length;
  const { shown, hiddenCount, gapAfter } = visibleTokenIndices(T);
  const room = L.W - 2 * L.marginX;
  const lay = (i: number, size: number, ids: boolean) => tokenChipLayout({ ...pieceView(trace, i), size, id: ids ? trace.tokens[i].id : undefined });
  const ellW = (size: number) => MONO_EM * size;
  const rowW = (size: number, ids: boolean, gap: number) => {
    let w = shown.reduce((acc, i) => acc + lay(i, size, ids).footprint, 0) + Math.max(0, shown.length - 1) * gap;
    if (gapAfter !== null) w += ellW(size) + gap;
    return w;
  };
  const largest = (ids: boolean, gap: number, floor: number) => {
    let size = CHIP_MAX;
    while (size > floor && rowW(size, ids, gap) > room) size -= 0.5;
    return size;
  };
  // ids at a gap of 10, then 8; then no ids at 10, then 8; then (overflow guard) below the floor
  let pick: { size: number; ids: boolean; gap: number } | null = null;
  for (const ids of [true, false]) {
    for (const gap of CHIP_GAPS) {
      const size = largest(ids, gap, CHIP_MIN);
      if (rowW(size, ids, gap) <= room) {
        pick = { size, ids, gap };
        break;
      }
    }
    if (pick) break;
  }
  if (!pick) {
    const gap = CHIP_GAPS[CHIP_GAPS.length - 1];
    pick = { size: largest(false, gap, CHIP_ABS_MIN), ids: false, gap };
  }
  const { size, gap } = pick;
  const showIds = pick.ids;

  const xs: number[] = [];
  const left: number[] = [];
  let ellipsisX: number | null = null;
  let cursor = L.W / 2 - rowW(size, showIds, gap) / 2;
  shown.forEach((i, k) => {
    const g = lay(i, size, showIds);
    // the footprint is centred on the chip (ids are centred under it)
    xs.push(cursor + g.footprint / 2);
    left.push(cursor + g.footprint / 2 - g.w / 2);
    cursor += g.footprint + gap;
    if (k === gapAfter) {
      ellipsisX = cursor + ellW(size) / 2;
      cursor += ellW(size) + gap;
    }
  });
  return { size, shown, hiddenCount, gapAfter, xs, left, ellipsisX: ellipsisX as number | null, showIds };
}

// ------------------------------------------------------------------ the workbench (beats 1-3)

/** Where a chip's wrapper sits: its origin (left edge, centre line) and its scale. */
interface Place {
  x: number;
  y: number;
  s: number;
}

const r3 = (v: number) => Math.round(v * 1000) / 1000;
const tf = (p: Place) => `translate(${r3(p.x)} ${r3(p.y)}) scale(${r3(p.s)})`;
const lerp = (a: Place, b: Place, r: number): Place => ({ x: a.x + (b.x - a.x) * r, y: a.y + (b.y - a.y) * r, s: a.s + (b.s - a.s) * r });

/** gap between word groups on the workbench, in mono cells */
const WORD_GAP_CELLS = 0.9;
/** pieces of one word part by this much (viewBox px) */
const SPLIT_GAP = 10;
/** the last workbench line's ids must stay above this y (caption at 668) */
const BENCH_BOTTOM = 600;

interface Layout {
  T: number;
  chip: ReturnType<typeof chipRow>;
  lines: SentenceLine[];
  restY: number[];
  /** joined: the mono sentence exactly over the ui sentence (scene 1's last frame) */
  J: Place[];
  /** slid apart, pieces of one word still touching */
  A: Place[];
  /** pieces parted */
  B: Place[];
  /** final row; hidden tokens shrink into the ellipsis */
  F: Place[];
  hidden: boolean[];
  cuts: { ax: number; bx: number; y1: number; y2: number }[];
  benchSize: number;
}

/** Width of a piece's chip at `size` (its ␣ cell and byte mark included). */
function chipW(trace: Trace, i: number, size: number): number {
  return tokenChipLayout({ ...pieceView(trace, i), size }).w;
}

function buildLayout(trace: Trace): Layout {
  const T = trace.tokens.length;
  const chip = chipRow(trace);
  const c = chip.size;
  const lines = sentenceLines(trace);
  const restY = sentenceRestY(lines.length);

  // How far a token's id sticks out past its chip on each side, at bench size S (ids are centred).
  const overhang = (i: number, S: number) => {
    const g = tokenChipLayout({ ...pieceView(trace, i), size: c, id: trace.tokens[i].id });
    return (Math.max(0, g.idW - g.w) / 2) * (S / c);
  };
  // Space in front of piece j of unit g on the bench: parted pieces keep SPLIT_GAP, units a wider
  // gap; either grows if the ids that drop in under the two neighbours would touch.
  const gapBefore = (g: number[], j: number, prev: number | null, S: number, closed = false) => {
    if (prev === null) return 0;
    if (closed && j > 0) return 0;
    const ids = overhang(prev, S) + overhang(g[j], S) + 10;
    return Math.max(j > 0 ? SPLIT_GAP : WORD_GAP_CELLS * MONO_EM * S, ids);
  };
  const benchLineW = (groups: number[][], S: number, closed = false) => {
    let w = 0;
    let prev: number | null = null;
    for (const g of groups) {
      g.forEach((i, j) => {
        w += gapBefore(g, j, prev, S, closed) + chipW(trace, i, S);
        prev = i;
      });
    }
    return w;
  };
  // the stack of n bench lines fits above the caption at size S (a line's block: text above its centre ~0.5 S, the id below ~1.7 S)
  const pitchAt = (n: number, S: number) => (n > 1 ? Math.min(3.0 * S, (BENCH_BOTTOM - 1.7 * S - L.sentenceY) / (n - 1)) : 3.0 * S);
  const stackFits = (n: number, S: number) => pitchAt(n, S) >= 2.5 * S;
  // the units re-wrapped greedily at size S (a sentence cut into bytes is many times wider than the typed text)
  const rewrap = (S: number): number[][][] => {
    const out: number[][][] = [[]];
    let prev: number | null = null;
    let w = 0;
    for (const g of lines.flatMap((ln) => ln.groups)) {
      const gw = g.reduce((acc, i, j) => acc + gapBefore(g, j, j === 0 ? prev : g[j - 1], S) + chipW(trace, i, S), 0);
      if (out[out.length - 1].length && w + gw > SENTENCE.maxW) {
        out.push([]);
        prev = null;
        w = 0;
      }
      w += prev === null ? gw - gapBefore(g, 0, prev, S) : gw;
      out[out.length - 1].push(g);
      prev = g[g.length - 1];
    }
    return out;
  };
  // bench size: the rest size, smaller only if a parted line or the stack of lines does not fit. The
  // sentence's own lines, unless re-wrapping the units onto more lines keeps the pieces larger (a
  // sentence cut into bytes is many times wider than the typed text).
  const S_MIN = 14;
  const fitsAll = (b: number[][][], size: number) => b.every((ln) => benchLineW(ln, size) <= SENTENCE.maxW) && stackFits(b.length, size);
  const own = lines.map((ln) => ln.groups);
  let sOwn: number = SENTENCE.size;
  while (sOwn > S_MIN && !fitsAll(own, sOwn)) sOwn -= 0.5;
  let sWrap: number = SENTENCE.size;
  while (sWrap > S_MIN && !fitsAll(rewrap(sWrap), sWrap)) sWrap -= 0.5;
  let S: number = fitsAll(own, sOwn) && sOwn >= sWrap ? sOwn : sWrap;
  const bench: number[][][] = S === sOwn && fitsAll(own, sOwn) ? own : rewrap(S);
  const n = bench.length;
  let pitch = pitchAt(n, S);
  if (pitch < 2.5 * S) S = pitch / 2.5;
  const benchY = bench.map((_, k) => L.sentenceY + k * pitch);
  const sB = S / c;

  const J: Place[] = new Array(T);
  const A: Place[] = new Array(T);
  const B: Place[] = new Array(T);
  const cuts: Layout["cuts"] = [];

  // bench: B every piece parted; A units apart but their pieces still touching (each line centred)
  bench.forEach((groups, k) => {
    let cursor = L.W / 2 - benchLineW(groups, S) / 2;
    let cursorA = L.W / 2 - benchLineW(groups, S, true) / 2;
    let prev: number | null = null;
    groups.forEach((g) => {
      g.forEach((i, j) => {
        const gap = gapBefore(g, j, prev, S);
        cursor += gap;
        cursorA += gapBefore(g, j, prev, S, true);
        B[i] = { x: cursor, y: benchY[k], s: sB };
        A[i] = { x: cursorA, y: benchY[k], s: sB };
        if (j > 0) cuts.push({ ax: cursorA, bx: cursor - gap / 2, y1: benchY[k] - 0.72 * S, y2: benchY[k] + 0.72 * S });
        cursor += chipW(trace, i, S);
        cursorA += chipW(trace, i, S);
        prev = i;
      });
    });
  });
  // joined: the mono sentence at the rest size exactly over the ui sentence (scene 1's last frame); a
  // piece's ␣ cell stands where the space was, the pieces of one character stack on that character
  const sJ = SENTENCE.size / c;
  const cellJ = MONO_EM * SENTENCE.size;
  lines.forEach((line, k) => {
    const printed = line.words.join("");
    let x = L.W / 2 - monoWidth(printed, SENTENCE.size) / 2;
    line.groups.forEach((g, u) => {
      const word = line.words[u];
      const first = trace.tokens[g[0]];
      if (first.is_special) return;
      const spacePrinted = word.startsWith(" ");
      const fragmentary = g.some((i) => pieceView(trace, i).mark !== undefined);
      if (fragmentary) {
        // all the pieces of the character at its place; the ␣ cell (if any) hangs left when no space is printed
        g.forEach((i) => { J[i] = { x: x + (spacePrinted ? 0 : -(first.leading_space ? cellJ : 0)), y: restY[k], s: sJ }; });
        x += monoWidth(word, SENTENCE.size);
        return;
      }
      g.forEach((i, j) => {
        const t = trace.tokens[i];
        const lead = j === 0 && t.leading_space;
        J[i] = { x: x - (lead && !spacePrinted ? cellJ : 0), y: restY[k], s: sJ };
        x += monoWidth((lead && spacePrinted ? " " : "") + t.text, SENTENCE.size);
      });
    });
  });
  // specials print nothing in the sentence: they appear in place on the workbench
  trace.tokens.forEach((t, i) => {
    if (!J[i]) J[i] = B[i];
  });

  const hidden = trace.tokens.map(() => true);
  const F: Place[] = new Array(T);
  chip.shown.forEach((i, k) => {
    hidden[i] = false;
    F[i] = { x: chip.left[k], y: L.chipRowY, s: 1 };
  });
  trace.tokens.forEach((t, i) => {
    if (!hidden[i]) return;
    const w = chipW(trace, i, c);
    const s = 0.2;
    F[i] = { x: (chip.ellipsisX ?? L.W / 2) - (w * s) / 2, y: L.chipRowY, s };
  });

  return { T, chip, lines, restY, J, A, B, F, hidden, cuts, benchSize: S };
}

// ------------------------------------------------------------------ captions (every number from the trace)

/** A piece the byte-level pre-tokenizer always splits off: an ASCII-apostrophe contraction. */
const CONTRACTION = /^'(s|t|re|ve|m|ll|d)$/i;
/** A piece with no letter or digit: punctuation, always split off from the word before it. */
const isPunct = (text: string) => !/[\p{L}\p{N}]/u.test(text);

type SplitKind = "subword" | "contraction" | "punct" | "bytes";

/** Why a multi-piece unit was cut: a character cut into its bytes, else a genuine sub-word split wins over the always-split kinds. */
function splitKind(trace: Trace, g: number[]): SplitKind {
  if (g.every((i) => isFragment(trace.tokens[i]))) return "bytes";
  const rest = g.slice(1).map((i) => trace.tokens[i].text);
  if (rest.some((t) => !CONTRACTION.test(t) && !isPunct(t))) return "subword";
  if (rest.some((t) => CONTRACTION.test(t))) return "contraction";
  return "punct";
}

/** Scene 2's last caption; scene 3 can open on it and fade it out, as scene 2 does with scene 1's. */
export function s02LastCaption(trace: Trace): string {
  return `These ${trace.tokens.length} ids are all the model receives.`;
}

/**
 * The count note top-right in scene 2's last frame (L.W - L.marginX, L.formulaY, 17 units, textDim, anchor end).
 * Only a folded row has one: otherwise the last caption already gives the count.
 */
export function s02CountLabel(trace: Trace): string | null {
  const T = trace.tokens.length;
  const { hiddenCount } = visibleTokenIndices(T);
  return hiddenCount > 0 ? `${T} tokens; ${hiddenCount} hidden as …` : null;
}

const fits1 = (text: string) => uiWidthEstimate(text, theme.size.caption) <= SENTENCE.maxW;

function buildCaptions(trace: Trace, lay: Layout) {
  const vocab = trace.model.vocab.toLocaleString("en-US");
  const caps: { key: string; lines: string[] }[] = [
    // one beat, two lines: the ␣ marks appear while the pieces slide apart
    { key: "list", lines: [`The encoder cuts the text into pieces (tokens) from a fixed list of ${vocab}.`, "A piece keeps the space in front of it, shown as ␣."] },
  ];
  const quoted = (g: number[]) => g.map((i) => pieceName(trace, i)).join(" + ");
  const splits = lay.lines.flatMap((ln) => ln.groups).filter((g) => g.length > 1 && !trace.tokens[g[0]].is_special);
  const of = (kind: SplitKind) => splits.find((g) => splitKind(trace, g) === kind);
  const sub = of("subword");
  const byt = of("bytes");
  const con = of("contraction");
  const pun = of("punct");
  let cut: string | null = null;
  if (sub) {
    const word = sub.map((i) => trace.tokens[i].text).join("");
    cut = `“${word}” is not in the list, so it is cut into ${quoted(sub)}.`;
    if (!fits1(cut)) cut = `“${word}” is not in the list, so it is cut into ${sub.length} pieces.`;
  } else if (byt) {
    // a character the list does not have: its UTF-8 bytes, cut into pieces (the marks say which piece of how many)
    const v = pieceView(trace, byt[0]);
    const nBytes = byt.reduce((acc, i) => acc + pieceBytes(trace.tokens[i].piece).length, 0) - (trace.tokens[byt[0]].leading_space ? 1 : 0);
    const marks = byt.map((_, j) => `${j + 1}/${byt.length}`).join(byt.length === 2 ? " and " : ", ");
    cut = `“${v.text}” is not in the list, so its ${nBytes} bytes are cut into ${byt.length} pieces (marked ${marks}).`;
    if (!fits1(cut)) cut = `“${v.text}” is not in the list, so its ${nBytes} bytes are cut into ${byt.length} pieces.`;
  } else if (con) {
    cut = `A contraction always gets its own pieces: ${quoted(con)}.`;
    const both = pun ? `Contractions and punctuation always get their own pieces: ${quoted(con)}, ${quoted(pun)}.` : null;
    if (both && fits1(both)) cut = both;
  } else if (pun) {
    cut = `Punctuation always gets its own piece: ${quoted(pun)}.`;
  }
  if (cut) caps.push({ key: "cut", lines: [cut] });
  caps.push({ key: "id", lines: ["Each piece gets a number: its id (its place in the list)."] });
  // two readable pieces to compare ids by: lettered ones first; a caption never quotes a byte piece
  const pieces = trace.tokens.filter(isReadable);
  const lettered = pieces.filter((t) => /\p{L}/u.test(t.text));
  const words = lettered.length >= 2 ? lettered : pieces;
  let hi = words[0];
  let lo = words[0];
  for (const t of words) {
    if (t.id > hi.id) hi = t;
    if (t.id < lo.id) lo = t;
  }
  const pair = hi && lo && hi.id !== lo.id ? { hi: hi.index, lo: lo.index } : null;
  let names = "An id is only a name: a bigger id is not a bigger or better piece.";
  if (pair) {
    names = `An id is only a name: ${hi.id} (${pieceName(trace, hi.index)}) is not bigger or better than ${lo.id} (${pieceName(trace, lo.index)}).`;
    if (!fits1(names)) names = `An id is only a name: ${hi.id} is not bigger or better than ${lo.id}.`;
  }
  caps.push({ key: "names", lines: [names] });
  caps.push({ key: "row", lines: [s02LastCaption(trace)] });
  return { caps, pair, hasSplit: splits.length > 0 };
}

// ------------------------------------------------------------------ scene

/**
 * Every caption is on screen (from the start of its fade-in to the start of its fade-out) at least
 * this long at 1x; it is fully opaque for CAPTION_HOLD - CAP_IN of that.
 */
const CAPTION_HOLD = 3.0;
const CAP_OUT = 0.2;
const CAP_IN = 0.3;
const CAP_LAG = 0.1;
/** the count note: an annotation, above the MIN_NOTE_SIZE floor */
const COUNT_SIZE = Math.max(MIN_NOTE_SIZE, 17);
/** pitch of a two-line caption */
const CAP_LINE = 1.3 * theme.size.caption;

export default function S02Tokenize({ trace, controls }: SceneProps) {
  const lay = useMemo(() => buildLayout(trace), [trace]);
  const { caps, pair, hasSplit } = useMemo(() => buildCaptions(trace, lay), [trace, lay]);
  const c = lay.chip.size;

  const ref = useSceneTimeline(
    (tl, root) => {
      const q = <E extends Element = SVGGraphicsElement>(sel: string) => Array.from(root.querySelectorAll<E>(sel)) as E[];
      const cap = (key: string) => root.querySelector<SVGGElement>(`.s02-cap[data-key="${key}"]`);
      const wraps = q<SVGGElement>(".tk");
      const byIndex = (i: number) => wraps.find((w) => Number(w.dataset.index) === i)!;
      const tokens = trace.tokens;
      const words = tokens.filter((t) => !t.is_special).map((t) => byIndex(t.index));
      const specials = tokens.filter((t) => t.is_special).map((t) => byIndex(t.index));
      const st = Math.min(0.04, 0.7 / Math.max(tokens.length, 1));

      // start: scene 1's last frame (the ui sentence and its last caption); the mono chips wait at J, hidden
      wraps.forEach((w) => w.setAttribute("transform", tf(lay.J[Number(w.dataset.index)])));
      const place = (w: SVGGElement, from: Place, to: Place, dur: number, pos: gsap.Position) =>
        tweenValue(tl, 0, 1, (r) => w.setAttribute("transform", tf(lerp(from, to, r))), { dur, pos });

      // Captions cross-fade; a caption that has not yet been on screen for CAPTION_HOLD pushes the next
      // one (and everything placed relative to it) later. Scene 1's caption is already up.
      let current = "s01";
      let shownAt = -Infinity;
      const say = (key: string, pos: gsap.Position) => {
        const el = cap(key);
        if (!el) return;
        const label = `cap-${key}`;
        tl.addLabel(label, pos);
        if (tl.labels[label] < shownAt + CAPTION_HOLD) tl.addLabel(label, shownAt + CAPTION_HOLD);
        fadeOut(tl, cap(current), CAP_OUT, label);
        fadeIn(tl, el, CAP_IN, `${label}+=${CAP_LAG}`);
        shownAt = tl.labels[label] + CAP_LAG;
        current = key;
      };

      // ---- beat 1: the prose becomes pieces, words slide apart, spaces become visible
      tl.addLabel("b1", S01_CARRY);
      // the prose is re-set as pieces: out, then in (overlapping glyphs of two fonts read as noise)
      fadeOut(tl, q(".s-line"), 0.3, "b1");
      fadeIn(tl, words, 0.35, "b1+=0.22");
      say("list", "b1");
      tl.addLabel("apart", "b1+=0.6");
      words.forEach((w, k) => {
        const i = Number(w.dataset.index);
        place(w, lay.J[i], lay.A[i], 0.9, `apart+=${k * st * 0.5}`);
      });
      fadeIn(tl, q(".chip-space"), 0.4, "apart+=0.7", st);

      // ---- beat 2: words made of several pieces are cut
      if (hasSplit) {
        say("cut", ">");
        tl.addLabel("cut", "cap-cut+=0.1");
        const cutEls = q<SVGLineElement>(".s02-cut");
        cutEls.forEach((el, k) => drawPath(tl, el, 0.35, `cut+=${k * 0.12}`));
        tl.addLabel("part", `cut+=${0.4 + cutEls.length * 0.12}`);
        words.forEach((w) => {
          const i = Number(w.dataset.index);
          place(w, lay.A[i], lay.B[i], 0.5, "part");
        });
        cutEls.forEach((el, k) => tl.to(el, { x: lay.cuts[k].bx - lay.cuts[k].ax, duration: 0.5, ease: theme.ease.inOut }, "part"));
        holdBeat(tl, 0.9);
        fadeOut(tl, cutEls, 0.3, ">");
      }

      // ---- beat 3: each piece becomes a chip with its id; <s> and </s> join at the ends
      say("id", ">");
      tl.addLabel("chips", "cap-id+=0.2");
      fadeIn(tl, specials, 0.5, "chips");
      q<SVGLineElement>(".chip-underline").forEach((u, k) => drawPath(tl, u, 0.35, `chips+=${0.2 + k * st}`));
      const ids = q<SVGTextElement>(".chip-id");
      tl.addLabel("ids", `chips+=${0.5 + tokens.length * st * 0.5}`);
      ids.forEach((el, k) => {
        fadeIn(tl, el, 0.3, `ids+=${k * st}`);
        tl.fromTo(el, { y: -10 }, { y: 0, duration: 0.35, ease: theme.ease.out }, `ids+=${k * st}`);
      });
      say("names", ">");
      if (pair) {
        const hiId = byIndex(pair.hi).querySelector(".chip-id");
        const loId = byIndex(pair.lo).querySelector(".chip-id");
        pulse(tl, [hiId, loId].filter((e): e is Element => Boolean(e)), "cap-names+=0.5", 1.25);
      }

      // ---- beat 4: settle on the row scene 3 starts from; hidden tokens shrink into the ellipsis
      say("row", ">");
      tl.addLabel("settle", "cap-row");
      wraps.forEach((w, k) => {
        const i = Number(w.dataset.index);
        const at = k * st * 0.4;
        place(w, lay.B[i], lay.F[i], 1.0, `settle+=${at}`);
        // visible all the way down to the ellipsis, gone only as it arrives
        if (lay.hidden[i]) fadeOut(tl, w, 0.3, `settle+=${at + 0.75}`);
      });
      if (!lay.chip.showIds) fadeOut(tl, q(".tk .chip-id"), 0.4, "settle");
      fadeIn(tl, root.querySelector(".s02-ellipsis"), 0.4, "settle+=0.8");
      fadeIn(tl, root.querySelector(".s02-count"), 0.5, "settle+=1.0");
      const end = shownAt + CAPTION_HOLD;
      if (tl.duration() < end) holdBeat(tl, end - tl.duration());
    },
    [trace],
    controls,
  );

  const count = s02CountLabel(trace);

  return (
    <Scene ref={ref} aria-label="Tokenize">
      <SentenceText lines={lay.lines} ys={lay.restY} size={SENTENCE.size} cut={trace.input.truncated} />
      {trace.tokens.map((t, i) => (
        <g key={i} className="tk" data-index={i} transform={tf(lay.J[i])}>
          <TokenChip x={0} y={0} {...pieceView(trace, i)} color={tokenColor(i, t.is_special)} special={t.is_special} size={c} id={t.id} />
        </g>
      ))}
      {lay.cuts.map((k, i) => (
        <line key={i} className="s02-cut" x1={k.ax} x2={k.ax} y1={k.y1} y2={k.y2} stroke={theme.text} strokeWidth={2} />
      ))}
      {lay.chip.ellipsisX !== null && (
        <Label className="s02-ellipsis" x={lay.chip.ellipsisX} y={L.chipRowY} text="…" mono size={c} color={theme.textDim} />
      )}
      {count && <Label className="s02-count" x={L.W - L.marginX} y={L.formulaY} text={count} anchor="end" size={COUNT_SIZE} color={theme.textDim} />}
      {/* scene 1's last caption, up in the first frame, fades as the first caption here comes in */}
      <Caption className="s02-cap" data-key="s01" text={S01_CAPTIONS[1]} y={L.captionY} />
      {caps.map((k) => (
        <g key={k.key} className="s02-cap" data-key={k.key}>
          {k.lines.map((line, j) => (
            <Caption key={j} text={line} y={L.captionY + (j - (k.lines.length - 1) / 2) * CAP_LINE} />
          ))}
        </g>
      ))}
    </Scene>
  );
}
