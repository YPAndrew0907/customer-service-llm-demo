// Simple mode, stage 1: words to numbers (slide 3's picture). The sentence splits into its word
// pieces, each piece gets its id, and each id picks one row of the table E: its first 4 numbers
// settle beside the piece, one line per piece (Word | id | first 4 numbers). The last frame is
// stage 2's first frame, so the list geometry lives here and stage 2 imports it.
// Every number comes from the trace: tokens[].id, embedding.word[t].first, embedding.E_shape.
import gsap from "gsap";
import { useMemo } from "react";
import type { Trace } from "../../types/trace";
import { drawPath, fadeIn, fadeOut, moveTo } from "../../viz/anim";
import { cls, Label, MONO, monoWidth, NUM_STYLE, Scene, TokenChip, tokenChipLayout, uiWidthEstimate } from "../../viz/primitives";
import { theme, tokenColor } from "../../viz/theme";
import { useSceneTimeline } from "../../viz/timeline";
import { L, visibleTokenIndices } from "../layout";
import { charsRead, hasFragments, pieceView, wrapUnits } from "../pieces";
import type { SceneProps } from "../types";
import { Captions, capSwap, CW, DIMS, FOLD_SIZE, foldText, holdUntil, moreText, NumRow, numRowLayout, q, qa, ROW_H, SZ, thousands } from "./common";

// ------------------------------------------------------------------ the list (stage 1's end, stage 2's start)

export type ListLine = { kind: "tok"; i: number; y: number } | { kind: "fold"; hidden: number; y: number };

const LIST_TOP = 104;
const LINE_H = 50;
const GAP_ID = 28;
const GAP_ROW = 36;
const CHIP_COL_MAX = 240;

/** Width of a piece's chip (its ␣ cell and byte mark included) at `size`. */
export const pieceW = (trace: Trace, i: number, size: number) => tokenChipLayout({ ...pieceView(trace, i), size }).w;

/**
 * Where every piece, id and row sits in the "Word | id | first 4 numbers" list, centred in the frame.
 * Long inputs fold their middle into one "… n more" line (visibleTokenIndices(T, 6)).
 */
export function wordList(trace: Trace) {
  const T = trace.tokens.length;
  const vis = visibleTokenIndices(T, 6);
  const lines: ListLine[] = [];
  vis.shown.forEach((i, k) => {
    lines.push({ kind: "tok", i, y: 0 });
    if (vis.gapAfter === k) lines.push({ kind: "fold", hidden: vis.hiddenCount, y: 0 });
  });
  lines.forEach((ln, k) => (ln.y = LIST_TOP + k * LINE_H));

  // piece column: chips at the text size unless the longest shown piece needs less
  const widest = Math.max(...vis.shown.map((i) => pieceW(trace, i, SZ.text)));
  const chipSize = widest > CHIP_COL_MAX ? Math.max(16, Math.floor((SZ.text * CHIP_COL_MAX) / widest)) : SZ.text;
  const chipColW = Math.max(
    vis.hiddenCount ? uiWidthEstimate(foldText(vis.hiddenCount), FOLD_SIZE) : 0,
    ...vis.shown.map((i) => pieceW(trace, i, chipSize)),
  );
  const idW = Math.max(...vis.shown.map((i) => String(trace.tokens[i].id).length)) * CW;
  const more = moreText(trace);
  const row = numRowLayout(more);
  const blockW = chipColW + GAP_ID + idW + GAP_ROW + row.w;
  const x0 = Math.round((L.W - blockW) / 2);
  const chipX = x0;
  const idRight = x0 + chipColW + GAP_ID + idW;
  const rowX = idRight + GAP_ROW;
  const lineOf = (i: number) => lines.find((ln) => ln.kind === "tok" && ln.i === i)!;
  return { T, vis, lines, chipSize, chipColW, idW, more, row, blockW, x0, chipX, idRight, rowX, lineOf, bottom: lines[lines.length - 1].y };
}

export type WordList = ReturnType<typeof wordList>;

/** The list as stage 1 leaves it: pieces, ids and their rows (3 decimals, blue). Classes for stage 2's timeline. */
export function WordListFrame({ trace, w, prefix }: { trace: Trace; w: WordList; prefix: string }) {
  return (
    <g className={`${prefix}-list`}>
      {w.lines.map((ln) => {
        if (ln.kind === "fold") {
          return <Label key="fold" className={`${prefix}-fold`} x={w.chipX} y={ln.y} text={foldText(ln.hidden)} size={FOLD_SIZE} color={theme.textDim} anchor="start" />;
        }
        const t = trace.tokens[ln.i];
        return (
          <g key={ln.i} className={`${prefix}-line`} data-index={ln.i} data-special={t.is_special ? 1 : 0}>
            <TokenChip className={`${prefix}-chip`} x={w.chipX} y={ln.y} {...pieceView(trace, ln.i)} special={t.is_special} color={tokenColor(ln.i, t.is_special)} size={w.chipSize} />
            <Label className={`${prefix}-id`} x={w.idRight} y={ln.y} text={String(t.id)} mono size={SZ.text} anchor="end" color={t.is_special ? theme.textDim : theme.text} />
            <NumRow className={`${prefix}-row`} data-index={ln.i} x={w.rowX} y={ln.y} values={trace.embedding.word[ln.i].first} digits={3} color={t.is_special ? theme.textDim : theme.blue} more={w.more} />
          </g>
        );
      })}
    </g>
  );
}

// ------------------------------------------------------------------ stage 1 model

const SENT_Y = 300;
const SENT_MAX_W = L.W - 2 * L.marginX;
const ROW_GAP = 34; // between chips in the split row
const ID_DY = 50; // ids under the chips in the split row
const TABLE = { x: 64, y: 140, w: 112, h: 360 } as const;

function stage1(trace: Trace) {
  const w = wordList(trace);
  const toks = trace.tokens;
  const pw = (i: number, size: number) => pieceW(trace, i, size);

  // the sentence as typed, in the mono font, wrapped at word boundaries into at most 3 lines, as large
  // as fits (36 at most, 16 at least); a word wider than a line breaks between its characters. The
  // pieces wait under it: a readable piece exactly over its letters (the chips read like the text), the
  // pieces of a character cut into bytes stacked on that character.
  let sentSize: number = SZ.big;
  let sentLines: { text: string; units: { tokens: number[]; text: string }[] }[] = [];
  for (;;) {
    const size = sentSize;
    sentLines = wrapUnits(trace, (t) => monoWidth(t, size) <= SENT_MAX_W)
      .map((line) => ({ text: line.map((u) => u.text).join(""), units: line.map((u) => ({ tokens: u.unit.tokens, text: u.text })) }))
      .filter((line) => line.text.length > 0);
    if (sentLines.length <= 3 || sentSize <= 16) break;
    sentSize -= 1;
  }
  const sentPitch = sentSize * 1.5;
  const sentPos = new Map<number, [number, number]>();
  const cellS = 0.6 * sentSize;
  sentLines.forEach((ln, r) => {
    let x = L.W / 2 - monoWidth(ln.text, sentSize) / 2;
    const y = SENT_Y + (r - (sentLines.length - 1) / 2) * sentPitch;
    for (const u of ln.units) {
      const first = toks[u.tokens[0]];
      if (first.is_special) continue;
      const spacePrinted = u.text.startsWith(" ");
      if (u.tokens.some((i) => pieceView(trace, i).mark)) {
        for (const i of u.tokens) sentPos.set(i, [x - (first.leading_space && !spacePrinted ? cellS : 0), y]);
        x += monoWidth(u.text, sentSize);
        continue;
      }
      u.tokens.forEach((i, j) => {
        const lead = j === 0 && first.leading_space;
        sentPos.set(i, [x - (lead && !spacePrinted ? cellS : 0), y]);
        x += monoWidth((lead && spacePrinted ? " " : "") + toks[i].text, sentSize);
      });
    }
  });
  // a piece the typed sentence does not show (its bytes never completed before the cut) waits at the end of the last line
  const lastLine = sentLines[sentLines.length - 1];
  const endX = L.W / 2 + (lastLine ? monoWidth(lastLine.text, sentSize) / 2 : 0);
  const endY = SENT_Y + ((sentLines.length - 1) / 2) * sentPitch;
  toks.forEach((t) => { if (!t.is_special && !sentPos.has(t.index)) sentPos.set(t.index, [endX, endY]); });
  const sentBottom = endY + sentSize / 2;

  // the split row: the shown pieces (specials included) with gaps, plus the fold slot
  type Slot = { kind: "chip"; i: number; w: number } | { kind: "fold"; w: number };
  const fold = foldText(w.vis.hiddenCount);
  const foldW = uiWidthEstimate(fold, FOLD_SIZE);
  const slotsAt = (size: number) => {
    const s: Slot[] = [];
    w.vis.shown.forEach((i, k) => {
      // a slot is as wide as its piece or its id, whichever is wider, so ids never collide
      s.push({ kind: "chip", i, w: Math.max(pw(i, size), String(toks[i].id).length * CW) });
      if (w.vis.gapAfter === k) s.push({ kind: "fold", w: foldW });
    });
    return s;
  };
  let rowSize: number = SZ.big;
  let slots = slotsAt(rowSize);
  const total = (s: Slot[]) => s.reduce((a, b) => a + b.w, 0) + ROW_GAP * (s.length - 1);
  while (total(slots) > SENT_MAX_W && rowSize > 16) slots = slotsAt(--rowSize);
  let cx = L.W / 2 - total(slots) / 2;
  const rowPos = new Map<number, [number, number]>(); // left edge of the piece
  const rowCx = new Map<number, number>(); // centre of the slot (piece and id share it)
  let foldPos: [number, number] = [L.W / 2, SENT_Y];
  for (const s of slots) {
    if (s.kind === "chip") {
      rowPos.set(s.i, [cx + (s.w - pw(s.i, rowSize)) / 2, SENT_Y]);
      rowCx.set(s.i, cx + s.w / 2);
    } else foldPos = [cx, SENT_Y];
    cx += s.w + ROW_GAP;
  }
  const foldCx = foldPos[0] + foldW / 2;

  // while the table is on screen the list stands right of it; afterwards it slides to the centre
  const dx = Math.max(0, TABLE.x + TABLE.w + 72 - w.x0);
  const nRows = trace.embedding.E_shape[0];
  const bandY = (id: number) => TABLE.y + (Math.min(id, nRows - 1) / nRows) * TABLE.h;

  const tf = (x: number, y: number, s: number) => `translate(${x.toFixed(2)} ${y.toFixed(2)}) scale(${s.toFixed(4)})`;
  return {
    w, sentSize, sentPos, sentBottom, rowSize, rowPos, rowCx, foldPos, foldCx, fold, dx, bandY, nRows, tf, pw,
    sentLines, sentPitch,
    truncNote: trace.input.truncated ? `The model reads only the first ${trace.tokens.length} pieces of this message (${charsRead(trace).read} of ${charsRead(trace).total} characters).` : null,
    caps: {
      c1: hasFragments(trace)
        ? [
            "A computer cannot read words, only numbers. So each piece gets an id number:",
            `its place in a list of ${thousands(nRows)}; a character not in it is cut into 2 or 3 byte pieces (1/2, 2/2).`,
          ]
        : `A computer cannot read words, only numbers. So each piece gets an id number: its place in a list of ${thousands(nRows)}.`,
      c2: `Each id picks one row of a big table: the word's vector, ${trace.model.hidden} numbers (first ${DIMS} shown).`,
    },
  };
}

type Stage1 = ReturnType<typeof stage1>;

// ------------------------------------------------------------------ stage 1 timeline

function build(tl: gsap.core.Timeline, root: SVGSVGElement, m: Stage1, trace: Trace) {
  const { w } = m;
  const toks = trace.tokens;
  const shown = new Set(w.vis.shown);
  const chipG = (i: number) => q(root, `.t1-chipmove[data-index="${i}"]`);
  const s = (size: number) => size / w.chipSize;
  const ease = theme.ease.inOut;

  // ---- 1. the sentence splits into its pieces; <s> and </s> join at the ends
  const split = 0.5;
  fadeOut(tl, qa(root, ".t1-sent"), 0.25, split);
  for (const t of toks) {
    if (t.is_special) continue;
    const g = chipG(t.index);
    if (shown.has(t.index)) {
      const [x, y] = m.rowPos.get(t.index)!;
      fadeIn(tl, g, 0.35, split + 0.15);
      tl.to(g, { attr: { transform: m.tf(x - m.dx, y, s(m.rowSize)) }, duration: 1.0, ease }, split);
    } else {
      // a folded piece shows briefly, heads for the "… n more" slot and is gone before the pieces bunch up there
      const [, y] = m.sentPos.get(t.index)!;
      fadeIn(tl, g, 0.2, split + 0.15);
      tl.to(g, { attr: { transform: m.tf(m.foldCx - m.dx - m.pw(t.index, m.rowSize) / 2, (y + SENT_Y) / 2, s(m.rowSize)) }, duration: 1.0, ease }, split);
      fadeOut(tl, g, 0.3, split + 0.45);
    }
  }
  fadeIn(tl, qa(root, ".t1-chipmove .chip-space"), 0.4, split + 0.3);
  qa<SVGGeometryElement>(root, ".t1-chipmove .chip-underline").forEach((u) => drawPath(tl, u, 0.5, split + 0.7));
  fadeIn(tl, qa(root, ".t1-special"), 0.5, split + 0.7);
  fadeIn(tl, qa(root, ".t1-foldmove"), 0.4, split + 0.8);

  // ---- 2. every piece gets its id
  capSwap(tl, null, q(root, ".c1"), 1.5);
  qa(root, ".t1-idmove").forEach((el, k) => fadeIn(tl, el, 0.4, 2.0 + k * 0.08));

  // ---- 3. the pieces line up, one per line (the ids step aside and return in their own column);
  //         the table stands at the left
  const lineUp = 4.3;
  const ids = qa(root, ".t1-idmove");
  fadeOut(tl, ids, 0.3, lineUp);
  if (m.truncNote) fadeOut(tl, q(root, ".t1-trunc"), 0.3, lineUp);
  let k = 0;
  for (const ln of w.lines) {
    const at = lineUp + 0.1 + k++ * 0.05;
    if (ln.kind === "fold") {
      tl.to(q(root, ".t1-foldmove"), { attr: { transform: m.tf(w.chipX, ln.y, 1) }, duration: 1.1, ease }, at);
      continue;
    }
    tl.to(chipG(ln.i), { attr: { transform: m.tf(w.chipX, ln.y, 1) }, duration: 1.1, ease }, at);
    tl.set(q(root, `.t1-idmove[data-index="${ln.i}"]`), { attr: { transform: m.tf(w.idRight, ln.y, 1) } }, lineUp + 0.35);
  }
  const landed = lineUp + 0.1 + (k - 1) * 0.05 + 1.1;
  fadeIn(tl, ids, 0.4, landed - 0.2);
  drawPath(tl, q<SVGGeometryElement>(root, ".t1-table-box"), 0.6, lineUp + 0.5);
  fadeIn(tl, qa(root, ".t1-table-rule"), 0.4, lineUp + 0.8);
  fadeIn(tl, qa(root, ".t1-table-label"), 0.4, lineUp + 0.9);

  // ---- 4. each id picks its row; the row slides out of the table to its line
  const c2 = Math.max(6.2, landed + 0.3);
  capSwap(tl, q(root, ".c1"), q(root, ".c2"), c2);
  const rowsAt = c2 + 0.5;
  const step = 0.5;
  w.lines.filter((ln) => ln.kind === "tok").forEach((ln, k) => {
    if (ln.kind !== "tok") return;
    const at = rowsAt + k * step;
    const band = q(root, `.t1-band[data-index="${ln.i}"]`);
    const slab = q(root, `.t1-slab[data-index="${ln.i}"]`);
    const row = q(root, `.t1-row[data-index="${ln.i}"]`);
    fadeIn(tl, band, 0.2, at);
    fadeIn(tl, slab, 0.15, at + 0.1);
    tl.to(slab, {
      attr: { x: w.rowX + m.dx, y: ln.y - ROW_H / 2, width: w.row.w, height: ROW_H },
      duration: 0.7, ease,
    }, at + 0.15);
    fadeIn(tl, row, 0.3, at + 0.75);
    fadeOut(tl, slab, 0.3, at + 0.8);
    fadeOut(tl, band, 0.3, at + 0.8);
  });
  const rowsEnd = rowsAt + (w.vis.shown.length - 1) * step + 1.1;

  // ---- 5. the table leaves; the list takes the middle of the frame (stage 2 starts here)
  const out = rowsEnd + 0.3;
  fadeOut(tl, qa(root, ".t1-table-box, .t1-table-rule, .t1-table-label"), 0.5, out);
  if (m.dx > 0) moveTo(tl, q(root, ".t1-list"), { x: 0, y: 0 }, 1.0, out + 0.2);
  holdUntil(tl, Math.max(out + 2.2, c2 + 0.3 + 4.5)); // the second caption stays at least 4.5 s
}

// ------------------------------------------------------------------ scene

export default function T01Words({ trace, controls }: SceneProps) {
  const m = useMemo(() => stage1(trace), [trace]);
  const ref = useSceneTimeline((tl, root) => build(tl, root, m, trace), [m], controls);
  const { w } = m;
  const toks = trace.tokens;
  const sc = (size: number) => size / w.chipSize;
  return (
    <Scene ref={ref} aria-label="Words to numbers">
      {/* the table E: 50,265 rows of 768 numbers, drawn as an outline (its numbers are not shown) */}
      <rect className="t1-table-box" x={TABLE.x} y={TABLE.y} width={TABLE.w} height={TABLE.h} fill="none" stroke={theme.textDim} strokeWidth={2} />
      {Array.from({ length: 11 }, (_, k) => (
        <line key={k} className="t1-table-rule" x1={TABLE.x + 1} x2={TABLE.x + TABLE.w - 1} y1={TABLE.y + ((k + 1) * TABLE.h) / 12} y2={TABLE.y + ((k + 1) * TABLE.h) / 12} stroke={theme.grid} strokeWidth={1} style={{ opacity: 0 }} />
      ))}
      <Label className="t1-table-label" x={TABLE.x + TABLE.w / 2} y={TABLE.y - 30} text="table E" size={SZ.text} />
      <Label className="t1-table-label" x={TABLE.x + TABLE.w / 2} y={TABLE.y + TABLE.h + 28} text={`${thousands(m.nRows)} rows`} size={SZ.note} color={theme.textDim} />
      <Label className="t1-table-label" x={TABLE.x + TABLE.w / 2} y={TABLE.y + TABLE.h + 52} text={`${trace.embedding.E_shape[1]} numbers each`} size={SZ.note} color={theme.textDim} />
      {w.lines.map((ln) =>
        ln.kind === "tok" ? (
          <g key={ln.i}>
            <rect className="t1-band" data-index={ln.i} x={TABLE.x} y={m.bandY(toks[ln.i].id) - 1.5} width={TABLE.w} height={3} fill={tokenColor(ln.i, toks[ln.i].is_special)} />
            <rect className="t1-slab" data-index={ln.i} x={TABLE.x} y={m.bandY(toks[ln.i].id) - 1.5} width={TABLE.w} height={3} fill={tokenColor(ln.i, toks[ln.i].is_special)} fillOpacity={0.3} />
          </g>
        ) : null,
      )}

      {m.truncNote && <Label className="t1-trunc" x={L.W / 2} y={m.sentBottom + 120} text={m.truncNote} size={SZ.note} color={theme.textDim} />}

      {/* the sentence as typed; it gives way to its pieces at the split */}
      {m.sentLines.map((ln, r) => (
        <text key={r} className="t1-sent" x={L.W / 2} y={SENT_Y + (r - (m.sentLines.length - 1) / 2) * m.sentPitch} textAnchor="middle" dominantBaseline="central" fontFamily={MONO} fontSize={m.sentSize} fill={theme.text} style={{ ...NUM_STYLE, whiteSpace: "pre" }}>
          {ln.text}{trace.input.truncated && r === m.sentLines.length - 1 ? "…" : ""}
        </text>
      ))}

      <g className="t1-list" transform={`translate(${m.dx} 0)`}>
        {/* the pieces: drawn once, moved sentence -> split row -> list line */}
        {toks.map((t) => {
          const i = t.index;
          let at: [number, number];
          let size: number;
          if (t.is_special) {
            if (!w.vis.shown.includes(i)) return null;
            at = m.rowPos.get(i)!;
            size = m.rowSize;
          } else {
            at = m.sentPos.get(i)!;
            size = m.sentSize;
          }
          return (
            <g key={i} className={cls("t1-chipmove", t.is_special && "t1-special")} data-index={i} transform={m.tf(at[0] - m.dx, at[1], sc(size))}>
              <TokenChip x={0} y={0} {...pieceView(trace, i)} special={t.is_special} color={tokenColor(i, t.is_special)} size={w.chipSize} />
            </g>
          );
        })}
        {w.vis.hiddenCount > 0 && (
          <g className="t1-foldmove" transform={m.tf(m.foldPos[0] - m.dx, m.foldPos[1], 1)}>
            <Label x={0} y={0} text={m.fold} size={FOLD_SIZE} color={theme.textDim} anchor="start" />
          </g>
        )}
        {/* the ids: under the pieces first, then in their own column */}
        {w.vis.shown.map((i) => {
          const t = toks[i];
          const idW = String(t.id).length * CW;
          const right = m.rowCx.get(i)! + idW / 2;
          return (
            <g key={i} className="t1-idmove" data-index={i} transform={m.tf(right - m.dx, SENT_Y + ID_DY, 1)}>
              <Label x={0} y={0} text={String(t.id)} mono size={SZ.text} anchor="end" color={t.is_special ? theme.textDim : theme.text} />
            </g>
          );
        })}
        {/* the rows, at their lines; each appears when its slab arrives from the table */}
        {w.lines.map((ln) =>
          ln.kind === "tok" ? (
            <NumRow key={ln.i} className="t1-row" data-index={ln.i} x={w.rowX} y={ln.y} values={trace.embedding.word[ln.i].first} digits={3}
              color={toks[ln.i].is_special ? theme.textDim : theme.blue} more={w.more} />
          ) : null,
        )}
      </g>

      <Captions className="c1" text={m.caps.c1} />
      <Captions className="c2" text={m.caps.c2} />
    </Scene>
  );
}
