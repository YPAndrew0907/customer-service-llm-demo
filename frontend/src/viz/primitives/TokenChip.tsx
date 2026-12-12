import { fmt, theme } from "../theme";
import { cls, MONO, MONO_EM, monoWidth, NUM_STYLE, pickData, r2, translate, type BaseProps } from "./common";

export const TOKEN_CHIP_SIZE = 24;

export interface TokenChipLayoutInput {
  text: string;
  leadingSpace?: boolean;
  size?: number;
  /** when given, `footprint` also covers the id printed under the chip */
  id?: number;
  /** a small dim mark after the text: "2/3" on a piece that is byte 2 of 3 of the character shown as `text` */
  mark?: string;
}

/** the mark's type size relative to the chip's, and the gap before it, in em of the chip size */
const MARK_EM = 0.5;
const MARK_GAP = 0.1;

/**
 * Geometry of a TokenChip in its local coordinates (origin = (x, y): left edge, text centre line).
 * Tokens are set in the mono font, so widths are exact: a sentence laid out chip after chip with
 * no gap reads exactly like the original text, the ␣ cell standing where the space was.
 */
export function tokenChipLayout({ text, leadingSpace = false, size = TOKEN_CHIP_SIZE, id, mark }: TokenChipLayoutInput) {
  const cell = MONO_EM * size;
  const markerW = leadingSpace ? cell : 0;
  const textW = monoWidth(text, size);
  const markSize = Math.max(10, Math.round(size * MARK_EM)); // 10 is the smallest mark that still reads 1/3 vs 2/3 on a projector
  const markX = markerW + textW + (mark ? MARK_GAP * size : 0);
  const markW = mark ? monoWidth(mark, markSize) : 0;
  const w = markX + markW;
  const underlineY = size * 0.62 + 1;
  const idSize = Math.max(13, Math.round(size * 0.6));
  const idW = id === undefined ? 0 : String(Math.round(id)).length * MONO_EM * idSize;
  // horizontal extent relative to x: the id is centred under the chip and may be wider than it
  const left = Math.min(0, (w - idW) / 2);
  const right = Math.max(w, (w + idW) / 2);
  return { w, markerW, cell, textW, markX, markSize, markY: -size * 0.22, underlineY, idSize, idY: underlineY + 5 + idSize * 0.6, idW, left, right, footprint: right - left };
}

/** Width of a chip (marker cell + text = its underline), for laying out a row of chips; see tokenChipLayout().footprint when ids are shown. */
export function tokenChipWidth(p: TokenChipLayoutInput): number {
  return tokenChipLayout(p).w;
}

export interface TokenChipProps extends BaseProps {
  /** left edge of the chip (of the ␣ cell when leadingSpace) */
  x: number;
  /** centre line of the text */
  y: number;
  text: string;
  /** underline colour, e.g. tokenColor(i, isSpecial) */
  color: string;
  /** draw the visible ␣ marker, dim, in a one-character cell before the text */
  leadingSpace?: boolean;
  /** <s>, </s>: text drawn dim */
  special?: boolean;
  /** default 24 */
  size?: number;
  /** vocabulary id, drawn small under the chip */
  id?: number;
  /** small dim mark after the text (see tokenChipLayout) */
  mark?: string;
}

/**
 * A token: text with a 2 px underline in its colour. Root: `<g class="chip">` at translate(x, y)
 * (pass data-index). Parts: `.chip-text`, `.chip-space` (the ␣ marker), `.chip-mark` (the byte mark),
 * `.chip-underline` (a line; drawPath it), `.chip-id`.
 */
export function TokenChip({ x, y, text, color, leadingSpace = false, special = false, size = TOKEN_CHIP_SIZE, id, mark, className, ...rest }: TokenChipProps) {
  const L = tokenChipLayout({ text, leadingSpace, size, mark });
  const base = size * 0.35; // alphabetic baseline below the central line
  const spacePath = `M ${r2(L.cell * 0.18)} ${r2(base - size * 0.2)} V ${r2(base)} H ${r2(L.cell * 0.82)} V ${r2(base - size * 0.2)}`;
  return (
    <g className={cls("chip", className)} transform={translate(x, y)} {...pickData(rest)}>
      {leadingSpace && (
        <path className="chip-space" d={spacePath} fill="none" stroke={theme.textDim} strokeWidth={r2(Math.max(1.5, size * 0.07))} strokeLinejoin="miter" />
      )}
      <text
        className="chip-text"
        x={r2(L.markerW)}
        y={0}
        dominantBaseline="central"
        fontFamily={MONO}
        fontSize={size}
        fill={special ? theme.textDim : theme.text}
        style={{ ...NUM_STYLE, whiteSpace: "pre" }}
      >
        {text}
      </text>
      {mark && (
        <text className="chip-mark" x={r2(L.markX)} y={r2(L.markY)} dominantBaseline="central" fontFamily={MONO} fontSize={L.markSize} fill={theme.textDim} style={NUM_STYLE}>
          {mark}
        </text>
      )}
      <line className="chip-underline" x1={0} x2={r2(L.w)} y1={r2(L.underlineY)} y2={r2(L.underlineY)} stroke={color} strokeWidth={2} />
      {id !== undefined && (
        <text
          className="chip-id"
          data-value={id}
          x={r2(L.w / 2)}
          y={r2(L.idY)}
          textAnchor="middle"
          dominantBaseline="central"
          fontFamily={MONO}
          fontSize={L.idSize}
          fill={theme.textDim}
          style={NUM_STYLE}
        >
          {fmt(id, 0)}
        </text>
      )}
    </g>
  );
}
