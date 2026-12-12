import { fmt, theme } from "../theme";
import { Bracket } from "./Bracket";
import { cls, MONO, MONO_EM, NUM_STYLE, numberChars, pickData, translate, type BaseProps } from "./common";
import { Dots } from "./Dots";
import { Label } from "./Label";
import { Tex } from "./Tex";

export interface VectorColumnLayoutInput {
  values: readonly number[];
  cellH?: number;
  digits?: number;
  ellipsis?: boolean;
  /** font size of the numbers, default theme.size.number */
  size?: number;
}

/** Geometry of a VectorColumn in its local coordinates (origin = its (x, y), the top-left of the brackets). */
export interface VectorColumnLayout {
  /** distance between the two bracket strokes */
  w: number;
  /** bracket height = rows x cellH */
  h: number;
  rows: number;
  cellH: number;
  /** x of the right edge of the numbers (they are right-aligned so decimal points line up) */
  textRight: number;
  /** horizontal centre of the column */
  cx: number;
  /** vertical centre of row i (i = values.length is the ⋮ row) */
  cellY: (i: number) => number;
}

const PAD_X = 20;

export function vectorColumnLayout({ values, cellH = 34, digits = 3, ellipsis = false, size = theme.size.number }: VectorColumnLayoutInput): VectorColumnLayout {
  const textW = numberChars(values, digits) * MONO_EM * size;
  const w = Math.ceil(textW + 2 * PAD_X);
  const rows = values.length + (ellipsis ? 1 : 0);
  return { w, h: rows * cellH, rows, cellH, textRight: w - PAD_X, cx: w / 2, cellY: (i) => (i + 0.5) * cellH };
}

export interface VectorColumnProps extends BaseProps {
  /** left bracket stroke */
  x: number;
  /** top of the brackets */
  y: number;
  values: readonly number[];
  /** row height, default 34 */
  cellH?: number;
  digits?: number;
  signed?: boolean;
  /** numbers, brackets and label; default theme.text */
  color?: string;
  /** above, mono, e.g. "E[657]"; also sets data-name on the root */
  label?: string;
  /** above, via Tex, e.g. "\\mathbf{x}" */
  labelTex?: string;
  /** add a ⋮ row */
  ellipsis?: boolean;
  /** below, e.g. "768 × 1" */
  footnote?: string;
  /** row indices drawn in theme.yellow */
  highlight?: readonly number[];
  /** extra class on every cell */
  cellClass?: string;
  /** font size of the numbers, default theme.size.number */
  size?: number;
}

/**
 * A column of numbers between two brackets that span exactly the rows. Root: `<g class="vc">` at
 * translate(x, y). Parts: `.vc-cell[data-row]` (text, also data-value / data-digits / data-signed),
 * `.vc-bracket[data-side]`, `.vc-label`, `.vc-ellipsis`, `.vc-footnote`.
 */
export function VectorColumn({
  x, y, values, cellH = 34, digits = 3, signed = false, color = theme.text, label, labelTex, ellipsis = false, footnote,
  highlight, cellClass, size = theme.size.number, className, ...rest
}: VectorColumnProps) {
  const L = vectorColumnLayout({ values, cellH, digits, ellipsis, size });
  return (
    <g className={cls("vc", className)} transform={translate(x, y)} {...pickData(rest)} data-name={label}>
      <Bracket className="vc-bracket" x={0} y={0} h={L.h} side="left" color={color} />
      <Bracket className="vc-bracket" x={L.w} y={0} h={L.h} side="right" color={color} />
      {values.map((v, i) => (
        <text
          key={i}
          className={cls("vc-cell", cellClass)}
          data-row={i}
          data-value={v}
          data-digits={digits}
          data-signed={signed ? 1 : 0}
          x={L.textRight}
          y={L.cellY(i)}
          textAnchor="end"
          dominantBaseline="central"
          fontFamily={MONO}
          fontSize={size}
          fill={highlight?.includes(i) ? theme.yellow : color}
          style={NUM_STYLE}
        >
          {fmt(v, digits, signed)}
        </text>
      ))}
      {ellipsis && <Dots className="vc-ellipsis" kind="v" cx={L.cx} cy={L.cellY(values.length)} size={size} color={color} />}
      {label && <Label className="vc-label" x={L.cx} y={-22} text={label} mono color={color} />}
      {labelTex && <Tex className="vc-label" x={L.cx} y={-26} tex={labelTex} color={color} />}
      {footnote && <Label className="vc-footnote" x={L.cx} y={L.h + 22} text={footnote} size={theme.size.small} color={theme.textDim} />}
    </g>
  );
}
