import { fmt, theme } from "../theme";
import { Bracket } from "./Bracket";
import { cls, MONO, MONO_EM, NUM_STYLE, numberChars, pickData, translate, type BaseProps } from "./common";
import { Dots } from "./Dots";
import { Label } from "./Label";
import { Tex } from "./Tex";

export interface RowVectorLayoutInput {
  values: readonly number[];
  cellW?: number;
  cellH?: number;
  digits?: number;
  ellipsis?: boolean;
  size?: number;
}

/** Geometry of a RowVector in its local coordinates (origin = its (x, y), the top-left of the brackets). */
export interface RowVectorLayout {
  /** distance between the two bracket strokes */
  w: number;
  /** bracket height = cellH */
  h: number;
  /** effective cell width (cellW widened if the numbers would not fit) */
  cellW: number;
  cols: number;
  /** horizontal centre of column j (j = values.length is the ⋯ cell) */
  cellX: (j: number) => number;
  /** vertical centre of the row */
  cy: number;
}

const PAD_X = 6;

export function rowVectorLayout({ values, cellW = 96, cellH = 34, digits = 3, ellipsis = false, size = theme.size.number }: RowVectorLayoutInput): RowVectorLayout {
  const textW = numberChars(values, digits) * MONO_EM * size;
  const cw = Math.max(cellW, Math.ceil(textW + 16));
  const cols = values.length + (ellipsis ? 1 : 0);
  return { w: 2 * PAD_X + cols * cw, h: cellH, cellW: cw, cols, cellX: (j) => PAD_X + (j + 0.5) * cw, cy: cellH / 2 };
}

export interface RowVectorProps extends BaseProps {
  /** left bracket stroke */
  x: number;
  /** top of the brackets */
  y: number;
  values: readonly number[];
  /** default 96; widened automatically if the numbers need more */
  cellW?: number;
  /** default 34 */
  cellH?: number;
  digits?: number;
  signed?: boolean;
  color?: string;
  /** above, mono; also sets data-name */
  label?: string;
  labelTex?: string;
  /** add a ⋯ cell */
  ellipsis?: boolean;
  footnote?: string;
  /** column indices drawn in theme.yellow */
  highlight?: readonly number[];
  cellClass?: string;
  size?: number;
}

/**
 * A row of numbers between two brackets. Root: `<g class="rv">` at translate(x, y). Parts:
 * `.rv-cell[data-col]`, `.rv-bracket[data-side]`, `.rv-label`, `.rv-ellipsis`, `.rv-footnote`.
 */
export function RowVector({
  x, y, values, cellW = 96, cellH = 34, digits = 3, signed = false, color = theme.text, label, labelTex, ellipsis = false,
  footnote, highlight, cellClass, size = theme.size.number, className, ...rest
}: RowVectorProps) {
  const L = rowVectorLayout({ values, cellW, cellH, digits, ellipsis, size });
  const half = (numberChars(values, digits) * MONO_EM * size) / 2;
  return (
    <g className={cls("rv", className)} transform={translate(x, y)} {...pickData(rest)} data-name={label}>
      <Bracket className="rv-bracket" x={0} y={0} h={L.h} side="left" color={color} tick={8} />
      <Bracket className="rv-bracket" x={L.w} y={0} h={L.h} side="right" color={color} tick={8} />
      {values.map((v, j) => (
        <text
          key={j}
          className={cls("rv-cell", cellClass)}
          data-col={j}
          data-value={v}
          data-digits={digits}
          data-signed={signed ? 1 : 0}
          x={L.cellX(j) + half}
          y={L.cy}
          textAnchor="end"
          dominantBaseline="central"
          fontFamily={MONO}
          fontSize={size}
          fill={highlight?.includes(j) ? theme.yellow : color}
          style={NUM_STYLE}
        >
          {fmt(v, digits, signed)}
        </text>
      ))}
      {ellipsis && <Dots className="rv-ellipsis" kind="h" cx={L.cellX(values.length)} cy={L.cy} size={size} color={color} />}
      {label && <Label className="rv-label" x={L.w / 2} y={-22} text={label} mono color={color} />}
      {labelTex && <Tex className="rv-label" x={L.w / 2} y={-26} tex={labelTex} color={color} />}
      {footnote && <Label className="rv-footnote" x={L.w / 2} y={L.h + 22} text={footnote} size={theme.size.small} color={theme.textDim} />}
    </g>
  );
}
