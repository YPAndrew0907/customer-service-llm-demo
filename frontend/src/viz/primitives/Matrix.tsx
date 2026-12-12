import { fmt, theme } from "../theme";
import { Bracket } from "./Bracket";
import { cls, MONO, MONO_EM, NUM_STYLE, numberChars, pickData, translate, type BaseProps } from "./common";
import { Dots } from "./Dots";
import { Label } from "./Label";
import { Tex } from "./Tex";

export interface MatrixLayoutInput {
  rows: readonly (readonly number[])[];
  cellW?: number;
  cellH?: number;
  digits?: number;
  ellipsisRows?: boolean;
  ellipsisCols?: boolean;
  size?: number;
}

/** Geometry of a Matrix in its local coordinates (origin = its (x, y), the top-left of the brackets). */
export interface MatrixLayout {
  /** distance between the bracket strokes */
  w: number;
  /** bracket height */
  h: number;
  /** effective cell width (cellW widened if the numbers would not fit) */
  cellW: number;
  cellH: number;
  /** number of value rows / columns (without the ⋮ / ⋯ ones) */
  nRows: number;
  nCols: number;
  /** centre of column j / row i (j = nCols is the ⋯ column, i = nRows the ⋮ row) */
  cellX: (j: number) => number;
  cellY: (i: number) => number;
  /** the band of row i, between the brackets, for placing a Highlight behind it */
  rowBand: (i: number) => { x: number; y: number; w: number; h: number };
  /** the band of column j */
  colBand: (j: number) => { x: number; y: number; w: number; h: number };
}

const PAD_X = 8;

export function matrixLayout({
  rows, cellW = 96, cellH = 34, digits = 3, ellipsisRows = false, ellipsisCols = false, size = theme.size.number,
}: MatrixLayoutInput): MatrixLayout {
  const textW = numberChars(rows.flat(), digits) * MONO_EM * size;
  const cw = Math.max(cellW, Math.ceil(textW + 16));
  const nRows = rows.length;
  const nCols = rows.reduce((m, r) => Math.max(m, r.length), 0);
  const w = 2 * PAD_X + (nCols + (ellipsisCols ? 1 : 0)) * cw;
  const h = (nRows + (ellipsisRows ? 1 : 0)) * cellH;
  const cellX = (j: number) => PAD_X + (j + 0.5) * cw;
  const cellY = (i: number) => (i + 0.5) * cellH;
  return {
    w, h, cellW: cw, cellH, nRows, nCols, cellX, cellY,
    rowBand: (i) => ({ x: 2, y: i * cellH, w: w - 4, h: cellH }),
    colBand: (j) => ({ x: PAD_X + j * cw, y: 0, w: cw, h }),
  };
}

export interface MatrixProps extends BaseProps {
  /** left bracket stroke */
  x: number;
  /** top of the brackets */
  y: number;
  rows: readonly (readonly number[])[];
  /** default 96; widened automatically if the numbers need more */
  cellW?: number;
  /** default 34 */
  cellH?: number;
  digits?: number;
  signed?: boolean;
  color?: string;
  /** left of each row, mono, dim (e.g. ids or pieces) */
  rowLabels?: readonly string[];
  /** above each column, mono, dim */
  colLabels?: readonly string[];
  /** above the matrix, e.g. "E"; also sets data-name */
  label?: string;
  labelTex?: string;
  /** add a ⋮ row */
  ellipsisRows?: boolean;
  /** add a ⋯ column */
  ellipsisCols?: boolean;
  /** below, e.g. "50265 × 768" */
  footnote?: string;
  /** row drawn in theme.yellow (numbers and row label) */
  highlightRow?: number;
  /** column drawn in theme.yellow */
  highlightCol?: number;
  size?: number;
}

/**
 * Numbers between brackets, with optional ⋮ / ⋯ markers and ⋱ in the corner when both. Root:
 * `<g class="mx">` at translate(x, y). Parts: `.mx-cell[data-row][data-col]`, `.mx-rowlabel[data-row]`,
 * `.mx-collabel[data-col]`, `.mx-bracket[data-side]`, `.mx-label`, `.mx-ellipsis`, `.mx-footnote`.
 */
export function Matrix({
  x, y, rows, cellW = 96, cellH = 34, digits = 3, signed = false, color = theme.text, rowLabels, colLabels, label, labelTex,
  ellipsisRows = false, ellipsisCols = false, footnote, highlightRow, highlightCol, size = theme.size.number, className, ...rest
}: MatrixProps) {
  const L = matrixLayout({ rows, cellW, cellH, digits, ellipsisRows, ellipsisCols, size });
  const half = (numberChars(rows.flat(), digits) * MONO_EM * size) / 2;
  const small = theme.size.small;
  const labelY = colLabels ? -46 : -22;
  return (
    <g className={cls("mx", className)} transform={translate(x, y)} {...pickData(rest)} data-name={label}>
      <Bracket className="mx-bracket" x={0} y={0} h={L.h} side="left" color={color} />
      <Bracket className="mx-bracket" x={L.w} y={0} h={L.h} side="right" color={color} />
      {rows.map((row, i) =>
        row.map((v, j) => (
          <text
            key={`${i}-${j}`}
            className="mx-cell"
            data-row={i}
            data-col={j}
            data-value={v}
            data-digits={digits}
            data-signed={signed ? 1 : 0}
            x={L.cellX(j) + half}
            y={L.cellY(i)}
            textAnchor="end"
            dominantBaseline="central"
            fontFamily={MONO}
            fontSize={size}
            fill={i === highlightRow || j === highlightCol ? theme.yellow : color}
            style={NUM_STYLE}
          >
            {fmt(v, digits, signed)}
          </text>
        )),
      )}
      {(ellipsisRows || ellipsisCols) && (
        <g className="mx-ellipsis">
          {ellipsisRows &&
            Array.from({ length: L.nCols }, (_, j) => (
              <Dots key={`r${j}`} kind="v" cx={L.cellX(j)} cy={L.cellY(L.nRows)} size={size} color={color} />
            ))}
          {ellipsisCols &&
            Array.from({ length: L.nRows }, (_, i) => (
              <Dots key={`c${i}`} kind="h" cx={L.cellX(L.nCols)} cy={L.cellY(i)} size={size} color={color} />
            ))}
          {ellipsisRows && ellipsisCols && <Dots kind="d" cx={L.cellX(L.nCols)} cy={L.cellY(L.nRows)} size={size} color={color} />}
        </g>
      )}
      {rowLabels?.map((t, i) => (
        <Label
          key={i}
          className="mx-rowlabel"
          data-row={i}
          x={-14}
          y={L.cellY(i)}
          text={t}
          anchor="end"
          mono
          size={small}
          color={i === highlightRow ? theme.yellow : theme.textDim}
        />
      ))}
      {colLabels?.map((t, j) => (
        <Label
          key={j}
          className="mx-collabel"
          data-col={j}
          x={L.cellX(j)}
          y={-16}
          text={t}
          mono
          size={small}
          color={j === highlightCol ? theme.yellow : theme.textDim}
        />
      ))}
      {label && <Label className="mx-label" x={L.w / 2} y={labelY} text={label} mono color={color} />}
      {labelTex && <Tex className="mx-label" x={L.w / 2} y={labelY - 4} tex={labelTex} color={color} />}
      {footnote && <Label className="mx-footnote" x={L.w / 2} y={L.h + 22} text={footnote} size={small} color={theme.textDim} />}
    </g>
  );
}
