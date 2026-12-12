import { fmt, theme } from "../theme";
import { cls, decimalsOf, KNOCKOUT, MONO, NUM_STYLE, pickData, r2, type BaseProps, type PlaneSpec } from "./common";
import { Label } from "./Label";
import { Tex } from "./Tex";

export type { PlaneSpec } from "./common";

/** Maps math coordinates on the plane to viewBox coordinates (y up in math, down on screen). */
export function planeMapper({ x, y, w, h, xRange, yRange }: PlaneSpec): (mx: number, my: number) => [number, number] {
  const sx = w / (xRange[1] - xRange[0]);
  const sy = h / (yRange[1] - yRange[0]);
  return (mx, my) => [x + (mx - xRange[0]) * sx, y + h - (my - yRange[0]) * sy];
}

const clamp = (v: number, [lo, hi]: readonly [number, number]) => Math.min(hi, Math.max(lo, v));

/**
 * Where the axes are drawn: at 0 when 0 is in range, otherwise along the nearest edge. `origin` is
 * the viewBox point of math (0, 0) clamped the same way; `zero` is math (0, 0) unclamped.
 */
export function planeAxes(p: PlaneSpec): { xAxisY: number; yAxisX: number; origin: [number, number]; zero: [number, number] } {
  const map = planeMapper(p);
  const origin = map(clamp(0, p.xRange), clamp(0, p.yRange));
  return { xAxisY: origin[1], yAxisX: origin[0], origin, zero: map(0, 0) };
}

/** Multiples of step inside [lo, hi]. */
function ticks([lo, hi]: readonly [number, number], step: number): number[] {
  const out: number[] = [];
  const eps = step * 1e-6;
  for (let k = Math.ceil((lo - eps) / step); k * step <= hi + eps; k++) out.push(Math.round(k * step * 1e9) / 1e9);
  return out;
}

/** A readable step giving about `target` divisions. */
function niceStep(span: number, target: number): number {
  const raw = span / target;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const f = raw / mag;
  return (f < 1.5 ? 1 : f < 2.25 ? 2 : f < 3.5 ? 2.5 : f < 7.5 ? 5 : 10) * mag;
}

export interface NumberPlaneProps extends BaseProps, PlaneSpec {
  /** grid / tick spacing in math units, one number for both axes or [x, y]; default: about 8 x 6 divisions */
  step?: number | readonly [number, number];
  /** default true */
  showGrid?: boolean;
  /** default true */
  showTicks?: boolean;
  /** default theme.textDim */
  axisColor?: string;
  /** default theme.grid */
  gridColor?: string;
  xLabel?: string;
  yLabel?: string;
  /** axis labels typeset with Tex instead */
  xLabelTex?: string;
  yLabelTex?: string;
  /** tick label size, default theme.size.small */
  tickSize?: number;
}

/**
 * Axes with grid and tick labels. Root: `<g class="np">` in absolute coordinates (things placed on
 * the plane use planeMapper and are siblings). Parts: `.np-grid` (group of grid lines), `.np-axis[data-axis]`
 * (one line per axis, drawPath-able), `.np-tick[data-axis][data-value]` (mark + label), `.np-label`.
 */
export function NumberPlane({
  x, y, w, h, xRange, yRange, step, showGrid = true, showTicks = true, axisColor = theme.textDim, gridColor = theme.grid,
  xLabel, yLabel, xLabelTex, yLabelTex, tickSize = theme.size.small, className, ...rest
}: NumberPlaneProps) {
  const p: PlaneSpec = { x, y, w, h, xRange, yRange };
  const map = planeMapper(p);
  const [sxStep, syStep] =
    step === undefined
      ? [niceStep(xRange[1] - xRange[0], 8), niceStep(yRange[1] - yRange[0], 6)]
      : typeof step === "number"
        ? [step, step]
        : step;
  const xs = ticks(xRange, sxStep);
  const ys = ticks(yRange, syStep);
  const { xAxisY, yAxisX } = planeAxes(p);
  const dx = decimalsOf(sxStep);
  const dy = decimalsOf(syStep);
  const near = (a: number, b: number) => Math.abs(a - b) < 0.5;
  const tick = 5;
  return (
    <g className={cls("np", className)} {...pickData(rest)}>
      {showGrid && (
        <g className="np-grid" stroke={gridColor} strokeWidth={2}>
          {xs.map((v) => {
            const px = r2(map(v, 0)[0]);
            return near(px, yAxisX) ? null : <line key={`x${v}`} x1={px} x2={px} y1={y} y2={y + h} />;
          })}
          {ys.map((v) => {
            const py = r2(map(0, v)[1]);
            return near(py, xAxisY) ? null : <line key={`y${v}`} x1={x} x2={x + w} y1={py} y2={py} />;
          })}
        </g>
      )}
      <line className="np-axis" data-axis="x" x1={x} x2={x + w} y1={r2(xAxisY)} y2={r2(xAxisY)} stroke={axisColor} strokeWidth={2} strokeLinecap="square" />
      <line className="np-axis" data-axis="y" x1={r2(yAxisX)} x2={r2(yAxisX)} y1={y + h} y2={y} stroke={axisColor} strokeWidth={2} strokeLinecap="square" />
      {showTicks &&
        xs.map((v) => {
          const px = r2(map(v, 0)[0]);
          if (near(px, yAxisX)) return null;
          return (
            <g key={`tx${v}`} className="np-tick" data-axis="x" data-value={v}>
              <line x1={px} x2={px} y1={xAxisY - tick} y2={xAxisY + tick} stroke={axisColor} strokeWidth={2} />
              <text x={px} y={xAxisY + tick + 4 + tickSize * 0.55} textAnchor="middle" dominantBaseline="central" fontFamily={MONO} fontSize={tickSize} fill={axisColor} style={{ ...NUM_STYLE, ...KNOCKOUT }}>
                {fmt(v, dx)}
              </text>
            </g>
          );
        })}
      {showTicks &&
        ys.map((v) => {
          const py = r2(map(0, v)[1]);
          if (near(py, xAxisY)) return null;
          return (
            <g key={`ty${v}`} className="np-tick" data-axis="y" data-value={v}>
              <line x1={yAxisX - tick} x2={yAxisX + tick} y1={py} y2={py} stroke={axisColor} strokeWidth={2} />
              <text x={yAxisX - tick - 6} y={py} textAnchor="end" dominantBaseline="central" fontFamily={MONO} fontSize={tickSize} fill={axisColor} style={{ ...NUM_STYLE, ...KNOCKOUT }}>
                {fmt(v, dy)}
              </text>
            </g>
          );
        })}
      {xLabel && <Label className="np-label" data-axis="x" x={x + w + 14} y={xAxisY} text={xLabel} anchor="start" color={axisColor} />}
      {yLabel && <Label className="np-label" data-axis="y" x={yAxisX} y={y - 20} text={yLabel} color={axisColor} />}
      {xLabelTex && <Tex className="np-label" data-axis="x" x={x + w + 14} y={xAxisY} tex={xLabelTex} anchor="start" color={axisColor} />}
      {yLabelTex && <Tex className="np-label" data-axis="y" x={yAxisX} y={y - 22} tex={yLabelTex} color={axisColor} />}
    </g>
  );
}
