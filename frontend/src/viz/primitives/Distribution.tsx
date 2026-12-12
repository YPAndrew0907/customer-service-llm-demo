import { fmt, theme } from "../theme";
import { cls, decimalsOf, KNOCKOUT, MONO, MONO_EM, NUM_STYLE, pickData, r2, translate, UI, uiWidthEstimate, type BaseProps } from "./common";

export interface DistributionItem {
  label: string;
  value: number;
  /** bar colour, default theme.blue */
  color?: string;
}

export interface DistributionProps extends BaseProps {
  /** left edge of the plot box */
  x: number;
  /** top of the plot box; the baseline is y + h */
  y: number;
  w: number;
  /** height of a bar whose value is `max` */
  h: number;
  items: readonly DistributionItem[];
  /** value of a full-height bar, default 1 */
  max?: number;
  /** numbers above the bars, default true */
  showValues?: boolean;
  /** default 3 */
  digits?: number;
  /** px between bars, default 28 % of a slot */
  barGap?: number;
  /** default theme.size.small */
  labelSize?: number;
  /** default theme.size.small */
  valueSize?: number;
  /** a thin dashed line at this value */
  threshold?: number;
}

/** Geometry of a Distribution in its local coordinates (origin = (x, y)). */
export function distributionLayout(w: number, h: number, n: number, max = 1, barGap?: number) {
  const slot = w / Math.max(1, n);
  const gap = barGap ?? slot * 0.28;
  return {
    slot,
    barW: Math.max(1, slot - gap),
    cx: (i: number) => (i + 0.5) * slot,
    baseline: h,
    barH: (v: number) => Math.max(0, Math.min(1, v / max)) * h,
  };
}

/**
 * Vertical bars with labels under and values above. Root: `<g class="dist">` at translate(x, y).
 * Parts: `.dist-bar[data-index]` (rect anchored at the baseline: it sits in a group whose local y
 * axis points up, so `tl.fromTo(bars, {scaleY: 0}, {scaleY: 1})` with GSAP's default origin grows it
 * upward, and survives timeline rebuilds; do not pass transformOrigin, or pass "50% 0%"; an attr
 * tween of `height` also grows it upward), `.dist-value[data-index]`, `.dist-label[data-index]`
 * (rotated -40 degrees when the labels would not fit side by side), `.dist-threshold` (the line) and
 * `.dist-threshold-label`, `.dist-axis`.
 */
export function Distribution({
  x, y, w, h, items, max = 1, showValues = true, digits = 3, barGap, labelSize = theme.size.small, valueSize = theme.size.small,
  threshold, className, ...rest
}: DistributionProps) {
  const L = distributionLayout(w, h, items.length, max, barGap);
  const vChars = Math.max(1, ...items.map((it) => fmt(it.value, digits).length));
  const vSize = Math.min(valueSize, (L.slot * 0.94) / (MONO_EM * vChars));
  const rotate = items.some((it) => uiWidthEstimate(it.label, labelSize) > L.slot * 0.94);
  const ty = threshold === undefined ? 0 : r2(h - L.barH(threshold));
  return (
    <g className={cls("dist", className)} transform={translate(x, y)} {...pickData(rest)}>
      <line className="dist-axis" x1={0} x2={w} y1={h} y2={h} stroke={theme.gridStrong} strokeWidth={2} />
      {items.map((it, i) => (
        // Each bar lives in a group whose local y axis points up from the baseline, so the rect's
        // bounding-box corner (GSAP's default SVG transform origin) is on the baseline.
        <g key={i} transform={`translate(${r2(L.cx(i))} ${h}) scale(1 -1)`}>
          <rect
            className="dist-bar"
            data-index={i}
            data-value={it.value}
            x={r2(-L.barW / 2)}
            y={0}
            width={r2(L.barW)}
            height={r2(L.barH(it.value))}
            fill={it.color ?? theme.blue}
          />
        </g>
      ))}
      {threshold !== undefined && (
        <>
          <line className="dist-threshold" x1={0} x2={w} y1={ty} y2={ty} stroke={theme.textDim} strokeWidth={2} strokeDasharray="6 6" />
          <text className="dist-threshold-label" x={w + 10} y={ty} dominantBaseline="central" fontFamily={MONO} fontSize={theme.size.small} fill={theme.textDim} style={NUM_STYLE}>
            {fmt(threshold, decimalsOf(threshold))}
          </text>
        </>
      )}
      {showValues &&
        items.map((it, i) => (
          <text
            key={i}
            className="dist-value"
            data-index={i}
            data-value={it.value}
            data-digits={digits}
            data-signed={0}
            x={r2(L.cx(i))}
            y={r2(h - L.barH(it.value) - 6 - vSize * 0.6)}
            textAnchor="middle"
            dominantBaseline="central"
            fontFamily={MONO}
            fontSize={r2(vSize)}
            fill={theme.text}
            style={{ ...NUM_STYLE, ...KNOCKOUT }}
          >
            {fmt(it.value, digits)}
          </text>
        ))}
      {items.map((it, i) =>
        rotate ? (
          <text
            key={i}
            className="dist-label"
            data-index={i}
            transform={`translate(${r2(L.cx(i) + labelSize * 0.3)} ${r2(h + 10)}) rotate(-40)`}
            textAnchor="end"
            dominantBaseline="central"
            fontFamily={UI}
            fontSize={labelSize}
            fill={theme.text}
          >
            {it.label}
          </text>
        ) : (
          <text
            key={i}
            className="dist-label"
            data-index={i}
            x={r2(L.cx(i))}
            y={r2(h + 8 + labelSize * 0.6)}
            textAnchor="middle"
            dominantBaseline="central"
            fontFamily={UI}
            fontSize={labelSize}
            fill={theme.text}
          >
            {it.label}
          </text>
        ),
      )}
    </g>
  );
}
