import { theme } from "../theme";
import { cls, pickData, r2, type BaseProps, type PlaneSpec, type XY } from "./common";
import { Label } from "./Label";
import { planeMapper } from "./NumberPlane";
import { Tex } from "./Tex";

export interface AngleArcProps extends BaseProps {
  plane: PlaneSpec;
  a: XY;
  b: XY;
  /** px, default 48 */
  radius?: number;
  /** default theme.text */
  color?: string;
  /** plain text, e.g. "θ" */
  label?: string;
  /** via Tex, e.g. "\\theta" */
  labelTex?: string;
  /** stroke, default 2 */
  width?: number;
  labelSize?: number;
}

/**
 * The arc between vectors a and b at the plane's origin, the short way round, drawn in screen space
 * so it meets the arrows as drawn. Root: `<g class="angle">` with data-deg = the true angle between
 * a and b in math coordinates. Parts: `.angle-arc` (drawPath it), `.angle-label`.
 */
export function AngleArc({ plane, a, b, radius = 48, color = theme.text, label, labelTex, width = 2, labelSize = theme.size.label, className, ...rest }: AngleArcProps) {
  const map = planeMapper(plane);
  const [ox, oy] = map(0, 0);
  const pa = map(a[0], a[1]);
  const pb = map(b[0], b[1]);
  const ta = Math.atan2(pa[1] - oy, pa[0] - ox);
  const tb = Math.atan2(pb[1] - oy, pb[0] - ox);
  let delta = tb - ta;
  while (delta > Math.PI) delta -= 2 * Math.PI;
  while (delta < -Math.PI) delta += 2 * Math.PI;
  const s = [ox + radius * Math.cos(ta), oy + radius * Math.sin(ta)];
  const e = [ox + radius * Math.cos(tb), oy + radius * Math.sin(tb)];
  const mid = ta + delta / 2;
  const lr = radius + 10 + labelSize * 0.6;
  const lx = ox + lr * Math.cos(mid);
  const ly = oy + lr * Math.sin(mid);
  const dot = a[0] * b[0] + a[1] * b[1];
  const na = Math.hypot(a[0], a[1]);
  const nb = Math.hypot(b[0], b[1]);
  const deg = na && nb ? (Math.acos(Math.max(-1, Math.min(1, dot / (na * nb)))) * 180) / Math.PI : 0;
  return (
    <g className={cls("angle", className)} data-deg={r2(deg)} {...pickData(rest)}>
      <path
        className="angle-arc"
        d={`M ${r2(s[0])} ${r2(s[1])} A ${radius} ${radius} 0 0 ${delta > 0 ? 1 : 0} ${r2(e[0])} ${r2(e[1])}`}
        fill="none"
        stroke={color}
        strokeWidth={width}
        strokeLinecap="round"
      />
      {label && <Label className="angle-label" x={lx} y={ly} text={label} color={color} size={labelSize} />}
      {labelTex && <Tex className="angle-label" x={lx} y={ly} tex={labelTex} color={color} size={labelSize} />}
    </g>
  );
}
