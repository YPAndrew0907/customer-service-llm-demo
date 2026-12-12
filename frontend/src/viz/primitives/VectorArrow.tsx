import { theme } from "../theme";
import { Arrow } from "./Arrow";
import { cls, pickData, type Anchor, type BaseProps, type PlaneSpec, type XY } from "./common";
import { Label } from "./Label";
import { planeMapper } from "./NumberPlane";
import { Tex } from "./Tex";

export interface VectorArrowProps extends BaseProps {
  plane: PlaneSpec;
  /** the vector in math coordinates */
  v: XY;
  /** default theme.blue */
  color?: string;
  label?: string;
  labelTex?: string;
  /** default 3 (a vector on a plane is usually the subject) */
  width?: number;
  labelSize?: number;
}

/** Label placement just beyond the tip of a vector drawn from `o` to `t`. */
export function tipLabelPlacement(o: XY, t: XY, gap = 22): { x: number; y: number; anchor: Anchor } {
  const dx = t[0] - o[0];
  const dy = t[1] - o[1];
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len;
  const uy = dy / len;
  return { x: t[0] + ux * gap, y: t[1] + uy * gap, anchor: ux > 0.38 ? "start" : ux < -0.38 ? "end" : "middle" };
}

/**
 * An arrow from the plane's origin (math (0, 0)) to v, label near the tip. Root: `<g class="vec">`
 * with data-x / data-y (math). Parts: `.arrow` (drawPath it), `.vec-label`.
 */
export function VectorArrow({ plane, v, color = theme.blue, label, labelTex, width = 3, labelSize = theme.size.label, className, ...rest }: VectorArrowProps) {
  const map = planeMapper(plane);
  const o = map(0, 0);
  const t = map(v[0], v[1]);
  const lp = tipLabelPlacement(o, t, 14 + labelSize * 0.5);
  return (
    <g className={cls("vec", className)} data-x={v[0]} data-y={v[1]} {...pickData(rest)}>
      <Arrow className="vec-arrow" from={o} to={t} color={color} width={width} />
      {label && <Label className="vec-label" x={lp.x} y={lp.y} text={label} anchor={lp.anchor} color={color} size={labelSize} />}
      {labelTex && <Tex className="vec-label" x={lp.x} y={lp.y} tex={labelTex} anchor={lp.anchor} color={color} size={labelSize} />}
    </g>
  );
}
