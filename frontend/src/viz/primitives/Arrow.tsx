import { theme } from "../theme";
import { cls, pickData, r2, type BaseProps, type XY } from "./common";
import { ARROW_HEAD, arrowMarkerId } from "./Scene";

export interface ArrowGeometry {
  /** the `d` attribute (shaft stops `ARROW_HEAD.inset * width` short of `to`; the head covers the gap) */
  d: string;
  /** quadratic control points [x0, y0, cx, cy, x1, y1] of the shaft, read by drawPath to grow it */
  geom: number[];
}

/** Path for an arrow from `from` to `to`; `curve` offsets a quadratic control point perpendicular to the chord (positive bows to the left of the direction of travel, i.e. up for a left-to-right arrow). */
export function arrowGeometry(from: XY, to: XY, curve = 0, width = 2, head = true): ArrowGeometry {
  const [x0, y0] = from;
  const [x1, y1] = to;
  const dx = x1 - x0;
  const dy = y1 - y0;
  const chord = Math.hypot(dx, dy) || 1;
  const cx = (x0 + x1) / 2 + (dy / chord) * curve;
  const cy = (y0 + y1) / 2 - (dx / chord) * curve;
  let ex = x1;
  let ey = y1;
  if (head) {
    const tx = x1 - cx;
    const ty = y1 - cy;
    const tl = Math.hypot(tx, ty) || 1;
    const inset = Math.min(ARROW_HEAD.inset * width, tl * 0.5);
    ex = x1 - (tx / tl) * inset;
    ey = y1 - (ty / tl) * inset;
  }
  if (curve === 0) {
    // control point at the midpoint: the quadratic is exactly linear in t, so drawPath grows it uniformly
    return { d: `M ${r2(x0)} ${r2(y0)} L ${r2(ex)} ${r2(ey)}`, geom: [x0, y0, (x0 + ex) / 2, (y0 + ey) / 2, ex, ey].map(r2) };
  }
  return { d: `M ${r2(x0)} ${r2(y0)} Q ${r2(cx)} ${r2(cy)} ${r2(ex)} ${r2(ey)}`, geom: [x0, y0, cx, cy, ex, ey].map(r2) };
}

export interface ArrowProps extends BaseProps {
  from: XY;
  to: XY;
  /** a theme colour (its marker #arrow-<name> lives in Scene's defs); default theme.text */
  color?: string;
  /** stroke width, default 2 (3 for the thing being talked about); the head scales with it */
  width?: number;
  /** perpendicular offset of the quadratic control point; 0 = straight */
  curve?: number;
  /** default true */
  head?: boolean;
  dashed?: boolean;
}

/**
 * A straight or curved arrow. Root: `<path class="arrow">` with marker-end and `data-geom`; the tip
 * of the head lands exactly on `to`. Reveal it with drawPath (the head rides on the growing tip).
 */
export function Arrow({ from, to, color = theme.text, width = 2, curve = 0, head = true, dashed = false, className, ...rest }: ArrowProps) {
  const { d, geom } = arrowGeometry(from, to, curve, width, head);
  return (
    <path
      className={cls("arrow", className)}
      d={d}
      data-geom={geom.join(" ")}
      fill="none"
      stroke={color}
      strokeWidth={width}
      strokeLinecap="round"
      strokeDasharray={dashed ? `${3 * width} ${4 * width}` : undefined}
      markerEnd={head ? `url(#${arrowMarkerId(color)})` : undefined}
      {...pickData(rest)}
    />
  );
}
