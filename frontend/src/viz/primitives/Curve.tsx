import { theme } from "../theme";
import { cls, pickData, r2, type BaseProps, type PlaneSpec, type XY } from "./common";
import { planeAxes, planeMapper } from "./NumberPlane";

/**
 * `d` for the graph of fn over `domain` (default the plane's xRange), clipped exactly at the plane's
 * yRange (segments that leave the window end on its edge) and broken at non-finite values.
 */
export function curvePath(plane: PlaneSpec, fn: (x: number) => number, samples = 200, domain?: XY): string {
  const map = planeMapper(plane);
  const [x0, x1] = domain ?? plane.xRange;
  const [lo, hi] = plane.yRange;
  const n = Math.max(2, Math.floor(samples));
  const parts: string[] = [];
  const pt = (cmd: "M" | "L", mx: number, my: number) => {
    const [px, py] = map(mx, my);
    parts.push(`${cmd} ${r2(px)} ${r2(py)}`);
  };
  let pen = false;
  let prev: [number, number] | null = null;
  for (let i = 0; i <= n; i++) {
    const mx = x0 + ((x1 - x0) * i) / n;
    const my = fn(mx);
    if (!Number.isFinite(my)) {
      pen = false;
      prev = null;
      continue;
    }
    if (prev) {
      // clip the segment prev -> (mx, my) to lo <= y <= hi
      const [ax, ay] = prev;
      const dy = my - ay;
      let t0 = 0;
      let t1 = 1;
      if (dy === 0) {
        if (ay < lo || ay > hi) t1 = -1;
      } else {
        const a = (lo - ay) / dy;
        const b = (hi - ay) / dy;
        t0 = Math.max(0, Math.min(a, b));
        t1 = Math.min(1, Math.max(a, b));
      }
      if (t0 < t1) {
        if (!pen || t0 > 0) pt("M", ax + (mx - ax) * t0, ay + dy * t0);
        pt("L", ax + (mx - ax) * t1, ay + dy * t1);
        pen = t1 >= 1;
      } else pen = false;
    }
    prev = [mx, my];
  }
  return parts.join(" ");
}

export interface CurveProps extends BaseProps {
  plane: PlaneSpec;
  fn: (x: number) => number;
  /** default 200 */
  samples?: number;
  /** default theme.blue */
  color?: string;
  /** default 3 */
  width?: number;
  /** math x interval to draw, default the plane's xRange */
  domain?: XY;
}

/** A function graph. Root: `<path class="curve">`; drawPath reveals it left to right. */
export function Curve({ plane, fn, samples = 200, color = theme.blue, width = 3, domain, className, ...rest }: CurveProps) {
  return (
    <path
      className={cls("curve", className)}
      d={curvePath(plane, fn, samples, domain)}
      fill="none"
      stroke={color}
      strokeWidth={width}
      strokeLinecap="round"
      strokeLinejoin="round"
      {...pickData(rest)}
    />
  );
}

export interface GuideGeometry {
  /** the point in viewBox coordinates */
  px: number;
  py: number;
  /** where the vertical guide meets the x-axis, and the horizontal guide the y-axis */
  xAxisY: number;
  yAxisX: number;
}

export function guideGeometry(plane: PlaneSpec, point: XY): GuideGeometry {
  const [px, py] = planeMapper(plane)(point[0], point[1]);
  const { xAxisY, yAxisX } = planeAxes(plane);
  return { px, py, xAxisY, yAxisX };
}

/** Move an existing GuideLines (its root `<g class="guides">`) to a new math point, e.g. from tweenValue. */
export function setGuideLines(root: Element, plane: PlaneSpec, point: XY) {
  const g = guideGeometry(plane, point);
  const set = (sel: string, attrs: Record<string, number>) => {
    const el = root.querySelector(sel);
    if (el) for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(r2(v)));
  };
  set(".guide-x", { x1: g.px, y1: g.py, x2: g.px, y2: g.xAxisY });
  set(".guide-y", { x1: g.px, y1: g.py, x2: g.yAxisX, y2: g.py });
  set(".guide-dot", { cx: g.px, cy: g.py });
}

export interface GuideLinesProps extends BaseProps {
  plane: PlaneSpec;
  /** math coordinates */
  point: XY;
  /** default theme.yellow */
  color?: string;
  /** default true */
  dashed?: boolean;
  /** default 6 */
  dotRadius?: number;
}

/**
 * Drop lines from a point to both axes with a dot at the point. Root: `<g class="guides">`. Parts:
 * `.guide-x` (vertical, from the point down to the x-axis: marks x), `.guide-y` (horizontal, to the
 * y-axis: marks y), `.guide-dot`. Animate the point with tweenValue + setGuideLines.
 */
export function GuideLines({ plane, point, color = theme.yellow, dashed = true, dotRadius = 6, className, ...rest }: GuideLinesProps) {
  const g = guideGeometry(plane, point);
  const dash = dashed ? "6 6" : undefined;
  return (
    <g className={cls("guides", className)} {...pickData(rest)}>
      <line className="guide-x" x1={r2(g.px)} y1={r2(g.py)} x2={r2(g.px)} y2={r2(g.xAxisY)} stroke={color} strokeWidth={2} strokeDasharray={dash} />
      <line className="guide-y" x1={r2(g.px)} y1={r2(g.py)} x2={r2(g.yAxisX)} y2={r2(g.py)} stroke={color} strokeWidth={2} strokeDasharray={dash} />
      <circle className="guide-dot" cx={r2(g.px)} cy={r2(g.py)} r={dotRadius} fill={color} />
    </g>
  );
}
