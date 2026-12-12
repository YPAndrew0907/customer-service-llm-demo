import { r2 } from "./common";

/**
 * Ellipsis drawn as three dots (font-independent): "v" = ⋮, "h" = ⋯, "d" = ⋱. Sized from the
 * font size of the numbers around it.
 */
export function Dots({ cx, cy, kind, size, color, className }: { cx: number; cy: number; kind: "v" | "h" | "d"; size: number; color: string; className?: string }) {
  const s = size * 0.3;
  const r = Math.max(1.5, size * 0.085);
  const [dx, dy] = kind === "v" ? [0, s] : kind === "h" ? [s, 0] : [s * 0.8, s * 0.8];
  return (
    <g className={className} fill={color}>
      {[-1, 0, 1].map((k) => (
        <circle key={k} cx={r2(cx + k * dx)} cy={r2(cy + k * dy)} r={r2(r)} />
      ))}
    </g>
  );
}
