import { forwardRef, type CSSProperties, type ReactNode } from "react";
import { VIEW, theme } from "../theme";
import { cls, pickData, type BaseProps } from "./common";

/**
 * Arrowhead geometry in units of the arrow's stroke width (markerUnits="strokeWidth"), so a 3 px
 * arrow gets a proportionally larger head. The head is a filled triangle `len` long and `2 * halfW`
 * wide. Its reference point sits `inset` behind the tip; Arrow shortens its shaft by the same amount,
 * so the tip lands exactly on `to` for every width and the round shaft cap stays inside the head.
 */
export const ARROW_HEAD = { len: 5.5, halfW: 2.3, inset: 2.75 } as const;

/** Every hex colour in theme gets a marker `#arrow-<key>`, e.g. `#arrow-blue`, `#arrow-yellow`. */
const MARKER_COLORS: readonly (readonly [string, string])[] = Object.entries(theme as Record<string, unknown>).flatMap(
  ([name, v]): [string, string][] => (typeof v === "string" && v.startsWith("#") ? [[name, v]] : []),
);

/** Marker id for a theme colour (falls back to the text colour's marker for anything else). */
export function arrowMarkerId(color: string): string {
  const c = color.toLowerCase();
  const hit = MARKER_COLORS.find(([, v]) => v.toLowerCase() === c);
  return `arrow-${hit ? hit[0] : "text"}`;
}

function ArrowMarkers() {
  const { len, halfW, inset } = ARROW_HEAD;
  return (
    <>
      {MARKER_COLORS.map(([name, hex]) => (
        <marker
          key={name}
          id={`arrow-${name}`}
          viewBox={`0 0 ${len} ${2 * halfW}`}
          refX={len - inset}
          refY={halfW}
          markerWidth={len}
          markerHeight={2 * halfW}
          markerUnits="strokeWidth"
          orient="auto"
        >
          <path d={`M 0 0 L ${len} ${halfW} L 0 ${2 * halfW} Z`} fill={hex} />
        </marker>
      ))}
    </>
  );
}

export interface SceneSvgProps extends BaseProps {
  /** Background rect: true = theme.bg (default), a colour string, or false for none. */
  bg?: boolean | string;
  children?: ReactNode;
  style?: CSSProperties;
  "aria-label"?: string;
}

/**
 * Root of every scene: `<svg viewBox="0 0 1280 720">` with a background rect and `<defs>` holding the
 * arrow markers. Forward the ref from `useSceneTimeline` to it.
 */
export const Scene = forwardRef<SVGSVGElement, SceneSvgProps>(function Scene(
  { bg = true, children, className, style, "aria-label": ariaLabel, ...rest },
  ref,
) {
  const fill = bg === false ? null : typeof bg === "string" ? bg : theme.bg;
  return (
    <svg
      ref={ref}
      className={cls("scene", className)}
      viewBox={`0 0 ${VIEW.w} ${VIEW.h}`}
      width="100%"
      height="100%"
      role="img"
      aria-label={ariaLabel}
      style={{ display: "block", fontFamily: theme.font.ui, ...style }}
      {...pickData(rest)}
    >
      <defs>
        <ArrowMarkers />
      </defs>
      {fill && <rect className="scene-bg" x={0} y={0} width={VIEW.w} height={VIEW.h} fill={fill} />}
      {children}
    </svg>
  );
});
