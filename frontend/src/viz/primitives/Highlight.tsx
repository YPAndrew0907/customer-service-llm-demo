import { theme } from "../theme";
import { cls, pickData, translate, type BaseProps } from "./common";

export interface HighlightProps extends BaseProps {
  x: number;
  y: number;
  w: number;
  h: number;
  /** default theme.yellow */
  color?: string;
  /** fill-opacity, default 0.15 (a timeline's opacity fade composes with it) */
  opacity?: number;
  radius?: number;
}

/**
 * Translucent rounded rect placed behind a region. Root: `<rect class="hl">` positioned by
 * transform, so `moveTo(tl, hl, {x, y})` moves its top-left corner to (x, y).
 */
export function Highlight({ x, y, w, h, color = theme.yellow, opacity = 0.15, radius = 4, className, ...rest }: HighlightProps) {
  return (
    <rect
      className={cls("hl", className)}
      transform={translate(x, y)}
      x={0}
      y={0}
      width={w}
      height={h}
      rx={radius}
      fill={color}
      fillOpacity={opacity}
      {...pickData(rest)}
    />
  );
}
