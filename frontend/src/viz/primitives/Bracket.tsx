import { theme } from "../theme";
import { cls, pickData, translate, type BaseProps } from "./common";

export interface BracketProps extends BaseProps {
  /** x of the vertical stroke */
  x: number;
  /** top of the bracket */
  y: number;
  /** height; the bracket spans exactly y .. y + h */
  h: number;
  side: "left" | "right";
  color?: string;
  /** stroke width, default 2 */
  width?: number;
  /** length of the serifs, default 10 */
  tick?: number;
}

/** A square bracket. Root: `<path class="bracket" data-side>`; drawPath reveals it top to bottom. */
export function Bracket({ x, y, h, side, color = theme.text, width = 2, tick = 10, className, ...rest }: BracketProps) {
  const t = side === "left" ? tick : -tick;
  return (
    <path
      className={cls("bracket", className)}
      data-side={side}
      transform={translate(x, y)}
      d={`M ${t} 0 H 0 V ${h} H ${t}`}
      fill="none"
      stroke={color}
      strokeWidth={width}
      strokeLinejoin="miter"
      strokeLinecap="butt"
      {...pickData(rest)}
    />
  );
}
