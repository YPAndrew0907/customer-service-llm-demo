import { theme } from "../theme";
import { cls, MONO, NUM_STYLE, pickData, translate, UI, type Anchor, type BaseProps } from "./common";

export interface LabelProps extends BaseProps {
  x: number;
  y: number;
  text: string;
  /** viewBox units; default theme.size.label */
  size?: number;
  color?: string;
  /** default "middle" */
  anchor?: Anchor;
  /** theme.font.mono with tabular figures (ids, pieces, shapes); default false = theme.font.ui */
  mono?: boolean;
  weight?: 400 | 500 | 600;
  /** Static de-emphasis, applied as fill-opacity so a timeline's opacity fade still composes with it. */
  opacity?: number;
}

/** One line of text centred vertically on y (dominant-baseline central). Root: `<text class="label">`. */
export function Label({
  x, y, text, size = theme.size.label, color = theme.text, anchor = "middle", mono = false, weight = 400, opacity, className, ...rest
}: LabelProps) {
  return (
    <text
      className={cls("label", className)}
      transform={translate(x, y)}
      fontSize={size}
      fill={color}
      fillOpacity={opacity}
      textAnchor={anchor}
      dominantBaseline="central"
      fontFamily={mono ? MONO : UI}
      fontWeight={weight}
      style={mono ? NUM_STYLE : undefined}
      {...pickData(rest)}
    >
      {text}
    </text>
  );
}
