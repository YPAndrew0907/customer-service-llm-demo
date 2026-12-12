import { fmt, theme } from "../theme";
import { cls, MONO, NUM_STYLE, pickData, translate, UI, type Anchor, type BaseProps } from "./common";

export interface DecimalNumberProps extends BaseProps {
  x: number;
  y: number;
  value: number;
  /** decimals, default 3 */
  digits?: number;
  /** print "+" for positives */
  signed?: boolean;
  /** default theme.size.number */
  size?: number;
  color?: string;
  /** default "middle"; use "end" when the value changes sign so the digits stay put */
  anchor?: Anchor;
  /** default true */
  mono?: boolean;
}

/**
 * A number printed with fmt() (true minus sign) in tabular figures. Root: `<text class="num">` with
 * `data-value`, `data-digits`, `data-signed`; `tweenNumber` reads the last two as its defaults.
 */
export function DecimalNumber({
  x, y, value, digits = 3, signed = false, size = theme.size.number, color = theme.text, anchor = "middle", mono = true, className, ...rest
}: DecimalNumberProps) {
  return (
    <text
      {...pickData(rest)}
      className={cls("num", className)}
      data-value={value}
      data-digits={digits}
      data-signed={signed ? 1 : 0}
      transform={translate(x, y)}
      fontSize={size}
      fill={color}
      textAnchor={anchor}
      dominantBaseline="central"
      fontFamily={mono ? MONO : UI}
      style={NUM_STYLE}
    >
      {fmt(value, digits, signed)}
    </text>
  );
}
