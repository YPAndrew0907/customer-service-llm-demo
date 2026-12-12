import { VIEW, theme } from "../theme";
import { cls, pickData, UI, type BaseProps } from "./common";
import { texHtml } from "./Tex";

export interface CaptionProps extends BaseProps {
  /** one sentence */
  text: string;
  /** optional formula typeset inline after the text */
  tex?: string;
  /** vertical centre, default 668 */
  y?: number;
  /** default theme.size.caption */
  size?: number;
  color?: string;
}

/**
 * The one-sentence line at the bottom of the frame, centred. Root: `<g class="caption">`.
 * With `tex`, the sentence and the formula share one baseline-aligned HTML row (KaTeX via Tex's
 * renderer), so the pair is centred as a whole without measuring text.
 */
export function Caption({ text, tex, y = 668, size = theme.size.caption, color = theme.text, className, ...rest }: CaptionProps) {
  if (!tex) {
    return (
      <g className={cls("caption", className)} {...pickData(rest)}>
        <text
          className="caption-text"
          x={VIEW.w / 2}
          y={y}
          textAnchor="middle"
          dominantBaseline="central"
          fontFamily={UI}
          fontSize={size}
          fill={color}
        >
          {text}
        </text>
      </g>
    );
  }
  const boxH = size * 5;
  return (
    <g className={cls("caption", className)} {...pickData(rest)}>
      <foreignObject x={0} y={y - boxH / 2} width={VIEW.w} height={boxH} style={{ overflow: "visible", pointerEvents: "none" }}>
        <div
          style={{
            height: "100%",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            fontFamily: UI,
            fontSize: size,
            color,
            lineHeight: 1.2,
            whiteSpace: "nowrap",
          }}
        >
          <div style={{ display: "flex", alignItems: "baseline", gap: "0.3em" }}>
            <span className="caption-text">{text}</span>
            <span className="tex" dangerouslySetInnerHTML={{ __html: texHtml(tex) }} />
          </div>
        </div>
      </foreignObject>
    </g>
  );
}
