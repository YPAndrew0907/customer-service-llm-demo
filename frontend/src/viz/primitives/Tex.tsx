import katex from "katex";
import { theme } from "../theme";
import { cls, pickData, translate, type Anchor, type BaseProps } from "./common";

const cache = new Map<string, string>();

/** KaTeX HTML for a formula (memoised). `display` typesets in display style without block margins. */
export function texHtml(tex: string, display = false): string {
  const key = (display ? "D|" : "I|") + tex;
  let html = cache.get(key);
  if (html === undefined) {
    html = katex.renderToString(display ? `\\displaystyle ${tex}` : tex, {
      throwOnError: false,
      output: "html",
      strict: "ignore",
      errorColor: theme.red,
    });
    cache.set(key, html);
  }
  return html;
}

// The foreignObject is a generous fixed box centred on the anchor; the formula is placed inside it by
// flexbox, so anchoring needs no measurement. overflow: visible keeps large formulas unclipped.
const BOX_W = 2000;
const BOX_H = 480;

export interface TexProps extends BaseProps {
  x: number;
  y: number;
  tex: string;
  /** CSS font size in viewBox units, default theme.size.label (KaTeX draws at 1.21 em of it, matching Label) */
  size?: number;
  color?: string;
  /** horizontal anchor; the formula is always centred vertically on y. Default "middle". */
  anchor?: Anchor;
  /** display style (\displaystyle): full-size fractions and limits */
  display?: boolean;
}

/** A KaTeX formula inside a `<foreignObject>`. Root: `<g class="tex">` positioned by transform. */
export function Tex({ x, y, tex, size = theme.size.label, color = theme.text, anchor = "middle", display = false, className, ...rest }: TexProps) {
  const fx = anchor === "start" ? 0 : anchor === "end" ? -BOX_W : -BOX_W / 2;
  const justify = anchor === "start" ? "flex-start" : anchor === "end" ? "flex-end" : "center";
  return (
    <g className={cls("tex", className)} transform={translate(x, y)} {...pickData(rest)}>
      <foreignObject x={fx} y={-BOX_H / 2} width={BOX_W} height={BOX_H} style={{ overflow: "visible", pointerEvents: "none" }}>
        <div
          style={{
            width: "100%",
            height: "100%",
            display: "flex",
            alignItems: "center",
            justifyContent: justify,
            color,
            fontSize: size,
            lineHeight: 1,
            whiteSpace: "nowrap",
          }}
          dangerouslySetInnerHTML={{ __html: texHtml(tex, display) }}
        />
      </foreignObject>
    </g>
  );
}
