import { theme } from "../theme";
import { cls, MONO, MONO_EM, NUM_STYLE, pickData, r2, type BaseProps } from "./common";

/** Where AttentionArcs puts its tokens. */
export interface AttentionLayout {
  /** x of token i */
  xs: number[];
  /** label font size actually used (shrunk to fit, see below) */
  size: number;
  /** 1, or 2 when labels alternate between two rows to fit */
  rows: 1 | 2;
  /** y of the centre of token i's label */
  labelY: (i: number) => number;
  /** y where arcs leave / land (just above the first label row) */
  anchorY: number;
}

/**
 * Tokens evenly spaced from x0 to x1. Labels (mono) keep `labelSize` when they fit; otherwise they
 * shrink, and if that would go below 14 the odd tokens drop to a second row so no label overlaps
 * its neighbours.
 */
export function attentionLayout(tokens: readonly string[], x0: number, x1: number, y: number, labelSize = 18): AttentionLayout {
  const n = tokens.length;
  const xs = tokens.map((_, i) => (n > 1 ? x0 + (i * (x1 - x0)) / (n - 1) : (x0 + x1) / 2));
  const spacing = n > 1 ? (x1 - x0) / (n - 1) : Infinity;
  const maxLen = Math.max(1, ...tokens.map((t) => Array.from(t).length));
  const fit = (room: number) => Math.min(labelSize, (0.92 * room) / (MONO_EM * maxLen));
  let size = fit(spacing);
  let rows: 1 | 2 = 1;
  if (size < Math.min(labelSize, 14)) {
    rows = 2;
    size = Math.max(10, fit(2 * spacing));
  }
  const rowGap = size * 1.35;
  return {
    xs,
    size,
    rows,
    labelY: (i) => y + (rows === 2 && i % 2 === 1 ? rowGap : 0),
    anchorY: y - size * 0.85,
  };
}

/** `d` of the arc from query q to key k (drawn from the query, so drawPath reveals query -> key). */
export function attentionArcPath(xq: number, xk: number, anchorY: number, maxH: number): string {
  if (Math.abs(xk - xq) < 1e-6) {
    // self-attention: a small loop standing on the token
    return `M ${r2(xq - 6)} ${r2(anchorY)} C ${r2(xq - 20)} ${r2(anchorY - 34)} ${r2(xq + 20)} ${r2(anchorY - 34)} ${r2(xq + 6)} ${r2(anchorY)}`;
  }
  const rx = Math.abs(xk - xq) / 2;
  const ry = Math.min(rx * 0.8, maxH);
  return `M ${r2(xq)} ${r2(anchorY)} A ${r2(rx)} ${r2(ry)} 0 0 ${xk > xq ? 1 : 0} ${r2(xk)} ${r2(anchorY)}`;
}

export interface AttentionArcsProps extends BaseProps {
  tokens: readonly string[];
  /** [query][key] weights, used as given (not re-normalised) */
  weights: readonly (readonly number[])[];
  x0: number;
  x1: number;
  /** centre line of the token labels; arcs rise above it */
  y: number;
  /** draw only this query's arcs (null / undefined = every query's) */
  focusQuery?: number | null;
  /** arc colour, default theme.blue */
  color?: string;
  /** stroke width of an arc with weight 1, default 10 (width = weight x maxWidth) */
  maxWidth?: number;
  /** stroke-opacity of the weakest arcs, default 0.08 */
  minOpacity?: number;
  /** label colour per token, default theme.text */
  tokenColors?: readonly string[];
  /** preferred label size, default 18 (shrinks / staggers to fit) */
  labelSize?: number;
}

/**
 * Attention as arcs over a line of tokens. Stroke width is proportional to the weight; stroke-opacity
 * rises from minOpacity to 1 relative to the strongest arc of the same query, so `opacity` stays free
 * for the timeline. Root: `<g class="attention">`. Parts: `.att-token[data-index]`,
 * `.att-arc[data-q][data-k][data-w]` (drawPath reveals each from its query), `.att-arcs`, `.att-tokens`.
 */
export function AttentionArcs({
  tokens, weights, x0, x1, y, focusQuery = null, color = theme.blue, maxWidth = 10, minOpacity = 0.08, tokenColors,
  labelSize = 18, className, ...rest
}: AttentionArcsProps) {
  const L = attentionLayout(tokens, x0, x1, y, labelSize);
  const n = tokens.length;
  const maxH = Math.max(40, (x1 - x0) * 0.32);
  const queries = focusQuery === null || focusQuery === undefined ? tokens.map((_, i) => i) : [focusQuery];
  const arcs: { q: number; k: number; w: number; rowMax: number }[] = [];
  for (const q of queries) {
    const row = weights[q] ?? [];
    const rowMax = Math.max(1e-9, ...row.slice(0, n));
    for (let k = 0; k < n; k++) arcs.push({ q, k, w: row[k] ?? 0, rowMax });
  }
  arcs.sort((a, b) => a.w - b.w); // strongest on top
  return (
    <g className={cls("attention", className)} {...pickData(rest)}>
      <g className="att-arcs" fill="none" stroke={color} strokeLinecap="round">
        {arcs.map(({ q, k, w, rowMax }) => (
          <path
            key={`${q}-${k}`}
            className="att-arc"
            data-q={q}
            data-k={k}
            data-w={w}
            d={attentionArcPath(L.xs[q], L.xs[k], L.anchorY, maxH)}
            strokeWidth={r2(Math.max(0.75, w * maxWidth))}
            strokeOpacity={r2(minOpacity + (1 - minOpacity) * Math.min(1, w / rowMax))}
          />
        ))}
      </g>
      <g className="att-tokens">
        {tokens.map((t, i) => (
          <text
            key={i}
            className="att-token"
            data-index={i}
            x={r2(L.xs[i])}
            y={r2(L.labelY(i))}
            textAnchor="middle"
            dominantBaseline="central"
            fontFamily={MONO}
            fontSize={r2(L.size)}
            fill={tokenColors?.[i] ?? theme.text}
            style={{ ...NUM_STYLE, whiteSpace: "pre" }}
          >
            {t}
          </text>
        ))}
      </g>
    </g>
  );
}
