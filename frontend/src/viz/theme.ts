// Visual language for the whole demo. Manim-like: dark field, few saturated hues, one idea at a time.
export const theme = {
  bg: "#0b0d12",
  bgPanel: "#10131a",
  grid: "#1a1f2b",
  gridStrong: "#273043",
  text: "#e8e8e8",
  textDim: "#8a8f98",
  textFaint: "#4a505c",
  blue: "#58C4DD",
  blueDim: "#2b6f80",
  teal: "#5CD0B3",
  yellow: "#F6DB5B",
  red: "#FC6255",
  green: "#83C167",
  purple: "#9A72AC",
  orange: "#F0A35E",
  white: "#FFFFFF",
  font: {
    ui: "'Source Sans 3', system-ui, -apple-system, sans-serif",
    mono: "'Source Code Pro', ui-monospace, SFMono-Regular, Menlo, monospace",
  },
  // sizes are in viewBox units (scenes draw into a 1280 x 720 box)
  size: { title: 30, caption: 24, label: 19, number: 20, small: 15 },
  ease: { out: "power2.out", in: "power2.in", inOut: "power2.inOut", smooth: "sine.inOut" },
  dur: { fast: 0.35, base: 0.7, slow: 1.2, beat: 0.25 },
} as const;

export const VIEW = { w: 1280, h: 720 } as const;

/**
 * What each colour means, in every scene:
 *   follow  (yellow)  the one object the viewer is asked to follow right now: the focus token, the mean
 *                     vector e-bar in scenes 6 and 7 (= the query arrow a), the chosen token in decoding
 *   best    (teal)    the winner of a comparison: the closest reference, the selected emotion
 *   base    (blue)    everything else that carries data, including the <s> vector x in scenes 6 and 8
 *   special (textDim) <s>, </s> and other bookkeeping tokens
 * Text that carries a number is never smaller than 15 viewBox units; annotations likewise 15 (chip ids may be 13).
 */
export const role = { follow: "#F6DB5B", best: "#5CD0B3", base: "#58C4DD", special: "#8a8f98" } as const;
export const MIN_NUMBER_SIZE = 15;
export const MIN_NOTE_SIZE = 15; // provenance notes must read on a projector too

// token hues never reuse the semantic colours (yellow = followed, teal = winner, blue = data), so those keep their meaning
const TOKEN_HUES = [theme.red, theme.green, theme.purple, theme.orange, "#E08BC8", "#C9B37E"];

/** Stable colour for token i across every scene; special tokens are dim. */
export function tokenColor(i: number, isSpecial = false): string {
  return isSpecial ? theme.textDim : TOKEN_HUES[i % TOKEN_HUES.length];
}

/** Fixed-width number with a proper minus sign, e.g. "−0.027", "+0.089" when signed. */
export function fmt(x: number, digits = 3, signed = false): string {
  const s = Math.abs(x).toFixed(digits);
  const isZero = Number(s) === 0; // a value that rounds to zero carries no sign (never "−0.000")
  if (x < 0 && !isZero) return "−" + s;
  return signed && !isZero ? "+" + s : s;
}

/** Visible marker for a leading-space BPE piece (Ġ). */
export const SPACE_MARK = "␣";
