import { fmt } from "../viz/theme";

/** Small temperatures make scaled logits large; scientific notation keeps the numeric columns separate. */
export function scaledScoreText(value: number): string {
  return Math.abs(value) >= 10_000 ? value.toExponential(3).replace("e+", "e").replace(/-/g, "−") : fmt(value, 3);
}
