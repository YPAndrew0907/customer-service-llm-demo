// Shared layout grammar so consecutive scenes line up (the end state of scene N is the start of N+1).
// All values are viewBox units in a 1280 x 720 frame.
export const L = {
  W: 1280,
  H: 720,
  marginX: 64,
  stageLabel: { x: 64, y: 44 },        // dim "3 · Embedding lookup" label at top-left
  sentenceY: 120,                       // where the input sentence sits after scene 1
  chipRowY: 150,                        // token chips row (scenes 2-6)
  columnTopY: 215,                      // top of the vector columns under the chips
  columnCellH: 30,
  captionY: 668,                        // Caption baseline
  formulaY: 90,                         // where a scene's governing formula lives (top-right)
  maxDetailTokens: 16,                  // inputs up to 17 tokens (16 + the slot an ellipsis would take) are shown in full in every scene; longer ones fold their middle
  maxArcTokens: 24,                     // how many tokens AttentionArcs lays out before compressing
} as const;

/**
 * Which token indices get drawn in full when T is large: the first half of `max` and the last half,
 * with the middle folded into one ellipsis. `gapAfter` is the position in `shown` after which the
 * ellipsis sits (null when nothing is hidden). Every scene must compress the same way.
 */
export function visibleTokenIndices(T: number, max: number = L.maxDetailTokens): { shown: number[]; hiddenCount: number; gapAfter: number | null } {
  // one token over the limit is shown too: the ellipsis would take a slot anyway
  if (T <= max + 1) return { shown: Array.from({ length: T }, (_, i) => i), hiddenCount: 0, gapAfter: null };
  const head = Math.ceil(max / 2);
  const tail = max - head;
  const shown = [...Array.from({ length: head }, (_, i) => i), ...Array.from({ length: tail }, (_, i) => T - tail + i)];
  return { shown, hiddenCount: T - max, gapAfter: head - 1 };
}

/** Evenly spaced x centres for n items between the margins. */
export function spreadX(n: number, x0: number = L.marginX, x1: number = L.W - L.marginX): number[] {
  if (n <= 1) return [(x0 + x1) / 2];
  const step = (x1 - x0) / (n - 1);
  return Array.from({ length: n }, (_, i) => x0 + i * step);
}
