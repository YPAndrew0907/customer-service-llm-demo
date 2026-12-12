import type { Trace } from "../types/trace";
import { hasLetter, isReadable, pieceLabel, units } from "./pieces";

/** Display form of a token piece as one line of text: visible space marker for Ġ pieces, raw for specials, "我 2/3" for a byte piece. */
export function tokenDisplay(trace: Trace, i: number): string {
  return pieceLabel(trace, i);
}

/** Group consecutive sub-word pieces into the words they came from (for the split animation). */
export function wordGroups(trace: Trace): number[][] {
  const groups: number[][] = [];
  for (const t of trace.tokens) {
    if (t.is_special) { groups.push([t.index]); continue; }
    const last = groups[groups.length - 1];
    const lastTok = last ? trace.tokens[last[last.length - 1]] : null;
    if (last && lastTok && !lastTok.is_special && !t.leading_space) last.push(t.index);
    else groups.push([t.index]);
  }
  return groups;
}

const STOPWORDS = new Set(["this", "that", "with", "from", "have", "been", "were", "they", "them", "their", "there", "what", "when", "where", "which", "will", "would", "could", "should", "about", "just", "really", "very", "also", "than", "then", "into", "your", "ours", "some", "more", "most", "much", "many", "does", "done", "being", "such", "only", "over", "here"]);

/**
 * The pool the focus token is picked from: the first non-empty tier among `among`. English content words
 * (4+ letters, not a stopword) that are whole words; then letter pieces that are whole words on their own
 * (a Chinese character, a Malay "dan"); then content-word fragments; then any letter piece (a Malay word
 * part); then pieces with 3+ Latin letters; then any readable piece
 * with a letter; then a byte piece of a letter (a Korean syllable); then any non-special piece. Punctuation,
 * bare spaces and bytes come last, so a caption never follows them when a word is there.
 */
export function focusPool(trace: Trace, among: readonly number[]): Trace["tokens"][number][] {
  const real = among.map((i) => trace.tokens[i]).filter((t) => !t.is_special);
  // a piece that is a whole word on its own (a Malay "dan", a Chinese character, "afraid" before a full stop), not a fragment of one
  const whole = new Set<number>();
  for (const u of units(trace)) {
    const lettered = u.tokens.filter((i) => /[\p{L}\p{N}]/u.test(trace.tokens[i].text));
    if (lettered.length === 1) whole.add(lettered[0]);
  }
  const letters = (t: Trace["tokens"][number]) => isReadable(t) && /^\p{L}+$/u.test(t.text) && (t.text.length >= 3 || /[^A-Za-z]/.test(t.text));
  const content = (t: Trace["tokens"][number]) => /^[A-Za-z]{4,}$/.test(t.text) && !STOPWORDS.has(t.text.toLowerCase());
  const tiers = [
    real.filter((t) => content(t) && whole.has(t.index)),
    real.filter((t) => letters(t) && whole.has(t.index)),
    real.filter(content),
    real.filter(letters),
    real.filter((t) => isReadable(t) && /[A-Za-z]{3,}/.test(t.text)),
    real.filter((t) => isReadable(t) && hasLetter(trace, t.index)),
    real.filter((t) => hasLetter(trace, t.index)),
    real,
  ];
  return tiers.find((tier) => tier.length) ?? [];
}

/**
 * The token the attention scene follows: from focusPool, the one whose final hidden state moved furthest
 * from its input row (lowest cosine).
 */
export function pickFocusToken(trace: Trace, among: readonly number[] = trace.tokens.map((t) => t.index)): number {
  const last = trace.layers[trace.layers.length - 1];
  const pool = focusPool(trace, among);
  let best = pool[0]?.index ?? among[0] ?? 1, bestCos = Infinity;
  for (const t of pool) {
    if (last.cos_to_input[t.index] < bestCos) { bestCos = last.cos_to_input[t.index]; best = t.index; }
  }
  return best;
}

/** Position in `shown` of the token scenes 3 and 4 work through: the first readable piece (else the first non-special one). */
export function firstReadableShown(trace: Trace, shown: readonly number[]): number {
  const tiers: ((i: number) => boolean)[] = [
    (i) => isReadable(trace.tokens[i]) && hasLetter(trace, i), // a whole piece with a letter
    (i) => !trace.tokens[i].is_special && hasLetter(trace, i), // the first byte piece of a character
    (i) => isReadable(trace.tokens[i]),                         // a bare space or punctuation
    (i) => !trace.tokens[i].is_special,
  ];
  for (const ok of tiers) {
    const k = shown.findIndex(ok);
    if (k >= 0) return k;
  }
  return 0;
}

/**
 * For a layer and query, the head whose attention row is most spread out (highest entropy) among heads
 * that are not one-hot (row maximum below 0.9); if every head is one-hot, the one with most weight off the query itself.
 */
export function pickHead(trace: Trace, layer: number, q: number): number {
  const att = trace.layers[layer].attention;
  if (!att) return 0;
  let best = -1, bestH = -Infinity;
  att.forEach((head, h) => {
    const row = head[q];
    if (Math.max(...row) >= 0.9) return;
    const H = -row.reduce((s, w) => (w > 0 ? s + w * Math.log(w) : s), 0);
    if (H > bestH) { bestH = H; best = h; }
  });
  if (best >= 0) return best;
  let bestMass = -1;
  att.forEach((head, h) => {
    const mass = head[q].reduce((s, w, k) => (k === q ? s : s + w), 0);
    if (mass > bestMass) { bestMass = mass; best = h; }
  });
  return Math.max(best, 0);
}

/** Top-n emotion entries with a short display label. */
export function topEmotions(trace: Trace, n = 3) {
  return trace.emotion.top.slice(0, n);
}

export const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));
