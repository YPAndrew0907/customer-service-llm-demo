// A pure module (no import.meta), so the e2e spec can import it in Node.

/** A question and its answer, typed into the input as `Q: <question> A: <answer>`. */
export interface TeachPair {
  question: string;
  answer: string;
}

/** The question label at the very start: Q or 问, then an ASCII or full-width colon (any case). */
const Q_LABEL = /^(?:q|问)[:：]/iu;
/**
 * The answer label: A after white space, or 答 after white space or punctuation (Chinese text puts no
 * space before it, as in "问：…？答：…"). The first one starts the answer; a later "A:" belongs to it.
 */
const A_LABEL = /(?<=\s)(?:a|答)[:：]|(?<=\p{P})答[:：]/iu;

/** Trimmed, with runs of white space as one space (the server stores the pair the same way). */
const squash = (s: string) => s.trim().replace(/\s+/g, " ");

/** `Q: <question> A: <answer>` as its two parts, or null when the text is not such a command. */
export function parseTeach(text: string): TeachPair | null {
  const t = text.trim();
  const q = Q_LABEL.exec(t);
  if (!q) return null;
  const rest = t.slice(q[0].length);
  const a = A_LABEL.exec(rest);
  if (!a) return null;
  const question = squash(rest.slice(0, a.index));
  const answer = squash(rest.slice(a.index + a[0].length));
  return question && answer ? { question, answer } : null;
}
