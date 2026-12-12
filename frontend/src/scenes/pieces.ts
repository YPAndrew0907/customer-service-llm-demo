// How a byte-level BPE piece is shown. RoBERTa's list was trained on English text: a Chinese, Japanese
// or Korean character is usually not in it and is cut into its 2-3 UTF-8 bytes, one piece each. Such a
// piece has no text of its own (the trace decodes it to U+FFFD), so every scene shows it the same way:
// the character its bytes belong to, with a small mark saying which byte it is ("我" 2/3). The pieces are
// the real pieces and the ids are real; only the label is reconstructed, from the raw `piece` strings.
// Qwen's reply candidates can be bytes too, but of a character that does not exist yet: those are shown
// as their bytes (⟨E6 88⟩), the only honest label for them.
import type { Trace } from "../types/trace";
import { SPACE_MARK } from "../viz/theme";

type Tok = Trace["tokens"][number];

/** The replacement character the trace prints for a piece that is only part of a character. */
export const FRAGMENT = "�";

// GPT-2's byte alphabet (shared by RoBERTa and Qwen): printable Latin-1 bytes stand for themselves,
// the other 68 bytes are mapped, in order, to U+0100 onwards.
const BYTE_OF = (() => {
  const map = new Map<number, number>();
  const printable = (b: number) => (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (printable(b)) map.set(b, b);
    else map.set(256 + n++, b);
  }
  return map;
})();

/** The UTF-8 bytes a raw byte-level piece stands for ("æĪ" -> [0xE6, 0x88]). */
export function pieceBytes(piece: string): number[] {
  return Array.from(piece).map((ch) => BYTE_OF.get(ch.codePointAt(0) ?? -1) ?? 0x3f);
}

/** "E6 88" */
export const hexOf = (bytes: number[]) => bytes.map((b) => b.toString(16).toUpperCase().padStart(2, "0")).join(" ");

/** The bytes form of a piece that is part of a character: ⟨E6 88⟩. */
export const bytesLabel = (piece: string) => `⟨${hexOf(pieceBytes(piece))}⟩`;

const utf8 = new TextDecoder("utf-8", { fatal: true });
function decodeBytes(bytes: number[]): string | null {
  try {
    return utf8.decode(new Uint8Array(bytes));
  } catch {
    return null;
  }
}

/** A non-special piece that is only part of a character (its text is U+FFFD). */
export const isFragment = (t: Tok) => !t.is_special && t.text.includes(FRAGMENT);
/** A non-special piece whose text is whole characters. */
export const isReadable = (t: Tok) => !t.is_special && !t.text.includes(FRAGMENT);
/** A piece with a letter in it: its own text, or the character its bytes belong to. */
export function hasLetter(trace: Trace, i: number): boolean {
  const t = trace.tokens[i];
  if (t.is_special) return false;
  const text = runs(trace).get(i)?.text ?? t.text;
  return /\p{L}/u.test(text);
}
/** True when any piece of the input is part of a character (the message is not in RoBERTa's script). */
export const hasFragments = (trace: Trace) => trace.tokens.some(isFragment);

/** A run of consecutive fragment pieces whose bytes together spell whole characters (`text` null when they never do). */
export interface Run {
  tokens: number[];
  /** the characters the run spells, without the leading space; null when the bytes never complete (the 64-token cut) */
  text: string | null;
}

/**
 * The runs of the input: for every fragment piece, the run it belongs to (readable and special pieces
 * are in no run). Bytes accumulate piece by piece until they decode; a run ends early at a word
 * boundary, a readable piece or the end of the input.
 */
const RUNS = new WeakMap<Trace, Map<number, Run>>();
export function runs(trace: Trace): Map<number, Run> {
  const cached = RUNS.get(trace);
  if (cached) return cached;
  const out = new Map<number, Run>();
  RUNS.set(trace, out);
  const toks = trace.tokens;
  for (let i = 0; i < toks.length; ) {
    if (!isFragment(toks[i])) { i++; continue; }
    const run: Run = { tokens: [], text: null };
    let bytes: number[] = [];
    let j = i;
    while (j < toks.length && isFragment(toks[j]) && (j === i || !toks[j].leading_space)) {
      run.tokens.push(j);
      bytes = bytes.concat(pieceBytes(toks[j].piece));
      j++;
      const text = decodeBytes(bytes);
      if (text !== null) { run.text = text.replace(/^ /, ""); break; }
    }
    for (const k of run.tokens) out.set(k, run);
    i = Math.max(j, i + 1);
  }
  return out;
}

/** What a chip shows for a piece: its text, or the character its bytes belong to with a "k/n" mark. */
export interface PieceView {
  text: string;
  mark?: string;
  leadingSpace: boolean;
}

export function pieceView(trace: Trace, i: number, runMap: Map<number, Run> = runs(trace)): PieceView {
  const t = trace.tokens[i];
  if (t.is_special) return { text: t.piece, leadingSpace: false };
  const run = runMap.get(i);
  if (!run) return { text: t.text, leadingSpace: t.leading_space };
  if (run.text === null) return { text: bytesLabel(t.piece), leadingSpace: t.leading_space };
  return { text: run.text, mark: `${run.tokens.indexOf(i) + 1}/${run.tokens.length}`, leadingSpace: t.leading_space };
}

/** The piece as a one-line label (a column head): "我 2/3". */
export function pieceLabel(trace: Trace, i: number, runMap?: Map<number, Run>): string {
  const v = pieceView(trace, i, runMap);
  return (v.leadingSpace ? SPACE_MARK : "") + v.text + (v.mark ? ` ${v.mark}` : "");
}

/**
 * The piece as a caption names it, quoted: “love”, “␣” (a bare space piece), “<s>”, or for a piece that
 * is part of a character “我” 2/3 (as its chip reads). `q` gives the quote pair (“” by default; "" where
 * a scene uses straight quotes).
 */
export function pieceName(trace: Trace, i: number, q: string = "“”", runMap?: Map<number, Run>): string {
  const t = trace.tokens[i];
  const quote = (s: string) => `${q[0]}${s}${q[1]}`;
  if (t.is_special) return quote(t.piece);
  const run = runMap?.get(i) ?? runs(trace).get(i);
  if (run) {
    if (run.text === null) return `the bytes ${bytesLabel(t.piece)}`;
    const k = `${run.tokens.indexOf(i) + 1}/${run.tokens.length}`;
    if (!/[\p{L}\p{N}]/u.test(run.text)) return `punctuation ${k}`; // a quoted full-width comma reads as a blank
    return `${quote(run.text)} ${k}`;
  }
  const text = t.text.trim();
  return quote(text === "" ? (t.leading_space ? SPACE_MARK : t.text) : text);
}

/**
 * The layout units of the input, in order: a word (the pieces after one leading space, as wordGroups)
 * when it decodes to text; a word that contains byte pieces is split into its runs and single readable
 * pieces, one unit per character. Each unit's `text` is what the typed sentence shows for it (no leading space).
 */
export interface Unit {
  tokens: number[];
  text: string;
  /** the unit is a run of byte pieces (or a lone readable piece inside such a word) rather than a whole word */
  fragmentary: boolean;
}

export function units(trace: Trace, runMap: Map<number, Run> = runs(trace)): Unit[] {
  const toks = trace.tokens;
  const out: Unit[] = [];
  const textOf = (ids: number[]) => ids.map((k) => (runMap.get(k) ? "" : toks[k].text)).join("");
  let word: number[] = [];
  const flush = () => {
    if (!word.length) return;
    if (!word.some((k) => runMap.has(k))) out.push({ tokens: word, text: textOf(word), fragmentary: false });
    else {
      for (let n = 0; n < word.length; ) {
        const run = runMap.get(word[n]);
        if (run) {
          out.push({ tokens: run.tokens, text: run.text ?? `⟨${hexOf(run.tokens.flatMap((k) => pieceBytes(toks[k].piece)))}⟩`, fragmentary: true });
          n += run.tokens.length;
        } else {
          out.push({ tokens: [word[n]], text: toks[word[n]].text, fragmentary: true });
          n++;
        }
      }
    }
    word = [];
  };
  for (const t of toks) {
    if (t.is_special) { flush(); out.push({ tokens: [t.index], text: "", fragmentary: false }); continue; }
    if (t.leading_space) flush();
    word.push(t.index);
  }
  flush();
  return out;
}

/** What the typed sentence prints for a unit: a space (not at the start of a line) and its characters; nothing for a marker or for bytes the cut left incomplete. */
export function unitPrint(trace: Trace, u: Unit, atLineStart: boolean): string {
  const first = trace.tokens[u.tokens[0]];
  if (first.is_special) return "";
  const body = u.text.startsWith("⟨") ? "" : u.text;
  return (first.leading_space && !atLineStart ? " " : "") + body;
}

/** Punctuation that must not start a line. */
const CLOSING = /^[.,;:!?)\]}”’。，、！？：；）」』]/;

export interface WrappedUnit {
  unit: Unit;
  /** the unit's printed text on its line (unitPrint) */
  text: string;
}

/**
 * The typed sentence wrapped into lines of units: a word (the units after one space) stays whole when it
 * fits; a word wider than a line (a Chinese or Japanese sentence has no spaces) breaks between its
 * characters, never before closing punctuation. `fits` judges a line's printed text.
 */
export function wrapUnits(trace: Trace, fits: (text: string) => boolean, runMap: Map<number, Run> = runs(trace)): WrappedUnit[][] {
  const lines: WrappedUnit[][] = [];
  let cur: WrappedUnit[] = [];
  const printed = () => cur.map((w) => w.text).join("");
  const push = (u: Unit) => cur.push({ unit: u, text: unitPrint(trace, u, printed().length === 0) });
  const newline = () => {
    lines.push(cur);
    cur = [];
  };
  // words: a unit that starts with a space (or a marker) opens one; the characters of a word cut into bytes follow it
  const words: Unit[][] = [];
  for (const u of units(trace, runMap)) {
    const first = trace.tokens[u.tokens[0]];
    const last = words[words.length - 1];
    const lastFirst = last ? trace.tokens[last[0].tokens[0]] : null;
    if (last && !first.is_special && !first.leading_space && lastFirst && !lastFirst.is_special) last.push(u);
    else words.push([u]);
  }
  for (const word of words) {
    const atStart = printed().length === 0;
    const text = word.map((u, j) => unitPrint(trace, u, atStart && j === 0)).join("");
    if (!text || fits(printed() + text)) { word.forEach(push); continue; }
    if (!atStart) newline();
    if (fits(word.map((u, j) => unitPrint(trace, u, j === 0)).join(""))) { word.forEach(push); continue; }
    for (const u of word) {
      const w = unitPrint(trace, u, printed().length === 0);
      if (printed().length > 0 && !fits(printed() + w) && !CLOSING.test(u.text)) newline();
      push(u);
    }
  }
  if (cur.length) lines.push(cur);
  return lines;
}

/**
 * True when the message is in a space-delimited script (its pieces have no byte fragments and no wide
 * glyphs), so "words" (wordGroups) is an honest count; otherwise the scenes count pieces.
 */
export function spaceDelimited(trace: Trace): boolean {
  const wide = /[ᄀ-ᅟ⺀-꓏가-힣豈-﫿︰-﹏＀-｠]|\p{Extended_Pictographic}/u;
  return trace.tokens.every((t) => t.is_special || (!t.text.includes(FRAGMENT) && !wide.test(t.text)));
}

/**
 * A reply-model token as a label: its text, or, for a byte that is only part of a character the model has
 * not finished (text U+FFFD), its bytes: ⟨F0 9F⟩ (a leading space kept, so the label can show its ␣).
 */
export function genTokenText(t: { token: string; piece: string }): string {
  if (!t.token.includes(FRAGMENT)) return t.token;
  const bytes = pieceBytes(t.piece);
  const lead = bytes[0] === 0x20 ? " " : "";
  return `${lead}⟨${hexOf(lead ? bytes.slice(1) : bytes)}⟩`;
}

/**
 * True when the message reads as English to the encoder: a space-delimited script whose words are mostly
 * one piece each (in Malay, say, most words are cut into 2-3 pieces; the scores of the English-trained
 * emotion model then say little).
 */
export function looksEnglish(trace: Trace): boolean {
  if (!spaceDelimited(trace)) return false;
  const toks = trace.tokens;
  let words = 0;
  let cut = 0;
  for (const u of units(trace)) {
    if (toks[u.tokens[0]].is_special || !/\p{L}/u.test(u.text)) continue;
    words++;
    // extra pieces that are letters (a contraction or punctuation piece is split off from any word)
    if (u.tokens.slice(1).some((i) => /^\p{L}+$/u.test(toks[i].text))) cut++;
  }
  return words === 0 || cut / words < 0.5;
}

/** The characters of the input the encoder read: all of them, or the first n when the 64-token cut applies. */
export function charsRead(trace: Trace): { read: number; total: number } {
  const total = Array.from(trace.input.text).length;
  if (!trace.input.truncated) return { read: total, total };
  const bytes = trace.tokens.filter((t) => !t.is_special).flatMap((t) => pieceBytes(t.piece));
  const text = new TextDecoder().decode(new Uint8Array(bytes)).replace(/\uFFFD+$/, "");
  return { read: Math.min(total, Array.from(text).length), total };
}
