import { useMemo } from "react";
import gsap from "gsap";
import type { Trace } from "../types/trace";
import { fadeIn, fadeOut, holdBeat } from "../viz/anim";
import { Caption, Label, Scene, UI, monoWidth, uiWidthEstimate } from "../viz/primitives";
import { theme } from "../viz/theme";
import { useSceneTimeline } from "../viz/timeline";
import { L } from "./layout";
import { charsRead, wrapUnits } from "./pieces";
import type { SceneProps } from "./types";

// ------------------------------------------------------------------ sentence layout (shared with S02)

/** Type sizes of the input sentence: fades in at `big`, rests at `size` on L.sentenceY (where scene 2 starts). */
export const SENTENCE = {
  big: 36,
  size: 30,
  /** line pitch in em */
  lineH: 1.35,
  /** vertical centre of the sentence block while it is big */
  bigCenterY: 330,
  /** the widest line, in both the ui font at `big` and the mono font at `size` (scene 2 re-sets it in mono) */
  maxW: L.W - 2 * L.marginX,
} as const;

export interface SentenceLine {
  /** layout units (token indices, from units()) on this line: words, or the characters of a word that was cut into bytes; special tokens print nothing */
  groups: number[][];
  /** printed text of each unit: leading space (not at the start of a line) + the unit's text; "" for specials */
  words: string[];
}

/**
 * Break the sentence into lines at word boundaries so that every line fits SENTENCE.maxW both in the
 * ui font at the big size (estimated) and in the mono font at the resting size (exact), since scene 2
 * re-sets the same lines in mono. A word wider than a line (a Chinese or Japanese sentence has no
 * spaces) breaks between its characters. Lines are built from the tokens, so scene 2 can find every piece.
 */
export function sentenceLines(trace: Trace): SentenceLine[] {
  const greedy = breakLines(trace, SENTENCE.maxW);
  if (greedy.length < 2) return greedy;
  // balance: the narrowest width that still needs no more lines, so the last line is not an orphan
  let lo = SENTENCE.maxW / 2;
  let hi = SENTENCE.maxW;
  for (let k = 0; k < 12; k++) {
    const mid = (lo + hi) / 2;
    if (breakLines(trace, mid).length <= greedy.length) hi = mid;
    else lo = mid;
  }
  return breakLines(trace, hi);
}

function breakLines(trace: Trace, maxW: number): SentenceLine[] {
  const fits = (s: string) => uiWidthEstimate(s, SENTENCE.big) <= maxW && monoWidth(s, SENTENCE.size) <= maxW;
  return wrapUnits(trace, fits).map((line) => ({ groups: line.map((w) => w.unit.tokens), words: line.map((w) => w.text) }));
}

/** Centre-line y of each sentence line at rest (size SENTENCE.size, first line on L.sentenceY). */
export function sentenceRestY(nLines: number): number[] {
  return Array.from({ length: nLines }, (_, k) => L.sentenceY + k * SENTENCE.lineH * SENTENCE.size);
}

function sentenceBigY(nLines: number): number[] {
  const pitch = SENTENCE.lineH * SENTENCE.big;
  const top = SENTENCE.bigCenterY - ((nLines - 1) * pitch) / 2;
  return Array.from({ length: nLines }, (_, k) => top + k * pitch);
}

/**
 * The sentence as typed, one centred `<text>` per line with one `<tspan>` per word (class `s-word`),
 * in the ui font. Scene 1 animates it; scene 2 draws it at rest as its first frame.
 */
export function SentenceText({ lines, ys, size, cut = false }: { lines: SentenceLine[]; ys: number[]; size: number; cut?: boolean }) {
  return (
    <g className="sentence">
      {lines.map((line, k) => (
        <text
          key={k}
          className="s-line"
          data-line={k}
          x={L.W / 2}
          y={ys[k]}
          textAnchor="middle"
          dominantBaseline="central"
          fontFamily={UI}
          fontSize={size}
          fill={theme.text}
          style={{ whiteSpace: "pre" }}
        >
          {line.words.map((w, j) => (w ? <tspan key={j} className="s-word">{w}</tspan> : null))}
          {cut && k === lines.length - 1 && <tspan className="s-word">…</tspan>}
        </text>
      ))}
    </g>
  );
}

// ------------------------------------------------------------------ scene

/** Scene 1's two captions; scene 2 opens on the second one still showing and fades it out. */
export const S01_CAPTIONS = [
  "A computer cannot read this. It can only add and multiply.",
  "So the first job is to turn text into numbers.",
] as const;

/** every caption stays fully visible at least this long (seconds at 1x) */
const CAPTION_HOLD = 3.0;
/** how long scene 2 keeps scene 1's last caption up before fading it out */
export const S01_CARRY = 0.05;

/** The note under a message the 64-token cut shortened (the same sentence as the chrome's, with the character count). */
export function truncationNote(trace: Trace): string | null {
  if (!trace.input.truncated) return null;
  const { read, total } = charsRead(trace);
  return `The encoder reads only the first ${trace.input.max_tokens} tokens of this message (${read} of ${total} characters).`;
}

export default function S01Input({ trace, controls }: SceneProps) {
  const lines = useMemo(() => sentenceLines(trace), [trace]);
  const restY = sentenceRestY(lines.length);
  const bigY = sentenceBigY(lines.length);
  const note = truncationNote(trace);

  const ref = useSceneTimeline(
    (tl, root) => {
      const words = Array.from(root.querySelectorAll<SVGTSpanElement>(".s-word"));
      const lineEls = Array.from(root.querySelectorAll<SVGTextElement>(".s-line"));
      const caps = Array.from(root.querySelectorAll<SVGGElement>(".s01-cap"));

      // 1. the sentence, word by word, complete within the first second. Chromium ignores `opacity`
      //    on <tspan>, so the reveal tweens fill-opacity.
      gsap.set(words, { attr: { "fill-opacity": 0 } });
      const stagger = Math.min(0.05, 0.5 / Math.max(words.length - 1, 1));
      tl.to(words, { attr: { "fill-opacity": 1 }, duration: 0.35, ease: theme.ease.smooth, stagger }, 0);

      // 2. the caption states the problem (fully visible from 0.85 s)
      fadeIn(tl, caps[0], 0.4, 0.45);
      fadeIn(tl, root.querySelector(".s01-note"), 0.4, 0.6);
      tl.addLabel("move", 0.85 + CAPTION_HOLD);

      // 3. the sentence shrinks and rises to where scene 2 picks it up; the caption gives the plan.
      //    Scene 2 opens on this caption and fades it out, so the boundary is not a cut.
      fadeOut(tl, caps[0], 0.3, "move");
      fadeOut(tl, root.querySelector(".s01-note"), 0.3, "move");
      fadeIn(tl, caps[1], 0.4, "move+=0.2");
      lineEls.forEach((el, k) => {
        tl.to(el, { attr: { "font-size": SENTENCE.size, y: restY[k] }, duration: 1.0, ease: theme.ease.inOut }, "move");
      });
      // the second caption is fully visible from move+0.6 (the move ends at move+1.0); scene 2 opens
      // on it and keeps it a further S01_CARRY seconds before fading it out (fully visible 3 s in all)
      holdBeat(tl, 0.6 + CAPTION_HOLD - S01_CARRY - 1.0);
    },
    [trace],
    controls,
  );

  return (
    <Scene ref={ref} aria-label="Input">
      <SentenceText lines={lines} ys={bigY} size={SENTENCE.big} cut={!!note} />
      {note && (
        <g className="s01-note" style={{ opacity: 0 }}>
          <Label x={L.W / 2} y={bigY[bigY.length - 1] + SENTENCE.lineH * SENTENCE.big + 10} text={note} size={18} color={theme.textDim} />
        </g>
      )}
      {S01_CAPTIONS.map((c, i) => (
        <Caption key={i} className="s01-cap" text={c} y={L.captionY} />
      ))}
    </Scene>
  );
}
