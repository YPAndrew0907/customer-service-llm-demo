// Scene 9: the numbers become words. Scene 8's chart shrinks to its top 3 in place; the tone rule the top
// emotion picks and the closest FAQ question (scene 7, with its answer when it matched) join it; the system prompt assembles sentence by sentence and the spans written
// from those numbers are traced back to their sources; the prompt becomes the message list, a second
// model is introduced, and, for the local model, the messages cross-fade into the chat-template text
// and its tokens. The scene ends on the template and its token row, where scene 10 continues. Everything
// shown comes from the trace and the generation's `prompt` event; the scene waits (and never
// completes) until that event exists.
import gsap from "gsap";
import { useMemo } from "react";
import type { GenPromptData, Trace } from "../types/trace";
import { drawPath, fadeIn, fadeOut, holdBeat, recolor } from "../viz/anim";
import {
  ARROW_HEAD, arrowMarkerId, Caption, KNOCKOUT, Label, MONO, MONO_EM, NUM_STYLE, Scene, Tex, TokenChip, tokenChipLayout, UI, UI_EM,
  uiWidthEstimate,
} from "../viz/primitives";
import { fmt, role, SPACE_MARK, theme, tokenColor } from "../viz/theme";
import { useSceneTimeline } from "../viz/timeline";
import { L, visibleTokenIndices } from "./layout";
import { genTokenText } from "./pieces";
import { promptAssembly } from "./promptText";
import { emotionVerdict } from "./S08Emotion";
import { Captions, elideLine, templateBlock, TemplateLines, TPL, TCW, type SpanTag, wrapUiText } from "./S10Decode";
import type { LegacyGenState as GenState, LegacySceneProps as SceneProps } from "./types";

type Timeline = gsap.core.Timeline;

// scene 8's final chart (S08Emotion chartGeom): this scene's first frame redraws it, then shrinks it
const C8 = { x0: 150, x1: 1160, top: 160, base: 440, nTop: 8, tailSlot: 10, groupGap: 28, barW: 44, tailW: 6, labelSize: 16 } as const;

// left column: the top 3 (same p scale as scene 8, half the height), the tone rule and the closest FAQ question
const MINI = { x0: 64, x1: 400, top: 168, base: 300 } as const;
// text width of the column, label size, the answer's width / size / line pitch (15-unit mono, a little wider than the
// column so a whole FAQ answer fits without an ellipsis), lowest point (above a two-line caption), and the x of the two
// connectors' vertical runs in the gap before the prompt. The tone connector leaves the rule names (higher) for the
// tone sentence (higher), the facts connector the answer (lower) for the facts sentence (lower): with the tone gutter
// left of the facts gutter the two never cross.
const LEFT = { colW: MINI.x1 - MINI.x0, size: 15, answerW: 418 - MINI.x0, answerSize: 15, answerPitch: 20, bottom: 622, toneGutter: 428, factsGutter: 444 } as const;
// the tone rules (data/tones.json) in their fixed display order; prompt_parts.tone.rule names the one used
const TONE_RULES = ["upset", "worried", "let down", "neutral", "happy"];
// the strings of this stage
const TONE_NOTE = ["Hand-written rule (not a model):", "the top emotion picks the tone."]; // s09.toneRuleNote
const CAP1 = "The numbers become words again: the tone rule from the emotion and the facts from the FAQ are written into the reply model's instructions."; // s09.cap1
const CAP1_NO_MATCH = "The numbers become words again: the tone rule and a no-match note are written into the reply model's instructions."; // s09.cap1NotMatched
const ANSWER_LABEL = "Its answer (the facts)"; // s09.answerLabel
const NO_ANSWER_LABEL = "No answer: nothing in the FAQ fits"; // s09.noAnswerLabel

// right column: the system prompt in mono (exact widths, so spans can be located without measuring)
const P = { x0: 460, x1: L.W - L.marginX, size: 17, top: 152, pitch: 32, routeY: 118, titleY: 96 } as const;
const PCW = P.size * MONO_EM;
const PCOLS = Math.floor((P.x1 - P.x0) / PCW);

// message list (phase 2): roles on the left, the system block moved next to its role
const M = { roleX: L.marginX, x0: 196, gap: 14 } as const;

// chat template (phase 3, local only): its lines and positions come from S10Decode's templateBlock, which scene 10 starts from
/** The prompt's token row (chips with their ids under them), the last thing scene 9 shows and the first scene 10 moves. */
export const CHIP = { size: 22, gap: 14, idSize: 15 } as const;

/** A prompt token as chip text: ↵ for newlines, a leading space as the chip's own marker, other spaces as SPACE_MARK. */
export function promptChipText(tok: string) {
  const raw = tok.replace(/\r?\n/g, "↵").replace(/\t/g, "⇥");
  const leadingSpace = raw.startsWith(" ") && raw.trim().length > 0;
  return { text: leadingSpace ? raw.slice(1) : raw.replace(/ /g, SPACE_MARK), leadingSpace };
}

/**
 * Where scene 9 leaves the prompt's token row (its last frame): one entry per shown prompt token
 * (visibleTokenIndices over prompt_tokens, the middle folded into one ellipsis at `ell`), each chip's
 * group translated to (x, chipRowY), TokenChip at size CHIP.size, its id centred under it at idY (local).
 * `from` gives each token's source point in the template text (scene 9 drops the chips from there).
 */
export function promptChipRow(trace: Trace, p: GenPromptData, from?: (ti: number) => [number, number] | null) {
  const toks = p.prompt_tokens ?? [];
  const chipRowY = templateBlock(trace, p).chipRowY;
  const chipRow = (max: number) => {
    const vis = visibleTokenIndices(toks.length, max);
    let cx = TPL.x0;
    let ell: number | null = null;
    const chips = vis.shown.map((ti, j) => {
      const t = toks[ti];
      const { text, leadingSpace } = promptChipText(genTokenText(t));
      const lay = tokenChipLayout({ text, leadingSpace, size: CHIP.size });
      const idW = String(t.id).length * MONO_EM * CHIP.idSize;
      const left = Math.min(0, (lay.w - idW) / 2);
      const footprint = Math.max(lay.w, (lay.w + idW) / 2) - left;
      const x = cx - left;
      cx += footprint + CHIP.gap;
      if (vis.gapAfter !== null && j === vis.gapAfter) {
        ell = cx + 4;
        cx += 40;
      }
      return { key: ti, text, leadingSpace, id: t.id, x, w: lay.w, idY: lay.underlineY + 5 + CHIP.idSize * 0.6, special: /^<\|.*\|>$/.test(t.token), from: from ? from(ti) : null };
    });
    return { chips, ell, right: cx - CHIP.gap };
  };
  let row = chipRow(L.maxDetailTokens);
  for (let max = L.maxDetailTokens - 2; row.right > L.W - L.marginX && max >= 4; max -= 2) row = chipRow(max);
  return { ...row, chipRowY };
}
export type PromptChipRowLayout = ReturnType<typeof promptChipRow>;

/** The token row as scene 9 draws it: `chipClass` on each chip group (data-index = prompt token index), `ellClass` on the ellipsis. */
export function PromptChips({ row, chipClass, ellClass, chipStyle }: { row: PromptChipRowLayout; chipClass: string; ellClass: string; chipStyle?: React.CSSProperties }) {
  return (
    <>
      {row.chips.map((c) => (
        <g key={c.key} className={chipClass} data-index={c.key} transform={`translate(${c.x} ${row.chipRowY})`} data-fx={c.from?.[0]} data-fy={c.from?.[1]} data-x={c.x} data-y={row.chipRowY} style={chipStyle}>
          <TokenChip x={0} y={0} text={c.text} leadingSpace={c.leadingSpace} color={tokenColor(c.key, c.special)} special={c.special} size={CHIP.size} />
          <text x={c.w / 2} y={c.idY} textAnchor="middle" dominantBaseline="central" fontFamily={MONO} fontSize={CHIP.idSize} fill={theme.textDim} style={NUM_STYLE}>{String(c.id)}</text>
        </g>
      ))}
      {row.ell !== null && <text className={ellClass} x={row.ell} y={row.chipRowY} dominantBaseline="central" fontFamily={MONO} fontSize={CHIP.size} fill={theme.textDim} style={chipStyle}>…</text>}
    </>
  );
}

// ------------------------------------------------------------------ text helpers

/** Greedy word wrap in a mono grid; each line keeps its offset into `text`. */
function wrapMono(text: string, maxChars: number): { text: string; start: number }[] {
  const out: { text: string; start: number }[] = [];
  const re = /\S+/g;
  let m: RegExpExecArray | null;
  let start = -1;
  let end = 0;
  while ((m = re.exec(text))) {
    const wEnd = m.index + m[0].length;
    if (start < 0) { start = m.index; end = wEnd; continue; }
    if (wEnd - start > maxChars) {
      out.push({ text: text.slice(start, end), start });
      start = m.index;
    }
    end = wEnd;
  }
  if (start >= 0) out.push({ text: text.slice(start, end), start });
  return out;
}

/** Word wrap for UI-font text using the conservative width estimate; at most `maxLines`, the last one ellipsised. */
function wrapUi(text: string, size: number, width: number, maxLines: number): string[] {
  const maxChars = Math.max(8, Math.floor(width / (UI_EM * size)));
  const lines = wrapMono(text, maxChars).map((l) => l.text);
  if (lines.length <= maxLines) return lines;
  const kept = lines.slice(0, maxLines);
  kept[maxLines - 1] = kept[maxLines - 1].replace(/\s*\S*$/, "") + " …";
  return kept;
}

/** Mono word wrap in at most `maxLines` lines, the last one ending in " …" when the text goes on. */
function wrapMonoLines(text: string, cols: number, maxLines: number): string[] {
  const lines = wrapMono(text, cols).map((l) => l.text);
  if (lines.length <= maxLines) return lines;
  const kept = lines.slice(0, maxLines);
  kept[maxLines - 1] = kept[maxLines - 1].replace(/\s*\S*$/, "") + " …";
  return kept;
}

/** A dim note on one line if it fits, else two: at the colon when both halves fit, otherwise balanced. */
function splitNote(text: string, size: number, width: number): string[] {
  if (uiWidthEstimate(text, size) <= width) return [text];
  const at = text.indexOf(": ");
  if (at > 0) {
    const a = text.slice(0, at + 1);
    const b = text.slice(at + 2);
    if (uiWidthEstimate(a, size) <= width && uiWidthEstimate(b, size) <= width) return [a, b];
  }
  return wrapUiText(text, size, width);
}

function splitSentences(s: string): { text: string; start: number }[] {
  const out: { text: string; start: number }[] = [];
  const re = /[^\s][\s\S]*?(?:[.!?](?=\s|$)|$)/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(s))) {
    if (!m[0].trim()) break;
    out.push({ text: m[0], start: m.index });
    if (re.lastIndex >= s.length) break;
  }
  return out;
}

type Tag = SpanTag | null;
interface Run { text: string; tag: Tag }
interface PLine { runs: Run[]; y: number; len: number; start: number; sent: number }

/** Role-aware message paragraphs wrap across sentences; older recordings keep their sentence reveals. */
function promptLines(sp: string, spans: { tag: Exclude<Tag, null>; start: number; end: number }[], roleAware = false): PLine[] {
  const tagAt = (i: number): Tag => spans.find((s) => i >= s.start && i < s.end)?.tag ?? null;
  const lines: PLine[] = [];
  let offset = 0;
  const sentences = sp.split("\n").flatMap((paragraph) => {
    const chunks = roleAware ? [{ text: paragraph, start: 0 }] : splitSentences(paragraph);
    const parts = chunks.map((sent) => ({ ...sent, start: sent.start + offset }));
    offset += paragraph.length + 1;
    return parts;
  });
  sentences.forEach((sent, si) => {
    for (const w of wrapMono(sent.text, PCOLS)) {
      const g0 = sent.start + w.start;
      const runs: Run[] = [];
      for (let i = 0; i < w.text.length; i++) {
        const tag = tagAt(g0 + i);
        const last = runs[runs.length - 1];
        if (last && last.tag === tag) last.text += w.text[i];
        else runs.push({ text: w.text[i], tag });
      }
      lines.push({ runs, y: P.top + lines.length * P.pitch, len: w.text.length, start: g0, sent: si });
    }
  });
  if (roleAware) {
    const pitch = Math.min(P.pitch, (610 - P.top) / Math.max(1, lines.length - 1));
    lines.forEach((line, index) => { line.y = P.top + index * pitch; });
  }
  return lines;
}

/** First (line, column) where a tagged span begins, and the column where it ends on that line. */
function spanPos(lines: PLine[], tag: Exclude<Tag, null>) {
  for (let li = 0; li < lines.length; li++) {
    let col = 0;
    for (const r of lines[li].runs) {
      if (r.tag === tag) return { line: li, c0: col, c1: col + r.text.length };
      col += r.text.length;
    }
  }
  return null;
}

/** An orthogonal connector with rounded corners through the given points (the last segment ends at the arrow tip minus the head). */
function elbowPath(pts: [number, number][], r = 10, width = 2): string {
  const head = ARROW_HEAD.inset * width; // the marker's tip sits this far beyond the path's end
  const p = pts.map((q) => [...q] as [number, number]);
  const [ax, ay] = p[p.length - 2];
  const [bx, by] = p[p.length - 1];
  const d = Math.hypot(bx - ax, by - ay) || 1;
  p[p.length - 1] = [bx - ((bx - ax) / d) * head, by - ((by - ay) / d) * head];
  let s = `M ${p[0][0]} ${p[0][1]}`;
  for (let i = 1; i < p.length - 1; i++) {
    const [x0, y0] = p[i - 1];
    const [x1, y1] = p[i];
    const [x2, y2] = p[i + 1];
    const d1 = Math.hypot(x1 - x0, y1 - y0) || 1;
    const d2 = Math.hypot(x2 - x1, y2 - y1) || 1;
    const rr = Math.min(r, d1 / 2, d2 / 2);
    s += ` L ${x1 - ((x1 - x0) / d1) * rr} ${y1 - ((y1 - y0) / d1) * rr} Q ${x1} ${y1} ${x1 + ((x2 - x1) / d2) * rr} ${y1 + ((y2 - y1) / d2) * rr}`;
  }
  s += ` L ${p[p.length - 1][0]} ${p[p.length - 1][1]}`;
  return s;
}

function shortModel(model: string) {
  return model.split("/").pop() || model;
}

function q<T extends Element = SVGGraphicsElement>(root: ParentNode, sel: string): T | null {
  return root.querySelector(sel) as T | null;
}
function qa<T extends Element = SVGGraphicsElement>(root: ParentNode, sel: string): T[] {
  return Array.from(root.querySelectorAll(sel)) as T[];
}

const HIDDEN = { opacity: 0 } as const;

// ------------------------------------------------------------------ entry

export default function S09Prompt(props: SceneProps) {
  // remount when the prompt arrives: the whole layout changes, so rebuild from a fresh DOM
  return <PromptStage key={props.gen.prompt ? "ready" : "waiting"} {...props} />;
}

function PromptStage({ trace, gen, controls }: SceneProps) {
  const p = gen.prompt;
  const lay = useMemo(() => (p ? promptLayout(trace, p) : null), [trace, p]);
  const ref = useSceneTimeline(
    (tl, root) => {
      if (!p || !lay) {
        fadeIn(tl, q(root, ".s9-wait"), 0.6, 0);
        // never completes: the stage must not advance before the prompt exists (rebuilt on arrival)
        tl.to({}, { duration: 1, repeat: -1 });
        return;
      }
      buildPrompt(tl, root, p, lay);
    },
    [p],
    controls,
  );
  return (
    <Scene ref={ref} aria-label="Prompt">
      {p && lay ? <PromptBody trace={trace} p={p} lay={lay} /> : <Waiting gen={gen} />}
    </Scene>
  );
}

function Waiting({ gen }: { gen: GenState }) {
  const err = gen.status === "error";
  return (
    <Label
      className="s9-wait"
      x={L.W / 2}
      y={330}
      text={err ? `the reply model failed: ${gen.error ?? "unknown error"}` : "waiting for the reply model…"}
      color={err ? theme.red : theme.textDim}
    />
  );
}

// ------------------------------------------------------------------ layout from the data

type Layout = ReturnType<typeof promptLayout>;

function promptLayout(trace: Trace, p: GenPromptData) {
  const e = trace.emotion;
  const assembly = promptAssembly(trace, p);
  const sp = assembly.text;
  const top3 = e.top.slice(0, 3);
  const best = trace.similarity.references[0];

  // ---- scene 8's chart (geometry as S08Emotion's chartGeom) and the mini chart it becomes
  const order = e.p.map((v, i) => ({ p: v, label: e.labels[i] })).sort((a, b) => b.p - a.p);
  const n = order.length;
  const nTop = Math.min(C8.nTop, n);
  const pMax = Math.max(0.6, Math.ceil(Math.max(...order.map((o) => o.p)) * 10) / 10);
  const groupGap = n > nTop ? C8.groupGap : 0;
  const slot8 = (C8.x1 - C8.x0 - (n - nTop) * C8.tailSlot - groupGap) / nTop;
  const cx8 = (r: number) => (r < nTop ? C8.x0 + (r + 0.5) * slot8 : C8.x0 + nTop * slot8 + groupGap + (r - nTop + 0.5) * C8.tailSlot);
  const y8 = (v: number) => C8.base - (v / pMax) * (C8.base - C8.top);
  const w8 = order.slice(0, nTop).map((o) => uiWidthEstimate(o.label, C8.labelSize));
  const stagger8 = w8.some((w, i) => i > 0 && (w + w8[i - 1]) / 2 > slot8 - 8);
  const ticks8: number[] = [];
  for (let v = 0; v <= pMax + 1e-9; v += 0.25) ticks8.push(Math.round(v * 100) / 100);
  const mslot = (MINI.x1 - MINI.x0) / 3;
  const mcx = (r: number) => MINI.x0 + (r + 0.5) * mslot;
  const my = (v: number) => MINI.base - (v / pMax) * (MINI.base - MINI.top);
  const wm = order.slice(0, 3).map((o) => uiWidthEstimate(o.label, C8.labelSize));
  const staggerM = wm.some((w, i) => i > 0 && (w + wm[i - 1]) / 2 > mslot - 8);
  const label8Y = (r: number) => C8.base + 20 + (stagger8 && r % 2 === 1 ? 22 : 0);
  const labelMY = (r: number) => MINI.base + 20 + (staggerM && r % 2 === 1 ? 22 : 0);
  const c8caption = emotionVerdict(e);

  // ---- the spans of the system prompt that were written from numbers, located by their trace values
  const spans = assembly.spans;
  const sim = trace.similarity;
  const matched = !!sim.matched;
  const answer = p.prompt_parts ? p.prompt_parts.facts?.text ?? null : matched ? best?.answer || null : null;

  const lines = promptLines(sp, spans, assembly.roleAware);
  const emoPos = spanPos(lines, "emo");
  const tonePos = spanPos(lines, "tone");
  const factsPos = spanPos(lines, "facts");

  // ---- the tone rule: the five rule names in their fixed order, the one prompt_parts names lit
  const rule = p.prompt_parts?.tone?.rule ?? null;
  const names = rule && !TONE_RULES.includes(rule) ? [...TONE_RULES, rule] : [...TONE_RULES];
  const sepW = uiWidthEstimate(" ·", LEFT.size);
  let nx = MINI.x0;
  const ruleNames = names.map((name) => {
    const w = uiWidthEstimate(name, LEFT.size);
    const item = { name, x: nx, w, lit: name === rule };
    nx += w + sepW;
    return item;
  });
  // s09.toneRuleLabel: the emotion the prompt names and the rule it picks
  const toneLabel = rule ? `Tone rule for ${p.prompt_parts?.emotion?.label ?? order[0]?.label ?? ""}: ${rule}` : "Tone rule";
  const toneNote = TONE_NOTE.flatMap((t) => splitNote(t, LEFT.size, LEFT.colW));

  // ---- the closest FAQ question under it, and its answer (the facts) when it matched
  const closestLabel = best
    ? matched ? `Closest question (cosine ${fmt(best.cos, 3)})` : `Closest (${fmt(best.cos, 3)}, under the match line ${fmt(sim.threshold, 2)})`
    : null;
  const quote = best ? wrapUi(`“${best.text}”`, 18, LEFT.answerW, 2) : [];
  // the whole answer (FAQ answers are at most 35 words); the stack below shrinks its gaps to make room
  const answerCols = Math.floor(LEFT.answerW / (LEFT.answerSize * MONO_EM));
  const answerLines = answer ? wrapMonoLines(answer, answerCols, 8) : [];

  // ---- the left column stacked under the mini chart's labels; the gaps shrink before anything would reach the caption
  const stack = (g: number) => {
    let y = labelMY(staggerM ? 1 : 0) + 34 * g;
    const toneHeadY = y; y += 34; // not shrunk: the tone connector runs in the gap under the heading
    const namesY = y; y += 24 * g;
    const noteY0 = y; y += (toneNote.length - 1) * 20 + 34 * g;
    const closestY = y; y += 26 * g;
    const quoteY0 = y; y += (Math.max(1, quote.length) - 1) * 24 + 30 * g;
    const answerLabelY = y; y += 24 * g;
    const answerY0 = y;
    const bottom = (answerLines.length ? answerY0 + (answerLines.length - 1) * LEFT.answerPitch : answerLabelY) + 10;
    return { toneHeadY, namesY, noteY0, closestY, quoteY0, answerLabelY, answerY0, bottom };
  };
  let lc = stack(1);
  for (let g = 0.95; lc.bottom > LEFT.bottom && g >= 0.5; g -= 0.05) lc = stack(g);

  // ---- connectors: emotion number -> its span (over the top of the prompt, dropping onto the span);
  // lit rule name -> the tone sentence (which starts a line); the answer -> the facts span (dropping onto its start)
  let emoPath: string | null = null;
  if (emoPos && order[0]) {
    const sx = mcx(0);
    const sy = my(order[0].p) - 14 - 12;
    const above = emoPos.line > 0 ? lines[emoPos.line - 1].len : -2;
    const col = Math.min(Math.max(above + 2, emoPos.c0 + 0.5), emoPos.c1 - 0.5);
    const dx = P.x0 + col * PCW;
    const ty = lines[emoPos.line].y - P.size * 0.75;
    emoPath = elbowPath([[sx, sy], [sx, P.routeY], [dx, P.routeY], [dx, ty]]);
  }
  let tonePath: string | null = null;
  const lit = ruleNames.find((r) => r.lit);
  if (tonePos && lit) {
    // up from the lit name into the gap under the heading, right to the gutter, up to the tone line, into its start
    const sx = lit.x + lit.w / 2;
    const sy = lc.namesY - 9;
    const gy = lc.namesY - 17;
    const ty = lines[tonePos.line].y;
    const tx = tonePos.c0 === 0 ? P.x0 - 6 : P.x0 + tonePos.c0 * PCW - 6;
    tonePath = elbowPath([[sx, sy], [sx, gy], [LEFT.toneGutter, gy], [LEFT.toneGutter, ty], [tx, ty]], 6);
  }
  let factsPath: string | null = null;
  if (factsPos && answerLines.length) {
    // as the tone connector: right from the answer's first line to the gutter, up to the line the facts sentence
    // starts on, then right into the start of that line (never across the prompt text, never down onto a word)
    const li = lines.findIndex((ln) => ln.sent === lines[factsPos.line].sent); // the first line of the facts sentence
    const sx = MINI.x0 + Array.from(answerLines[0]).length * LEFT.answerSize * MONO_EM + 10;
    const sy = lc.answerY0;
    const ty = lines[li].y;
    factsPath = elbowPath([[sx, sy], [LEFT.factsGutter, sy], [LEFT.factsGutter, ty], [P.x0 - 6, ty]], 6);
  }

  // ---- message list (phase 2)
  // With role-aware parts, the assembly already displays every actual message and its role.
  const msgs = assembly.roleAware ? [] : p.messages;
  const sysIsFirst = msgs[0]?.role === "system";
  const rest = sysIsFirst ? msgs.slice(1) : msgs;
  const lastSysY = lines.length ? lines[lines.length - 1].y : P.top;
  const contentCols = Math.floor((L.W - L.marginX - M.x0) / PCW);
  const short = (t: string, max: number) => elideLine(t, [], max).text;
  const rows: { role: string; lines: string[]; y: number; dim: boolean; idx: number }[] = [];
  let y = (sysIsFirst ? lastSysY : P.top - P.pitch) + P.pitch + M.gap;
  const history = rest.slice(0, -1);
  const shownHistory = history.slice(-4);
  const hiddenHistory = history.length - shownHistory.length;
  let skipped: { y: number; n: number } | null = null;
  if (hiddenHistory > 0) { skipped = { y, n: hiddenHistory }; y += P.pitch; }
  shownHistory.forEach((m) => {
    rows.push({ role: m.role, lines: [short(m.content.replace(/\s+/g, " "), contentCols)], y, dim: true, idx: msgs.indexOf(m) });
    y += P.pitch;
  });
  const last = rest[rest.length - 1];
  if (last) {
    const wl = wrapMono(last.content.replace(/\s+/g, " "), contentCols).map((l) => l.text);
    const shown = wl.length > 3 ? [...wl.slice(0, 2), short(wl.slice(2).join(" "), contentCols)] : wl;
    rows.push({ role: last.role, lines: shown, y: y + 4, dim: false, idx: msgs.length - 1 });
    y += 4 + shown.length * P.pitch;
  }
  const msgBottom = assembly.roleAware ? lastSysY : y;
  const dropped = p.history_dropped ?? 0;
  const cap = p.max_prompt_tokens ? ` to fit ${p.max_prompt_tokens.toLocaleString("en-US")} tokens` : "";
  const cutNote = dropped > 0 && p.user_truncated
    ? `The ${dropped} oldest message${dropped === 1 ? " is" : "s are"} left out and the end of this one is cut${cap}.`
    : dropped > 0
      ? `The ${dropped} oldest message${dropped === 1 ? " is" : "s are"} left out${cap}.`
      : p.user_truncated ? `The end of this message is cut${cap}.` : null;

  // ---- chat template (phase 3): every line elided in the middle, never across a coloured span;
  // the block (lines, tokens, count) is centred in the frame, and scene 10 starts from the same positions
  const block = templateBlock(trace, p);
  const tplLines = block.lines;
  const rawLines = block.rawLines;
  const tplY = block.y;
  // where a character offset of the rendered text is drawn in the template (if it is drawn)
  const rawStart: number[] = [];
  rawLines.reduce((acc, l, i) => ((rawStart[i] = acc), acc + l.length + 1), 0);
  const tplPoint = (offset: number): [number, number] | null => {
    let li = rawStart.length - 1;
    while (li > 0 && rawStart[li] > offset) li--;
    const di = tplLines.findIndex((l) => l.raw === li);
    if (di < 0) return null;
    const col = tplLines[di].cols.indexOf(offset - rawStart[li]);
    if (col < 0) return null;
    return [TPL.x0 + col * TCW, tplY(di)];
  };
  // ---- prompt tokens: the middle folds into one ellipsis, as in every token row; fewer if the row is too wide
  const toks = p.prompt_tokens ?? [];
  const offsets: number[] = [];
  const joined = toks.reduce((acc, t, i) => ((offsets[i] = acc.length), acc + t.token), "");
  const offsetsOk = p.rendered !== null && joined === p.rendered;
  const row = promptChipRow(trace, p, (ti) => (offsetsOk ? tplPoint(offsets[ti]) : null));
  const chipRowY = row.chipRowY;

  return {
    order, nTop, pMax, cx8, y8, ticks8, label8Y, mcx, my, labelMY, c8caption, threshold: e.threshold, selected: e.selected, nLabels: e.labels.length,
    top3, best, matched, answer, lines, emoPath, tonePath, factsPath, ruleNames, toneLabel, toneNote, closestLabel, quote, answerLines, lc,
    sysIsFirst, rows, skipped, msgBottom, cutNote, block, roleAware: assembly.roleAware,
    chipRow: row, chips: row.chips, ell: row.ell, chipRowY, countY: block.countY, nTokens: p.n_prompt_tokens ?? toks.length,
  };
}

// ------------------------------------------------------------------ drawing

function PromptBody({ trace, p, lay }: { trace: Trace; p: GenPromptData; lay: Layout }) {
  const hasTemplate = !!p.rendered;
  const model = shortModel(p.model);
  const modelShort = model.replace(/-Instruct$/i, "");
  const { order, nTop, cx8, y8 } = lay;
  const tailX0 = cx8(nTop) - 5;
  const tailX1 = cx8(order.length - 1) + 5;
  const ty8 = y8(lay.threshold);
  const sumP = trace.emotion.p.reduce((a, b) => a + b, 0);
  const c2 = lay.roleAware
    ? `The messages keep their roles. ${modelShort} cuts them into its own tokens.`
    : `A second model, ${modelShort}, cuts these instructions and the message into its own tokens.`;
  return (
    <>
      {/* 0. scene 8's last frame: the extras go, the top 3 shrink into the left column */}
      <g className="s9-c8">
        <Tex x={640} y={L.formulaY} tex={`\\text{selected} = \\{\\,k : p_k \\ge ${lay.threshold}\\,\\}`} size={24} />
        <line x1={C8.x0 - 12} x2={C8.x0 - 12} y1={C8.base} y2={C8.top} stroke={theme.gridStrong} strokeWidth={2} />
        {lay.ticks8.map((v) => (
          <g key={v}>
            <line x1={C8.x0 - 18} x2={C8.x0 - 12} y1={y8(v)} y2={y8(v)} stroke={theme.gridStrong} strokeWidth={2} />
            <text x={C8.x0 - 24} y={y8(v)} textAnchor="end" dominantBaseline="central" fontFamily={MONO} fontSize={15} fill={theme.textDim} style={NUM_STYLE}>{fmt(v, 2)}</text>
          </g>
        ))}
        {order.slice(3).map((o, i) => {
          const r = i + 3;
          const w = r < nTop ? C8.barW : C8.tailW;
          return <rect key={r} x={cx8(r) - w / 2} y={y8(o.p)} width={w} height={C8.base - y8(o.p)} fill={o.p >= lay.threshold ? role.follow : role.base} />;
        })}
        <line x1={C8.x0} x2={C8.x1} y1={ty8} y2={ty8} stroke={theme.textDim} strokeWidth={2} strokeDasharray="6 6" />
        <text x={C8.x1} y={ty8 - 14} textAnchor="end" dominantBaseline="central" fontFamily={UI} fontSize={15} fill={theme.textDim} style={KNOCKOUT}>{`threshold ${lay.threshold}`}</text>
        {order.slice(3, nTop).map((o, i) => (
          <text key={i} x={cx8(i + 3)} y={lay.label8Y(i + 3)} textAnchor="middle" dominantBaseline="central" fontFamily={UI} fontSize={C8.labelSize} fill={theme.textDim}>{o.label}</text>
        ))}
        {order.length > nTop && (
          <g>
            <path d={`M ${tailX0} ${C8.base + 8} v 6 H ${tailX1} v -6`} fill="none" stroke={theme.textFaint} strokeWidth={1.5} />
            <text x={(tailX0 + tailX1) / 2} y={C8.base + 32} textAnchor="middle" dominantBaseline="central" fontFamily={UI} fontSize={15} fill={theme.textDim}>{`other ${order.length - nTop} labels`}</text>
          </g>
        )}
        <text x={C8.x1} y={C8.top + 6} textAnchor="end" dominantBaseline="central" fontFamily={MONO} fontSize={15} fill={theme.textDim} style={NUM_STYLE}>
          {`Σ p = ${fmt(sumP, 2)}`}
        </text>
        <Caption y={L.captionY} text={lay.c8caption} />
      </g>
      <line className="s9-axis" x1={C8.x0} x2={C8.x1} y1={C8.base} y2={C8.base} stroke={theme.gridStrong} strokeWidth={2} />
      {order.slice(0, 3).map((o, r) => (
        <g key={r}>
          <rect className="s9-bar" data-rank={r} x={cx8(r) - C8.barW / 2} y={y8(o.p)} width={C8.barW} height={C8.base - y8(o.p)} fill={r === 0 || o.p >= lay.threshold ? role.follow : role.base} />
          <text className="s9-val" data-rank={r} x={cx8(r)} y={y8(o.p) - 14} textAnchor="middle" dominantBaseline="central" fontFamily={MONO} fontSize={16} fill={theme.text} style={{ ...NUM_STYLE, ...KNOCKOUT }}>
            {fmt(o.p, 3)}
          </text>
          <text className="s9-lab" data-rank={r} x={cx8(r)} y={lay.label8Y(r)} textAnchor="middle" dominantBaseline="central" fontFamily={UI} fontSize={C8.labelSize} fill={r === 0 ? role.follow : theme.text}>
            {o.label}
          </text>
        </g>
      ))}
      {/* 1. the tone rule the top emotion picks, and the closest FAQ question (with its answer when it matched) */}
      <g className="s9-tone" style={HIDDEN}>
        <Label x={MINI.x0} y={lay.lc.toneHeadY} text={lay.toneLabel} anchor="start" size={LEFT.size} color={theme.textDim} />
        {lay.ruleNames.map((r, i) => (
          <g key={r.name}>
            {i > 0 && <text x={r.x - (r.x - (lay.ruleNames[i - 1].x + lay.ruleNames[i - 1].w)) / 2} y={lay.lc.namesY} textAnchor="middle" dominantBaseline="central" fontFamily={UI} fontSize={LEFT.size} fill={theme.textFaint}>·</text>}
            {/* centred in its estimated slot: the estimate runs wide, so the slack splits evenly on both sides of each dot */}
            <text className={r.lit ? "s9-rule s9-rule-lit" : "s9-rule"} x={r.x + r.w / 2} y={lay.lc.namesY} textAnchor="middle" dominantBaseline="central" fontFamily={UI} fontSize={LEFT.size} fill={r.lit ? theme.yellow : theme.textDim}>{r.name}</text>
          </g>
        ))}
        {lay.toneNote.map((t, i) => (
          <Label key={i} x={MINI.x0} y={lay.lc.noteY0 + i * 20} text={t} anchor="start" size={LEFT.size} color={theme.textDim} />
        ))}
      </g>
      {lay.best && (
        <g className="s9-ref" style={HIDDEN}>
          <Label x={MINI.x0} y={lay.lc.closestY} text={lay.closestLabel ?? ""} anchor="start" size={LEFT.size} color={theme.textDim} />
          {lay.quote.map((t, i) => (
            <Label key={i} x={MINI.x0} y={lay.lc.quoteY0 + i * 24} text={t} anchor="start" size={18} color={theme.text} />
          ))}
          <Label x={MINI.x0} y={lay.lc.answerLabelY} text={lay.answer ? ANSWER_LABEL : NO_ANSWER_LABEL} anchor="start" size={LEFT.size} color={theme.textDim} />
          {lay.answerLines.map((t, i) => (
            <Label key={i} x={MINI.x0} y={lay.lc.answerY0 + i * LEFT.answerPitch} text={t} anchor="start" size={LEFT.answerSize} mono color={theme.teal} />
          ))}
        </g>
      )}

      {/* 2. the system prompt, one sentence per line */}
      <Label className="s9-sys-title" x={P.x0} y={P.titleY} text={lay.roleAware ? "messages for the reply model" : "system prompt for the reply model"} anchor="start" size={theme.size.small} color={theme.textDim} />
      <g className="s9-sys" data-testid="prompt-assembly">
        <SystemLines lay={lay} />
      </g>
      {lay.emoPath && <path className="s9-link s9-link-emo" d={lay.emoPath} fill="none" stroke={theme.yellow} strokeWidth={2} markerEnd={`url(#${arrowMarkerId(theme.yellow)})`} />}
      {lay.tonePath && <path className="s9-link s9-link-tone" d={lay.tonePath} fill="none" stroke={theme.yellow} strokeWidth={2} markerEnd={`url(#${arrowMarkerId(theme.yellow)})`} />}
      {lay.factsPath && <path className="s9-link s9-link-facts" d={lay.factsPath} fill="none" stroke={theme.teal} strokeWidth={2} markerEnd={`url(#${arrowMarkerId(theme.teal)})`} />}

      {/* 3. the message list */}
      <g className="s9-msgs" style={HIDDEN}>
        <MessageRows lay={lay} />
      </g>
      {lay.cutNote && (
        <g className="s9-cutnote" style={HIDDEN}>
          <Label x={M.x0} y={lay.roleAware ? 635 : Math.min(lay.msgBottom + 36, 600)} text={lay.cutNote} anchor="start" size={theme.size.small} color={theme.textDim} />
        </g>
      )}

      {/* 4. local only: the chat template the model actually reads, and its tokens */}
      {hasTemplate && (
        <>
          <g className="s9-tpl">
            <TemplateLines block={lay.block} lineClass="s9-tline" lastClass="s9-tlast" />
          </g>
          <g className="s9-chips">
            <PromptChips row={lay.chipRow} chipClass="s9-chip" ellClass="s9-chip-ell" />
          </g>
          <g className="s9-count" style={HIDDEN}>
            <text x={TPL.x0} y={lay.countY} dominantBaseline="central" fontFamily={UI} fontSize={theme.size.label} fill={theme.textDim}>
              <tspan className="s9-ntok" fontFamily={MONO} fill={theme.text} style={NUM_STYLE}>{String(lay.nTokens)}</tspan>
              <tspan> prompt tokens</tspan>
            </text>
          </g>
        </>
      )}

      <Captions className="s9-cap1" text={lay.roleAware
        ? lay.answer ? "The emotion picks a tone rule for the system message. The FAQ answer is added to the user message."
          : "The emotion picks a tone rule for the system message. With no FAQ match, the user message asks for clarification."
        : lay.matched ? CAP1 : CAP1_NO_MATCH} />
      <Captions className="s9-cap2" text={c2} />
      {hasTemplate && <Captions className="s9-cap3" text={`${model.replace(/-Instruct$/, "")} reads these tokens. Its only job is to continue them.`} />} {/* the same short name as cap2 */}
    </>
  );
}

/** The system prompt, one sentence per line (the timeline colours the number-made spans). */
function SystemLines({ lay }: { lay: Layout }) {
  return (
    <>
      {lay.lines.map((ln, i) => (
        <text key={i} className="s9-line" data-line={i} x={P.x0} y={ln.y} dominantBaseline="central" fontFamily={MONO} fontSize={P.size} fill={theme.text} style={{ ...NUM_STYLE, whiteSpace: "pre" }}>
          {ln.runs.map((r, j) => (
            <tspan key={j} className={r.tag ? `s9-span-${r.tag}` : undefined}>{r.text}</tspan>
          ))}
        </text>
      ))}
    </>
  );
}

/** The roles and the conversation under the system prompt. */
function MessageRows({ lay }: { lay: Layout }) {
  return (
    <>
      {lay.sysIsFirst && <text className="s9-role" data-msg={0} x={M.roleX} y={lay.lines[0]?.y ?? P.top} dominantBaseline="central" fontFamily={MONO} fontSize={16} fill={theme.textDim}>system</text>}
      {lay.skipped && (
        <text x={M.x0} y={lay.skipped.y} dominantBaseline="central" fontFamily={UI} fontSize={theme.size.small} fill={theme.textDim}>{`⋮ ${lay.skipped.n} earlier messages`}</text>
      )}
      {lay.rows.map((r) => (
        <g key={r.idx}>
          <text className="s9-role" data-msg={r.idx} x={M.roleX} y={r.y} dominantBaseline="central" fontFamily={MONO} fontSize={16} fill={theme.textDim}>{r.role}</text>
          {r.lines.map((t, i) => (
            <text key={i} x={M.x0} y={r.y + i * P.pitch} dominantBaseline="central" fontFamily={MONO} fontSize={P.size} fill={r.dim ? theme.textDim : theme.text} style={{ ...NUM_STYLE, whiteSpace: "pre" }}>{t}</text>
          ))}
        </g>
      ))}
    </>
  );
}

// ------------------------------------------------------------------ timeline

function buildPrompt(tl: Timeline, root: SVGSVGElement, p: GenPromptData, lay: Layout) {
  const hasTemplate = !!p.rendered;

  // 0. from scene 8's chart: everything but the top 3 goes, the top 3 shrink into the left column
  fadeOut(tl, q(root, ".s9-c8"), 0.5, 0.05);
  const morph = { dur: 1.1, pos: 0.3, ease: theme.ease.inOut };
  qa(root, ".s9-bar").forEach((b, r) => {
    const v = lay.order[r].p;
    tl.to(b, { attr: { x: lay.mcx(r) - C8.barW / 2, y: lay.my(v), height: MINI.base - lay.my(v) }, duration: morph.dur, ease: morph.ease }, morph.pos);
  });
  qa(root, ".s9-val").forEach((t, r) => tl.to(t, { attr: { x: lay.mcx(r), y: lay.my(lay.order[r].p) - 14 }, duration: morph.dur, ease: morph.ease }, morph.pos));
  qa(root, ".s9-lab").forEach((t, r) => tl.to(t, { attr: { x: lay.mcx(r), y: lay.labelMY(r) }, duration: morph.dur, ease: morph.ease }, morph.pos));
  const axis = q(root, ".s9-axis");
  if (axis) tl.to(axis, { attr: { x1: MINI.x0, x2: MINI.x1, y1: MINI.base, y2: MINI.base }, duration: morph.dur, ease: morph.ease }, morph.pos);
  // the top estimate is the one followed into the prompt: it stays yellow, as scene 8 left it; under it the
  // tone rule it picks, then the closest FAQ question and its answer
  const toneG = q(root, ".s9-tone");
  if (toneG) {
    fadeIn(tl, toneG, 0.6, 1.2);
    tl.fromTo(toneG, { y: 14 }, { y: 0, duration: 0.6, ease: theme.ease.out }, 1.2);
  }
  const refG = q(root, ".s9-ref");
  if (refG) {
    fadeIn(tl, refG, 0.6, 1.7);
    tl.fromTo(refG, { y: 14 }, { y: 0, duration: 0.6, ease: theme.ease.out }, 1.7);
  }
  fadeIn(tl, q(root, ".s9-cap1"), 0.5, 0.6);
  holdBeat(tl, 0.3);

  // 1. the system prompt assembles sentence by sentence; spans made from numbers trace back to their sources
  tl.addLabel("sys");
  fadeIn(tl, q(root, ".s9-sys-title"), 0.4, "sys");
  qa(root, ".s9-line").forEach((ln, i) => {
    tl.fromTo(ln, { opacity: 0, y: 8 }, { opacity: 1, y: 0, duration: 0.45, ease: theme.ease.out }, `sys+=${0.15 + i * 0.26}`);
  });
  holdBeat(tl, 0.2);
  const emoLink = q<SVGGeometryElement>(root, ".s9-link-emo");
  if (emoLink) {
    tl.addLabel("emoLink");
    drawPath(tl, emoLink, 0.8, "emoLink");
    recolor(tl, qa(root, ".s9-span-emo"), theme.yellow, 0.35, "emoLink+=0.7");
    holdBeat(tl, 0.4);
  }
  const toneLink = q<SVGGeometryElement>(root, ".s9-link-tone");
  if (toneLink) {
    tl.addLabel("toneLink");
    drawPath(tl, toneLink, 0.8, "toneLink");
    recolor(tl, qa(root, ".s9-span-tone"), theme.yellow, 0.35, "toneLink+=0.7");
    holdBeat(tl, 0.4);
  }
  const factsLink = q<SVGGeometryElement>(root, ".s9-link-facts");
  if (factsLink) {
    tl.addLabel("factsLink");
    drawPath(tl, factsLink, 0.8, "factsLink");
    recolor(tl, qa(root, ".s9-span-facts"), theme.teal, 0.35, "factsLink+=0.7");
  }
  // the completed wiring (every coloured span with its connector) holds 3 s before the column fades
  holdBeat(tl, factsLink || !toneLink ? 3.0 : 2.6);

  // 2. the prompt becomes the first of the messages; a second model takes over from here
  tl.addLabel("msgs");
  const miniParts = [...qa(root, ".s9-bar, .s9-val, .s9-lab"), q(root, ".s9-axis")].filter(Boolean) as Element[];
  fadeOut(tl, [...miniParts, toneG, refG, emoLink, toneLink, factsLink, q(root, ".s9-sys-title")].filter(Boolean) as Element[], 0.45, "msgs");
  fadeOut(tl, q(root, ".s9-cap1"), 0.3, "msgs");
  fadeIn(tl, q(root, ".s9-cap2"), 0.5, "msgs+=0.3");
  const sys = q(root, ".s9-sys");
  if (sys) tl.to(sys, { x: M.x0 - P.x0, duration: 0.9, ease: theme.ease.inOut }, "msgs+=0.2");
  fadeIn(tl, q(root, ".s9-msgs"), 0.6, "msgs+=0.9");
  fadeIn(tl, q(root, ".s9-cutnote"), 0.5, "msgs+=1.5");
  if (!hasTemplate) {
    holdBeat(tl, 3.0);
    return;
  }
  holdBeat(tl, 2.6);

  // 3. the chat template: the message list goes, then the same text comes back as the template the model
  // reads, line by line (one after the other, so no text is ever drawn twice)
  tl.addLabel("tpl");
  fadeOut(tl, [sys, q(root, ".s9-msgs"), q(root, ".s9-cutnote")].filter(Boolean) as Element[], 0.4, "tpl");
  qa(root, ".s9-tline").forEach((ln, i) => fadeIn(tl, ln, 0.4, `tpl+=${0.45 + i * 0.08}`));
  holdBeat(tl, 0.5);

  // its tokens: each piece drops out of the template text (where it is drawn) into the row of tokens
  tl.addLabel("chips");
  qa(root, ".s9-chip").forEach((c, i) => {
    const pos = `chips+=${i * 0.07}`;
    const fx = c.getAttribute("data-fx");
    const fy = c.getAttribute("data-fy");
    const x = Number(c.getAttribute("data-x"));
    const y = Number(c.getAttribute("data-y"));
    if (fx !== null && fy !== null) {
      tl.fromTo(c, { x: Number(fx), y: Number(fy), opacity: 0 }, { x, y, opacity: 1, duration: 0.55, ease: theme.ease.inOut }, pos);
    } else fadeIn(tl, c, 0.3, pos);
  });
  const landed = 0.55 + Math.max(0, lay.chips.length - 1) * 0.07;
  fadeIn(tl, q(root, ".s9-chip-ell"), 0.3, "chips+=0.5");
  // the count once the row has landed (the row shows the first and last pieces; the count is all of them)
  fadeIn(tl, q(root, ".s9-count"), 0.4, `chips+=${landed}`);
  fadeOut(tl, q(root, ".s9-cap2"), 0.3, "chips+=0.7");
  fadeIn(tl, q(root, ".s9-cap3"), 0.5, "chips+=1.0");
  holdBeat(tl, 2.6);

  // 4. hand-over: the count and the caption go; the template lines and the token row stay where they are (scene 10 starts from them)
  tl.addLabel("exit");
  fadeOut(tl, [q(root, ".s9-count"), q(root, ".s9-cap3")].filter(Boolean) as Element[], 0.5, "exit");
  holdBeat(tl, 0.3);
}
