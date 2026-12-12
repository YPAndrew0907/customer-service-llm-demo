// Scene 12: the reply, and where it came from. The reply starts exactly where scene 11 (decoding) left it and
// moves to the centre as one block. When the tone rule asks for an apology (upset, worried, let down) its
// first sentence gets a yellow underline labelled with the rule; when an FAQ entry matched, the reply's words
// that also occur in its answer turn teal (a literal word overlap, labelled as such). Then a recap: the two
// signals the message produced (the closest FAQ question by cosine -> the facts or no match, and the top
// emotion after the 12 layers -> the tone rule) feed one prompt, one model, one reply. Counts and values
// come from the trace and the generation; nothing invented.
import { fadeIn, fadeOut, holdBeat, tweenValue } from "../viz/anim";
import { ARROW_HEAD, arrowMarkerId, Caption, Label, MONO, NUM_STYLE, Scene, UI, uiWidthEstimate } from "../viz/primitives";
import { fmt, role, theme } from "../viz/theme";
import { useSceneTimeline } from "../viz/timeline";
import { L } from "./layout";
import { genTokenText, looksEnglish, spaceDelimited } from "./pieces";
import { AssistantHeader, isStopToken, pieceText, piecesFromSteps, REPLY, ReplyBlock, replyTier, skippedStop, stopSentence, type ReplyPiece } from "./S10Decode";
import type { LegacyGenState as GenState, LegacySceneProps as SceneProps } from "./types";
import type { Trace } from "../types/trace";

const TARGET = { cx: L.W / 2, cy: 222, maxH: 270, maxSize: 34 } as const;
/** recap: row 1 above row 2; the merged tail continues row 2's line; connectors meet at a junction right of row 2 */
const RECAP = { size: 18, y1: 432, y2: 494, busGap: 16, mergeGap: 30 } as const;
const STOP_Y = 560;
const HINT = { size: 15, lift: 14, stroke: 2.5, gap: 14 } as const;
const NOTE_SIZE = 15;
const MAX_MARKS = 12;

/** On-screen strings of this scene. */
const CAP = {
  recapFacts: "the facts",
  recapNoMatch: "no match (under ${thr})",
  factsMark: "Words also in the FAQ answer",
  toneMark: "From “${rule}” tone rule",
} as const;
const fill = (s: string, v: Record<string, string>) => s.replace(/\$\{(\w+)\}/g, (_, k: string) => v[k] ?? "");
/** the tone rules whose sentence asks for an apology first: the reply's first sentence is where it lands */
const APOLOGY_RULES = ["upset", "worried", "let down"];
/** ten common English function words of 5+ letters, never counted as facts ("within" no, "business" yes) */
const FUNCTION_WORDS = new Set(["about", "after", "their", "there", "these", "those", "which", "would", "could", "within"]);

interface Seg { t: string; color?: string; mono?: boolean; cls?: string }

const ARROW: Seg = { t: " → ", color: theme.textDim };

/** A word that can carry a fact: a number, or 5+ letters and not a function word. */
const countable = (w: string) => /^\d+$/.test(w) || (/^\p{L}{5,}$/u.test(w) && !FUNCTION_WORDS.has(w));

/**
 * Reply words that also occur in the FAQ answer (case-insensitive, countable words only, at most 12), as
 * groups of step indices: a word's pieces, in reading order.
 */
function factsWords(pieces: ReplyPiece[], facts: string | null): number[][] {
  if (!facts) return [];
  const vocab = new Set((facts.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []).filter(countable));
  const spans: [number, number][] = [];
  let at = 0;
  pieces.forEach((p) => {
    spans.push([at, at + (p.eos ? 0 : p.text.length)]);
    at += p.eos ? 0 : p.text.length;
  });
  const text = pieces.map((p) => (p.eos ? "" : p.text)).join("");
  const out: number[][] = [];
  for (const m of text.matchAll(/[\p{L}\p{N}]+/gu)) {
    if (out.length >= MAX_MARKS) break;
    const w = m[0].toLowerCase();
    if (!countable(w) || !vocab.has(w)) continue;
    const a = m.index!;
    const b = a + m[0].length;
    const steps = spans.flatMap(([s, e], i) => (!pieces[i].eos && s < b && e > a ? [i] : []));
    if (steps.length) out.push(steps);
  }
  return out;
}

/** The recap rows, every number from the trace / the generation. */
function recapRows(trace: Trace, gen: GenState) {
  const nTok = String(trace.tokens.length);
  const best = trace.similarity.references[0];
  const top = trace.emotion.top[0];
  // stage 6 averages only the word rows (n leaves out the markers)
  const nWords = String(trace.sentence.mean_static.pooled_token_indices.length);
  // "word rows" where the pieces are words; "token rows" for a script the list cuts into bytes
  const rowWord = looksEnglish(trace) ? "word row" : spaceDelimited(trace) ? "piece row" : "token row";
  const row1: Seg[] = [{ t: nWords, mono: true }, { t: ` ${rowWord}${nWords === "1" ? "" : "s"}` }, ARROW, { t: "mean ē" }];
  if (best) {
    // under the match line the closest question is not used: its cosine in dim teal, as in stage 7
    row1.push(ARROW, { t: "cos " }, { t: fmt(best.cos, 3), color: trace.similarity.matched ? role.best : theme.blueDim, mono: true, cls: "s11-cos" });
    // what the match line decided: the FAQ answer's facts went into the prompt, or nothing did
    const result: Seg[] = trace.similarity.matched
      ? [ARROW, { t: CAP.recapFacts, color: role.best }]
      : [ARROW, { t: fill(CAP.recapNoMatch, { thr: fmt(trace.similarity.threshold, 2) }), color: theme.textDim }];
    // the closest example, shortened so the row (with its result) never leaves the frame
    const room = L.W - 2 * L.marginX - estWidth(row1) - estWidth(result);
    let text = best.text.trim();
    const quoted = (t: string) => ` (closest: “${t}”)`;
    while (text.length > 8 && uiWidthEstimate(quoted(text), RECAP.size) > room) text = text.slice(0, -2).trimEnd() + "…";
    if (uiWidthEstimate(quoted(text), RECAP.size) <= room) row1.push({ t: quoted(text.replace(/……$/, "…")), color: theme.textDim });
    row1.push(...result);
  }
  const row2: Seg[] = [{ t: nTok, mono: true }, { t: " tokens" }, ARROW, { t: String(trace.layers.length), mono: true }, { t: " layers" }, ARROW, { t: "<s>", color: role.special, mono: true }];
  if (top) row2.push(ARROW, { t: `${top.label} `, color: role.follow }, { t: fmt(top.p, 3), color: role.follow, mono: true });
  // the tone rule the top emotion picked (yellow: derived from the followed emotion)
  const rule = gen.prompt?.prompt_parts?.tone.rule;
  if (rule) row2.push(ARROW, { t: rule, color: role.follow });

  const model = gen.done?.model ?? gen.prompt?.model ?? "the reply model";
  const family = (model.split("/").pop() || model).replace(/-Instruct$/, ""); // the same short name stage 9 uses
  const nPrompt = gen.prompt?.n_prompt_tokens ?? gen.prompt?.prompt_tokens?.length ?? null;
  const merge: Seg[] = nPrompt ? [{ t: String(nPrompt), mono: true }, { t: "-token prompt" }] : [{ t: "prompt" }];
  merge.push(ARROW, { t: family });
  if (gen.steps.length) {
    const words = gen.steps.filter((s) => !s.chosen.is_eos).length;
    const last = gen.steps[gen.steps.length - 1];
    merge.push(ARROW, { t: String(words), mono: true }, { t: " tokens" });
    if (last.chosen.is_eos) merge.push({ t: " + " }, { t: last.chosen.token, color: role.special, mono: true });
  }
  return { row1, row2, merge, hasCos: !!best };
}

/** Sentence ends (. ! ?, a run counts once) in a piece of text. */
const sentenceEnds = (text: string) => (text.match(/[.!?]+(?=\s|$)/g) ?? []).length;

/**
 * Why the reply ran past the one or two sentences it was asked for: from the first step after the second
 * sentence ends, the first step whose top 10 holds a stop token (its p, and the token that won instead).
 * Without that instruction, the most likely stop token in the top 3 that sampling passed over.
 */
function stopNote(gen: GenState): string | null {
  const steps = gen.steps;
  // cut off by the token limit: the stop token was never drawn
  if (gen.done?.finish_reason === "length" && gen.prompt?.max_new_tokens) {
    return `The reply reaches the ${gen.prompt.max_new_tokens}-token limit before the stop token is drawn.`;
  }
  if (!/one or two sentences/i.test(gen.prompt?.system_prompt ?? "")) {
    let pick = -1;
    let best = 0;
    steps.forEach((s, i) => {
      const t = skippedStop(s);
      if (t && t.prob >= 0.1 && t.prob > best) { pick = i; best = t.prob; }
    });
    return pick < 0 ? null : stopSentence(steps[pick]);
  }
  const end2 = steps.findIndex((s) => sentenceEnds(s.text_so_far) >= 2);
  const last = steps.length - 1;
  // within two sentences, or nothing generated after the second one: no overrun to explain
  if (end2 < 0 || end2 >= last || steps.slice(end2 + 1).every((s) => s.chosen.is_eos || !s.chosen.token.trim())) return null;
  const head = "The prompt asks for one or two sentences, but after sentence 2";
  for (let k = end2 + 1; k < last; k++) {
    const s = steps[k];
    const stop = s.top.slice(0, 10).find((t) => isStopToken(t.token) && t.id !== s.chosen.id);
    if (stop) {
      return `${head} the stop token first reaches the top 10 at step ${k + 1} (p = ${fmt(stop.prob, 3)}), and “${pieceText(genTokenText(s.chosen))}” (${fmt(s.chosen.prob, 3)}) is drawn instead.`;
    }
  }
  return `${head} the stop token stays out of the top 10 until the last step.`;
}

/** A piece of the reply by step, and a character range [a, b) inside its text. */
interface Part { k: number; a: number; b: number }

/** The range with its leading and trailing whitespace left out (null when nothing is left). */
function trimPart(text: string, part: Part): Part | null {
  let { a, b } = part;
  while (a < b && /\s/.test(text[a])) a++;
  while (b > a && /\s/.test(text[b - 1])) b--;
  return b > a ? { k: part.k, a, b } : null;
}

/** Whole pieces as parts, whitespace trimmed. */
const wholeParts = (pieces: ReplyPiece[], steps: number[]): Part[] =>
  steps.flatMap((k) => (pieces[k] && !pieces[k].eos ? [trimPart(pieces[k].text, { k, a: 0, b: pieces[k].text.length })] : [])).filter((p): p is Part => !!p);

/** The characters of the reply's first sentence (through its . ! or ?), as parts of the pieces that hold them. */
function firstSentenceParts(pieces: ReplyPiece[]): Part[] {
  const text = pieces.map((p) => (p.eos ? "" : p.text)).join("");
  const m = /[.!?](?=\s|$)/.exec(text);
  const end = m ? m.index + 1 : text.length;
  const out: Part[] = [];
  let at = 0;
  pieces.forEach((p, k) => {
    if (p.eos) return;
    const len = p.text.length;
    if (at < end) {
      const part = trimPart(p.text, { k, a: 0, b: Math.min(len, end - at) });
      if (part) out.push(part);
    }
    at += len;
  });
  return out;
}

/** The stop note on one line, or two (split after its "; " or ", but") when one line would not fit. */
function noteLines(note: string): string[] {
  if (uiWidthEstimate(note, NOTE_SIZE) <= L.W - 2 * L.marginX) return [note];
  for (const sep of ["; ", ", but "]) {
    const i = note.indexOf(sep);
    if (i > 0) return [note.slice(0, i + 1).trim(), note.slice(i + 2).trim()];
  }
  return [note];
}

function estWidth(segs: Seg[]) {
  return segs.reduce((a, s) => a + (s.mono ? Array.from(s.t).length * 0.6 * RECAP.size : uiWidthEstimate(s.t, RECAP.size)), 0);
}

function Row({ className, segs, x, y }: { className: string; segs: Seg[]; x: number; y: number }) {
  return (
    <text className={className} x={x} y={y} dominantBaseline="central" fontFamily={UI} fontSize={RECAP.size} fill={theme.text} style={{ whiteSpace: "pre", opacity: 0 }}>
      {segs.map((s, i) => (
        <tspan key={i} className={s.cls} fill={s.color} fontFamily={s.mono ? MONO : undefined} style={s.mono ? NUM_STYLE : undefined}>{s.t}</tspan>
      ))}
    </text>
  );
}

/** The first `r` of a polyline's length, as a path. */
function polyPrefix(pts: [number, number][], r: number): string {
  const segs = pts.slice(1).map((p, i) => Math.hypot(p[0] - pts[i][0], p[1] - pts[i][1]));
  let left = segs.reduce((a, b) => a + b, 0) * Math.max(0, Math.min(1, r));
  let d = `M ${pts[0][0]} ${pts[0][1]}`;
  for (let i = 0; i < segs.length && left > 0; i++) {
    const f = Math.min(1, left / (segs[i] || 1));
    const x = pts[i][0] + (pts[i + 1][0] - pts[i][0]) * f;
    const y = pts[i][1] + (pts[i + 1][1] - pts[i][1]) * f;
    d += ` L ${x} ${y}`;
    left -= segs[i];
  }
  return d;
}

export default function S11Reply(props: SceneProps) {
  // rebuild once the reply is complete (opened directly, the generation may still be streaming); a reply that is
  // only the stop token has no text but is complete too
  const ready = props.gen.status === "done";
  return <ReplyStage key={ready ? "ready" : props.gen.status} ready={ready} {...props} />;
}

function ReplyStage({ trace, gen, controls, ready }: SceneProps & { ready: boolean }) {
  const pieces = ready ? piecesFromSteps(gen.steps) : [];
  // the first token drawn was the stop token: there is no text to show, so say so
  const empty = ready && !pieces.some((pc) => !pc.eos && pc.text.trim());
  const stopTok = gen.steps.find((s) => s.chosen.is_eos)?.chosen.token ?? "the stop token";
  const tier = replyTier(pieces);
  const rows = ready ? recapRows(trace, gen) : null;
  const note = ready && !empty ? stopNote(gen) : null;
  const parts = gen.prompt?.prompt_parts;
  const rule = parts?.tone.rule ?? "";
  // the tone span: an apology rule's first sentence (yellow); neutral and happy have none
  const first = ready && !empty && APOLOGY_RULES.includes(rule) ? firstSentenceParts(pieces) : [];
  // the facts marks: only when an FAQ answer went into the prompt (teal)
  const facts = trace.similarity.matched ? parts?.facts?.text ?? trace.similarity.references[0]?.answer ?? null : null;
  const marks = ready && !empty ? factsWords(pieces, facts) : [];
  // row x from the width estimate (conservative); the junction and the merged tail are placed from measured widths
  const w1 = rows ? estWidth(rows.row1) : 0;
  const w2 = rows ? estWidth(rows.row2) + RECAP.busGap + RECAP.mergeGap + estWidth(rows.merge) : 0;
  const rowX = Math.max(L.marginX, (L.W - Math.max(w1, w2)) / 2);

  const ref = useSceneTimeline(
    (tl, root) => {
      if (!ready || !rows) {
        fadeIn(tl, root.querySelector(".s11-wait"), 0.6, 0);
        // never completes: nothing to recap until the reply exists (rebuilt when it does)
        tl.to({}, { duration: 1, repeat: -1 });
        return;
      }
      const q = <T extends Element = SVGGraphicsElement>(sel: string) => root.querySelector(sel) as T | null;
      const qa = (sel: string) => Array.from(root.querySelectorAll(sel)) as SVGGraphicsElement[];

      // 1. scene 11's last frame: the header and the stop token go, the reply moves to the centre as one block
      fadeOut(tl, [q(".s11-head"), ...qa(".d-eos")].filter(Boolean) as Element[], 0.4, 0);
      fadeIn(tl, q(".s11-empty"), 0.5, 0.5);
      const block = q<SVGGElement>(".s11-block");
      const inner = q(".d-inner");
      if (block && inner) {
        let geo: { cx: number; cy: number; s: number } | null = null;
        const measure = () => {
          const m = root.getScreenCTM();
          if (!m) return null;
          const range = document.createRange();
          range.selectNodeContents(inner);
          const words = Array.from(inner.querySelectorAll(".d-tok:not(.d-eos)"));
          const rects = words.flatMap((w) => Array.from(w.getClientRects()));
          if (!rects.length) rects.push(range.getBoundingClientRect());
          const inv = m.inverse();
          const pts = rects.flatMap((r) => [new DOMPoint(r.left, r.top).matrixTransform(inv), new DOMPoint(r.right, r.bottom).matrixTransform(inv)]);
          const x0 = Math.min(...pts.map((p) => p.x));
          const x1 = Math.max(...pts.map((p) => p.x));
          const y0 = Math.min(...pts.map((p) => p.y));
          const y1 = Math.max(...pts.map((p) => p.y));
          const s = Math.max(1, Math.min(TARGET.maxSize / tier.size, (L.W - 2 * L.marginX) / Math.max(1, x1 - x0), TARGET.maxH / Math.max(1, y1 - y0)));
          return { cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, s };
        };
        tweenValue(tl, 0, 1, (r) => {
          if (r <= 0) { block.removeAttribute("transform"); return; }
          if (!geo) geo = measure();
          if (!geo) return;
          const { cx, cy, s } = geo;
          const x = cx + (TARGET.cx - cx) * r;
          const y = cy + (TARGET.cy - cy) * r;
          block.setAttribute("transform", `translate(${x} ${y}) scale(${1 + (s - 1) * r}) translate(${-cx} ${-cy})`);
        }, { dur: 1.1, pos: 0.25, ease: theme.ease.inOut });
      }

      // the glyph rects of some characters of the reply in block coordinates (so marks drawn there move and
      // scale with the block): a range over each piece's text node, so a space that hangs at the end of a
      // wrapped line, or trails a piece, is never measured
      type Box = { x0: number; x1: number; y: number; top: number };
      const boxesOfParts = (parts: Part[]): Box[] => {
        const m = block?.getScreenCTM();
        if (!m) return [];
        const inv = m.inverse();
        const out: Box[] = [];
        const range = document.createRange();
        parts.forEach(({ k, a, b }) => {
          const node = root.querySelector(`.s11-block .d-tok[data-step="${k}"]`)?.firstChild;
          if (!node || node.nodeType !== Node.TEXT_NODE) return;
          const len = (node.textContent ?? "").length;
          range.setStart(node, Math.min(a, len));
          range.setEnd(node, Math.min(b, len));
          Array.from(range.getClientRects()).forEach((r) => {
            if (r.width < 1) return;
            const p = new DOMPoint(r.left, r.top).matrixTransform(inv);
            const q2 = new DOMPoint(r.right, r.bottom).matrixTransform(inv);
            out.push({ x0: p.x, x1: q2.x, y: q2.y, top: p.y });
          });
        });
        return out;
      };
      const boxesOf = (steps: number[]): Box[] => boxesOfParts(wholeParts(pieces, steps));
      const sameLine = (u: number, v: number) => Math.abs(u - v) < tier.size * 0.5;
      let at = 1.4;

      // 2a. the tone span: an apology rule's first sentence gets a yellow underline, labelled with the rule
      const lines = qa(".s11-ul");
      const toneEl = q<SVGTextElement>(".s11-tone");
      let toneBox: { x0: number; x1: number; top: number } | null = null;
      if (block && lines.length && first.length) {
        let geo: Box[] | null = null;
        const measure = () => {
          const byLine: Box[] = [];
          boxesOfParts(first).forEach((bx) => {
            const cur = byLine.find((g) => sameLine(g.y, bx.y));
            if (!cur) byLine.push({ ...bx });
            else Object.assign(cur, { x0: Math.min(cur.x0, bx.x0), x1: Math.max(cur.x1, bx.x1), y: Math.max(cur.y, bx.y), top: Math.min(cur.top, bx.top) });
          });
          return byLine.sort((u, v) => u.y - v.y);
        };
        tweenValue(tl, 0, 1, (r) => {
          if (r > 0 && !geo) {
            geo = measure();
            if (geo[0] && toneEl) {
              toneEl.setAttribute("transform", `translate(${geo[0].x0} ${geo[0].top - HINT.lift})`);
              toneBox = { x0: geo[0].x0, x1: geo[0].x0 + toneEl.getComputedTextLength(), top: geo[0].top };
            }
          }
          const total = geo ? geo.reduce((a, g) => a + (g.x1 - g.x0), 0) : 0;
          let left = total * r;
          lines.forEach((ln, i) => {
            const g = geo?.[i];
            if (!g || r <= 0) { ln.setAttribute("width", "0"); return; }
            const w = Math.max(0, Math.min(g.x1 - g.x0, left));
            left -= g.x1 - g.x0;
            ln.setAttribute("x", String(g.x0));
            ln.setAttribute("y", String(g.y - tier.size * 0.08));
            ln.setAttribute("width", String(w));
          });
        }, { dur: 0.6, pos: at, ease: theme.ease.inOut });
        fadeIn(tl, toneEl, 0.35, at + 0.15);
        at += 0.85;
      }

      // 2b. the facts marks: reply words that also occur in the FAQ answer turn teal, one word after another
      const factsEl = q<SVGTextElement>(".s11-facts");
      if (block && marks.length) {
        const STAG = 0.07;
        let placed = false;
        marks.forEach((word, i) => {
          const spans = word.map((k) => root.querySelector(`.s11-block .d-tok[data-step="${k}"]`)).filter(Boolean) as Element[];
          tl.fromTo(spans, { color: theme.text }, { color: role.best, duration: 0.4, ease: theme.ease.inOut, immediateRender: false }, at + i * STAG);
        });
        // the label sits over the first marked word with free space above it (first line, clear of the tone
        // label), else under a marked word of the last line, else over the first marked word
        tweenValue(tl, 0, 1, (r) => {
          if (r <= 0 || !factsEl || placed) return;
          const all = boxesOf(pieces.flatMap((p, k) => (p.eos ? [] : [k])));
          if (!all.length) return;
          const topLine = Math.min(...all.map((b) => b.top));
          const lastLine = Math.max(...all.map((b) => b.y));
          const w = factsEl.getComputedTextLength();
          const right = REPLY.x + REPLY.w;
          const words = marks.map((wd) => boxesOf(wd)[0]).filter(Boolean);
          const clear = (bx: Box) => {
            const tb = toneBox as { x0: number; x1: number; top: number } | null;
            if (!tb || !sameLine(tb.top, bx.top)) return true;
            const x = Math.min(bx.x0, right - w);
            return x > tb.x1 + HINT.gap || x + w < tb.x0 - HINT.gap;
          };
          const above = words.find((bx) => sameLine(bx.top, topLine) && clear(bx));
          const below = above ? null : words.find((bx) => sameLine(bx.y, lastLine));
          const pick = above ?? below ?? words[0];
          if (!pick) return;
          const y = below ? pick.y + HINT.lift : pick.top - HINT.lift;
          factsEl.setAttribute("transform", `translate(${Math.min(pick.x0, right - w)} ${y})`);
          placed = true;
        }, { dur: 0.001, pos: at - 0.01, ease: "none" });
        fadeIn(tl, factsEl, 0.35, at + 0.2);
        at += 0.4 + marks.length * STAG + 0.5;
      }

      // 3. the recap: two rows, the two signals; both feed one prompt
      const R1 = q<SVGTextElement>(".s11-row1");
      const R2 = q<SVGTextElement>(".s11-row2");
      const RM = q<SVGTextElement>(".s11-merge");
      const c1 = q(".s11-c1");
      const c2 = q(".s11-c2");
      let route: { p1: [number, number][]; p2: [number, number][] } | null = null;
      const place = () => {
        if (route || !R1 || !R2 || !RM) return route;
        // centre the recap on its measured widths (the rows are still hidden when this runs); a recap wider
        // than the frame (long emotion + rule + counts) steps its type down, never below 15
        const span = () => Math.max(R1.getComputedTextLength(), R2.getComputedTextLength() + RECAP.busGap + RECAP.mergeGap + RM.getComputedTextLength());
        const room = L.W - 2 * L.marginX;
        const wide = span();
        if (wide > room) {
          const size = Math.max(15, Math.floor(RECAP.size * (room / wide) * 10) / 10);
          [R1, R2, RM].forEach((el) => el.setAttribute("font-size", String(size)));
        }
        const w1m = R1.getComputedTextLength();
        const w2m = R2.getComputedTextLength();
        const x = Math.max(L.marginX, (L.W - Math.max(w1m, w2m + RECAP.busGap + RECAP.mergeGap + RM.getComputedTextLength())) / 2);
        R1.setAttribute("x", String(x));
        R2.setAttribute("x", String(x));
        const end2 = x + w2m;
        const bus = end2 + RECAP.busGap;
        RM.setAttribute("x", String(bus + RECAP.mergeGap));
        const head = ARROW_HEAD.inset * 2;
        const yMid = (RECAP.y1 + RECAP.y2) / 2;
        // row 1: from its end (after its result: the facts, or no match), down to between the rows, across
        // to the junction, down onto it; straight across at row 1's height when row 1 ends left of the junction
        const end1 = x + w1m + 8;
        const p1: [number, number][] = end1 + 8 <= bus
          ? [[end1, RECAP.y1], [bus, RECAP.y1], [bus, RECAP.y2]]
          : [[end1, RECAP.y1], [end1 + 8, RECAP.y1], [end1 + 8, yMid], [bus, yMid], [bus, RECAP.y2]];
        // row 2: from its end through the junction into the merged tail
        const p2: [number, number][] = [[end2 + 6, RECAP.y2], [bus + RECAP.mergeGap - 6 - head, RECAP.y2]];
        route = { p1, p2 };
        return route;
      };
      tl.addLabel("recap", Math.max(1.75, at));
      tweenValue(tl, 0, 1, (r) => { if (r > 0) place(); }, { dur: 0.001, pos: "recap-=0.01", ease: "none" });
      fadeIn(tl, R1, 0.4, "recap");
      fadeIn(tl, R2, 0.4, "recap+=0.4");
      const drawLine = (el: Element | null, which: "p1" | "p2", pos: string) => {
        if (!el) return;
        tweenValue(tl, 0, 1, (r) => {
          const rt = place();
          if (!rt) return;
          (el as SVGElement).style.visibility = r <= 0 ? "hidden" : "visible";
          el.setAttribute("d", polyPrefix(rt[which], r));
        }, { dur: 0.45, pos, ease: theme.ease.inOut });
      };
      if (rows.hasCos) drawLine(c1, "p1", "recap+=0.85");
      drawLine(c2, "p2", "recap+=1.05");
      fadeIn(tl, RM, 0.4, "recap+=1.35");
      const after = "recap+=1.75";
      if (note) fadeIn(tl, q(".s11-stop"), 0.45, after);
      fadeIn(tl, q(".s11-cap"), 0.5, note ? "recap+=2.05" : after);
      holdBeat(tl, 3.0);
    },
    [ready],
    controls,
  );

  return (
    <Scene ref={ref} aria-label="Reply">
      {!ready || !rows ? (
        <Label
          className="s11-wait"
          x={L.W / 2}
          y={300}
          text={gen.status === "error" ? `the reply model failed: ${gen.error ?? "unknown error"}` : "waiting for the reply…"}
          color={gen.status === "error" ? theme.red : theme.textDim}
        />
      ) : (
        <>
          <AssistantHeader className="s11-head" />
          {empty && (
            <g className="s11-empty" style={{ opacity: 0 }}>
              <Label x={TARGET.cx} y={TARGET.cy} text={`The model ended its reply at once: its first token was ${stopTok}.`} size={theme.size.label} color={theme.textDim} />
            </g>
          )}
          <g className="s11-block">
            <ReplyBlock pieces={pieces} size={tier.size} hidden={false} />
            {first.length > 0 && (
              <>
                {[0, 1, 2, 3].map((i) => (
                  <rect key={i} className="s11-ul" x={0} y={0} width={0} height={HINT.stroke} fill={role.follow} />
                ))}
                <text className="s11-tone" x={0} y={0} dominantBaseline="central" fontFamily={UI} fontSize={HINT.size} fill={role.follow} style={{ opacity: 0 }}>
                  {fill(CAP.toneMark, { rule })}
                </text>
              </>
            )}
            {marks.length > 0 && (
              <text className="s11-facts" x={0} y={0} dominantBaseline="central" fontFamily={UI} fontSize={HINT.size} fill={role.best} style={{ opacity: 0 }}>
                {CAP.factsMark}
              </text>
            )}
          </g>
          <Row className="s11-row1" segs={rows.row1} x={rowX} y={RECAP.y1} />
          <Row className="s11-row2" segs={rows.row2} x={rowX} y={RECAP.y2} />
          <Row className="s11-merge" segs={rows.merge} x={rowX + estWidth(rows.row2) + RECAP.busGap + RECAP.mergeGap} y={RECAP.y2} />
          {/* not matched: nothing from row 1 entered the prompt, so its connector is dashed and dimmer */}
          <path
            className="s11-c1"
            d="M 0 0"
            fill="none"
            stroke={theme.textDim}
            strokeWidth={1.5}
            strokeLinejoin="round"
            strokeDasharray={trace.similarity.matched ? undefined : "4 5"}
            strokeOpacity={trace.similarity.matched ? 1 : 0.55}
            style={{ visibility: "hidden" }}
          />
          <path className="s11-c2" d="M 0 0" fill="none" stroke={theme.textDim} strokeWidth={2} markerEnd={`url(#${arrowMarkerId(theme.textDim)})`} style={{ visibility: "hidden" }} />
          {note && (
            <g className="s11-stop">
              {noteLines(note).map((line, j, all) => (
                <Label key={j} x={L.W / 2} y={STOP_Y - (all.length - 1) * 10 + j * 20} text={line} size={NOTE_SIZE} color={theme.textDim} />
              ))}
            </g>
          )}
          <g className="s11-cap" style={{ opacity: 0 }}>
            <Caption y={L.captionY} text="Every step is arithmetic. Type another message to run it again." />
          </g>
        </>
      )}
    </Scene>
  );
}
