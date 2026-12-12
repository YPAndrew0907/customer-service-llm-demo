import type { GenPromptData, PromptParts, Trace } from "../types/trace";
import { fmt } from "../viz/theme";

export type SpanTag = "emo" | "tone" | "facts";
export interface PromptSpan { tag: SpanTag; start: number; end: number }

export function hasRoleParts(p: GenPromptData): boolean {
  return !!(p.prompt_parts?.tone.role || p.prompt_parts?.facts?.role || p.prompt_parts?.emotion?.role);
}

/** Only literal strings are highlighted. A null emotion is never inferred from the classifier score. */
export function numberSpans(trace: Trace, text: string, parts?: PromptParts | null, messageRole?: string): PromptSpan[] {
  const spans: PromptSpan[] = [];
  const add = (tag: SpanTag, part: { text: string; role?: string } | null | undefined) => {
    if (!part?.text || (messageRole && (part.role ?? "system") !== messageRole)) return;
    // The appended answer follows the raw question; an identical quotation in the question is not its source.
    const at = tag === "facts" && part.role === "user" ? text.lastIndexOf(part.text) : text.indexOf(part.text);
    if (at >= 0 && !spans.some((s) => at < s.end && s.start < at + part.text.length)) spans.push({ tag, start: at, end: at + part.text.length });
  };
  if (parts) {
    add("emo", parts.emotion); add("tone", parts.tone); add("facts", parts.facts);
    return spans.sort((a, b) => a.start - b.start);
  }
  const top = trace.emotion.top[0];
  if (top) {
    const nums = [fmt(top.p, 2), fmt(top.p, 3)];
    let at = text.indexOf(top.label);
    while (at >= 0) {
      const close = text.indexOf(")", at);
      const segment = close > at ? text.slice(at, close + 1) : "";
      if (segment && nums.some((n) => segment.includes(n)) && close - at < 60) {
        spans.push({ tag: "emo", start: at, end: close + 1 }); break;
      }
      at = text.indexOf(top.label, at + 1);
    }
    if (!spans.length && text.includes(top.label)) spans.push({ tag: "emo", start: text.indexOf(top.label), end: text.indexOf(top.label) + top.label.length });
  }
  return spans;
}

function messageSpans(trace: Trace, p: GenPromptData, index: number): PromptSpan[] {
  const message = p.messages[index];
  // Current facts/tone belong to the latest message of their role, never a matching history quotation.
  if (p.messages.slice(index + 1).some((m) => m.role === message.role)) return [];
  return numberSpans(trace, message.content, p.prompt_parts, message.role);
}

/** Roles are display labels; every message body is copied exactly from the actual fitted messages. */
export function promptAssembly(trace: Trace, p: GenPromptData): { text: string; spans: PromptSpan[]; roleAware: boolean } {
  if (!hasRoleParts(p)) return { text: p.system_prompt, spans: numberSpans(trace, p.system_prompt, p.prompt_parts), roleAware: false };
  let text = "";
  const spans: PromptSpan[] = [];
  p.messages.forEach((message, index) => {
    if (index) text += "\n\n";
    text += `${message.role.toUpperCase()}:\n`;
    const start = text.length;
    text += message.content;
    spans.push(...messageSpans(trace, p, index).map((span) => ({ ...span, start: span.start + start, end: span.end + start })));
  });
  return { text, spans, roleAware: true };
}

/** Locate source spans inside their actual message in the serialized chat template. */
export function renderedPromptSpans(trace: Trace, p: GenPromptData): PromptSpan[] {
  const rendered = p.rendered ?? "";
  if (!hasRoleParts(p)) return numberSpans(trace, rendered, p.prompt_parts);
  const spans: PromptSpan[] = [];
  let from = 0;
  p.messages.forEach((message, index) => {
    const start = rendered.indexOf(message.content, from);
    if (start < 0) return;
    spans.push(...messageSpans(trace, p, index).map((span) => ({ ...span, start: span.start + start, end: span.end + start })));
    from = start + message.content.length;
  });
  return spans;
}
