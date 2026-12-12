import type { CSSProperties } from "react";
import { theme } from "../theme";

/** `data-*` attributes; every primitive forwards these to its root element. */
export type DataAttrs = { [key: `data-${string}`]: string | number | boolean | undefined };

/** Props shared by every primitive. */
export interface BaseProps extends DataAttrs {
  className?: string;
}

export type Anchor = "start" | "middle" | "end";
export type XY = readonly [number, number];

/** A rectangle of the frame that shows a mathematical window xRange x yRange (y up). */
export interface PlaneSpec {
  x: number;
  y: number;
  w: number;
  h: number;
  xRange: readonly [number, number];
  yRange: readonly [number, number];
}

/** Advance width of one character of theme.font.mono, in em (Source Code Pro is exactly 0.6). */
export const MONO_EM = 0.6;
/** Conservative average advance of theme.font.ui, in em; used only for fit decisions, never for placement. */
export const UI_EM = 0.52;

/** Tabular figures for every number. */
export const NUM_STYLE: CSSProperties = { fontVariantNumeric: "tabular-nums" };

/**
 * For text that sits on top of grid or reference lines: a stroke in the scene background colour is
 * painted under the glyphs so lines stop short of the text instead of crossing it (no glow: the
 * stroke is the background colour). Assumes the default Scene background.
 */
export const KNOCKOUT: CSSProperties = { paintOrder: "stroke", stroke: theme.bg, strokeWidth: 5, strokeLinejoin: "round" };

/**
 * Advance of one character, in em: MONO_EM in the mono font, UI_EM in the ui font. East Asian wide and
 * fullwidth glyphs (CJK, Hangul, kana, fullwidth punctuation, emoji) fall back to a system font about 1 em
 * wide in either font; the replacement character U+FFFD is about 0.7 em.
 */
function glyphEm(ch: string, em: number): number {
  const c = ch.codePointAt(0) ?? 0;
  if (c === 0xfffd) return 0.7;
  const wide =
    (c >= 0x1100 && c <= 0x115f) || (c >= 0x2e80 && c <= 0xa4cf) || (c >= 0xac00 && c <= 0xd7a3) ||
    (c >= 0xf900 && c <= 0xfaff) || (c >= 0xfe30 && c <= 0xfe4f) || (c >= 0xff00 && c <= 0xff60) || c >= 0x1f300;
  return wide ? 1 : em;
}

/** Width of `text` in theme.font.mono at `size` (exact for Source Code Pro, wide glyphs at 1 em). */
export function monoWidth(text: string, size: number): number {
  let w = 0;
  for (const ch of text) w += glyphEm(ch, MONO_EM);
  return w * size;
}

/** Conservative width of `text` in theme.font.ui at `size` (wide glyphs at 1 em). */
export function uiWidthEstimate(text: string, size: number): number {
  let w = 0;
  for (const ch of text) w += glyphEm(ch, UI_EM);
  return w * size;
}

/** Characters needed by the widest `fmt(v, digits)`, always reserving one slot for the sign. */
export function numberChars(values: readonly number[], digits: number): number {
  let intLen = 1;
  for (const v of values) {
    if (!Number.isFinite(v)) continue;
    intLen = Math.max(intLen, Math.abs(v).toFixed(digits).split(".")[0].length);
  }
  return 1 + intLen + (digits > 0 ? 1 + digits : 0);
}

/** Number of decimals needed to print multiples of `step` exactly (0.25 -> 2, 0.5 -> 1, 2 -> 0). */
export function decimalsOf(step: number): number {
  let d = 0;
  while (d < 6 && Math.abs(step * 10 ** d - Math.round(step * 10 ** d)) > 1e-9) d++;
  return d;
}

/** Keep only `data-*` keys of a props object, for forwarding to the root element. */
export function pickData(props: object): DataAttrs {
  const out: Record<string, string | number | boolean | undefined> = {};
  for (const [k, v] of Object.entries(props)) {
    if (k.startsWith("data-")) out[k] = v as string | number | boolean | undefined;
  }
  return out as DataAttrs;
}

export function cls(...names: (string | false | null | undefined)[]): string {
  return names.filter(Boolean).join(" ");
}

/** Round to 2 decimals for tidy SVG attributes. */
export function r2(v: number): number {
  return Math.round(v * 100) / 100;
}

export function translate(x: number, y: number): string {
  return `translate(${r2(x)} ${r2(y)})`;
}

/** Fonts as SVG presentation attributes. */
export const MONO = theme.font.mono;
export const UI = theme.font.ui;
