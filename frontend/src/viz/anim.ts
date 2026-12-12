// Imperative animation helpers. Each one adds tweens to the scene's timeline at a position, so
// play / pause / scrub / speed / loop act on everything uniformly.
//
// Rules every helper follows:
// - Initial states are applied once, at build time, the first time a helper claims an element
//   (fadeIn hides it, drawPath un-draws it, tweenNumber writes `from`). Later calls on the same
//   element (fade out, fade in again) do not reset it, so call helpers in timeline order. A claim
//   lasts until the claiming timeline's gsap.context is reverted, so beats appended later as their
//   own sub-timelines (useLiveSceneTimeline) never reset an element already on screen.
// - Anything that is not a plain GSAP property tween (path growth, dash reveal, text, clones) is
//   written from a GSAP plugin's render(), which GSAP calls on every render, including seeks with
//   suppressed events and the rewind when a repeating timeline wraps. Nothing depends on onUpdate.
// - Every DOM change is undone when the gsap.context that useSceneTimeline builds in is reverted
//   (React StrictMode double mount, rebuild on new data): GSAP reverts its tweens, and the helpers
//   register cleanups on the current context for what they wrote themselves (clones are removed).
//   Those cleanups only undo a value that is still the helper's own, because on a deps change React
//   commits the new DOM before the old context reverts. GSAP's own revert does not have that guard:
//   it restores transforms / attributes it parsed when the tweens were created. So when a primitive's
//   position props change, remount (key) the subtree rather than relying on a deps rebuild.
import gsap from "gsap";
import { arrowMarkerId } from "./primitives/Scene";
import { fmt, theme } from "./theme";

type Timeline = gsap.core.Timeline;
type Position = gsap.Position;

/** An element, a NodeList / array of elements, or nothing. */
export type Targets = Element | ArrayLike<Element> | null | undefined;

// ---------------------------------------------------------------- internals

type DriveFn = (ratio: number) => void;
interface DriveData {
  fn: DriveFn;
}

/** True while GSAP is reverting (gsap.context().revert()); typed locally, gsap's d.ts omits it. */
function gsapReverting(): boolean {
  const core = gsap.core as unknown as { reverting?: () => unknown };
  return Boolean(core.reverting?.());
}

let driveRegistered = false;
/**
 * Registers `vizDrive`: a tween property whose value is a function called with the eased progress.
 * While a context reverts, GSAP renders every tween back to its start; the drive skips those
 * renders and leaves restoring to the helpers' own (guarded) cleanups.
 */
function ensureDrive() {
  if (driveRegistered) return;
  driveRegistered = true;
  gsap.registerPlugin({
    name: "vizDrive",
    rawVars: 1,
    init(this: DriveData, _target: unknown, value: unknown) {
      this.fn = value as DriveFn;
    },
    render(ratio: number, data: DriveData) {
      if (gsapReverting()) return;
      data.fn(ratio);
    },
  });
}

function drive(tl: Timeline, fn: DriveFn, dur: number, pos: Position | undefined, ease: string): Timeline {
  ensureDrive();
  return tl.to({}, { vizDrive: fn, duration: dur, ease }, pos);
}

/**
 * Per channel, per element: the timeline that first claimed it and the state the element had then.
 * A claim lasts until its timeline's gsap.context is reverted, so beats appended later as separate
 * sub-timelines (useLiveSceneTimeline) share it and never reset an element that is already on screen,
 * while a rebuilt timeline (StrictMode, new data) starts fresh.
 */
const claims = new Map<string, WeakMap<Element, { tl: Timeline; state: unknown }>>();
const revertedTimelines = new WeakSet<Timeline>();
const watchedTimelines = new WeakSet<Timeline>();

function remember<T>(tl: Timeline, channel: string, el: Element, snapshot: () => T): { first: boolean; state: T } {
  let byEl = claims.get(channel);
  if (!byEl) claims.set(channel, (byEl = new WeakMap()));
  const prev = byEl.get(el);
  if (prev && !revertedTimelines.has(prev.tl)) return { first: false, state: prev.state as T };
  const state = snapshot();
  byEl.set(el, { tl, state });
  if (!watchedTimelines.has(tl)) {
    watchedTimelines.add(tl);
    onRevert(() => revertedTimelines.add(tl));
  }
  return { first: true, state };
}

/** Run `fn` when the gsap.context currently being built is reverted. */
function onRevert(fn: () => void) {
  const ctx = gsap.context() as gsap.Context | undefined;
  if (ctx && typeof ctx.add === "function") ctx.add(() => fn);
}

function toArray(els: Targets): Element[] {
  if (!els) return [];
  if (els instanceof Element) return [els];
  return Array.from(els);
}

function parseNumbers(s: string | null | undefined): number[] {
  if (!s || s === "none") return [];
  return s.split(/[\s,]+/).map(parseFloat).filter((v) => Number.isFinite(v));
}

/** Dash list that shows the first `drawn` units of a path of length `len`, keeping its dash pattern. */
function revealDash(drawn: number, len: number, pattern: number[]): string {
  const gap = len + 2;
  if (!pattern.length) return `${drawn} ${gap}`;
  const out: number[] = [];
  let acc = 0;
  for (let i = 0; acc < drawn && i < 100000; i++) {
    const take = Math.min(pattern[i % pattern.length], drawn - acc);
    out.push(take);
    acc += take;
  }
  if (out.length % 2 === 1) out.push(gap);
  else out[out.length - 1] = gap;
  return out.map((v) => Math.round(v * 100) / 100).join(" ");
}

function quadPrefix(g: number[], t: number): string {
  const [x0, y0, cx, cy, x2, y2] = g;
  const u = 1 - t;
  const qx = x0 + (cx - x0) * t;
  const qy = y0 + (cy - y0) * t;
  const ex = u * u * x0 + 2 * u * t * cx + t * t * x2;
  const ey = u * u * y0 + 2 * u * t * cy + t * t * y2;
  const f = (v: number) => Math.round(v * 100) / 100;
  return `M ${f(x0)} ${f(y0)} Q ${f(qx)} ${f(qy)} ${f(ex)} ${f(ey)}`;
}

function applyMatrix(m: DOMMatrix, x: number, y: number): [number, number] {
  return [m.a * x + m.c * y + m.e, m.b * x + m.d * y + m.f];
}

// ---------------------------------------------------------------- geometry helpers for scenes

/**
 * Centre of `el`'s bounding box in the user coordinates of `space` (e.g. the scene's svg, i.e.
 * viewBox units), correct under any nesting of transforms and any on-screen scale.
 */
export function centerIn(el: SVGGraphicsElement, space: SVGGraphicsElement): [number, number] {
  const bb = el.getBBox();
  const cx = bb.x + bb.width / 2;
  const cy = bb.y + bb.height / 2;
  const E = el.getScreenCTM();
  const S = space.getScreenCTM();
  if (!E || !S) return [cx, cy];
  return applyMatrix(S.inverse().multiply(E), cx, cy);
}

/** Write a number into a DecimalNumber (or any text element) the way tweenNumber does. */
export function setNumber(el: Element, value: number, digits = 3, signed = false) {
  el.textContent = fmt(value, digits, signed);
  el.setAttribute("data-value", String(value));
}

// ---------------------------------------------------------------- helpers

/**
 * Reveal a stroke from its start. Paths drawn by Arrow / VectorArrow (they carry `data-geom`) grow
 * geometrically so the arrowhead rides on the tip; other paths and lines get a stroke-dash reveal
 * that keeps their own dash pattern and holds back any marker until the stroke arrives.
 */
export function drawPath(tl: Timeline, el: SVGGeometryElement, dur: number = theme.dur.base, pos?: Position): Timeline {
  const st = el.style;
  const { first, state } = remember(tl, "draw", el, () => {
    const cs = getComputedStyle(el);
    const pattern = parseNumbers(cs.strokeDasharray);
    return {
      d: el.getAttribute("d"),
      dash: st.strokeDasharray,
      offset: st.strokeDashoffset,
      vis: st.visibility,
      marker: st.markerEnd,
      hasMarker: cs.markerEnd !== "none" && cs.markerEnd !== "",
      pattern: pattern.length % 2 === 1 ? pattern.concat(pattern) : pattern,
      geom: parseNumbers(el.getAttribute("data-geom")),
      lastD: null as string | null,
    };
  });
  const show = () => {
    st.visibility = state.vis;
    st.markerEnd = state.marker;
  };
  const writeD = (d: string) => {
    el.setAttribute("d", d);
    state.lastD = d;
  };
  const hide = () => {
    st.visibility = "hidden";
    if (state.hasMarker) st.markerEnd = "none";
  };
  let render: DriveFn;
  if (state.geom.length === 6 && el instanceof SVGPathElement) {
    // geometry is read from data-geom on every render, so a re-render of the Arrow with new props
    // while the timeline lives still grows the current shape
    render = (r) => {
      if (r <= 0) return hide();
      show();
      const g = parseNumbers(el.getAttribute("data-geom"));
      if (g.length !== 6) return;
      if (r >= 1) {
        const same = g.every((v, i) => v === state.geom[i]);
        writeD(same && state.d !== null ? state.d : quadPrefix(g, 1));
      } else writeD(quadPrefix(g, r));
    };
  } else {
    const len = el.getTotalLength();
    const sum = state.pattern.reduce((a, b) => a + b, 0);
    const pattern = sum > 0 ? state.pattern : [];
    render = (r) => {
      if (r <= 0) return hide();
      if (r >= 1) {
        show();
        st.strokeDasharray = state.dash;
        st.strokeDashoffset = state.offset;
        return;
      }
      st.visibility = state.vis;
      if (state.hasMarker) st.markerEnd = "none";
      st.strokeDasharray = revealDash(len * r, len, pattern);
      st.strokeDashoffset = "0";
    };
  }
  if (first) {
    onRevert(() => {
      // undo only our own write: React may have committed a new `d` just before this revert runs
      if (state.lastD !== null && el.getAttribute("d") === state.lastD) {
        const g = parseNumbers(el.getAttribute("data-geom"));
        const same = g.length === 6 && g.every((v, i) => v === state.geom[i]);
        if (same && state.d !== null) el.setAttribute("d", state.d);
        else if (g.length === 6) el.setAttribute("d", quadPrefix(g, 1));
      }
      st.strokeDasharray = state.dash;
      st.strokeDashoffset = state.offset;
      st.visibility = state.vis;
      st.markerEnd = state.marker;
    });
    render(0);
  }
  return drive(tl, render, dur, pos, theme.ease.inOut);
}

/** Fade to opacity 1. Elements are hidden at build time the first time they are claimed. */
export function fadeIn(tl: Timeline, els: Targets, dur: number = theme.dur.base, pos?: Position, stagger = 0): Timeline {
  const list = toArray(els);
  if (!list.length) return tl;
  const fresh = list.filter((el) => remember(tl, "opacity", el, () => true).first);
  if (fresh.length) gsap.set(fresh, { opacity: 0 });
  return tl.fromTo(
    list,
    { opacity: 0 },
    { opacity: 1, duration: dur, ease: theme.ease.smooth, stagger, immediateRender: false },
    pos,
  );
}

/** Fade to opacity 0 from whatever opacity the element has when the tween starts. */
export function fadeOut(tl: Timeline, els: Targets, dur: number = theme.dur.fast, pos?: Position, stagger = 0): Timeline {
  const list = toArray(els);
  if (!list.length) return tl;
  list.forEach((el) => remember(tl, "opacity", el, () => true));
  return tl.to(list, { opacity: 0, duration: dur, ease: theme.ease.smooth, stagger }, pos);
}

export interface TweenNumberOptions {
  /** decimals; defaults to the element's data-digits (DecimalNumber sets it), else 3 */
  digits?: number;
  /** defaults to the element's data-signed */
  signed?: boolean;
  dur?: number;
  pos?: Position;
  ease?: string;
}

/**
 * Count a number from `from` to `to`, writing fmt(value) into the element's text (and data-value)
 * on every render. The element shows `from` from the start of the timeline until the tween runs.
 */
export function tweenNumber(tl: Timeline, el: Element, from: number, to: number, opts: TweenNumberOptions = {}): Timeline {
  const attrDigits = parseInt(el.getAttribute("data-digits") ?? "", 10);
  const digits = opts.digits ?? (Number.isFinite(attrDigits) ? attrDigits : 3);
  const signed = opts.signed ?? el.getAttribute("data-signed") === "1";
  const { first, state } = remember(tl, "text", el, () => ({
    text: el.textContent,
    value: el.getAttribute("data-value"),
    last: null as string | null,
  }));
  const write = (v: number) => {
    setNumber(el, v, digits, signed);
    state.last = el.textContent;
  };
  if (first) {
    onRevert(() => {
      // undo only our own write: React may have committed a new value just before this revert runs
      if (state.last === null || el.textContent !== state.last) return;
      el.textContent = state.text;
      if (state.value === null) el.removeAttribute("data-value");
      else el.setAttribute("data-value", state.value);
    });
    write(from);
  }
  return drive(tl, (r) => write(r >= 1 ? to : from + (to - from) * r), opts.dur ?? theme.dur.base, opts.pos, opts.ease ?? theme.ease.inOut);
}

/**
 * Tween an element's translation. Primitives that take an (x, y) anchor render it as
 * transform="translate(x y)" on their root, so for them {x, y} is the absolute viewBox position of
 * the anchor. On an element without a transform it is an offset from where it was drawn.
 */
export function moveTo(tl: Timeline, g: SVGGraphicsElement, to: { x: number; y: number }, dur: number = theme.dur.base, pos?: Position): Timeline {
  return tl.to(g, { x: to.x, y: to.y, duration: dur, ease: theme.ease.inOut }, pos);
}

/** Where a flying clone should land: a point in `parent`'s coordinates, or an element whose centre it should cover. */
export type FlyTarget = readonly [number, number] | { x: number; y: number } | SVGGraphicsElement;

export interface FlyOptions {
  /**
   * Bow the flight into a quadratic curve: perpendicular offset of the control point from the
   * chord's midpoint, same convention as Arrow's `curve` (positive bows to the left of the direction
   * of travel, i.e. up for a left-to-right flight). 0 = straight (default).
   */
  arc?: number;
  ease?: string;
}

const SVG_NS = "http://www.w3.org/2000/svg";

function syncClone(clone: Element, src: Element) {
  const style = src.getAttribute("style");
  if (style === null) clone.removeAttribute("style");
  else clone.setAttribute("style", style);
  const cs = (clone as SVGElement).style;
  cs.removeProperty("opacity");
  cs.removeProperty("visibility");
  if (src instanceof SVGTextElement && clone.textContent !== src.textContent) clone.textContent = src.textContent;
}

/**
 * Copy `fromEl` and fly the copy from where `fromEl` is drawn to `toXY` (its bbox centre lands on
 * the point, or on the target element's centre), e.g. a number travelling into a sum. The source
 * stays. The copy is visible only while it flies and is removed from the DOM when the timeline's
 * context is reverted (it must stay in the DOM while the timeline exists so scrubbing back works).
 * `parent` is where the copy is appended, normally the scene's svg; points are in its coordinates.
 * The copy carries no class, id or data-* attributes, so selectors in the scene never match it.
 */
export function flyClone(
  tl: Timeline,
  fromEl: SVGGraphicsElement,
  toXY: FlyTarget,
  parent: SVGGraphicsElement,
  dur: number = theme.dur.base,
  pos?: Position,
  opts: FlyOptions = {},
): Timeline {
  const wrap = document.createElementNS(SVG_NS, "g");
  wrap.setAttribute("class", "fly-clone");
  wrap.setAttribute("pointer-events", "none");
  wrap.style.visibility = "hidden";
  const inner = document.createElementNS(SVG_NS, "g");
  const clone = fromEl.cloneNode(true) as SVGGraphicsElement;
  // the copy must not answer to the scene's selectors (".vc-cell", "[data-row]") or duplicate ids
  for (const el of [clone, ...Array.from(clone.querySelectorAll("*"))]) {
    for (const a of Array.from(el.attributes)) {
      if (a.name === "id" || a.name === "class" || a.name.startsWith("data-")) el.removeAttribute(a.name);
    }
  }
  syncClone(clone, fromEl);
  inner.appendChild(clone);
  wrap.appendChild(inner);
  parent.appendChild(wrap);
  onRevert(() => wrap.remove());

  // Geometry is measured on the first in-flight render (fonts loaded, earlier motion applied), in
  // `parent` user units via CTMs, so on-screen scaling of the svg does not matter.
  let path: { dx: number; dy: number; cx: number; cy: number } | null = null;
  const measure = () => {
    const P = parent.getScreenCTM();
    const host = fromEl.parentNode;
    const S = host instanceof SVGGraphicsElement ? host.getScreenCTM() : null;
    if (!P || !S) return null;
    const m = P.inverse().multiply(S);
    inner.setAttribute("transform", `matrix(${m.a} ${m.b} ${m.c} ${m.d} ${m.e} ${m.f})`);
    const c = centerIn(fromEl, parent);
    const t: readonly [number, number] =
      toXY instanceof SVGGraphicsElement ? centerIn(toXY, parent) : "x" in toXY ? [toXY.x, toXY.y] : toXY;
    const dx = t[0] - c[0];
    const dy = t[1] - c[1];
    const len = Math.hypot(dx, dy) || 1;
    const arc = opts.arc ?? 0;
    // control point of the flight, relative to the start
    return { dx, dy, cx: dx / 2 + (dy / len) * arc, cy: dy / 2 - (dx / len) * arc };
  };

  return drive(
    tl,
    (r) => {
      if (r <= 0 || r >= 1) {
        wrap.style.visibility = "hidden";
        return;
      }
      if (!path) path = measure();
      if (!path) return;
      syncClone(clone, fromEl);
      const x = 2 * r * (1 - r) * path.cx + r * r * path.dx;
      const y = 2 * r * (1 - r) * path.cy + r * r * path.dy;
      wrap.setAttribute("transform", `translate(${x} ${y})`);
      wrap.style.visibility = "visible";
    },
    dur,
    pos,
    opts.ease ?? theme.ease.inOut,
  );
}

let recolorCount = 0;

/**
 * Change elements to another theme colour ("colour for emphasis"): tweens `fill` where an element is
 * filled (text, bars, dots) and `stroke` where it is stroked; an element with an arrowhead also gets
 * the marker of the new colour (#arrow-<name>) half-way through, so heads always match shafts; a
 * Tex root (`.tex`) tweens its formula's CSS colour.
 */
export function recolor(tl: Timeline, els: Targets, color: string, dur: number = theme.dur.fast, pos?: Position): Timeline {
  const list = toArray(els);
  if (!list.length) return tl;
  const label = `recolor-${++recolorCount}`;
  tl.addLabel(label, pos);
  const fills: Element[] = [];
  const strokes: Element[] = [];
  const markers: Element[] = [];
  const tex: Element[] = [];
  for (const el of list) {
    if (el.classList.contains("tex")) {
      const div = el.querySelector("foreignObject > div");
      if (div) tex.push(div);
      continue;
    }
    const cs = getComputedStyle(el);
    if (cs.fill !== "none") fills.push(el);
    if (cs.stroke !== "none") strokes.push(el);
    if (el.hasAttribute("marker-end")) markers.push(el);
  }
  const ease = theme.ease.inOut;
  if (fills.length) tl.to(fills, { fill: color, duration: dur, ease }, label);
  if (strokes.length) tl.to(strokes, { stroke: color, duration: dur, ease }, label);
  if (tex.length) tl.to(tex, { color, duration: dur, ease }, label);
  if (markers.length) tl.set(markers, { attr: { "marker-end": `url(#${arrowMarkerId(color)})` } }, `${label}+=${dur / 2}`);
  return tl;
}

/** A brief scale-up about the element's centre that returns to 1 (total 0.36 s). */
export function pulse(tl: Timeline, el: Targets, pos?: Position, scale = 1.15): Timeline {
  const list = toArray(el);
  if (!list.length) return tl;
  return tl.to(list, { scale, duration: 0.18, ease: theme.ease.out, transformOrigin: "50% 50%", yoyo: true, repeat: 1 }, pos);
}

/** Append an empty tween so the viewer can read (default 1 s). */
export function holdBeat(tl: Timeline, seconds = 1): Timeline {
  return tl.to({}, { duration: seconds });
}

/**
 * Tween a plain number and hand every rendered value to `render` (also on seeks, rewinds and loop
 * wraps), for motion the other helpers do not cover: a dot sliding along a curve, guides following.
 */
export function tweenValue(
  tl: Timeline,
  from: number,
  to: number,
  render: (value: number) => void,
  opts: { dur?: number; pos?: Position; ease?: string } = {},
): Timeline {
  return drive(tl, (r) => render(from + (to - from) * r), opts.dur ?? theme.dur.base, opts.pos, opts.ease ?? theme.ease.inOut);
}
