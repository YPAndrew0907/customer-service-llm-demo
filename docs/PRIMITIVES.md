# Visualization primitives (frontend/src/viz/primitives)

Scenes draw into an SVG with `viewBox="0 0 1280 720"` (see VIEW in theme.ts) and animate it with one GSAP timeline per scene via `useSceneTimeline` (viz/timeline.ts). Primitives are small React components that render SVG with stable class names and `data-*` hooks so a scene's timeline can target their parts, plus a few imperative helpers in `viz/anim.ts`. They never animate themselves; the scene's timeline does, so play/pause/scrub/speed work uniformly.

Conventions
- Coordinates are viewBox units. Fonts: theme.font.ui for words, theme.font.mono for numbers (always `font-variant-numeric: tabular-nums`). Colours only from theme.ts.
- Every primitive accepts `className` and forwards `data-*` props to its root `<g>`. Parts carry predictable classes listed below so scenes can do `root.querySelectorAll(".vc-cell")`.
- Numbers are formatted with `fmt()` from theme.ts (true minus sign U+2212). Default 3 decimals.
- No gradients, shadows, glows, filters. Strokes 2 px for structure, 3 px for the thing being talked about. Opacity for de-emphasis, colour for emphasis.
- Export everything from `viz/primitives/index.ts`.

Components (props in TypeScript):

1. `Scene` — `<Scene ref={svgRef} bg?>` renders the root `<svg viewBox="0 0 1280 720" width="100%" height="100%">` with a background rect (theme.bg) and `<defs>` holding arrow markers (`#arrow-blue` etc. for each theme hue) so Arrow can reference them. forwardRef to the svg element.
2. `Caption` — `{ text: string; tex?: string; y?: number (default 668) }` one-sentence line at the bottom of the frame, centred, size theme.size.caption, class `caption`. If `tex` is given it is rendered inline after the text via Tex.
3. `Label` — `{ x; y; text; size?; color?; anchor?: "start"|"middle"|"end"; mono?: boolean; weight?: 400|500|600; opacity? }` SVG `<text>` with dominant-baseline central. Class `label`.
4. `Tex` — `{ x; y; tex: string; size?: number; color?; anchor?: "start"|"middle"|"end"; display?: boolean }` KaTeX inside a `<foreignObject>` (style overflow visible; translate for anchor). Class `tex`. Use for every formula; never hand-draw fractions.
5. `DecimalNumber` — `{ x; y; value: number; digits?: number; signed?: boolean; size?; color?; anchor?; mono?: boolean (default true) }` SVG text with `data-value`. Animated through `tweenNumber` (below). Class `num`.
6. `Bracket` — `{ x; y; h; side: "left"|"right"; color?; width?: number (stroke) }` a square bracket path. Class `bracket`.
7. `VectorColumn` — `{ x; y; values: number[]; cellH?: number (default 34); digits?; signed?; color?; label?: string (above, e.g. "E[657]" rendered via Label mono); labelTex?: string (via Tex); ellipsis?: boolean (adds a ⋮ row); footnote?: string (below, e.g. "768 × 1"); highlight?: number[] (row indices drawn in theme.yellow); cellClass?: string }` column of numbers between two Brackets. Parts: `.vc-cell` (each number `<text>` with `data-row`), `.vc-bracket`, `.vc-label`, `.vc-ellipsis`, `.vc-footnote`. The root `<g>` carries `data-name` if `label` given.
8. `RowVector` — same as VectorColumn but horizontal (`cellW` default 96). Parts `.rv-cell[data-col]`.
9. `Matrix` — `{ x; y; rows: number[][]; cellW?: number (96); cellH?: number (34); digits?; color?; rowLabels?: string[]; colLabels?: string[]; label?: string; ellipsisRows?: boolean; ellipsisCols?: boolean; footnote?: string ("28 × 768"); highlightRow?: number; highlightCol?: number }` numbers between brackets with optional ⋮ and ⋯ markers and a ⋱ at the corner when both. Parts: `.mx-cell[data-row][data-col]`, `.mx-rowlabel[data-row]`, `.mx-collabel[data-col]`, `.mx-bracket`, `.mx-footnote`.
10. `Arrow` — `{ from: [x, y]; to: [x, y]; color?; width?: number (2); curve?: number (perpendicular offset of a quadratic control point; 0 = straight); head?: boolean (true); dashed?: boolean }` a `<path>` with marker-end. Class `arrow`. Draw it with `drawPath`.
11. `NumberPlane` — `{ x; y; w; h; xRange: [min, max]; yRange: [min, max]; step?: number; showGrid?: boolean; axisColor?; gridColor?; xLabel?: string; yLabel?: string }` axes with grid and tick labels. Exports helper `planeMapper({x,y,w,h,xRange,yRange})` returning `(mx, my) => [px, py]` so scenes place things on it. Parts `.np-grid`, `.np-axis`, `.np-tick`.
12. `VectorArrow` — `{ plane: PlaneSpec; v: [x, y]; color?; label?: string; labelTex?: string; width?: number }` arrow from the plane origin to the math point, label near the tip. Class `vec`.
13. `AngleArc` — `{ plane: PlaneSpec; a: [x, y]; b: [x, y]; radius?: number (px); color?; label?: string (e.g. "θ") }` arc between two vectors at the origin. Class `angle`.
14. `AttentionArcs` — `{ tokens: string[]; weights: number[][] (query x key); x0; x1; y; focusQuery?: number | null; color?; maxWidth?: number (10); minOpacity?: number (0.08); tokenColors?: string[] }` tokens laid out evenly on a horizontal line at y, arcs above the line from each query to each key with stroke width proportional to weight; when focusQuery is set only that query's arcs are drawn. Parts: `.att-token[data-index]`, `.att-arc[data-q][data-k]`. Weights are not re-normalised; the scene decides.
15. `Distribution` — `{ x; y; w; h; items: { label: string; value: number; color?: string }[]; max?: number (1); showValues?: boolean; digits?: number (3); barGap?: number; labelSize?; threshold?: number (draws a thin dashed line at that value) }` vertical bars with labels under and values above. Parts `.dist-bar[data-index]` (rect, anchored at the baseline so `scaleY` animates from 0), `.dist-value[data-index]`, `.dist-label[data-index]`, `.dist-threshold`.
16. `Curve` — `{ plane: PlaneSpec; fn: (x: number) => number; samples?: number (200); color?; width?: number }` a function graph as a path. Class `curve`. Plus `GuideLines` — `{ plane; point: [x, y]; color?; dashed?: boolean }` dashed drop lines from a point to both axes with a dot at the point. Parts `.guide-x`, `.guide-y`, `.guide-dot`.
17. `TokenChip` — `{ x; y; text: string; color: string; leadingSpace?: boolean (renders the visible ␣ marker in dim colour before the text); special?: boolean; size?: number; id?: number (small id under the chip when given); mark?: string (a small dim mark after the text, "2/3" on a piece that is byte piece 2 of 3 of the character shown as `text`; scenes get `{text, mark, leadingSpace}` from scenes/pieces.ts pieceView) }` a token drawn as text with a 2-px underline in its colour. Widths are glyph-aware (monoWidth: CJK and Hangul at 1 em). Parts `.chip-text`, `.chip-mark`, `.chip-underline`, `.chip-id`. Root `<g data-index>`.
18. `Highlight` — `{ x; y; w; h; color?; opacity?: number (0.15); radius?: number (4) }` translucent rounded rect placed behind a region. Class `hl`.

Helpers in `viz/anim.ts` (all take the timeline and a position parameter so scenes sequence them):
- `drawPath(tl, el: SVGPathElement | SVGLineElement, dur, pos?)` stroke-dash reveal.
- `fadeIn(tl, els, dur?, pos?, stagger?)` / `fadeOut(...)` opacity with the theme easing; `els` can be an element, NodeList or array.
- `tweenNumber(tl, el, from, to, { digits, signed, dur, pos })` tweens a proxy and writes `fmt(value)` into the text on each update.
- `moveTo(tl, g: SVGGElement, { x, y }, dur?, pos?)` tween the group's `transform: translate(...)` via gsap attr `transform`-safe approach (use gsap's `x`/`y` on SVG elements; GSAP handles SVG transforms).
- `flyClone(tl, fromEl, toXY, parent, dur, pos)` clones an element, moves the clone from its current position to a target and removes it (for "a number travels into the sum").
- `pulse(tl, el, pos?)` brief scale emphasis that returns to 1.
- `holdBeat(tl, seconds?)` an empty tween so the viewer can read.

Gallery
`src/dev/Gallery.tsx`, mounted when the URL has `?gallery=1`, shows every primitive with a looping demo timeline (one card per primitive, each using useSceneTimeline). This is how reviewers and scene builders see the vocabulary. App.tsx renders the Gallery instead of the app when the param is present (the orchestrator will add the switch; export `Gallery` as default).

Quality bar for the implementer
- A scene author should be able to write a convincing "row slides out of the matrix and becomes a column vector" in under 40 lines using these parts.
- Text never overflows its container: VectorColumn/Matrix compute widths from `digits` and the mono font (0.6 em per character is a safe estimate at these sizes).
- Everything renders crisply at 1280 x 720 and still reads at 960 x 540.
- Type-checks with `npm run typecheck`; no `any` in public props.

## Usage notes from the implementation (read before writing a scene)

- Position convention. Anchored primitives (Label, DecimalNumber, Tex, Bracket, Highlight, VectorColumn, RowVector, Matrix, TokenChip, Distribution) render `transform="translate(x y)"` on their root with parts in local coordinates, so `moveTo(tl, root, {x, y})` moves the anchor to an absolute viewBox position. Geometry primitives (Arrow, NumberPlane, VectorArrow, AngleArc, Curve, GuideLines, AttentionArcs, Caption) use absolute coordinates, so GSAP x/y on them is an offset. VectorColumn, RowVector and Matrix take x, y = top-left of the brackets. Single-element roots: Label, DecimalNumber (`<text class="num">`), Bracket, Arrow, Curve (`<path>`), Highlight (`<rect>`).
- TokenChip `x` is the left edge; `spreadX()` returns centres, so use `x = cx - tokenChipWidth({ text, leadingSpace, size }) / 2`. Pass `t.text` with `leadingSpace` (not `tokenDisplay(t)`), or the space marker appears twice. `tokenDisplay` strings are fine as AttentionArcs labels.
- Distribution bars live in a group whose local y axis points up: animate `scaleY` with GSAP's default origin, or `attr: {height}`; never pass `transformOrigin: "50% 100%"`. `.dist-value` labels sit at the final bar top and do not follow height tweens; a live scene must move them itself.
- Changing an arrow's colour: `recolor(tl, [arrowPath, label], theme.teal)`; a bare stroke tween leaves the head in the old colour. Pass leaf elements, not the `.vec` group.
- Column cell height: `L.columnCellH` is 30 but the primitive default is 34; pass `cellH` explicitly. Use `vectorColumnLayout().w`, `matrixLayout`, `tokenChipLayout`, `distributionLayout`, `attentionLayout` for widths; never hard-code.
- Extra helpers in anim.ts: `tweenValue` (scrub-safe driver for a dot on a curve; what the callback writes is not undone on revert), `setNumber`, `centerIn`, `recolor`; `flyClone` takes an optional 7th argument `{ arc, ease }` and keeps its copies hidden in the DOM so scrubbing back works.
- Call helpers in timeline order: the first helper to touch an element sets its starting state.
- Rebuild by remounting (`key`) rather than by changing deps when positions change: React commits the new DOM before the old gsap context reverts.
- The gallery accepts `&paused=1&seek=0..1&card=<id>&cols=1` and has play / speed / scrub controls; useful for reviewing scenes too.
