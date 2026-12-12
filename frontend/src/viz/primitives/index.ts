// Visualization primitives: the visual vocabulary every scene is built from. See docs/PRIMITIVES.md.
//
// Conventions
// - Coordinates are viewBox units of the 1280 x 720 Scene. Colours come from theme.ts; numbers are
//   printed with fmt() in the mono font with tabular figures.
// - Primitives never animate themselves. They render stable class names and data-* hooks; a scene's
//   timeline (useSceneTimeline + viz/anim.ts) does all motion. Static emphasis props (Label opacity,
//   Highlight opacity, attention arc strength) use fill-/stroke-opacity, leaving `opacity` to the timeline.
// - Position convention: a primitive that takes an (x, y) anchor (Label, DecimalNumber, Tex, Bracket,
//   Highlight, VectorColumn, RowVector, Matrix, TokenChip, Distribution) renders it as
//   transform="translate(x y)" on its root and lays its parts out in local coordinates. GSAP's x / y
//   on that root, and moveTo(tl, root, {x, y}), are therefore the absolute viewBox position of the
//   anchor. Primitives defined by geometry (Arrow, NumberPlane, VectorArrow, AngleArc, Curve,
//   GuideLines, AttentionArcs, Caption) use absolute coordinates and no root transform, so x / y on
//   them is an offset.
// - Every primitive accepts className and forwards data-* props to its root element.
export * from "./common";
export { Scene, arrowMarkerId, ARROW_HEAD, type SceneSvgProps } from "./Scene";
export { Caption, type CaptionProps } from "./Caption";
export { Label, type LabelProps } from "./Label";
export { Tex, texHtml, type TexProps } from "./Tex";
export { DecimalNumber, type DecimalNumberProps } from "./DecimalNumber";
export { Bracket, type BracketProps } from "./Bracket";
export { VectorColumn, vectorColumnLayout, type VectorColumnProps, type VectorColumnLayout, type VectorColumnLayoutInput } from "./VectorColumn";
export { RowVector, rowVectorLayout, type RowVectorProps, type RowVectorLayout, type RowVectorLayoutInput } from "./RowVector";
export { Matrix, matrixLayout, type MatrixProps, type MatrixLayout, type MatrixLayoutInput } from "./Matrix";
export { Arrow, arrowGeometry, type ArrowProps, type ArrowGeometry } from "./Arrow";
export { NumberPlane, planeMapper, planeAxes, type NumberPlaneProps } from "./NumberPlane";
export { VectorArrow, tipLabelPlacement, type VectorArrowProps } from "./VectorArrow";
export { AngleArc, type AngleArcProps } from "./AngleArc";
export { AttentionArcs, attentionLayout, attentionArcPath, type AttentionArcsProps, type AttentionLayout } from "./AttentionArcs";
export { Distribution, distributionLayout, type DistributionProps, type DistributionItem } from "./Distribution";
export { Curve, curvePath, GuideLines, guideGeometry, setGuideLines, type CurveProps, type GuideLinesProps, type GuideGeometry } from "./Curve";
export { TokenChip, tokenChipLayout, tokenChipWidth, TOKEN_CHIP_SIZE, type TokenChipProps, type TokenChipLayoutInput } from "./TokenChip";
export { Highlight, type HighlightProps } from "./Highlight";

export { Dots } from "./Dots";
