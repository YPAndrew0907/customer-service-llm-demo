import { theme } from "../viz/theme";
import { useAutoComplete } from "../viz/timeline";
import type { SceneControls } from "./types";

/** Temporary text rendering of a stage's numbers. Each real scene replaces one of these. */
export default function CrudeStage({ title, lines, controls }: { title: string; lines: string[]; controls: SceneControls }) {
  useAutoComplete(controls, 2500);
  return (
    <div style={{ padding: 24, height: "100%", boxSizing: "border-box", overflow: "auto" }}>
      <div style={{ color: theme.textDim, fontSize: 14, textTransform: "uppercase", letterSpacing: 1 }}>placeholder</div>
      <h2 style={{ margin: "6px 0 14px", fontWeight: 500, fontSize: 24 }}>{title}</h2>
      <pre style={{ fontFamily: theme.font.mono, fontSize: 13, lineHeight: 1.5, color: theme.text, whiteSpace: "pre-wrap", margin: 0 }}>
        {lines.join("\n")}
      </pre>
    </div>
  );
}
