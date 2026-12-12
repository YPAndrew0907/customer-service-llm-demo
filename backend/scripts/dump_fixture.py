"""Dump real traces to fixtures/ for front-end development. Usage: dump_fixture.py "text" [name]"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmdemo.trace import ROOT, build_trace  # noqa: E402

text = sys.argv[1] if len(sys.argv) > 1 else "I am not afraid."
name = sys.argv[2] if len(sys.argv) > 2 else re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
out = ROOT / "fixtures" / f"{name}.json"
trace = build_trace(text)
out.write_text(json.dumps(trace, separators=(",", ":")))
print(f"wrote {out} ({out.stat().st_size/1e6:.2f} MB, {len(trace['tokens'])} tokens, encoder {trace['timing']['encoder_ms']} ms)")
sim = trace["similarity"]
print("top emotions:", trace["emotion"]["top"][:3], "| best ref:", sim["best"], sim["references"][0]["cos"],
      "| matched:", sim["matched"], "at threshold", sim["threshold"])
