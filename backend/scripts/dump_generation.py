"""Dump a real generation event stream to fixtures/gen-<name>.json (local generator, fixed seed).

Usage: dump_generation.py "<text>" [<name>] [<seed>]"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmdemo.generate import build_messages, build_prompt, get_local_generator  # noqa: E402
from llmdemo.trace import ROOT, build_trace  # noqa: E402

text = sys.argv[1] if len(sys.argv) > 1 else "I am not afraid."
name = sys.argv[2] if len(sys.argv) > 2 else re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 7  # the seed is recorded in the prompt event of the fixture
tr = build_trace(text, include_attention=False)
emotions = tr["emotion"]["top"][:3]
sim = tr["similarity"]
# the same rule as the client (useRun.ts): the closest FAQ entry is sent only when it clears the match line
ref = {k: sim["references"][0][k] for k in ("id", "text", "cos", "answer")} if sim["matched"] else None
prompt = build_prompt(emotions, ref)
system = prompt["system_prompt"]
messages = build_messages(system, [], text)
events = []
# avoid_refusals as the server: the prompt event records the seed actually used and the redraws
for ev in get_local_generator().stream(messages, temperature=0.7, top_k=10, top_p=0.9, max_new_tokens=120, seed=seed,
                                       avoid_refusals=True):
    if ev["event"] == "prompt":
        ev["data"]["system_prompt"] = system
        ev["data"]["prompt_parts"] = prompt["parts"]
    events.append(ev)
out = ROOT / "fixtures" / f"gen-{name}.json"
out.write_text(json.dumps({"request": {"text": text, "emotions": emotions, "reference": ref}, "events": events}, separators=(",", ":"), ensure_ascii=False))
done = events[-1]["data"]
print(f"wrote {out} ({out.stat().st_size/1e3:.0f} KB) steps={done.get('steps')} {done.get('elapsed_ms')} ms")
print(f"matched={sim['matched']} best={sim['best']} cos={sim['references'][0]['cos']} threshold={sim['threshold']}"
      f" tone={prompt['parts']['tone']['rule']} seed={events[0]['data']['seed']} redraws={events[0]['data']['redraws']}")
print("reply:", done.get("text"))
