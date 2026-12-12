import type { Page } from "@playwright/test";
import {
  compact,
  expect,
  fixtureUrl,
  recording,
  sleep,
  test,
  type TextPiece,
  textPieces,
  visibleText,
  waitForStage,
} from "./helpers";

// Stage 6 prints the instructions as they were sent: every piece of text in the two message panels
// (data-testid prompt-system and prompt-user) is a verbatim slice of the prompt event's `system` or
// `user` string, except the fold markers. A fold marker is italic and either a bracketed note that says
// what is folded ("[Rules 1 to 6 and the closing line: ... (folded)]", "[… 43 more entries, folded; ...]",
// " […]") or the "…" that ends an answer cut to one line. Between two verbatim pieces with no marker in
// between, the sent string holds only white space: nothing is left out without a marker.

const PANELS = { system: '[data-testid="prompt-system"]', user: '[data-testid="prompt-user"]' } as const;
const FOLD_NOTE = /^\s*\[(?:…|[^\]]*\b(?:folded|cut to one line)\b[^\]]*)\]$/;
const CUT = "…";

/**
 * Plays stage 6 until every piece of both panels is on screen (the instructions are complete), then
 * returns the pieces. Fails with what is still hidden if the stage ends first.
 */
async function completePanels(page: Page): Promise<{ system: TextPiece[]; user: TextPiece[] }> {
  await waitForStage(page, "prompt");
  let last: { system: TextPiece[]; user: TextPiece[] } = { system: [], user: [] };
  for (;;) {
    const stage = await page.getByTestId("stage-frame").getAttribute("data-stage");
    const now = { system: await textPieces(page, PANELS.system), user: await textPieces(page, PANELS.user) };
    if (stage !== "prompt") break;
    last = now;
    if (now.system.length && now.user.length && [...now.system, ...now.user].every((p) => p.shown)) return now;
    await sleep(100);
  }
  const hidden = [...last.system, ...last.user].filter((p) => !p.shown).map((p) => JSON.stringify(p.text));
  throw new Error(`stage 6 ended before both panels were on screen in full; still hidden: ${hidden.join(", ") || "(the panels were empty)"}`);
}

/** Checks one panel against the string that was sent; returns the problems found. */
function verbatim(panel: string, pieces: TextPiece[], sent: string): string[] {
  const problems: string[] = [];
  let pos = 0; // end of the last verbatim piece in `sent`
  let marked = false; // a fold marker since that piece
  for (const p of pieces) {
    const at = sent.indexOf(p.text, pos);
    const skipped = at < 0 ? "" : sent.slice(pos, at);
    if (at >= 0 && (marked || skipped.trim() === "")) {
      pos = at + p.text.length;
      marked = false;
      continue;
    }
    const isMarker = p.italic && FOLD_NOTE.test(p.text);
    const isCut = p.text === CUT;
    if (isMarker || isCut) {
      marked = true;
      continue;
    }
    problems.push(at < 0
      ? `${panel}: ${JSON.stringify(p.text)} is not in the ${panel} string as sent (after character ${pos}), and is not a fold marker`
      : `${panel}: before ${JSON.stringify(p.text)} the panel leaves out ${JSON.stringify(skipped.slice(0, 120))} without a fold marker`);
  }
  const rest = sent.slice(pos);
  if (!marked && rest.trim() !== "") problems.push(`${panel}: the panel ends without a fold marker but leaves out ${JSON.stringify(rest.slice(0, 120))}`);
  return problems;
}

for (const name of ["keyboard-refund", "refund-upset", "refund-calm", "refund-zh", "refund-zh-error"]) {
  test(`${name}: every piece of text in stage 6's two message panels is verbatim from the sent strings, or a fold marker`, async ({ page, request }) => {
    test.setTimeout(240_000);
    const rec = await recording(request, name);
    await page.goto(fixtureUrl(name, { stage: "prompt", speed: 2 }));
    const panels = await completePanels(page);

    const problems = [...verbatim("system", panels.system, rec.prompt.system), ...verbatim("user", panels.user, rec.prompt.user)];
    expect(problems, problems.join("\n")).toEqual([]);

    // the panels show what the mathematics wrote, large and whole: the tone sentence, the customer's
    // message and, when entries were sent, entry 1's question line
    const system = panels.system.map((p) => p.text).join("");
    const user = panels.user.map((p) => p.text).join("");
    expect(system, "the system panel holds the tone sentence").toContain(rec.prompt.tone.text);
    const customer = /^Customer message: "[\s\S]*?"(?=\n\n|$)/.exec(rec.prompt.user)?.[0];
    expect(customer, "the user message opens with the customer's message").toBeTruthy();
    if (customer!.length < 200) expect(user, "the user panel holds the customer's message").toContain(customer!);
    if (rec.prompt.candidates.length) {
      const q1 = /\n(\[1\] \(cosine \d\.\d{3}\) Q: [^\n]*)/.exec(rec.prompt.user)![1];
      expect(user, "the user panel holds entry 1's question line as sent").toContain(q1);
    }

    // the fold markers count what they fold, from the strings that were sent
    const markers = [...panels.system, ...panels.user].filter((p) => p.italic && FOLD_NOTE.test(p.text)).map((p) => p.text);
    for (const m of markers) {
      const rules = /Rules? (\d+)(?: to (\d+))?/.exec(m);
      if (rules) {
        const numbered = Array.from(rec.prompt.system.matchAll(/^\s*(\d+)\.\s/gm), (x) => x[1]);
        expect([rules[1], rules[2] ?? rules[1]], `"${m}" names the first and last numbered rule of the system message`).toEqual([numbered[0], numbered.at(-1)]);
      }
      const more = /(\d+) more entr(?:y|ies)/.exec(m);
      if (more) {
        const shownEntries = new Set(Array.from(user.matchAll(/\[(\d+)\] \(cosine /g), (x) => x[1])).size;
        expect(Number(more[1]), `"${m}" counts the entries not shown`).toBe(rec.prompt.candidates.length - shownEntries);
      }
    }
  });
}

test("refund-zh: stage 6's user message shows the sent line that says no FAQ entry is provided", async ({ page, request }) => {
  test.setTimeout(240_000);
  const rec = await recording(request, "refund-zh");
  expect(rec.prompt.candidates, "the recording sends no entry").toEqual([]);
  // the line of the sent user message after the customer's message
  const noEntry = rec.prompt.user.split("\n\n").slice(1).join("\n\n").trim();
  expect(noEntry, "the sent user message has a line after the customer's message").toMatch(/\bno FAQ entry\b/i);
  await page.goto(fixtureUrl("refund-zh", { stage: "prompt", speed: 2 }));
  await completePanels(page);
  const shown = await visibleText(page, PANELS.user);
  expect(compact(shown), `the user panel shows "${noEntry}"\npanel: ${shown}`).toContain(compact(noEntry));
  expect(shown, "the user panel shows no FAQ entry").not.toMatch(/\[\d+\]\s*\(cosine/);
});
