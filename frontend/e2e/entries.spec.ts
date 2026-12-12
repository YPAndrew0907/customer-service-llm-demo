import type { Page } from "@playwright/test";
import {
  describeLog,
  expect,
  fixtureUrl,
  readSamples,
  readStageLog,
  recording,
  type Samples,
  sleep,
  tail,
  test,
  visibleText,
  waitForEnd,
  WORDING,
} from "./helpers";

// One number, three stages: the FAQ entries sent to the reply model. Stage 3 ends by saying how many
// entries go on (one per topic among the closest phrasings); stage 6 shows that many entries in its source
// column and in the user message (the entries written out plus the count of the rest); stage 7 names the
// same number ("used FAQ entry 4 of 46", "46 entries sent"). Each count is read from the screen. They must
// agree with each other and with the prompt event's candidates, for every recording that sends entries.
// refund-calm sends 45 entries and the others 46, so a count that does not come from the data fails on
// one of them.

const RECORDINGS = ["keyboard-refund", "refund-upset", "refund-calm", "refund-zh", "refund-zh-error"] as const;
const WITH_ENTRIES = ["keyboard-refund", "refund-upset", "refund-calm"] as const;

/** Every distinct number `pattern`'s first group takes across the samples of `stage`. */
function counts(s: Samples, stage: string, pattern: RegExp): number[] {
  const out = new Set<number>();
  const g = new RegExp(pattern.source, "g");
  for (const text of s.frame[stage] ?? []) for (const m of text.matchAll(g)) out.add(Number(m[1]));
  return [...out];
}

/** Stage 6's source column as on screen now: its heading, each listed entry line, the "… N more entries" line. */
interface SourceColumn {
  head: string;
  lines: { n: string; text: string }[];
  more: string;
}

async function sourceColumn(page: Page): Promise<SourceColumn> {
  return page.evaluate(() => {
    const vt = (window as unknown as { __e2eVisibleText: (s: string) => string }).__e2eVisibleText;
    const F = '[data-testid="stage-frame"]';
    const lines = Array.from(document.querySelectorAll(`${F} .t6-src-line`), (el) => el.getAttribute("data-n") ?? "")
      .map((n) => ({ n, text: vt(`${F} .t6-src-line[data-n="${n}"]`) }))
      .filter((l) => l.text);
    return { head: vt(`${F} .t6-src-head`), lines, more: vt(`${F} .t6-src-more`) };
  });
}

test("the recordings that send entries are keyboard-refund, refund-upset and refund-calm", async ({ request }) => {
  const sending: string[] = [];
  for (const name of RECORDINGS) if ((await recording(request, name)).prompt.candidates.length) sending.push(name);
  expect(sending).toEqual([...WITH_ENTRIES]);
});

for (const name of WITH_ENTRIES) {
  test(`${name}: the entries count stage 3 ends on is the number of entries stage 6 and stage 7 name`, async ({ page, request }) => {
    test.setTimeout(360_000);
    const rec = await recording(request, name);
    const n = rec.prompt.candidates.length;
    expect(n, "the recording sends entries").toBeGreaterThan(3);
    expect(rec.trace.similarity.n_topics, "one entry per topic: the trace's topic count is the number of entries sent").toBe(n);
    expect(rec.prompt.candidates.map((c) => c.n), "the entries are numbered 1 to n").toEqual(Array.from({ length: n }, (_, i) => i + 1));

    // stage 6, polled while it plays: the user panel once it shows its fold marker for the rest, the
    // source column's heading, and the source column while it lists entries and counts the rest
    let user = "";
    let column: SourceColumn | null = null;
    const heads = new Set<string>();
    await page.goto(fixtureUrl(name, { stage: "similar", speed: 2 }));
    for (;;) {
      const stage = await page.getByTestId("stage-frame").getAttribute("data-stage");
      if (stage === "prompt") {
        const u = await visibleText(page, '[data-testid="prompt-user"]');
        if (WORDING.promptMoreMarker.test(u)) user = u;
        const c = await sourceColumn(page);
        if (c.head) heads.add(c.head);
        if (c.more && c.lines.length >= (column?.lines.length ?? 0)) column = c;
      }
      if (stage === "reply") break;
      await sleep(120);
    }
    await waitForEnd(page);
    await sleep(600);
    const s = await readSamples(page);
    const log = await readStageLog(page);

    // stage 3: one closing count, the number of entries sent
    const n3 = counts(s, "similar", WORDING.similarEntries);
    expect(n3, `stage 3 ends on one entries count, ${n}\n${tail(s, "similar")}\nstages: ${describeLog(log)}`).toEqual([n]);

    // stage 6, user message: the entries written out ("[k] (cosine ...") plus the fold marker's count
    expect(user, `stage 6's user message shows the fold marker for the entries not written out\n${tail(s, "prompt")}`).not.toBe("");
    const written = new Set(Array.from(user.matchAll(/\[(\d+)\] \(cosine /g), (m) => Number(m[1])));
    const more = Number(WORDING.promptMoreMarker.exec(user)![1]);
    expect([...written].sort((a, b) => a - b), "stage 6 writes out the first entries, from 1").toEqual(Array.from({ length: written.size }, (_, i) => i + 1));
    expect(written.size + more, `stage 6's user message names ${written.size} + ${more} entries\n${user}`).toBe(n);

    // stage 6, source column: "Closest FAQ entries, one per topic", the lines [1] [2] [3] and "… 43 more entries"
    expect([...heads], "stage 6's source column is headed one per topic").toEqual([expect.stringMatching(WORDING.promptSourceHead)]);
    expect(column, `stage 6's source column lists entries and counts the rest\n${tail(s, "prompt")}`).not.toBeNull();
    const listed = column!.lines.map((l) => {
      const m = /^\[(\d+)\] \d\.\d{3} /.exec(l.text);
      expect(m && m[1], `source line ${l.n} reads "[${l.n}] cosine question": ${l.text}`).toBe(l.n);
      return Number(l.n);
    });
    expect(listed, "the source column lists the first entries, from 1").toEqual(Array.from({ length: listed.length }, (_, i) => i + 1));
    const moreM = WORDING.promptSourceMore.exec(column!.more);
    expect(moreM, `the source column's count of the rest: ${column!.more}`).toBeTruthy();
    const moreSrc = Number(moreM![1]);
    expect(listed.length + moreSrc, `stage 6's source column names ${listed.length} + ${moreSrc} entries\n${JSON.stringify(column)}`).toBe(n);

    // stage 7: "used FAQ entry k of n" and the recap's "n entries sent"
    const of = counts(s, "reply", WORDING.usedEntryOf);
    const sent = counts(s, "reply", WORDING.recapSent);
    expect(of, `stage 7's used entry line counts ${n} entries\n${tail(s, "reply")}`).toEqual([n]);
    expect(sent, `stage 7's recap counts ${n} entries sent\n${tail(s, "reply")}`).toEqual([n]);

    // and all four screens agree
    expect(new Set([...n3, written.size + more, listed.length + moreSrc, ...of, ...sent]).size, "stages 3, 6 and 7 name one entries count").toBe(1);
  });
}
