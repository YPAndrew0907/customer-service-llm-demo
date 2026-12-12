import type { Page } from "@playwright/test";
import {
  compact,
  describeLog,
  expect,
  fixtureUrl,
  readStageLog,
  recording,
  sleep,
  test,
  visibleText,
  waitForEnd,
} from "./helpers";

// Stage 7 after stage 6.
// - Its first frame is stage 6's last: the instructions are still there, and the customer's message (the
//   first line of the user message) stays on screen as the question the reply answers.
// - Under the reply it shows the answer of the entry the model used (done.used_faq), verbatim: the text on
//   screen is the whole recorded answer, or a prefix of it that ends in "…".
// - The words the reply shares with that answer are marked in both texts, in the cosine colour.

const RECORDINGS = ["keyboard-refund", "refund-upset", "refund-calm", "refund-zh", "refund-zh-error"] as const;
const FRAME = '[data-testid="stage-frame"]';
const ANSWER = `${FRAME} .t7-answer`;
const BEST = "rgb(92, 208, 179)"; // role.best, #5CD0B3 (src/viz/theme.ts)

interface FirstFrame {
  /** the stage frame's visible text when data-stage first reads "reply" */
  atChange: string;
  /** the same at the first animation frame after it (the first frame painted) */
  painted: string;
  /** the visible text of stage 6's two message panels in its last sample (every 100 ms) */
  lastPanels: { system: string; user: string };
  /** at the change: stage 7's scene holds the carried column, and stage 6's panels are gone */
  scene: { carry: boolean; stage6Panels: boolean };
}

/**
 * Records, before any app script runs, the visible text of the stage frame at the moment data-stage
 * becomes "reply" and at the next animation frame, and keeps the last visible text of stage 6's two panels.
 */
async function recordFirstFrame(page: Page): Promise<void> {
  await page.addInitScript(() => {
    type First = { atChange: string; painted: string; lastPanels: { system: string; user: string }; scene: { carry: boolean; stage6Panels: boolean } };
    type W = Window & { __e2eFirst?: First; __e2eVisibleText?: (s: string) => string };
    const w = window as W;
    if (w.__e2eFirst) return;
    const first: First = { atChange: "", painted: "", lastPanels: { system: "", user: "" }, scene: { carry: false, stage6Panels: false } };
    w.__e2eFirst = first;
    let seen = false;
    const read = (sel: string) => w.__e2eVisibleText?.(sel) ?? "";
    const stage = () => document.querySelector('[data-testid="stage-frame"]')?.getAttribute("data-stage") ?? null;
    window.setInterval(() => {
      if (stage() !== "prompt") return;
      const system = read('[data-testid="prompt-system"]');
      const user = read('[data-testid="prompt-user"]');
      if (system && user) first.lastPanels = { system, user };
    }, 100);
    new MutationObserver(() => {
      if (seen || stage() !== "reply") return;
      seen = true;
      const frame = document.querySelector('[data-testid="stage-frame"]');
      first.scene = { carry: !!frame?.querySelector(".t7-carry"), stage6Panels: !!frame?.querySelector('[data-testid="prompt-user"]') };
      first.atChange = read('[data-testid="stage-frame"]');
      requestAnimationFrame(() => { first.painted = read('[data-testid="stage-frame"]'); });
    }).observe(document, { subtree: true, childList: true, attributes: true, attributeFilter: ["data-stage"] });
  });
}

const readFirstFrame = (page: Page) =>
  page.evaluate(() => ({ ...(window as unknown as { __e2eFirst: FirstFrame }).__e2eFirst }));

/** The customer's message as the user message sent it: `Customer message: "..."`. */
const customerOf = (user: string) => /^Customer message: "[\s\S]*?"(?=\n\n|$)/.exec(user)?.[0] ?? null;

for (const name of RECORDINGS) {
  test(`${name}: stage 7 opens on stage 6's instructions and keeps the customer's message on screen`, async ({ page, request }) => {
    test.setTimeout(240_000);
    const rec = await recording(request, name);
    const customer = customerOf(rec.prompt.user);
    expect(customer, "the user message opens with the customer's message").toBeTruthy();
    expect(customer!.length, "the recording's customer message is short enough to show whole").toBeLessThan(200);
    await recordFirstFrame(page);
    await page.goto(fixtureUrl(name, { stage: "prompt", speed: 2 }));
    await waitForEnd(page);
    await sleep(600);
    const first = await readFirstFrame(page);
    const log = await readStageLog(page);
    expect(log.map((e) => e.stage).slice(-2), `stage 6 hands over to stage 7: ${describeLog(log)}`).toEqual(["prompt", "reply"]);

    expect(first.scene, "as data-stage changes, the frame holds stage 7's scene with the carried column, not stage 6's")
      .toEqual({ carry: true, stage6Panels: false });
    for (const [when, text] of [["as data-stage changes", first.atChange], ["in the first painted frame", first.painted]] as const) {
      expect(compact(text), `stage 7, ${when}, shows the customer's message ${customer}\nframe: ${text}`).toContain(compact(customer!));
      // both messages as stage 6 left them are carried across, not only the customer's line
      for (const panel of ["system", "user"] as const) {
        const last = first.lastPanels[panel];
        expect(last, `stage 6's ${panel} panel was sampled`).not.toBe("");
        expect(compact(text), `stage 7, ${when}, still shows stage 6's ${panel} message\nstage 6: ${last}\nframe: ${text}`).toContain(compact(last));
      }
    }
    const final = await visibleText(page);
    expect(compact(final), `the last frame still shows the customer's message ${customer}\nframe: ${final}`).toContain(compact(customer!));
  });
}

/** White space collapsed, as the answer's lines show it. */
const norm = (t: string) => t.replace(/\s+/g, " ").trim();

/**
 * Reads the used entry's answer in stage 7 (one or two lines in quotes; a cut answer ends in "…" before
 * the closing quote) and checks it against `recorded`: the whole text, or a prefix of it cut at a word.
 */
async function expectAnswerFrom(page: Page, n: number, recorded: string): Promise<{ shown: string; cut: boolean }> {
  const raw = await visibleText(page, ANSWER);
  expect(raw, `stage 7 shows entry ${n}'s answer in quotes\nframe: ${await visibleText(page)}`).toMatch(/^“[\s\S]+”$/);
  const inner = raw.slice(1, -1);
  const cut = inner.endsWith("…");
  const shown = norm(cut ? inner.slice(0, -1) : inner);
  if (cut) {
    expect(recorded.startsWith(shown) && shown.length < recorded.length,
      `the cut answer on screen is a prefix of entry ${n}'s answer\nscreen:   ${shown}\nrecorded: ${recorded}`).toBe(true);
    expect(recorded.slice(shown.length), "the answer is cut at a word").toMatch(/^[\s,;:.]/);
    expect(shown.length, "the cut answer still fills most of its two lines").toBeGreaterThan(100);
  } else {
    expect(shown, `the answer on screen is entry ${n}'s answer, whole`).toBe(recorded);
  }
  return { shown, cut };
}

for (const name of ["keyboard-refund", "refund-upset", "refund-calm"] as const) {
  test(`${name}: stage 7 shows the used entry's answer verbatim and marks the words it shares with the reply in both`, async ({ page, request }) => {
    test.setTimeout(240_000);
    const rec = await recording(request, name);
    const usedN = rec.done?.used_faq;
    expect(usedN, "the recording names the entry it used").toBeTruthy();
    const used = rec.prompt.candidates.find((c) => c.n === usedN)!;
    expect(used?.answer, `entry ${usedN} carries an answer`).toBeTruthy();
    await page.goto(fixtureUrl(name, { stage: "reply", speed: 2 }));
    await waitForEnd(page);
    await sleep(600);

    const recorded = norm(used.answer);
    const { shown } = await expectAnswerFrom(page, usedN!, recorded);
    // the answer is the used entry's, not entry 1's (when those differ)
    const first = rec.prompt.candidates[0];
    const firstAnswer = norm(first.answer);
    if (first.n !== used.n && firstAnswer.slice(0, 40) !== recorded.slice(0, 40)) {
      expect(firstAnswer.startsWith(shown), `stage 7 shows entry ${usedN}'s answer, not entry 1's`).toBe(false);
    }

    // the marks: in the answer, each marked word occurs in the reply; in the reply, each marked word
    // occurs in the answer on screen; both are the cosine colour at the end
    const reply = rec.done!.text.toLowerCase();
    const words = (t: string) => new Set(t.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []);
    const replyWords = words(reply);
    const answerWords = words(shown);
    const answerMarks = await page.locator(`${ANSWER} .t7-amark`).evaluateAll((els) =>
      els.map((e) => ({ t: e.textContent ?? "", fill: getComputedStyle(e).fill })));
    const replyMarks = await page.locator(`${FRAME} .t7-w[data-mark='1']`).evaluateAll((els) =>
      els.map((e) => ({ t: e.textContent ?? "", color: getComputedStyle(e).color })));
    expect(answerMarks.length, "the answer marks the words it shares with the reply").toBeGreaterThan(0);
    expect(replyMarks.length, "the reply marks the words it shares with the answer").toBeGreaterThan(0);
    for (const mk of answerMarks) {
      expect(replyWords.has(mk.t.toLowerCase()), `the answer's marked word "${mk.t}" occurs in the reply`).toBe(true);
      expect(mk.fill, `the answer's marked word "${mk.t}" is the cosine colour`).toBe(BEST);
    }
    for (const mk of replyMarks) {
      expect(answerWords.has(mk.t.toLowerCase()), `the reply's marked word "${mk.t}" occurs in the answer on screen`).toBe(true);
      expect(mk.color, `the reply's marked word "${mk.t}" is the cosine colour`).toBe(BEST);
    }
    // a word marked in one text is marked in the other wherever both show it
    const markedA = new Set(answerMarks.map((m) => m.t.toLowerCase()));
    const markedR = new Set(replyMarks.map((m) => m.t.toLowerCase()));
    expect([...markedR].filter((w) => !markedA.has(w)), "every word marked in the reply is marked in the answer").toEqual([]);
    expect([...markedA].filter((w) => !markedR.has(w)), "every word marked in the answer is marked in the reply").toEqual([]);
  });
}

test("keyboard-refund, a used answer too long for two lines (mocked): stage 7 shows a prefix of it cut at a word, ending in …", async ({ page, request }) => {
  test.setTimeout(240_000);
  // the recorded reply events, with entry 4's answer lengthened by entry 5's (both recorded text), so that
  // the answer stage 7 shows has to be cut; no recorded answer is long enough for that
  const rec = await recording(request, "keyboard-refund");
  const usedN = rec.done!.used_faq!;
  const used = rec.prompt.candidates.find((c) => c.n === usedN)!;
  const other = rec.prompt.candidates.find((c) => c.n === usedN + 1)!;
  const long = `${used.answer} ${other.answer}`;
  await page.route(/\/api\/fixtures\/reply-keyboard-refund$/, async (route) => {
    const body = (await (await route.fetch()).json()) as { events: { event: string; data: { candidates?: { n: number; answer: string }[] } }[] };
    for (const e of body.events) for (const c of e.data.candidates ?? []) if (c.n === usedN) c.answer = long;
    await route.fulfill({ json: body });
  });
  await page.goto(fixtureUrl("keyboard-refund", { stage: "reply", speed: 2 }));
  await waitForEnd(page);
  await sleep(600);
  const { cut } = await expectAnswerFrom(page, usedN, norm(long));
  expect(cut, "an answer of this length is cut").toBe(true);
});
