import type { Page } from "@playwright/test";
import {
  CONTROLS,
  DEFAULT_TEXT,
  PIPELINE,
  STAGES,
  STAGE_IDS,
  WORDING,
  compact,
  describeLog,
  expect,
  expectStageOnScreen,
  fixtureUrl,
  matchedIn,
  withPattern,
  progressPercent,
  readSamples,
  readStageLog,
  recording,
  shownIn,
  sleep,
  type StageEntry,
  tail,
  test,
  visibleControls,
  visibleText,
  waitForEnd,
  expectOnlyContactLink,
  waitForStage,
  wakeChrome,
  wholeNumber,
} from "./helpers";

// The one flow: one input, seven stages, the hosted model's reply. Every test runs on recordings
// (fixtures/<name>.json + fixtures/reply-<name>.json) or on the start page, and fails on a console
// error, a failed request, a live /api/trace or /api/reply call, or a request beyond the local servers.

const AWAKE = [...CONTROLS].sort();
const START = ["composer-input", "composer-send", "contact-link"];
const fmt = (x: number, d: number) => x.toFixed(d);
/** Stages played from a ?stage= start (the frame reads "words" until the trace arrives; that entry is dropped). */
const playedFrom = (log: StageEntry[], start: string) => log.slice(Math.max(0, log.findIndex((e) => e.stage === start))).map((e) => e.stage);

/**
 * Visible controls while the mouse moves. The first wake waits out the 0.4 s fade-in; later samples
 * are read once, so a control that shows only briefly is caught.
 */
async function expectAwake(page: Page, where: string, first = true) {
  await wakeChrome(page);
  const message = `${where}: with the mouse moving, the visible controls are exactly ${AWAKE.join(", ")}`;
  if (first) await expect.poll(() => visibleControls(page), { message, timeout: 2_000 }).toEqual(AWAKE);
  else expect(await visibleControls(page), message).toEqual(AWAKE);
}

/** With the mouse at rest the chrome fades out completely (2.5 s idle, 0.4 s fade). */
async function expectAsleep(page: Page, where: string) {
  await expect.poll(() => visibleControls(page), { message: `${where}: with the mouse at rest, no control is visible`, timeout: 6_000 }).toEqual([]);
}

// ------------------------------------------------------------------------------------------- start page

for (const query of ["", "?mode=full", "?mode=simple", "?assistant=1"]) {
  test(`start page${query ? ` (${query})` : ""}: the input holds the class question, Run is the only other control, one contact link`, async ({ page }) => {
    await page.goto(`/${query}`);
    const input = page.getByTestId("composer-input");
    await expect(input).toHaveValue(DEFAULT_TEXT);
    await expect(page.getByTestId("composer-send")).toHaveText("Run");
    await expect(page.getByTestId("composer-send")).toBeEnabled();
    await expect.poll(() => visibleText(page)).toContain(PIPELINE);
    expect(await visibleControls(page), "before the mouse moves").toEqual(START);
    await wakeChrome(page);
    expect(await visibleControls(page), "with the mouse moving").toEqual(START);
    await expectOnlyContactLink(page);
    await expect(page.locator(".topbar .question"), "no stage in the header before a run").toHaveText("");
    // the start page has no chrome to hide: the input and Run stay after the idle time
    await sleep(3_200);
    expect(await visibleControls(page), "after 3 s at rest").toEqual(START);
    await expect(page.getByTestId("stage-frame")).toHaveAttribute("data-stage", "words");
  });
}

test("?compare=1 still opens the comparison page, not the flow", async ({ page }) => {
  await page.goto("/?compare=1");
  await expect(page.getByRole("heading", { name: "Change the topic or attitude" })).toBeVisible();
  await expect(page.getByTestId("composer-input")).toHaveCount(0);
  await expect(page.getByTestId("stage-frame")).toHaveCount(0);
});

// ------------------------------------------------------------------------------------------- full run

test("full run: keyboard-refund at 2x plays the seven stages in order and ends on the recorded reply", async ({ page, request }) => {
  test.setTimeout(480_000);
  const rec = await recording(request, "keyboard-refund");
  // the recording is the one the brief describes
  expect(rec.trace.input.text).toBe(DEFAULT_TEXT);
  expect(rec.done?.used_faq).toBe(4);
  expect(rec.prompt.candidates).toHaveLength(46);
  expect(rec.trace.similarity.n_topics).toBe(46);
  const done = rec.done!;

  await page.goto(fixtureUrl("keyboard-refund", { speed: 2 }));
  await waitForEnd(page);
  await sleep(600); // one more sample of the final frame
  const log = await readStageLog(page);
  expect(log.map((e) => e.stage), `stages in play order: ${describeLog(log)}`).toEqual(STAGE_IDS);
  const s = await readSamples(page);

  // the header names each stage while it plays
  for (const st of STAGES) {
    const want = `${st.n} ${st.title} ${st.question}`;
    expect((s.header[st.id] ?? []).some((h) => h.includes(want)), `header during "${st.id}" reads "${want}"; saw ${JSON.stringify(s.header[st.id])}`).toBe(true);
  }

  // stage 3: a shortlist, sent on as reference; the topic count comes from the trace
  expect(matchedIn(s, "similar", WORDING.similarSent), `stage 3 says the shortlist goes on as reference\n${tail(s, "similar")}`).toBe(true);
  expect(matchedIn(s, "similar", WORDING.similarNotSent), "stage 3 does not say nothing is sent").toBe(false);
  const sent = withPattern(s, "similar", WORDING.similarSent);
  const nTopics = rec.trace.similarity.n_topics!, nClose = rec.trace.similarity.references.length;
  expect(sent.some((t) => wholeNumber(nTopics).test(t) && wholeNumber(nClose).test(t)),
    `stage 3's shortlist sentence shows ${nClose} phrasings and ${nTopics} topics\n${sent.at(-1)}`).toBe(true);

  // stage 6: slices of the exact strings that were sent (the fixed rules and the long answers are folded;
  // prompt.spec.ts checks that every other piece of the two panels is verbatim)
  expect(shownIn(s, "prompt", rec.prompt.tone.text), `stage 6 shows the tone sentence "${rec.prompt.tone.text}"\n${tail(s, "prompt")}`).toBe(true);
  const opening = /^[^\n]*?\.(?=\s)/.exec(rec.prompt.system)![0];
  expect(shownIn(s, "prompt", opening), `stage 6 shows the system message's opening sentence as sent:\n${opening}\n${tail(s, "prompt")}`).toBe(true);
  const toneLine = rec.prompt.system.split("\n").find((l) => l.includes(rec.prompt.tone.text))!;
  expect(shownIn(s, "prompt", toneLine), `stage 6 shows the system message's tone line as sent:\n${toneLine}\n${tail(s, "prompt")}`).toBe(true);
  const firstQuestion = rec.prompt.user.slice(0, rec.prompt.user.indexOf("\n", rec.prompt.user.indexOf("\n[1] ") + 1));
  expect(shownIn(s, "prompt", firstQuestion), `stage 6 shows the user message as sent, through entry 1's question:\n${firstQuestion}\n${tail(s, "prompt")}`).toBe(true);
  const entry2 = /\n(\[2\] \(cosine \d\.\d{3}\))/.exec(rec.prompt.user)![1];
  expect(shownIn(s, "prompt", entry2), `stage 6 shows "${entry2}" as sent\n${tail(s, "prompt")}`).toBe(true);

  // stage 7: entry 4 of 46, and the run ends on the recorded reply
  const used = withPattern(s, "reply", WORDING.usedEntry(done.used_faq!));
  expect(used.length, `stage 7 shows "entry ${done.used_faq}"\n${tail(s, "reply")}`).toBeGreaterThan(0);
  expect(matchedIn(s, "reply", WORDING.usedEntry(1)), "stage 7 does not call entry 1 the used one").toBe(false);
  expect(used.some((t) => wholeNumber(rec.prompt.candidates.length).test(t)), `stage 7 shows ${rec.prompt.candidates.length} with the used entry\n${used.at(-1)}`).toBe(true);
  const final = await visibleText(page);
  expect(compact(final), `the last frame shows the recorded reply "${done.text}"\nlast frame: ${final}`).toContain(compact(done.text));
  expect(final).toMatch(WORDING.usedEntry(done.used_faq!));

  await expect(page.getByTestId("notice")).toHaveText("");
  await expect(page.getByTestId("composer-input")).toHaveValue(DEFAULT_TEXT);
  await expect(page.getByTestId("composer-send")).toHaveText("Run");
});

// ------------------------------------------------------------------------------------------- controls audit

for (const st of STAGES) {
  test(`controls audit, stage ${st.n} (${st.id}): asleep shows nothing, awake shows only input, Run, Play/Pause, speed and the contact link`, async ({ page }) => {
    test.setTimeout(240_000);
    await page.goto(fixtureUrl("keyboard-refund", { stage: st.id, speed: 2 }));
    await expectStageOnScreen(page, st.id);
    await expectAsleep(page, `stage ${st.id}, before the mouse moves`);
    // the whole stage with the mouse moving: sample the controls every ~400 ms until the stage changes
    // (or, on the last stage, until the run has ended and a little after)
    let samples = 0;
    let endedAt: number | null = null;
    for (;;) {
      const stage = await page.getByTestId("stage-frame").getAttribute("data-stage");
      if (stage !== st.id) break;
      await expectAwake(page, `stage ${st.id}, sample ${samples + 1}`, samples === 0);
      samples++;
      if (st.id === "reply" && endedAt === null && (await page.getByTestId("play").textContent()) === "Play") endedAt = Date.now();
      if (endedAt !== null && Date.now() - endedAt > 2_000) break;
      await sleep(400);
    }
    expect(samples, "the audit sampled the stage").toBeGreaterThan(2);
    await expectAsleep(page, `after stage ${st.id}, mouse at rest`);
  });
}

// ------------------------------------------------------------------------------------------- playback controls

test("Play/Pause stops the progress, the speed button toggles 1x and 2x, the progress bar ignores clicks", async ({ page }) => {
  test.setTimeout(180_000);
  await page.goto(fixtureUrl("keyboard-refund", { stage: "vector" }));
  await expectStageOnScreen(page, "vector");
  const play = page.getByTestId("play");
  const speed = page.getByTestId("speed");
  const bar = page.getByTestId("progress");
  await expect(play).toHaveText("Pause");
  await expect(speed).toHaveText("1×");
  await expect.poll(() => progressPercent(page)).toBeGreaterThan(2);

  // the bar is display only
  await expect(bar).not.toHaveAttribute("role", /.+/);
  await expect(bar).not.toHaveAttribute("tabindex", /.*/);
  await expect(bar).toHaveAttribute("aria-hidden", "true");

  // Pause holds the progress and the stage
  await wakeChrome(page);
  await play.click();
  await expect(play).toHaveText("Play");
  await sleep(300);
  const held = await progressPercent(page);
  await sleep(2_500);
  expect(await progressPercent(page), "progress while paused").toBe(held);
  await expect(page.getByTestId("stage-frame")).toHaveAttribute("data-stage", "vector");

  // clicks on the bar while paused change nothing
  const box = (await bar.boundingBox())!;
  for (const f of [0.9, 0.05, 0.5]) {
    await wakeChrome(page);
    await page.mouse.click(box.x + box.width * f, box.y + box.height / 2);
    await sleep(300);
    expect(await progressPercent(page), `progress after a click at ${f * 100}% of the bar`).toBe(held);
    await expect(play).toHaveText("Play");
    await expect(page.getByTestId("stage-frame")).toHaveAttribute("data-stage", "vector");
  }

  // Play resumes from where it stopped
  await wakeChrome(page);
  await play.click();
  await expect(play).toHaveText("Pause");
  await expect.poll(() => progressPercent(page), { message: "progress moves again after Play" }).toBeGreaterThan(held + 1);

  // a click near the start of the bar while playing does not jump back
  const before = await progressPercent(page);
  await wakeChrome(page);
  await page.mouse.click(box.x + box.width * 0.02, box.y + box.height / 2);
  expect(await progressPercent(page), "a click on the bar does not move the playhead back").toBeGreaterThanOrEqual(before);
  await expect(play).toHaveText("Pause");

  // the speed button steps through 1x, 2x, 4x and 8x, then back to 1x
  for (const label of ["2×", "4×", "8×", "1×", "2×"]) {
    await wakeChrome(page);
    await speed.click();
    await expect(speed).toHaveText(label);
  }
});

test("keyboard: arrows scrub and pause, Shift+Left crosses back a stage, r restarts, Space toggles, Up/Down set the speed, f does nothing; keys never wake the chrome", async ({ page }) => {
  test.setTimeout(180_000);
  await page.goto(fixtureUrl("keyboard-refund", { stage: "vector", speed: 2 }));
  await expectStageOnScreen(page, "vector");
  const play = page.getByTestId("play");
  await expect.poll(() => progressPercent(page)).toBeGreaterThan(5);

  await page.keyboard.press("ArrowLeft");
  await expect(play).toHaveText("Play");
  const p1 = await progressPercent(page);
  await page.keyboard.press("ArrowLeft");
  await expect.poll(() => progressPercent(page), { message: "ArrowLeft steps back" }).toBeLessThan(p1);

  for (let i = 0; i < 120 && (await page.getByTestId("stage-frame").getAttribute("data-stage")) === "vector"; i++) {
    await page.keyboard.press("Shift+ArrowLeft");
  }
  await expect(page.getByTestId("stage-frame")).toHaveAttribute("data-stage", "words");
  await expect(play).toHaveText("Play");

  await page.keyboard.press("r");
  await expect(play).toHaveText("Pause");
  await expect(page.getByTestId("stage-frame")).toHaveAttribute("data-stage", "words");

  await page.keyboard.press(" ");
  await expect(play).toHaveText("Play");
  await page.keyboard.press(" ");
  await expect(play).toHaveText("Pause");

  await page.keyboard.press("ArrowDown");
  await expect(page.getByTestId("speed")).toHaveText("1×");
  await page.keyboard.press("ArrowUp");
  await expect(page.getByTestId("speed")).toHaveText("2×");

  const classes = await page.locator(".app").getAttribute("class");
  await page.keyboard.press("f");
  await sleep(500);
  expect(await page.locator(".app").getAttribute("class"), "f changes nothing").toBe(classes);
  expect(await visibleControls(page), "keys alone never show the chrome").toEqual([]);
});

// ------------------------------------------------------------------------------------------- the other recordings

test("refund-upset: stage 7 shows entry 1 and the recorded reply", async ({ page, request }) => {
  test.setTimeout(240_000);
  const rec = await recording(request, "refund-upset");
  expect(rec.done?.used_faq).toBe(1);
  await page.goto(fixtureUrl("refund-upset", { stage: "prompt", speed: 2 }));
  await waitForEnd(page);
  await sleep(600);
  const s = await readSamples(page);
  expect(shownIn(s, "prompt", rec.prompt.tone.text), `stage 6 shows the upset tone sentence\n${tail(s, "prompt")}`).toBe(true);
  const final = await visibleText(page);
  expect(final, `the last frame names entry 1\n${final}`).toMatch(WORDING.usedEntry(1));
  expect(compact(final), `the last frame shows the recorded reply\n${final}`).toContain(compact(rec.done!.text));
  await expect(page.getByTestId("notice")).toHaveText("");
});

test("refund-zh: under the gate in stage 3, no entries in stage 6, the Mandarin reply in stage 7", async ({ page, request }) => {
  test.setTimeout(360_000);
  const rec = await recording(request, "refund-zh");
  expect(rec.prompt.candidates).toEqual([]);
  expect(rec.prompt.best_cosine).toBeLessThan(rec.prompt.gate);
  expect(rec.done?.used_faq).toBeNull();
  const gate = rec.trace.similarity.reference_gate ?? 0.5;
  await page.goto(fixtureUrl("refund-zh", { stage: "similar", speed: 2 }));
  await waitForEnd(page);
  await sleep(600);
  const s = await readSamples(page);
  expect(playedFrom(await readStageLog(page), "similar")).toEqual(STAGE_IDS.slice(STAGE_IDS.indexOf("similar")));

  // stage 3: nothing is close enough, so nothing is sent
  const notSent = withPattern(s, "similar", WORDING.similarNotSent);
  expect(notSent.length, `stage 3 says no FAQ entries go on\n${tail(s, "similar")}`).toBeGreaterThan(0);
  expect(matchedIn(s, "similar", WORDING.similarSent), "stage 3 does not say a shortlist goes on").toBe(false);
  const best = fmt(rec.trace.similarity.references[0].cos, 3);
  expect(notSent.some((t) => t.includes(fmt(gate, 2)) && t.includes(best)),
    `stage 3's under-the-gate sentences show the gate ${fmt(gate, 2)} and the best cosine ${best}\n${notSent.at(-1)}`).toBe(true);

  // stage 6: the user message as sent, with no entry in it
  expect(shownIn(s, "prompt", rec.prompt.user), `stage 6 shows the user message as sent:\n${rec.prompt.user}\n${tail(s, "prompt")}`).toBe(true);
  expect(matchedIn(s, "prompt", /\[\d+\]\s*\(cosine/), "stage 6 shows no FAQ entry").toBe(false);

  // stage 7: the Mandarin reply and no used entry
  const final = await visibleText(page);
  expect(compact(final), `the last frame shows the Mandarin reply\n${final}`).toContain(compact(rec.done!.text));
  expect(matchedIn(s, "reply", WORDING.usedEntry("\\d+")), "stage 7 names no used entry").toBe(false);
  await expect(page.getByTestId("notice")).toHaveText("");
});

test("refund-zh-error: stage 6 still shows the prompt, stage 7 shows the failure sentence and no reply", async ({ page, request }) => {
  test.setTimeout(240_000);
  const rec = await recording(request, "refund-zh-error");
  const zh = await recording(request, "refund-zh"); // the same question's reply, which must not appear
  expect(rec.error?.message).toBeTruthy();
  expect(rec.done).toBeUndefined();
  await page.goto(fixtureUrl("refund-zh-error", { stage: "prompt", speed: 2 }));
  await waitForEnd(page);
  await sleep(600);
  const s = await readSamples(page);
  expect(shownIn(s, "prompt", rec.prompt.user), `stage 6 shows the user message that was sent\n${tail(s, "prompt")}`).toBe(true);
  const final = await visibleText(page);
  expect(compact(final), `the last frame shows "${rec.error!.message}"\n${final}`).toContain(compact(rec.error!.message));
  expect(shownIn(s, "reply", zh.done!.text), "no reply text in stage 7").toBe(false);
  await expect(page.getByTestId("reply-text"), "stage 7 renders no reply block").toHaveCount(0);
  expect(matchedIn(s, "reply", WORDING.usedEntry("\\d+")), "stage 7 names no used entry").toBe(false);
  await expect(page.getByTestId("notice"), "the reply's failure is told once, in stage 7").toHaveText("");
});

test("an error event without a prompt event (server busy): stages 6 and 7 play through and stage 7 shows the sentence", async ({ page }) => {
  test.setTimeout(180_000);
  // the contract allows `error` before any `prompt`; the message is the brief's example for kind "busy"
  const busy = "The reply model is busy. Press Run to try again in a moment.";
  await page.route(/\/api\/fixtures\/reply-refund-zh-error$/, (route) =>
    route.fulfill({ json: { events: [{ event: "error", data: { message: busy, kind: "busy" } }] } }));
  await page.goto(fixtureUrl("refund-zh-error", { stage: "prompt", speed: 2 }));
  await waitForEnd(page, 60_000);
  const final = await visibleText(page);
  expect(compact(final), `the last frame shows the busy sentence\n${final}`).toContain(compact(busy));
  await expect(page.getByTestId("reply-text"), "stage 7 renders no reply block").toHaveCount(0);
  expect(playedFrom(await readStageLog(page), "prompt")).toEqual(["prompt", "reply"]);
});

test("?mode=full changes nothing: the same stages, header and controls", async ({ page }) => {
  test.setTimeout(180_000);
  await page.goto(fixtureUrl("keyboard-refund", { stage: "feeling", speed: 2, extra: "&mode=full" }));
  await expectStageOnScreen(page, "feeling");
  await expect(page.locator(".topbar .question .q")).toHaveText(STAGES[4].question);
  await expectAwake(page, "?mode=full");
  await waitForStage(page, "prompt");
  await expectStageOnScreen(page, "prompt");
  await expectOnlyContactLink(page);
});
