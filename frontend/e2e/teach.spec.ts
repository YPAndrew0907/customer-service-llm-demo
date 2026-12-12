import { test as unit, type Page, type Route } from "@playwright/test";
import { parseTeach } from "../src/api/parseTeach";
import type { ReplyEvent } from "../src/types/trace";
import { allowFailures, DEFAULT_TEXT, expect, fixtureUrl, recording, sleep, test, visibleText, waitForEnd, WORDING } from "./helpers";

// `Q: <question> A: <answer>` in the input teaches the FAQ a new entry (POST /api/teach), then the page runs
// the question alone. Every server answer is mocked in the page: POST /api/teach, /api/trace and /api/reply
// never reach the backend (the development backend has no /api/teach, and a live run would call the hosted
// model). Stage 7's "· added live" is checked on the keyboard-refund recording with one candidate marked
// learned in the route handler; the files in fixtures/ are not changed.
// With E2E_SHOTS=<folder>, two tests save a screenshot there: the start page after a taught pair, and
// stage 7 with "added live".

const QUESTION = "Can I return a keyboard after 40 days?";
const ANSWER = "Yes, within 60 days if it is unused and still in its box.";
const COMMAND = `Q: ${QUESTION} A: ${ANSWER}`;
const N_REFERENCES = 118_797;
const TRACE_BUSY = "the encoder is busy with other visitors' messages; press Run to try again in a moment";
const SHOTS = process.env.E2E_SHOTS;

unit("parseTeach reads `Q: … A: …` with either colon or the Chinese labels, and nothing else", () => {
  expect(parseTeach(COMMAND)).toEqual({ question: QUESTION, answer: ANSWER });
  // any case, full-width colons, runs of white space collapsed as the server stores them
  expect(parseTeach("  q：Where is   my refund?\n a：It arrives within 5 days. ")).toEqual({ question: "Where is my refund?", answer: "It arrives within 5 days." });
  // the Chinese labels, with or without a space before 答
  expect(parseTeach("问：我的键盘退款到哪儿了？答：退款在五个工作日内到账。")).toEqual({ question: "我的键盘退款到哪儿了？", answer: "退款在五个工作日内到账。" });
  expect(parseTeach("问: 退款多久到账？ 答: 五个工作日内。")).toEqual({ question: "退款多久到账？", answer: "五个工作日内。" });
  // the first A: after white space starts the answer; a later one belongs to the answer, one inside a word to the question
  expect(parseTeach("Q: Which plan is cheaper? A: Plan A: it costs 5 dollars a month.")).toEqual({ question: "Which plan is cheaper?", answer: "Plan A: it costs 5 dollars a month." });
  expect(parseTeach("Q: Do you ship to the USA: east coast too? A: Yes, at no extra cost.")).toEqual({ question: "Do you ship to the USA: east coast too?", answer: "Yes, at no extra cost." });
  // no answer, no question, no Q: label: an ordinary message
  expect(parseTeach("Q: Where is my refund?")).toBeNull();
  expect(parseTeach("Q: Where is my refund? A:  ")).toBeNull();
  expect(parseTeach("Q: A: It arrives within 5 days.")).toBeNull();
  expect(parseTeach("Where is my refund? A: It arrives within 5 days.")).toBeNull();
  expect(parseTeach(DEFAULT_TEXT)).toBeNull();
});

/**
 * Answers every POST to /api/<path> in the page with `reply` and keeps the request bodies; `order` gets the
 * path of each request as it arrives. Registered after the guard's route, so it runs first.
 */
async function answer(page: Page, path: "teach" | "trace" | "reply", order: string[], reply: (route: Route) => Promise<void>): Promise<string[]> {
  const bodies: string[] = [];
  await page.route(new RegExp(`/api/${path}(\\?|$)`), async (route) => {
    if (route.request().method() !== "POST") return route.fallback();
    bodies.push(route.request().postData() ?? "");
    order.push(path);
    await reply(route);
  });
  return bodies;
}

/** The server's 200 for a taught pair. */
const taughtBody = (replaced: boolean) =>
  ({ id: "learned-1", question: QUESTION, answer: ANSWER, replaced, n_learned: 1, n_references: N_REFERENCES });

/** Reply events as the server streams them. */
const sse = (events: ReplyEvent[]) => events.map((e) => `event: ${e.event}\ndata: ${JSON.stringify(e.data)}\n\n`).join("");

async function typeAndRun(page: Page, text: string): Promise<void> {
  await page.goto("/");
  const input = page.getByTestId("composer-input");
  await expect(input).toHaveValue(DEFAULT_TEXT);
  await expect(input, "the placeholder names the teach command").toHaveAttribute("placeholder", WORDING.placeholder);
  await input.fill(text);
  await page.getByTestId("composer-send").click();
}

for (const replaced of [false, true]) {
  test(`a teach command (${replaced ? "a question taught before" : "a new question"}) posts the pair, then runs the question alone`, async ({ page, request }) => {
    const rec = await recording(request, "keyboard-refund");
    const order: string[] = [];
    let release!: () => void;
    const held = new Promise<void>((resolve) => { release = resolve; }); // the trace waits, so the start page can be checked
    const teach = await answer(page, "teach", order, (route) => route.fulfill({ json: taughtBody(replaced) }));
    const traces = await answer(page, "trace", order, async (route) => { await held; await route.fulfill({ json: rec.trace }); });
    const replies = await answer(page, "reply", order, (route) =>
      route.fulfill({ status: 200, contentType: "text/event-stream", body: sse([{ event: "prompt", data: rec.prompt }, { event: "done", data: rec.done! }]) }));

    await typeAndRun(page, COMMAND);
    const input = page.getByTestId("composer-input");
    const notice = page.getByTestId("notice");
    const want = replaced ? WORDING.taughtReplaced : WORDING.taughtAdded;
    await expect(notice, "the notice says the FAQ took the pair").toHaveText(want, { timeout: 15_000 });
    if (!replaced) expect(want.exec((await notice.textContent()) ?? "")?.[1], "with the bank's size, thousands separated").toBe("118,797");
    await expect(notice, "in the normal style, not the alert style").not.toHaveClass(/\berror\b/);
    await expect(notice).not.toHaveAttribute("role", "alert");
    await expect(input, "the input holds the question alone").toHaveValue(QUESTION);
    expect(teach.map((b) => JSON.parse(b)), "the page posted the pair once").toEqual([{ question: QUESTION, answer: ANSWER }]);
    await expect.poll(() => traces.length, { message: "then asked for the trace" }).toBe(1);
    expect(JSON.parse(traces[0]).text, "of the question alone").toBe(QUESTION);
    if (SHOTS && !replaced) await page.screenshot({ path: `${SHOTS}/teach-start.png` });

    release();
    await expect.poll(() => replies.length, { message: "and for the reply", timeout: 15_000 }).toBe(1);
    expect(JSON.parse(replies[0]).text, "of the question alone").toBe(QUESTION);
    expect(order, "teach, then trace, then reply").toEqual(["teach", "trace", "reply"]);
    await expect(page.getByTestId("stage-frame"), "the run is on screen").toHaveAttribute("data-stage", "words", { timeout: 15_000 });
    await expect(notice, "the note stays while the run plays").toHaveText(want);
    await expect(input).toHaveValue(QUESTION);
  });
}

const REFUSED = [
  { status: 409, detail: "the FAQ cannot take more new entries until the server restarts", sentence: /^The FAQ cannot take more new entries until the server restarts\.$/ },
  { status: 404, detail: "this server does not take new FAQ entries", sentence: WORDING.teachOff },
] as const;

for (const refusal of REFUSED) {
  test(`a teach command refused with ${refusal.status} shows one sentence in the alert style and runs nothing`, async ({ page, guard }) => {
    // the refusal is the point of the test: its failed response and the browser's console line are expected
    allowFailures(guard, new RegExp(`^${refusal.status} POST .*/api/teach$`),
      new RegExp(`^console\\.error: Failed to load resource: the server responded with a status of ${refusal.status}\\b`));
    const order: string[] = [];
    const teach = await answer(page, "teach", order, (route) => route.fulfill({ status: refusal.status, json: { detail: refusal.detail } }));
    const traces = await answer(page, "trace", order, (route) => route.abort());
    const replies = await answer(page, "reply", order, (route) => route.abort());

    await typeAndRun(page, COMMAND);
    const notice = page.getByTestId("notice");
    await expect(notice, "the refusal's sentence").toHaveText(refusal.sentence, { timeout: 15_000 });
    await expect(notice, "in the alert style").toHaveClass(/\berror\b/);
    await expect(notice).toHaveAttribute("role", "alert");
    expect(teach.map((b) => JSON.parse(b))).toEqual([{ question: QUESTION, answer: ANSWER }]);
    await page.waitForTimeout(1_500);
    expect(traces, "no trace request after a refused teach").toEqual([]);
    expect(replies, "and no reply request").toEqual([]);
    await expect(notice, "the sentence stays").toHaveText(refusal.sentence);
    await expect(page.getByTestId("composer-input"), "the input keeps the command, to change it").toHaveValue(COMMAND);
    await expect(page.getByTestId("composer-send"), "Run can be pressed again").toBeEnabled();
  });
}

test("a teach command refused while a run is on screen keeps its sentence on screen with the mouse at rest", async ({ page, request, guard }) => {
  allowFailures(guard, /^409 POST .*\/api\/teach$/, /^console\.error: Failed to load resource: the server responded with a status of 409\b/);
  const rec = await recording(request, "keyboard-refund");
  const order: string[] = [];
  await answer(page, "teach", order, (route) => route.fulfill({ status: 409, json: { detail: REFUSED[0].detail } }));
  await answer(page, "trace", order, (route) => route.fulfill({ json: rec.trace }));
  await answer(page, "reply", order, (route) =>
    route.fulfill({ status: 200, contentType: "text/event-stream", body: sse([{ event: "prompt", data: rec.prompt }, { event: "done", data: rec.done! }]) }));

  await typeAndRun(page, DEFAULT_TEXT);
  await expect(page.getByTestId("stage-frame"), "the plain question's run is on screen").toHaveAttribute("data-stage", "words", { timeout: 15_000 });
  // typed and sent from the keyboard: the mouse stays where it was, so the idle chrome would fade
  const input = page.getByTestId("composer-input");
  await expect(input).toBeEnabled({ timeout: 15_000 });
  await input.fill(COMMAND);
  await input.press("Enter");
  const notice = page.getByTestId("notice");
  await expect(notice).toHaveText(REFUSED[0].sentence, { timeout: 15_000 });
  await page.waitForTimeout(3_500); // past the 2.5 s idle delay and the fade
  const opacity = await notice.evaluate((el) => {
    let op = 1;
    for (let e: Element | null = el; e; e = e.parentElement) op *= Number(getComputedStyle(e).opacity);
    return op;
  });
  expect(opacity, "the refusal's sentence stays on screen").toBeGreaterThan(0.9);
  expect(order).toEqual(["trace", "reply", "teach"]);
});

test("a failed trace after a taught pair replaces the note with its own sentence", async ({ page, guard }) => {
  allowFailures(guard, /^503 POST .*\/api\/trace$/, /^console\.error: Failed to load resource: the server responded with a status of 503\b/);
  const order: string[] = [];
  await answer(page, "teach", order, (route) => route.fulfill({ json: taughtBody(false) }));
  await answer(page, "trace", order, (route) => route.fulfill({ status: 503, headers: { "Retry-After": "2" }, json: { detail: TRACE_BUSY } }));
  const replies = await answer(page, "reply", order, (route) => route.abort());

  await typeAndRun(page, COMMAND);
  const notice = page.getByTestId("notice");
  const busy = `${TRACE_BUSY.charAt(0).toUpperCase()}${TRACE_BUSY.slice(1)}.`;
  await expect(notice, "the trace's own sentence").toHaveText(busy, { timeout: 15_000 });
  await expect(notice, "in the alert style").toHaveClass(/\berror\b/);
  expect(order).toEqual(["teach", "trace"]);
  expect(replies, "no reply request").toEqual([]);
  await expect(page.getByTestId("composer-input")).toHaveValue(QUESTION);
});

test("a plain question makes no teach request", async ({ page, request }) => {
  const rec = await recording(request, "keyboard-refund");
  const order: string[] = [];
  const teach = await answer(page, "teach", order, (route) => route.fulfill({ json: taughtBody(false) }));
  const traces = await answer(page, "trace", order, (route) => route.fulfill({ json: rec.trace }));
  const replies = await answer(page, "reply", order, (route) =>
    route.fulfill({ status: 200, contentType: "text/event-stream", body: sse([{ event: "prompt", data: rec.prompt }, { event: "done", data: rec.done! }]) }));

  await typeAndRun(page, DEFAULT_TEXT);
  await expect.poll(() => replies.length, { message: "the run reaches the reply", timeout: 15_000 }).toBe(1);
  expect(order).toEqual(["trace", "reply"]);
  expect(teach, "no teach request").toEqual([]);
  expect(JSON.parse(traces[0]).text).toBe(DEFAULT_TEXT);
  await expect(page.getByTestId("stage-frame")).toHaveAttribute("data-stage", "words", { timeout: 15_000 });
  await expect(page.getByTestId("notice"), "no note").toHaveText("");
});

const FRAME = '[data-testid="stage-frame"]';
/** A taught question at the server's limit (200 characters), so the line has to cut it to keep the note. */
const LONG_QUESTION = "Where is the refund for the mechanical keyboard I sent back three weeks ago, and why is it not on my card yet when the tracking page says the warehouse got the parcel last Monday morning before noon?";

for (const marked of ["the used entry", "another entry"] as const) {
  test(`keyboard-refund with ${marked} marked as taught (mocked): stage 7 ${marked === "the used entry" ? "ends" : "does not end"} the used entry's line with "· added live"`, async ({ page, request }) => {
    test.setTimeout(240_000);
    const rec = await recording(request, "keyboard-refund");
    const usedN = rec.done!.used_faq!;
    const markN = marked === "the used entry" ? usedN : usedN === 1 ? 2 : 1;
    expect(LONG_QUESTION.length, "the long question is at the server's limit").toBeLessThanOrEqual(200);
    await page.route(/\/api\/fixtures\/reply-keyboard-refund$/, async (route) => {
      const body = (await (await route.fetch()).json()) as { events: ReplyEvent[] };
      for (const e of body.events) {
        if (e.event !== "prompt") continue;
        for (const c of e.data.candidates) {
          if (c.n !== markN) continue;
          c.learned = true;
          if (marked === "the used entry") c.text = LONG_QUESTION; // the longest question a visitor can teach
        }
      }
      await route.fulfill({ json: body });
    });
    await page.goto(fixtureUrl("keyboard-refund", { stage: "reply", speed: 2 }));
    await waitForEnd(page);
    await sleep(600);

    const line = await visibleText(page, `${FRAME} .t7-entry`);
    expect(line, `stage 7 names entry ${usedN}\nframe: ${await visibleText(page)}`).toMatch(WORDING.usedEntry(usedN));
    if (marked === "the used entry") {
      expect(line, "the taught entry's line ends with the note").toMatch(WORDING.addedLive);
      expect(line, "and cuts the long question to make room for it").toMatch(/“[^”]+…”/);
    } else expect(line, "an entry that was not taught gets no note").not.toMatch(/added live/);
    const room = await page.locator(`${FRAME} .t7-entry`).evaluate((g) => {
      const r = g.getBoundingClientRect();
      const svg = (g as SVGGElement).ownerSVGElement!.getBoundingClientRect();
      return { left: r.left - svg.left, right: svg.right - r.right };
    });
    expect(room.left, "the line starts inside the scene").toBeGreaterThanOrEqual(0);
    expect(room.right, "and ends inside it").toBeGreaterThanOrEqual(0);
    if (SHOTS && marked === "the used entry") await page.screenshot({ path: `${SHOTS}/teach-stage7.png` });
  });
}
