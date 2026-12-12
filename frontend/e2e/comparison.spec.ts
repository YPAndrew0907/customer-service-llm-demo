import { expect, test } from "@playwright/test";
import data from "../src/compare/comparisons.json" with { type: "json" };
import { DEFAULT_TEXT, expectClean, expectOnlyContactLink, guardPage, progressPercent, recording } from "./helpers";

test("saved comparisons keep exact sentence pairs and fixed labels across all choices", async ({ page }) => {
  const errors: string[] = [];
  const inferenceRequests: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("request", (request) => {
    if (request.method() === "POST" && /\/api\/(trace|reply|generate|step_trace)/.test(request.url())) inferenceRequests.push(request.url());
  });
  await page.goto("/?compare=1&experiment=earlier");
  await expect(page.getByRole("heading", { name: "Earlier comparisons", exact: true })).toBeVisible();
  await expect(page.getByTestId("compare-topic")).toHaveValue("dessert");
  await expect(page.getByTestId("compare-change")).toHaveValue("direct_negation");
  for (const item of data.cases) {
    await page.getByTestId("compare-topic").selectOption(item.topic);
    await page.getByTestId("compare-change").selectOption(item.scenario);
    await expect(page.getByTestId("compare-pair")).toContainText(item.a);
    await expect(page.getByTestId("compare-pair")).toContainText(item.b);
    for (const value of Object.values(item.similarities)) {
      await expect(page.getByTestId("compare-similarities")).toContainText(value.toFixed(3).replace("-", "−"));
    }
    const labelTable = page.getByTestId("compare-labels");
    for (const values of [item.classifications.twitter_sentiment, item.classifications.yelp]) {
      for (const side of [values.a, values.b]) await expect(labelTable).toContainText(`${(side.positive * 100).toFixed(1)}%`);
    }
    await expect(page).toHaveURL(new RegExp(`topic=${item.topic}&change=${item.scenario}`));
  }
  expect(inferenceRequests).toEqual([]);
  expect(errors).toEqual([]);
});

test("invalid choices recover and the refund example links to real recordings", async ({ page }) => {
  await page.goto("/?compare=1&experiment=earlier&topic=missing&change=missing");
  await expect(page.getByTestId("compare-pair")).toContainText("I don't like dessert");
  await page.getByText("See it in a reply: same facts, different tone", { exact: true }).click();
  await expect(page.locator("#refund-example")).toHaveAttribute("open", "");
  await expect(page.getByText(data.support[0].answer, { exact: true })).toBeVisible();
  await expect(page.getByRole("link", { name: /Watch the calm request/ })).toHaveAttribute("href", "?fixture=refund-calm&autorun=1");
  await expect(page.getByRole("link", { name: /Watch the frustrated request/ })).toHaveAttribute("href", "?fixture=refund-upset&autorun=1");
  await page.getByRole("link", { name: /Crossed experiment/ }).click();
  await expect(page.getByRole("heading", { name: "Change the topic or attitude" })).toBeVisible();
  // the way back leads to the one flow's start page, whose only link is the contact link
  await page.getByRole("link", { name: /Animated demo/ }).click();
  await expect(page.getByTestId("composer-input")).toHaveValue(DEFAULT_TEXT);
  await expectOnlyContactLink(page);
});

test("the two recorded runs linked from the comparison page open and play", async ({ page, request }) => {
  test.setTimeout(120_000);
  const guard = await guardPage(page);
  for (const [who, fixture] of [["calm", "refund-calm"], ["frustrated", "refund-upset"]] as const) {
    const { trace } = await recording(request, fixture);
    await page.goto("/?compare=1");
    await page.getByText("See it in a reply: same facts, different tone", { exact: true }).click();
    await page.getByRole("link", { name: new RegExp(`Watch the ${who} request`) }).click();
    await expect(page).toHaveURL(new RegExp(`\\?fixture=${fixture}&autorun=1$`));
    await expect(page.getByTestId("composer-input"), `${fixture}: the recorded question is in the input`).toHaveValue(trace.input.text);
    await expect(page.getByTestId("stage-frame")).toHaveAttribute("data-stage", "words");
    await expect(page.locator(".topbar .question .title")).toHaveText("Words to numbers");
    await expect(page.getByTestId("play")).toHaveText("Pause");
    await expect.poll(() => progressPercent(page), { message: `${fixture}: stage 1 plays` }).toBeGreaterThan(3);
  }
  expectClean(guard);
});

test("comparison remains usable on a narrow screen", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/?compare=1&experiment=earlier");
  await expect(page.getByTestId("compare-pair")).toBeVisible();
  await expect(page.getByTestId("compare-topic")).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.getByText("Methods, labels & sources", { exact: true }).click();
  await expect(page.getByRole("heading", { name: "GoEmotions", exact: true })).toBeVisible();
});
