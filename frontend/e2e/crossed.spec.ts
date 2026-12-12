import { expect, test } from "@playwright/test";
import type { Locator, Page } from "@playwright/test";
import data from "../src/compare/crossed.json" with { type: "json" };
import { DEFAULT_TEXT, expectOnlyContactLink } from "./helpers";

const cosine = (value: number) => value.toFixed(3).replace("-", "−");
const percent = (value: number) => `${(value * 100).toFixed(1)}%`;
const sample = (id: string) => data.samples.find((item) => item.sample_id === id)!;

async function renderedSentence(group: Locator) {
  return group.locator(".crossed-words").evaluate((element) => Array.from(element.childNodes).map((node) =>
    node instanceof HTMLSelectElement ? node.selectedOptions[0].text : node.textContent
  ).join("").replace(/\s+/g, " ").trim());
}

async function selectMain(page: Page, pair: (typeof data.pairs)[number]) {
  await page.getByRole("combobox", { name: "Sentence A topic", exact: true }).selectOption(pair.topic_a);
  await page.getByRole("combobox", { name: "Sentence A attitude", exact: true }).selectOption(pair.attitude_a);
  await page.getByRole("combobox", { name: "Sentence B topic", exact: true }).selectOption(pair.topic_b);
  await page.getByRole("combobox", { name: "Sentence B attitude", exact: true }).selectOption(pair.attitude_b);
}

function monitor(page: Page) {
  const errors: string[] = [], inferenceRequests: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("request", (request) => {
    if (request.method() === "POST" && /\/api\/(trace|reply|generate|step_trace)/.test(request.url())) inferenceRequests.push(request.url());
  });
  return { errors, inferenceRequests };
}

test("all 100 crossed choices show exact saved words, cosines and native probabilities without inference", async ({ page }) => {
  test.setTimeout(120_000);
  const observed = monitor(page);
  await page.goto("/?compare=1");
  await expect(page.getByTestId("compare-pair")).toHaveAttribute("data-pair-id", "p001");
  for (const pair of data.pairs.filter((item) => item.kind === "main")) {
    await selectMain(page, pair);
    await expect(page.getByTestId("compare-pair")).toHaveAttribute("data-pair-id", pair.pair_id);
    await expect(page.getByTestId("sentence-a")).toHaveAccessibleName(pair.text_a);
    await expect(page.getByTestId("sentence-b")).toHaveAccessibleName(pair.text_b);
    expect(await renderedSentence(page.getByTestId("sentence-a"))).toBe(pair.text_a);
    expect(await renderedSentence(page.getByTestId("sentence-b"))).toBe(pair.text_b);
    for (const key of ["minilm", "siebert"] as const) await expect(page.getByTestId(`compare-similarities-${key}`)).toHaveText(cosine(pair.cosines[key]));
    await expect(page.getByTestId("compare-positive-a")).toHaveText(percent(sample(pair.sample_a).sentiment.positive.probability));
    await expect(page.getByTestId("compare-positive-b")).toHaveText(percent(sample(pair.sample_b).sentiment.positive.probability));
    const params = new URL(page.url()).searchParams;
    expect([params.get("topicA"), params.get("attitudeA"), params.get("topicB"), params.get("attitudeB")]).toEqual([pair.topic_a, pair.attitude_a, pair.topic_b, pair.attitude_b]);
  }
  expect(observed.errors).toEqual([]);
  expect(observed.inferenceRequests).toEqual([]);
});

test("all 50 factual controls retain the selected anchor and actual saved outputs", async ({ page }) => {
  test.setTimeout(90_000);
  const observed = monitor(page);
  await page.goto("/?compare=1");
  await page.getByText("Neutral controls", { exact: true }).click();
  await expect(page.getByTestId("neutral-controls")).toHaveAttribute("open", "");
  for (const pair of data.pairs.filter((item) => item.kind === "control")) {
    await page.getByRole("combobox", { name: "Sentence A topic", exact: true }).selectOption(pair.topic_a);
    await page.getByRole("combobox", { name: "Sentence A attitude", exact: true }).selectOption(pair.attitude_a);
    await page.getByRole("combobox", { name: "Control topic", exact: true }).selectOption(pair.topic_b);
    await expect(page.getByTestId("control-pair")).toHaveAttribute("data-pair-id", pair.pair_id);
    await expect(page.getByTestId("control-a")).toHaveText(pair.text_a);
    await expect(page.getByTestId("control-b")).toHaveText(pair.text_b);
    for (const key of ["minilm", "siebert"] as const) await expect(page.getByTestId(`control-similarities-${key}`)).toHaveText(cosine(pair.cosines[key]));
    await expect(page.getByTestId("control-positive-a")).toHaveText(percent(sample(pair.sample_a).sentiment.positive.probability));
    await expect(page.getByTestId("control-positive-b")).toHaveText(percent(sample(pair.sample_b).sentiment.positive.probability));
  }
  expect(observed.errors).toEqual([]);
  expect(observed.inferenceRequests).toEqual([]);
});

test("invalid choices recover, the earlier experiment is preserved, and animation links remain available", async ({ page }) => {
  await page.goto("/?compare=1&topicA=missing&attitudeA=neutral&topicB=missing&attitudeB=neutral&controlTopic=missing");
  await expect(page.getByTestId("compare-pair")).toHaveAttribute("data-pair-id", "p001");
  await expect(page.getByRole("combobox", { name: "Sentence A attitude", exact: true })).toHaveValue("positive");
  await expect(page.getByRole("combobox", { name: "Sentence B attitude", exact: true })).toHaveValue("negative");
  await page.getByText("Methods, labels & sources", { exact: true }).click();
  await expect(page.getByTestId("native-labels")).toBeVisible();
  await page.getByRole("link", { name: "More comparisons: earlier experiment", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Earlier comparisons", exact: true })).toBeVisible();
  await expect(page.getByTestId("compare-pair")).toContainText("I don't like dessert");
  await page.getByRole("link", { name: /Crossed experiment/ }).click();
  await page.getByText("See it in a reply: same facts, different tone", { exact: true }).click();
  await expect(page.getByRole("link", { name: /Watch the calm request/ })).toHaveAttribute("href", "?fixture=refund-calm&autorun=1");
  await expect(page.getByRole("link", { name: /Watch the frustrated request/ })).toHaveAttribute("href", "?fixture=refund-upset&autorun=1");
  // the way back leads to the one flow's start page, whose only link is the contact link (not back to this page either)
  await page.getByRole("link", { name: /Animated demo/ }).click();
  await expect(page.getByTestId("composer-input")).toHaveValue(DEFAULT_TEXT);
  await expectOnlyContactLink(page);
});

test("inline word controls and output tables fit a narrow viewport", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/?compare=1");
  const pair = data.pairs.find((item) => item.kind === "main" && item.topic_a === "service" && item.attitude_a === "negative" && item.topic_b === "service" && item.attitude_b === "negative")!;
  await selectMain(page, pair);
  expect(await renderedSentence(page.getByTestId("sentence-b"))).toBe(pair.text_b);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.getByText("Neutral controls", { exact: true }).click();
  await page.getByRole("combobox", { name: "Control topic", exact: true }).selectOption("service");
  await page.getByText("Methods, labels & sources", { exact: true }).click();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await expect(page.getByTestId("native-labels")).toBeVisible();
});
