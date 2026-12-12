import { expect, test } from "@playwright/test";
import data from "../src/compare/actual-pairs.json" with { type: "json" };

const cosine = (value: number) => value.toFixed(3).replace("-", "−");

test("the sentence-pair table contains exactly the sixteen audited rows in source order", async ({ page }) => {
  const errors: string[] = [], inferenceRequests: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("request", (request) => {
    if (request.method() === "POST" && /\/api\/(trace|reply|generate|step_trace)/.test(request.url())) inferenceRequests.push(request.url());
  });
  await page.goto("/?compare=1&experiment=cases");
  await expect(page.getByRole("heading", { name: "Sentence pairs", exact: true })).toBeVisible();
  await expect(page.getByText("16 teaching pairs", { exact: true })).toBeVisible();
  await expect(page.getByText("Cosines rounded to 3 decimals.", { exact: true })).toBeVisible();
  const rows = page.locator(".case-data-row");
  await expect(rows).toHaveCount(16);
  expect(await rows.evaluateAll((elements) => elements.map((element) => element.getAttribute("data-pair-id")))).toEqual(data.pairs.map((pair) => pair.pair_id));
  await expect(page.locator(".case-section")).toHaveCount(2);
  for (const pair of data.pairs) {
    await expect(page.getByTestId(`case-a-${pair.pair_id}`)).toHaveText(pair.text_a);
    await expect(page.getByTestId(`case-b-${pair.pair_id}`)).toHaveText(pair.text_b);
    await expect(page.getByTestId(`case-minilm-${pair.pair_id}`)).toHaveText(cosine(pair.cosines.minilm));
    await expect(page.getByTestId(`case-siebert-${pair.pair_id}`)).toHaveText(cosine(pair.cosines.siebert));
  }
  await page.getByTestId("case-row-c16").scrollIntoViewIfNeeded();
  await expect(page.getByTestId("case-row-c16")).toBeInViewport();
  await page.getByText("Methods & sources", { exact: true }).click();
  await expect(page.getByTestId("case-methods")).toHaveAttribute("open", "");
  await expect(page.getByRole("link", { name: "Download the 16 pairs and provenance" })).toHaveAttribute("download", "capstone-sentence-pairs.json");
  expect(inferenceRequests).toEqual([]);
  expect(errors).toEqual([]);
});

test("the visible table link and back link preserve the interactive comparison", async ({ page }) => {
  await page.goto("/?compare=1");
  await expect(page.getByText("Saved scores for this pair.", { exact: true })).toBeVisible();
  await page.getByRole("link", { name: "See 16 teaching pairs", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Sentence pairs", exact: true })).toBeVisible();
  await page.getByRole("link", { name: /Interactive comparison/ }).click();
  await expect(page.getByTestId("compare-pair")).toHaveAttribute("data-pair-id", "p001");
});

test("narrow rows retain both sentences and numeric columns with a sticky cosine header", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/?compare=1&experiment=cases");
  const table = page.getByTestId("case-table");
  await expect(table.locator(".case-measure")).toHaveCount(2);
  for (const measure of await table.locator(".case-measure").all()) await expect(measure).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.getByTestId("case-row-c15").scrollIntoViewIfNeeded();
  const header = await table.locator("thead").boundingBox();
  const row = await page.getByTestId("case-row-c15").boundingBox();
  expect(header).not.toBeNull();
  expect(row).not.toBeNull();
  expect(row!.y).toBeGreaterThanOrEqual(header!.y + header!.height);
  await expect(page.getByTestId("case-a-c15")).toBeInViewport();
  await expect(page.getByTestId("case-b-c15")).toBeInViewport();
  await expect(page.getByTestId("case-minilm-c15")).toBeInViewport();
  await expect(page.getByTestId("case-siebert-c15")).toBeInViewport();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
});
