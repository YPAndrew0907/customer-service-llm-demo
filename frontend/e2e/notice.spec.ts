import { allowFailures, DEFAULT_TEXT, expect, test } from "./helpers";

// A trace request that the server refuses with 503 puts one plain sentence on the notice line, never a
// status code. The refusal is mocked in the page: POST /api/trace answers 503 and never reaches the
// backend; POST /api/reply is aborted and must not be requested at all. These are the 503 bodies the
// demo can meet: the backend's own JSON detail when the encoder slot stays taken (server.py TRACE_BUSY),
// uvicorn's plain-text over-limit refusal, a JSON detail that names internals (with digits in it), a
// JSON body without a detail, and a host's HTML page while the server restarts.

const TRACE_BUSY = "the encoder is busy with other visitors' messages; press Run to try again in a moment";
const REFUSALS = [
  { what: "the backend's encoder-busy detail", contentType: "application/json", headers: { "Retry-After": "2" }, body: JSON.stringify({ detail: TRACE_BUSY }) },
  { what: "uvicorn's plain-text refusal", contentType: "text/plain; charset=utf-8", headers: {}, body: "Service Unavailable" },
  { what: "a detail that names internals", contentType: "application/json", headers: {}, body: JSON.stringify({ detail: "the encoder or the FAQ bank could not be loaded (OSError: [Errno 503] 503 Service Unavailable)" }) },
  { what: "a JSON body without a detail", contentType: "application/json", headers: {}, body: JSON.stringify({ error: "503 Service Unavailable", status: 503 }) },
  { what: "a host's HTML page", contentType: "text/html", headers: {}, body: "<html><head><title>503 Service Temporarily Unavailable</title></head><body><h1>503</h1></body></html>" },
] as const;

for (const refusal of REFUSALS) {
  test(`a trace request refused with 503 (${refusal.what}) shows a notice without a status code`, async ({ page, guard }) => {
    // the refusal is the point of the test: its failed response and the browser's console line are expected
    allowFailures(guard, /^503 POST .*\/api\/trace$/, /^console\.error: Failed to load resource: the server responded with a status of 503\b/);
    const traces: string[] = [];
    const replies: string[] = [];
    // registered after the guard's route, so these handlers run first: neither request leaves the page
    await page.route(/\/api\/trace(\?|$)/, async (route) => {
      if (route.request().method() !== "POST") return route.fallback();
      traces.push(route.request().postData() ?? "");
      await route.fulfill({ status: 503, contentType: refusal.contentType, headers: refusal.headers, body: refusal.body });
    });
    await page.route(/\/api\/reply(\?|$)/, async (route) => {
      replies.push(route.request().method());
      await route.abort();
    });

    await page.goto("/");
    await expect(page.getByTestId("composer-input")).toHaveValue(DEFAULT_TEXT);
    await expect(page.getByTestId("notice")).toHaveText("");
    await page.getByTestId("composer-send").click();

    const notice = page.getByTestId("notice");
    await expect(notice, "the refusal puts a sentence on the notice line").not.toHaveText("", { timeout: 15_000 });
    const text = (await notice.textContent())?.trim() ?? "";
    expect(traces, "the page asked for one trace").toHaveLength(1);
    expect(JSON.parse(traces[0]).text, "with the message in the input").toBe(DEFAULT_TEXT);
    expect(text, "the notice shows no status code (no three-digit number, no 503)").not.toMatch(/(?<!\d)[1-5]\d\d(?!\d)|503/);
    expect(text, "the notice does not echo the server's status text or internals").not.toMatch(/service (temporarily )?unavailable|\bHTTP\b|errno|OSError/i);
    expect(text, "the notice is one plain sentence").toMatch(/^[A-Z][^\n]*[.!?]$/);
    if (refusal.what === "the backend's encoder-busy detail") {
      expect(text, "the server's own sentence, as a sentence").toBe(`${TRACE_BUSY.charAt(0).toUpperCase()}${TRACE_BUSY.slice(1)}.`);
    }
    // the notice stays and no reply is requested for a run that has no trace
    await page.waitForTimeout(1_500);
    await expect(notice).toHaveText(text);
    expect(replies, "no reply request after a refused trace").toEqual([]);
    await expect(page.getByTestId("composer-send"), "Run can be pressed again").toBeEnabled();
  });
}
