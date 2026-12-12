import { defineConfig } from "@playwright/test";

// The suite runs against servers that are already up (frontend :5173 with /api proxied to the backend
// on :8000). There is deliberately no webServer entry: tests never start or stop
// servers, and no test starts a live run (see e2e/README.md).
export default defineConfig({
  testDir: "./e2e",
  timeout: 300_000, // a cap; the longest test (the full keyboard-refund run at 2x) takes about a minute
  retries: 0,
  fullyParallel: true, // every test opens its own page; in parallel the suite takes about 1.5 minutes
  use: {
    baseURL: process.env.PLAYWRIGHT_BASE_URL || "http://127.0.0.1:5173",
    viewport: { width: 1280, height: 720 },
    video: "retain-on-failure",
    trace: "retain-on-failure",
  },
  reporter: [["list"]],
});
