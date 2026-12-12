import { expect, test as base, type APIRequestContext, type BrowserContext, type ConsoleMessage, type Page } from "@playwright/test";
import type { ReplyDoneData, ReplyErrorData, ReplyEvent, ReplyPromptData, Trace } from "../src/types/trace";

// ---------------------------------------------------------------------------------------------
// The flow

/**
 * The seven stages of the one flow, in play order (src/scenes/registry.ts). Copied rather than imported:
 * the registry pulls the scene components (TSX, gsap) into Node. A renamed or added stage fails the
 * full-run test's order check, which is where to update this list.
 */
export const STAGES = [
  { id: "words", n: 1, title: "Words to numbers", question: "How does a sentence become numbers?" },
  { id: "vector", n: 2, title: "One vector", question: "How do those numbers become one vector for the sentence?" },
  { id: "similar", n: 3, title: "Similarity", question: "Which stored questions is this sentence closest to?" },
  { id: "context", n: 4, title: "Context", question: "Does a word always get the same numbers?" },
  { id: "feeling", n: 5, title: "Emotion", question: "How do the numbers become a feeling score?" },
  { id: "prompt", n: 6, title: "System prompt", question: "What do the numbers write for the reply model?" },
  { id: "reply", n: 7, title: "Reply", question: "What does the reply model answer?" },
] as const;
export const STAGE_IDS: readonly string[] = STAGES.map((s) => s.id);
export type StageId = (typeof STAGES)[number]["id"];

/** The question the start page opens with (the one that failed in class). */
export const DEFAULT_TEXT = "Where's the refund of my keyboard?";
/** The dim pipeline line under the start page's input. */
export const PIPELINE = "text → numbers → one vector → similarity (facts) → emotion (tone) → system prompt → reply";
/** The only controls a visitor ever sees: the input, Run, Play/Pause, the speed button, and the contact link in the
 * strip's bottom right corner (data-testids). */
export const CONTROLS = ["composer-input", "composer-send", "contact-link", "play", "speed"] as const;
/** The page's one link (2026-12-08, the owner's request): the way back to the owner's site, in a new tab. */
export const CONTACT = { testid: "contact-link", href: "https://yipeng-wang.onrender.com/", text: "Contact: Yipeng Wang ↗" } as const;
/** The flow page has exactly one link, the contact link, and it leads to the owner's site in a new tab. */
export async function expectOnlyContactLink(page: Page) {
  const links = page.locator("a, [role=link]");
  await expect(links, "the contact link is the only link on the page").toHaveCount(1);
  await expect(links).toHaveAttribute("data-testid", CONTACT.testid);
  await expect(links).toHaveAttribute("href", CONTACT.href);
  await expect(links).toHaveAttribute("target", "_blank");
  await expect(links).toHaveAttribute("rel", "noopener");
  await expect(links).toHaveText(CONTACT.text);
}
/** What counts as an interactive element in the controls audit. */
export const INTERACTIVE = "button, a, select, summary, input, textarea, [role=slider], [tabindex]";

/**
 * Wording the scenes use today, in one place because a writer pass may change it. Numbers inside these
 * sentences are checked separately against the recordings.
 */
export const WORDING = {
  /** stage 3, best cosine at or over the gate: the shortlist goes on to the reply model */
  similarSent: /goe?s? to the reply model as reference/i,
  /** stage 3, best cosine under the gate */
  similarNotSent: /no FAQ entries go to the reply model/i,
  /** stage 3's closing count of the entries sent, one per topic: "so 46 entries go to the reply model" (group 1) */
  similarEntries: /\b(\d+) entr(?:y goes|ies go) to the reply model\b/,
  /** stage 6's source column heading */
  promptSourceHead: /^Closest FAQ entries, one per topic$/,
  /** stage 6's source column, the entries it does not list: "… 43 more entries" (group 1) */
  promptSourceMore: /^… (\d+) more entr(?:y|ies)$/,
  /** stage 6's user message, the fold marker for the entries not written out: "[… 43 more entries, folded; ...]" (group 1) */
  promptMoreMarker: /\[… (\d+) more entr(?:y|ies), folded/,
  /** stage 7: the FAQ entry the model used, "used FAQ entry 4 of 46 · ..." */
  usedEntry: (n: number | string) => new RegExp(`\\bused\\b[^.·]{0,30}?\\bentry\\s*${n}(?!\\d)`, "i"),
  /** stage 7, the entries count in the used entry's line: "used FAQ entry 4 of 46" (group 1) */
  usedEntryOf: /\bused FAQ entry \d+ of (\d+)\b/,
  /** stage 7's recap: "46 entries sent" (group 1) */
  recapSent: /\b(\d+) entr(?:y|ies) sent\b/,
  /** stage 7: the end of the used entry's line when that entry was taught while the server runs */
  addedLive: /· added live$/,
  /** the empty input's placeholder */
  placeholder: /^Ask the shop a question, or teach it one: Q: … A: …$/,
  /** the notice after a taught pair: "Added to the FAQ, which now holds 118,797 questions. ..." (group 1) */
  taughtAdded: /^Added to the FAQ, which now holds ([\d,]+) questions\. Running your question\.$/,
  /** the notice after a pair whose question was taught before */
  taughtReplaced: /^Updated that answer in the FAQ\. Running your question\.$/,
  /** the alert when the server does not take new FAQ entries (404) */
  teachOff: /^This demo server does not take new FAQ entries\.$/,
} as const;

/** A whole number on screen, not part of a longer number or a decimal (46, not 0.7746 or 146). */
export const wholeNumber = (n: number) => new RegExp(`(?<![\\d.,])${n}(?![\\d.,]\\d|\\d)`);

/** Text with every space removed: wrapped and word-by-word text compares character for character. */
export const compact = (s: string) => s.replace(/\s+/g, "");

/**
 * A stage whose scene never finishes fails the wait after this long. Stages run about 6 to 60 s at 1x,
 * so this is a stall detector, not a duration budget.
 */
export const STAGE_STALL_MS = Number(process.env.E2E_STAGE_STALL_MS || 150_000);

export const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, Math.max(0, ms)));

// ---------------------------------------------------------------------------------------------
// Recordings (fixtures/<name>.json and fixtures/reply-<name>.json, served at /api/fixtures/<name>)

export interface Recording {
  trace: Trace;
  prompt: ReplyPromptData;
  done?: ReplyDoneData;
  error?: ReplyErrorData;
}

async function getFixture<T>(request: APIRequestContext, name: string): Promise<T> {
  const response = await request.get(`/api/fixtures/${encodeURIComponent(name)}`);
  expect(response.ok(), `GET /api/fixtures/${name} -> ${response.status()} (is the backend running?)`).toBe(true);
  return (await response.json()) as T;
}

/** A recording's trace and reply events. */
export async function recording(request: APIRequestContext, name: string): Promise<Recording> {
  const trace = await getFixture<Trace>(request, name);
  const { events } = await getFixture<{ events: ReplyEvent[] }>(request, `reply-${name}`);
  const prompt = events.find((e) => e.event === "prompt");
  expect(prompt, `reply-${name} has a prompt event`).toBeTruthy();
  const done = events.find((e) => e.event === "done");
  const error = events.find((e) => e.event === "error");
  return {
    trace,
    prompt: prompt!.data as ReplyPromptData,
    done: done?.data as ReplyDoneData | undefined,
    error: error?.data as ReplyErrorData | undefined,
  };
}

/** The URL of a fixture run. */
export const fixtureUrl = (name: string, opts: { stage?: StageId; speed?: number; extra?: string } = {}) =>
  `/?fixture=${encodeURIComponent(name)}&autorun=1${opts.stage ? `&stage=${opts.stage}` : ""}` +
  `${opts.speed ? `&speed=${opts.speed}` : ""}${opts.extra ?? ""}`;

// ---------------------------------------------------------------------------------------------
// In-page recorder: stage changes and the text that is actually on screen

export interface StageEntry {
  stage: string;
  t: number;
}

/** Visible text of the stage frame and the header, sampled every 250 ms and grouped by stage. */
export interface Samples {
  frame: Record<string, string[]>;
  header: Record<string, string[]>;
}

/**
 * Installs, before any app script runs:
 * - a MutationObserver that logs every data-stage value of the stage frame with the page's Date.now(),
 *   so a short stage cannot slip between two polls;
 * - window.__e2eVisibleText(selector): the text inside `selector` that is on screen. A text node counts
 *   when its element has a box, is displayed and not visibility-hidden, and the product of its and its
 *   ancestors' opacities is over 0.25. Scenes keep unrevealed text in the DOM at opacity 0 and the
 *   idle chrome fades by opacity, so Playwright's toBeVisible/toContainText would pass on hidden text.
 *   Pieces of one SVG <text> join without a space; other pieces are separated by one space.
 * - a sampler that stores each distinct visible text of the stage frame and of the header, per stage.
 */
export async function installRecorder(target: Page | BrowserContext): Promise<void> {
  await target.addInitScript(() => {
    type W = Window & {
      __e2eStageLog?: { stage: string; t: number }[];
      __e2eVisibleText?: (selector: string) => string;
      __e2eSamples?: { frame: Record<string, string[]>; header: Record<string, string[]> };
    };
    const w = window as W;
    if (w.__e2eStageLog) return;
    const log: { stage: string; t: number }[] = [];
    w.__e2eStageLog = log;
    let last: string | null = null;
    const currentStage = () => document.querySelector('[data-testid="stage-frame"]')?.getAttribute("data-stage") ?? null;
    const check = () => {
      const stage = currentStage();
      if (stage === last) return;
      last = stage;
      if (stage) log.push({ stage, t: Date.now() });
    };
    new MutationObserver(check).observe(document, {
      subtree: true, childList: true, attributes: true, attributeFilter: ["data-stage"],
    });

    const visibleText = (selector: string): string => {
      const root = document.querySelector(selector);
      if (!root) return "";
      const cache = new Map<Element, number>(); // element -> effective opacity, 0 when not displayed
      const opacityOf = (el: Element | null): number => {
        if (!el) return 1;
        const hit = cache.get(el);
        if (hit !== undefined) return hit;
        const cs = getComputedStyle(el);
        const own = cs.display === "none" ? 0 : Number(cs.opacity);
        const value = own === 0 ? 0 : own * opacityOf(el.parentElement);
        cache.set(el, value);
        return value;
      };
      const shown = (el: Element) => {
        if (getComputedStyle(el).visibility !== "visible") return false;
        const r = el.getBoundingClientRect();
        if (r.width <= 0 && r.height <= 0) return false;
        return opacityOf(el) > 0.25;
      };
      const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
      const parts: string[] = [];
      let lastGroup: Element | null = null;
      for (let node = walker.nextNode(); node; node = walker.nextNode()) {
        const el = node.parentElement;
        const text = node.nodeValue ?? "";
        if (!el || !text || !shown(el)) continue;
        const group = el.closest("text") ?? el;
        parts.push(group === lastGroup ? text : ` ${text}`);
        lastGroup = group;
      }
      return parts.join("").replace(/\s+/g, " ").trim();
    };
    w.__e2eVisibleText = visibleText;

    const samples = { frame: {} as Record<string, string[]>, header: {} as Record<string, string[]> };
    w.__e2eSamples = samples;
    const seen = { frame: new Map<string, Set<string>>(), header: new Map<string, Set<string>>() };
    const keep = (kind: "frame" | "header", stage: string, text: string) => {
      if (!text) return;
      let set = seen[kind].get(stage);
      if (!set) { set = new Set(); seen[kind].set(stage, set); samples[kind][stage] = []; }
      if (set.has(text)) return;
      set.add(text);
      samples[kind][stage].push(text);
    };
    window.setInterval(() => {
      const stage = currentStage();
      if (!stage) return;
      keep("frame", stage, visibleText('[data-testid="stage-frame"]'));
      keep("header", stage, visibleText(".topbar .question"));
    }, 250);
  });
}

export async function readStageLog(page: Page): Promise<StageEntry[]> {
  return page.evaluate(() => [
    ...((window as unknown as { __e2eStageLog?: StageEntry[] }).__e2eStageLog ?? []),
  ]);
}

export async function readSamples(page: Page): Promise<Samples> {
  return page.evaluate(() => {
    const s = (window as unknown as { __e2eSamples?: Samples }).__e2eSamples;
    return { frame: { ...(s?.frame ?? {}) }, header: { ...(s?.header ?? {}) } };
  });
}

/** The text inside `selector` that is on screen now (see installRecorder). */
export async function visibleText(page: Page, selector = '[data-testid="stage-frame"]'): Promise<string> {
  return page.evaluate((sel) => (window as unknown as { __e2eVisibleText: (s: string) => string }).__e2eVisibleText(sel), selector);
}

/** One text node inside an element: its text, whether it is on screen (see installRecorder) and its font style. */
export interface TextPiece {
  text: string;
  shown: boolean;
  italic: boolean;
}

/** Every text node inside `selector`, in document order, with its visibility (opacity over 0.25, as installRecorder). */
export async function textPieces(page: Page, selector: string): Promise<TextPiece[]> {
  return page.evaluate((sel) => {
    const root = document.querySelector(sel);
    if (!root) return [];
    const opacityOf = (el: Element | null): number => {
      let op = 1;
      for (let e = el; e; e = e.parentElement) {
        const cs = getComputedStyle(e);
        if (cs.display === "none") return 0;
        op *= Number(cs.opacity);
      }
      return op;
    };
    const out: { text: string; shown: boolean; italic: boolean }[] = [];
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
      const el = node.parentElement;
      const text = node.nodeValue ?? "";
      if (!el || !text) continue;
      const cs = getComputedStyle(el);
      const r = el.getBoundingClientRect();
      const shown = cs.visibility === "visible" && (r.width > 0 || r.height > 0) && opacityOf(el) > 0.25;
      out.push({ text, shown, italic: cs.fontStyle === "italic" });
    }
    return out;
  }, selector);
}

/**
 * A decimal number on screen, seen by installNumberSampler: the number as printed (with "−" when
 * negative), the visible text of its row, and whether its element stood still since the previous sample.
 */
export interface NumberSample {
  stage: string;
  token: string;
  row: string;
  stable: boolean;
}

/**
 * Installs, before any app script runs, a sampler that every 200 ms, during the listed stages, records
 * each decimal number on screen in the stage frame (a number with a decimal point, in a text node that is
 * on screen by installRecorder's measure) with its row: the visible texts whose vertical centre lies
 * within 0.35 of the number's height (at least 3 px) of the number's centre, left to right. A text
 * element is one SVG <text> or one HTML element. `stable` is true when the number's element has not
 * moved since the previous sample (a number in flight is recorded, but its row means nothing).
 */
export async function installNumberSampler(page: Page, stages: readonly string[]): Promise<void> {
  await page.addInitScript((wanted: string[]) => {
    type Sample = { stage: string; token: string; row: string; stable: boolean };
    const w = window as Window & { __e2eNumbers?: Sample[] };
    if (w.__e2eNumbers) return;
    const out: Sample[] = [];
    w.__e2eNumbers = out;
    const keys = new Set<string>();
    const last = new WeakMap<Element, { x: number; y: number }>();
    const TOKEN = /(?<![\d.,])[−-]?\d+\.\d+(?!\d)/g;
    window.setInterval(() => {
      const frame = document.querySelector('[data-testid="stage-frame"]');
      const stage = frame?.getAttribute("data-stage");
      if (!frame || !stage || !wanted.includes(stage)) return;
      const cache = new Map<Element, number>();
      const opacityOf = (el: Element | null): number => {
        if (!el) return 1;
        const hit = cache.get(el);
        if (hit !== undefined) return hit;
        const cs = getComputedStyle(el);
        const own = cs.display === "none" ? 0 : Number(cs.opacity);
        const value = own === 0 ? 0 : own * opacityOf(el.parentElement);
        cache.set(el, value);
        return value;
      };
      const groups = new Map<Element, string>();
      const walker = document.createTreeWalker(frame, NodeFilter.SHOW_TEXT);
      for (let node = walker.nextNode(); node; node = walker.nextNode()) {
        const el = node.parentElement;
        const text = node.nodeValue ?? "";
        if (!el || !text.trim()) continue;
        if (getComputedStyle(el).visibility !== "visible" || opacityOf(el) <= 0.25) continue;
        const group = el.closest("text") ?? el;
        groups.set(group, (groups.get(group) ?? "") + text);
      }
      const items = [...groups].map(([el, text]) => {
        const r = el.getBoundingClientRect();
        return { el, text: text.replace(/\s+/g, " ").trim(), x: r.left, cy: r.top + r.height / 2, h: r.height, w: r.width };
      }).filter((it) => it.text && (it.w > 0 || it.h > 0));
      for (const it of items) {
        const tokens = it.text.match(TOKEN);
        if (!tokens) continue;
        const prev = last.get(it.el);
        const stable = !!prev && Math.abs(prev.x - it.x) < 0.5 && Math.abs(prev.y - it.cy) < 0.5;
        last.set(it.el, { x: it.x, y: it.cy });
        const tol = Math.max(3, 0.35 * it.h);
        const row = items.filter((o) => Math.abs(o.cy - it.cy) <= tol).sort((a, b) => a.x - b.x).map((o) => o.text).join(" ");
        for (const token of tokens) {
          const key = `${stage}|${token}|${row}|${stable}`;
          if (keys.has(key) || out.length >= 20_000) continue;
          keys.add(key);
          out.push({ stage, token: token.replace("-", "−"), row, stable });
        }
      }
    }, 200);
  }, [...stages]);
}

export async function readNumberSamples(page: Page): Promise<NumberSample[]> {
  return page.evaluate(() => [...((window as unknown as { __e2eNumbers?: NumberSample[] }).__e2eNumbers ?? [])]);
}

export function describeLog(log: StageEntry[], origin = log[0]?.t ?? 0): string {
  return log.length ? log.map((e) => `${e.stage}@+${e.t - origin}ms`).join(" > ") : "(none recorded)";
}

/** Some sample of `stage` (visible text of the stage frame) contains `text`, compared without spaces. */
export function shownIn(samples: Samples, stage: string, text: string): boolean {
  const want = compact(text);
  return (samples.frame[stage] ?? []).some((s) => compact(s).includes(want));
}

/** Some sample of `stage` matches `pattern`. */
export function matchedIn(samples: Samples, stage: string, pattern: RegExp): boolean {
  return (samples.frame[stage] ?? []).some((s) => pattern.test(s));
}

/** The samples of `stage` that match `pattern` (to check numbers inside one particular sentence). */
export function withPattern(samples: Samples, stage: string, pattern: RegExp): string[] {
  return (samples.frame[stage] ?? []).filter((s) => pattern.test(s));
}

/** The last few samples of a stage, for failure messages. */
export function tail(samples: Samples, stage: string, n = 2): string {
  const list = samples.frame[stage] ?? [];
  return list.length ? list.slice(-n).map((s) => `  [${stage}] ${s.slice(0, 700)}`).join("\n") : `  [${stage}] (no visible text sampled)`;
}

// ---------------------------------------------------------------------------------------------
// Waiting for stages

/**
 * Polls data-stage every 100 ms until it is `target` or a later stage (strictly later with `after`).
 * Fails as soon as one stage has held for `stallMs` without reaching the goal.
 */
export async function waitForStage(page: Page, target: StageId, opts: { after?: boolean; stallMs?: number } = {}): Promise<string> {
  const goal = STAGE_IDS.indexOf(target);
  const stallMs = opts.stallMs ?? STAGE_STALL_MS;
  const frame = page.getByTestId("stage-frame");
  let last: string | null = null;
  let changedAt = Date.now();
  for (;;) {
    const stage = await frame.getAttribute("data-stage");
    if (stage !== last) { last = stage; changedAt = Date.now(); }
    const index = stage ? STAGE_IDS.indexOf(stage) : -1;
    if (opts.after ? index > goal : index >= goal) return stage as string;
    if (Date.now() - changedAt > stallMs) {
      throw new Error(`data-stage stayed "${stage}" for ${stallMs} ms while waiting for ${opts.after ? "a stage after " : ""}"${target}". ` +
        `Stages seen: ${describeLog(await readStageLog(page))}`);
    }
    await sleep(100);
  }
}

/** The run has ended: the reply stage is on screen and Play/Pause reads "Play" (nothing left to play). */
export async function waitForEnd(page: Page, stallMs = STAGE_STALL_MS): Promise<void> {
  await waitForStage(page, "reply", { stallMs });
  const start = Date.now();
  for (;;) {
    if ((await page.getByTestId("play").textContent())?.trim() === "Play") return;
    if (Date.now() - start > stallMs) throw new Error(`the reply stage did not finish within ${stallMs} ms`);
    await sleep(150);
  }
}

/** The run's trace is on screen: the header shows the stage number of `stage`. */
export async function expectStageOnScreen(page: Page, stage: StageId): Promise<void> {
  const def = STAGES.find((s) => s.id === stage)!;
  await expect(page.getByTestId("stage-frame")).toHaveAttribute("data-stage", stage);
  await expect(page.locator(".topbar .question .n")).toHaveText(String(def.n));
  await expect(page.locator(".topbar .question .title")).toHaveText(def.title);
}

// ---------------------------------------------------------------------------------------------
// Controls

/**
 * The interactive elements a visitor can see now: data-testid (or tag and text) of every element
 * matching INTERACTIVE that has a box, is displayed, is not visibility-hidden and whose effective opacity
 * (its own times its ancestors') is over 0.05. Sorted.
 */
export async function visibleControls(page: Page): Promise<string[]> {
  return page.evaluate((selector) => {
    const effective = (el: Element) => {
      let op = 1;
      for (let e: Element | null = el; e; e = e.parentElement) {
        const cs = getComputedStyle(e);
        if (cs.display === "none") return 0;
        op *= Number(cs.opacity);
      }
      return op;
    };
    return [...document.querySelectorAll(selector)]
      .filter((el) => {
        const r = el.getBoundingClientRect();
        if (r.width <= 0 || r.height <= 0) return false;
        if (getComputedStyle(el).visibility !== "visible") return false;
        return effective(el) > 0.05;
      })
      .map((el) => el.getAttribute("data-testid") ?? `${el.tagName.toLowerCase()}:${(el.textContent ?? "").trim().slice(0, 40)}`)
      .sort();
  }, INTERACTIVE);
}

/** Moves the mouse over the stage frame (wakes the chrome; the app wakes on mousemove only). */
let wiggle = 0;
export async function wakeChrome(page: Page): Promise<void> {
  wiggle = (wiggle + 1) % 2;
  await page.mouse.move(600 + wiggle * 40, 300 + wiggle * 20, { steps: 2 });
}

/** Width of the progress bar's fill, 0..100 (percent of the bar). */
export async function progressPercent(page: Page): Promise<number> {
  return page.getByTestId("progress").evaluate((el) => {
    const fill = el.firstElementChild as HTMLElement | null;
    return fill ? Number.parseFloat(fill.style.width) || 0 : NaN;
  });
}

// ---------------------------------------------------------------------------------------------
// Hot reload isolation

const HELD_HMR_TYPES = new Set(["update", "full-reload", "prune", "error"]);

/**
 * Keeps the page on the code it loaded. Other builders edit src/ while tests run; Vite would hot-swap
 * modules or reload the page mid-test (restarting autorun from stage 1). Hot-update messages from the
 * dev server are held back instead and listed in `held`. The app itself uses no WebSockets.
 */
export async function holdHotUpdates(target: Page | BrowserContext, held: string[]): Promise<void> {
  await target.routeWebSocket(/.*/, (ws) => {
    const server = ws.connectToServer();
    server.onMessage((message) => {
      if (typeof message === "string") {
        let payload: { type?: string; path?: string; paths?: string[]; updates?: { path: string }[]; err?: { message?: string } } = {};
        try {
          payload = JSON.parse(message);
        } catch {
          // not a Vite payload: pass it through
        }
        if (payload.type && HELD_HMR_TYPES.has(payload.type)) {
          const what = payload.updates?.map((u) => u.path).join(", ") ?? payload.path ?? payload.paths?.join(", ") ?? payload.err?.message ?? "";
          held.push(`held back Vite "${payload.type}" ${what}`.trim());
          return;
        }
      }
      ws.send(message);
    });
  });
}

// ---------------------------------------------------------------------------------------------
// Network guard and diagnostics

export interface Guard {
  /** console.error messages and uncaught page errors */
  errors: string[];
  /** requests that failed or answered 400 or more */
  failed: string[];
  /**
   * POST /api/trace, /api/reply or /api/teach: a live run, which the tests never start (the hosted model is
   * configured), or a pair added to the server's FAQ bank
   */
  live: string[];
  /** requests to hosts other than the local servers, except the stubbed Google Fonts */
  external: string[];
  /** Vite hot updates held back (other builders editing src/) */
  held: string[];
  /**
   * Failures a test causes on purpose (a mocked refusal): entries of `errors` and `failed` that match one
   * of these are not reported by expectClean. Add to it with allowFailures().
   */
  allowed: RegExp[];
}

/** Lets a test cause a failure on purpose: matching console errors and failed requests are not reported. */
export function allowFailures(g: Guard, ...patterns: RegExp[]): void {
  g.allowed.push(...patterns);
}

const LOCAL_HOSTS = new Set(["127.0.0.1", "localhost"]);
const FONT_HOSTS = /^https:\/\/fonts\.(googleapis|gstatic)\.com\//;

/**
 * Keeps a page on the local servers and fixtures:
 * - POST /api/trace, /api/reply and /api/teach are aborted and listed in `live` (a live run would call
 *   the hosted model, which is configured on the development backend; a teach would change its FAQ bank);
 * - Google Fonts (linked from index.html) answer an empty 200, so the page renders in fallback fonts;
 * - any other non-local host is aborted and listed in `external`;
 * - failed requests, answers of 400 or more, console errors and page errors are collected.
 */
export async function guardPage(page: Page): Promise<Guard> {
  const g: Guard = { errors: [], failed: [], live: [], external: [], held: [], allowed: [] };
  await page.route(
    (url) => url.protocol.startsWith("http") && !LOCAL_HOSTS.has(url.hostname),
    async (route) => {
      const url = route.request().url();
      if (FONT_HOSTS.test(url)) {
        await route.fulfill({ status: 200, contentType: url.includes("googleapis") ? "text/css" : "font/woff2", body: "" });
        return;
      }
      g.external.push(url);
      await route.abort();
    },
  );
  await page.route(/\/api\/(trace|reply|teach)(\?|$)/, async (route) => {
    if (route.request().method() === "POST") {
      g.live.push(`${route.request().method()} ${route.request().url()}`);
      await route.abort();
    } else await route.fallback();
  });
  page.on("requestfailed", (r) => {
    if (FONT_HOSTS.test(r.url()) || g.live.some((l) => l.endsWith(r.url())) || g.external.includes(r.url())) return; // already listed
    g.failed.push(`${r.method()} ${r.url()}: ${r.failure()?.errorText ?? "failed"}`);
  });
  page.on("response", (r) => {
    if (r.status() >= 400) g.failed.push(`${r.status()} ${r.request().method()} ${r.url()}`);
  });
  const where = (m: ConsoleMessage) => {
    const { url, lineNumber } = m.location();
    return url ? ` (${url}:${lineNumber})` : "";
  };
  page.on("console", (m) => {
    if (m.type() === "error") g.errors.push(`console.error: ${m.text()}${where(m)}`);
  });
  page.on("pageerror", (e) => g.errors.push(`pageerror: ${e.stack || e.message}`));
  await holdHotUpdates(page, g.held);
  return g;
}

export function expectClean(g: Guard): void {
  const held = g.held.length ? `\n(Vite hot updates held back during the test: ${g.held.join("; ")})` : "";
  const unexpected = (list: string[]) => list.filter((s) => !g.allowed.some((p) => p.test(s)));
  expect(unexpected(g.errors), `console errors or page errors${held}`).toEqual([]);
  expect(unexpected(g.failed), "failed requests").toEqual([]);
  expect(g.live, "a fixture or start page test must never start a live run").toEqual([]);
  expect(g.external, "requests beyond the local servers").toEqual([]);
}

/**
 * The test object of the flow specs: every page is guarded (guardPage) and carries the recorder
 * (installRecorder), and the test fails at its end on any console error, failed request, live run or
 * external request.
 */
export const test = base.extend<{ guard: Guard }>({
  guard: [async ({ page }, use) => {
    const g = await guardPage(page);
    await installRecorder(page);
    await use(g);
    expectClean(g);
  }, { auto: true }],
});
export { expect };
