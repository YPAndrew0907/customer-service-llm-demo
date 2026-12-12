# End-to-end tests

Playwright (Chromium, 1280 × 720) tests of the one flow and of the comparison page. They run
against servers that are already up and never start, stop or restart them:

- frontend: Vite dev server on http://127.0.0.1:5173, which proxies `/api` to the backend;
- backend: FastAPI on http://127.0.0.1:8000, which serves the recordings at `/api/fixtures/<name>`.

Start the backend using the project README. Run `npm run dev` in `frontend/` if the tests will use port 5173. Run the test commands from `frontend/`.

```sh
npx playwright test                         # the whole suite: 66 tests, about 1.5 minutes with 9 workers on an idle machine
npx playwright test e2e/flow.spec.ts        # the flow alone (20 tests)
npx playwright test -g "controls audit"     # one group, by title
npx playwright test --output=<own folder>   # concurrent runs share test-results/ otherwise
```

`playwright.config.ts` has no `webServer` entry, no retries, a 300 s cap per test, and keeps a
video and a trace of each failed test in `test-results/`.

## No live run, ever

The development backend has the hosted reply model configured, so one press of Run on the start
page would call it. No test presses Run without a fixture or a mocked trace route (`notice.spec.ts`,
below). Every flow test also routes the page:

- `POST /api/trace`, `POST /api/reply` and `POST /api/teach` are aborted and the test fails
  (`guard.live`; a teach would add an entry to the backend's FAQ bank);
- Google Fonts, linked from `index.html`, answer an empty 200, so pages render in fallback fonts
  (the suite checks content and controls, not the production layout);
- any other host than `127.0.0.1` or `localhost` is aborted and the test fails (`guard.external`);
- a failed request, an answer of 400 or more, a `console.error` or an uncaught error fails the test,
  unless the test caused it on purpose and named it with `allowFailures()` (`notice.spec.ts` and
  `teach.spec.ts` do).

The notice tests press Run on the start page, but only after routing `POST /api/trace` to a mocked 503
and `POST /api/reply` to an abort, so neither request leaves the page. The teach tests press Run after
routing `POST /api/teach`, `/api/trace` and `/api/reply` to mocked answers or aborts.

The comparison specs count `POST /api/(trace|reply|generate|step_trace)` requests and require none.

## Recordings

Real runs of the backend contract, in `fixtures/`: `<name>.json` is the trace and
`reply-<name>.json` the reply events (`prompt`, then `done` or `error`). A fixture run is
`/?fixture=<name>&autorun=1`, with `&stage=<id>` to start at a later stage and `&speed=2` to play
at 2×. The page replays the `prompt` event at once and the `done` or `error` event 1.2 s later.

| fixture | message | what the tests check |
|---|---|---|
| `keyboard-refund` | "Where's the refund of my keyboard?" | the full run, the controls audit, playback and keyboard tests: best cosine 0.7726, 46 entries sent, 46 topics, tone neutral, the model used entry 4 |
| `refund-upset` | "I'm frustrated, where is my refund?" | stage 6 shows the upset tone sentence; stage 7 names entry 1 and shows the reply |
| `refund-zh` | "我的键盘退款到哪儿了？" | best cosine 0.3602 under the gate 0.50: stage 3 says nothing is sent, stage 6 has no entry, stage 7 shows the Mandarin reply and no used entry |
| `refund-zh-error` | the same question | `prompt` then `error`: stage 6 still shows the prompt, stage 7 shows the failure sentence and no reply |
| `refund-calm` | "Where is my refund?" | linked from the comparison page; the test opens it and checks that stage 1 plays |

The tests read the expected numbers and strings from these files through the backend
(`recording()` in `helpers.ts`), and check first that each recording is the one described above.

## What "on screen" means

Scenes keep unrevealed text in the DOM at opacity 0, and the idle chrome fades by opacity, so
Playwright's `toBeVisible` and `toContainText` would pass on hidden text. The tests use their own
measure instead, installed in the page before any app script (`installRecorder` in `helpers.ts`):

- a text node is on screen when its element has a box, is not `display: none` or
  visibility-hidden, and the product of its and its ancestors' opacities is over 0.25;
- every 250 ms the recorder stores each distinct on-screen text of the stage frame and of the
  header, grouped by the `data-stage` value at that moment;
- a MutationObserver logs every `data-stage` change with its time, so a short stage is never missed.

Text checks compare with all spaces removed (`compact`), because the reply appears one word or
character per element and wraps over several lines. Numbers are matched as whole numbers (`46`
does not match `0.7746`).

An interactive element is visible when it matches
`button, a, select, summary, input, textarea, [role=slider], [tabindex]`, has a box, is not
visibility-hidden and its effective opacity is over 0.05 (`visibleControls`).

## The flow tests (`flow.spec.ts`)

1. **Start page** at `/`, `/?mode=full`, `/?mode=simple` and `/?assistant=1`. The input holds
   "Where's the refund of my keyboard?", Run is enabled, the pipeline line is on screen, the only
   visible controls are the input, Run and the contact link (before the mouse moves, while it moves
   and 3 s later), the contact link is the page's only link and the header shows no stage.
2. **`?compare=1`** opens the comparison page and not the flow.
3. **Full run** of `keyboard-refund` at 2× (about 1 minute). The stages are, in order, words,
   vector, similar, context, feeling, prompt, reply, and the header names each one with its number,
   title and question. Stage 3 says the shortlist goes on as reference, and that sentence shows 48
   (phrasings) and 46 (topics). Stage 6 shows the tone sentence, the system message's opening sentence and
   tone line, the user message through entry 1's question line and entry 2's `[2] (cosine 0.771)`, exactly as
   recorded (the fixed rules and the long answers are folded; `prompt.spec.ts` checks the rest). Stage 7 shows "used FAQ entry 4" (not entry 1), with 46 in the same line. The
   last frame shows the recorded reply. The notice line is empty and the input holds the question.
4. **Controls audit**, one test per stage (`&stage=<id>&speed=2`). With the mouse at rest no control
   is visible. Then the mouse moves about every 400 ms for the whole stage (on the last stage until
   2 s after the run ends) and each sample must show exactly the input, Run, Play/Pause, the
   speed button and the contact link. With the mouse at rest again, nothing is visible.
5. **Playback controls** (`&stage=vector`, 1×). Pause holds the progress and the stage for 2.5 s.
   Clicks at 90 %, 5 % and 50 % of the progress bar while paused change nothing, and a click near
   its start while playing does not move the playhead back. The bar has no role and no tabindex and
   is `aria-hidden`. Play resumes. The speed button reads 1×, 2×, 1×, 2×, 1×.
6. **Keyboard** (`&stage=vector`, 2×). ArrowLeft pauses and steps back; Shift+ArrowLeft crosses
   into stage 1; `r` restarts the stage and plays; Space toggles Play/Pause; ArrowDown and ArrowUp
   step the speed down and up (1×, 2×, 4×, 8×); `f` changes nothing. Keys never make a control visible.
7. **`refund-upset`** from stage 6: the upset tone sentence, then "used FAQ entry 1" and the reply.
8. **`refund-zh`** from stage 3: the under-the-gate sentence, with the gate 0.50 and the best cosine
   0.360 in the same caption, never the "as reference" sentence; stage 6 shows the user message as sent and no
   `[n] (cosine` entry; stage 7 shows the Mandarin reply and no used entry.
9. **`refund-zh-error`** from stage 6: the user message as sent, then the failure sentence in
   stage 7, no reply text (the `refund-zh` reply is absent and no `reply-text` block is rendered), no
   used entry and an empty notice line.
10. **Error without a prompt.** The test replaces `reply-refund-zh-error` with a single `error`
    event of kind `busy` (the brief's sentence "The reply model is busy. Press Run to try again in a
    moment."). Stages 6 and 7 play through, stage 7 shows the sentence and renders no `reply-text`.
11. **`?mode=full`** changes nothing: from stage 5 the header, the controls and the next stage are
    those of the one flow, and the contact link is the page's only link.

### Wording the tests depend on

The scenes' sentences may change in the writer pass. The few patterns the tests match are in
`WORDING` in `helpers.ts`:

| key | pattern | where |
|---|---|---|
| `similarSent` | `go to the reply model as reference` | stage 3, best cosine at or over the gate |
| `similarNotSent` | `no FAQ entries go to the reply model` | stage 3, under the gate |
| `usedEntry(n)` | "used" then "entry n" within one clause | stage 7 |
| `addedLive` | `· added live` at the end of the used entry's line | stage 7, a taught entry |
| `placeholder` | `Ask the shop a question, or teach it one: Q: … A: …` | the empty input |
| `taughtAdded` | `Added to the FAQ, which now holds N questions. Running your question.` | notice, after a taught pair |
| `taughtReplaced` | `Updated that answer in the FAQ. Running your question.` | notice, a question taught before |
| `teachOff` | `This demo server does not take new FAQ entries.` | notice (alert), a 404 from `/api/teach` |

Three scene test ids are used: T07Reply's `data-testid="reply-text"` (the reply block), which the two
error tests require to be absent, and T06Prompt's `prompt-system` and `prompt-user` (the two message
panels), which `prompt.spec.ts` reads.

Everything else is either taken from the recordings (reply text, error sentence, tone sentence,
system and user messages, numbers) or from the brief (stage titles and questions in `STAGES`, the
start-page question, the pipeline line). `STAGES` copies `src/scenes/registry.ts` because importing
the registry would pull the scene components into Node; the full-run test fails if they differ.

## Stage 6 as sent (`prompt.spec.ts`)

1. **Verbatim panels**, one test per recording (`&stage=prompt&speed=2`). The test plays stage 6 until every
   text node of the two message panels is on screen, then reads them in document order. Each piece must
   be a slice of the prompt event's `system` (or `user`) string, found after the previous piece, with only
   white space between the two; or a fold marker. A fold marker is italic and is a bracketed note that
   says "folded" or "cut to one line" (`[Rules 1 to 6 and the closing line: … (folded)]`,
   `[… 43 more entries, folded; …]`, `[long answers cut to one line]`) or ` […]`, or it is the `…` that
   ends an answer cut to one line. Text left out of the sent string without
   a marker fails, and so does a panel that ends early without one. The panels hold the tone sentence,
   the customer's message and entry 1's question line whole. The numbers in the markers are checked: the
   rule range against the numbered lines of `system`, the count of further entries against the
   candidates not shown.
2. **`refund-zh`**: the user panel shows the sent line after the customer's message ("No FAQ entry is
   provided for this message.") and no `[n] (cosine` entry.

## One count, three stages (`entries.spec.ts`)

For keyboard-refund, refund-upset and refund-calm (the only recordings that send entries; a fourth
test checks that), four counts are one number, equal to the candidates sent: the entries count at
the end of stage 3, the entries stage 6 shows in its source column and in its user message (written
out plus "N more"), stage 7's "used FAQ entry k of N", and the recap's "N entries sent".

## Stage 7 (`reply.spec.ts`)

Stage 7 opens on stage 6's two panels with the customer's message, captured as `data-stage` changes
and at the next frame, for all five recordings. It shows the used entry's answer whole, or a prefix
cut at a word that ends in "…"; a mocked long answer covers the cut. The words the answer shares
with the reply are marked in both texts, in the cosine colour.

## Cosines (`numbers.spec.ts`)

`keyboard-refund` from stage 3 to the end at 2×. A sampler installed before the app (`installNumberSampler`)
records every 200 ms each decimal number on screen in stages 3, 6 and 7 with its row (the visible texts
at the same height) and whether it stood still since the previous sample. A number is taken for a
cosine when it rounds one of the recording's cosines (the 48 trace references, the 46 sent entries,
`best_cosine`) at its own number of decimals. Every such number must have exactly 3 decimals and be a
recorded cosine to 3 decimals. When it stands still, its row names its entry (`[n]`, `entry n`, "best"
or "Here it is", or a stored question, whole or cut with `…`), and it must show that entry's digits:
for a sent entry the `(cosine x.xxx)` of the user message as sent, which the test first checks against
the trace cosine. One entry never shows two sets of digits. The test also requires that the sampler
identified the 3 closest questions in stage 3, entries 1 to 3 in stage 6 and entries 4 and 1 in stage 7.

## The notice line (`notice.spec.ts`)

One test per 503 body the trace request can meet: the backend's JSON detail when the encoder slot stays
taken (`TRACE_BUSY` in `backend/llmdemo/server.py`), uvicorn's plain-text "Service Unavailable", a JSON
detail that names internals and digits, a JSON body without a detail, and a host's HTML page. The test
presses Run on the start page with the mocked refusal. The page must request one trace with the input's
message and no reply; the notice must be one plain sentence without a three-digit number, "503", the
status text or internals, and must stay; Run stays enabled. For the backend's own detail the notice is
that sentence, capitalised and with a full stop.

## Teaching the FAQ (`teach.spec.ts`)

`Q: <question> A: <answer>` in the input posts the pair to `POST /api/teach`, then runs the question
alone. The development backend has no `/api/teach`, so every server answer is mocked in the page.

1. **`parseTeach`**, in Node: both colons, any case, the Chinese labels `问：… 答：…` (with or without a
   space before 答), an answer that contains "A:" later, an "A:" inside a word, no answer, no question.
2. **A taught pair**, new and taught before: the page posts the pair once, then requests the trace and
   the reply of the question alone, in that order. The input shows the question, and the notice shows
   `taughtAdded` (with 118,797 written so) or `taughtReplaced` in the normal style, before and after the
   trace arrives.
3. **A refused pair**, 409 (the server's own sentence) and 404 (`teachOff`): one sentence in the alert
   style, no trace or reply request within 1.5 s, the input keeps the command, Run stays enabled.
4. **A refused pair while a run is on screen**, typed and sent from the keyboard: 3.5 s later, with the
   mouse at rest, the sentence's effective opacity is still over 0.9 (the idle chrome does not fade
   while the notice shows an error).
5. **A failed trace after a taught pair**: the trace's 503 sentence replaces the note.
6. **A plain question** makes no teach request.
7. **Stage 7** of `keyboard-refund` (`&stage=reply&speed=2`), with the reply recording rewritten in the
   route handler: when the used entry carries `learned: true` and a 200-character question, its line
   cuts the question with `…`, ends with `addedLive` and still lies inside the scene; when another
   entry carries `learned: true`, the line has no note.

With `E2E_SHOTS=<folder>`, the tests save `teach-start.png` (the start page after a taught pair, the
trace held back) and `teach-stage7.png` (stage 7 with "added live") in that folder.

## The comparison page (`comparison.spec.ts`, `crossed.spec.ts`, `cases.spec.ts`)

The comparison specs open `?compare=1` directly and test the saved comparison data: every crossed choice, every
factual control, the earlier experiment, the sixteen sentence pairs, recovery from invalid URL
choices and narrow screens. Two tests follow the page's links: the two "Watch the … request" links
point to `?fixture=refund-calm&autorun=1` and `?fixture=refund-upset&autorun=1`, and a third test
clicks each one and checks that the recorded question is in the input and stage 1 plays. The
"Animated demo" link leads to the flow's start page, whose only link is the contact link.

## Hot updates

Other builders edit `src/` while tests run. A Vite hot update would swap modules or reload the page
mid-test and restart the autorun from stage 1. The guarded pages route the Vite WebSocket and hold
back `update`, `full-reload`, `prune` and `error` messages, so each page keeps the code it loaded;
held updates are listed when a test fails on a console error.

## Removed with the old app

The specs for the old two-mode app are gone: the smoke tests (rail, panels, presets, thread, the
live `/api/generate` run), the hosted assistant page, the recorded-only static build, model
details, the retrieval dialog, the small model's prompt roles, the compact small-model run and the
frame-capture harness (`capture.spec.ts`, Full mode on `refund-frustrated`). Their package scripts
went with them: `npm run capture` and `npm run build:static` no longer exist, and `npm run test:e2e`
(the same as `npx playwright test`) is the only test script. `e2e/artifacts/` (gitignored) still
holds that harness's old frames.
