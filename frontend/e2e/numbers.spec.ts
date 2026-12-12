import {
  expect,
  fixtureUrl,
  installNumberSampler,
  type NumberSample,
  readNumberSamples,
  readStageLog,
  recording,
  describeLog,
  sleep,
  STAGES,
  test,
  waitForEnd,
} from "./helpers";

// Cosines on screen: every cosine that stages 3, 6 and 7 of keyboard-refund show has exactly 3 decimals,
// and one FAQ entry shows the same digits wherever it appears (stage 3's list, stage 6's sources and user
// message, stage 7's used and closest entry and recap), which are the digits the prompt event sent
// ("[n] (cosine 0.773) Q: ...").

const STAGES_WITH_COSINES = ["similar", "prompt", "reply"] as const;
const stageNo = (id: string) => STAGES.find((s) => s.id === id)?.n ?? "?";

test("keyboard-refund: every cosine in stages 3, 6 and 7 has 3 decimals and the same digits for the same entry", async ({ page, request }) => {
  test.setTimeout(360_000);
  const rec = await recording(request, "keyboard-refund");
  const refs = rec.trace.similarity.references;
  const cands = rec.prompt.candidates;
  expect(cands.length, "the recording sends entries").toBeGreaterThan(3);
  expect(rec.done?.used_faq, "the recording used entry 4").toBe(4);

  // the digits each entry carries: for a sent entry, the "(cosine x.xxx)" of the user message as sent;
  // for a stored question that was not sent, its trace cosine to 3 decimals
  const digits = new Map<string, string>(); // id -> "0.773"
  const label = new Map<string, string>(); // id -> how failure messages name it
  for (const r of refs) {
    digits.set(r.id, r.cos.toFixed(3));
    label.set(r.id, `"${r.text}"`);
  }
  for (const c of cands) {
    const sent = new RegExp(String.raw`\n\[${c.n}\] \(cosine (\d\.\d{3})\) Q: `).exec(rec.prompt.user);
    expect(sent, `the user message as sent carries entry ${c.n}'s cosine with 3 decimals`).toBeTruthy();
    const ref = refs.find((r) => r.id === c.id);
    if (ref) expect(sent![1], `entry ${c.n}: the sent digits are the trace cosine ${ref.cos} to 3 decimals`).toBe(ref.cos.toFixed(3));
    expect(sent![1], `entry ${c.n}: the sent digits are the candidate cosine ${c.cos}`).toBe(c.cos.toFixed(3));
    digits.set(c.id, sent![1]);
    label.set(c.id, `entry ${c.n} "${c.text}"`);
  }
  const best = refs[0];
  expect(cands[0].id, "entry 1 is the closest stored question").toBe(best.id);

  // every cosine of the recording, at full precision: a number on screen that rounds one of these at its
  // own number of decimals is taken for a cosine
  const cosines = [...refs.map((r) => r.cos), ...cands.map((c) => c.cos), rec.prompt.best_cosine];
  const asPrinted = new Set(cosines.map((c) => c.toFixed(3)));
  const looksLikeCosine = (token: string) => {
    const decimals = token.split(".")[1].length;
    const v = Number(token.replace("−", "-"));
    return cosines.some((c) => Math.abs(v - c) <= 0.5 * 10 ** -decimals + 1e-9);
  };

  // the entry a cosine belongs to, from its row: "[n]" or "entry n" (a sent entry), the word "best" or
  // "Here it is" (the closest), or a stored question, whole or cut with "…"
  const byQuestion = (row: string): string[] => {
    const ids = new Set<string>();
    for (const x of [...refs, ...cands]) {
      const t = x.text;
      if (row.includes(t)) ids.add(x.id);
      else {
        for (let k = t.length - 1; k >= 15; k--) {
          if (row.includes(`${t.slice(0, k).trimEnd()}…`)) { ids.add(x.id); break; }
        }
      }
    }
    return [...ids];
  };
  const entryOf = (row: string): string | null => {
    const n = /\[(\d+)\]/.exec(row)?.[1] ?? /\bentry\s+(\d+)\b/i.exec(row)?.[1];
    if (n) return cands.find((c) => c.n === Number(n))?.id ?? null;
    if (/\bbest\b|\bHere it is\b/i.test(row)) return best.id;
    const ids = byQuestion(row);
    return ids.length === 1 ? ids[0] : null;
  };

  await installNumberSampler(page, STAGES_WITH_COSINES);
  await page.goto(fixtureUrl("keyboard-refund", { stage: "similar", speed: 2 }));
  await waitForEnd(page);
  await sleep(800);
  const log = await readStageLog(page);
  for (const st of STAGES_WITH_COSINES) expect(log.some((e) => e.stage === st), `stage ${st} played: ${describeLog(log)}`).toBe(true);
  const samples: NumberSample[] = await readNumberSamples(page);

  const problems: string[] = [];
  const seen = new Map<string, Map<string, Set<string>>>(); // id -> digits -> stages
  const identified = new Map<string, Set<string>>(); // stage -> ids
  const cosineCount = new Map<string, number>();
  for (const s of samples) {
    if (!looksLikeCosine(s.token)) continue;
    cosineCount.set(s.stage, (cosineCount.get(s.stage) ?? 0) + 1);
    const where = `stage ${stageNo(s.stage)} (${s.stage}), row "${s.row.slice(0, 160)}"`;
    if (!/^\d+\.\d{3}$/.test(s.token)) {
      problems.push(`${where}: cosine ${s.token} does not have exactly 3 decimals`);
      continue;
    }
    if (!asPrinted.has(s.token)) {
      problems.push(`${where}: ${s.token} is no recorded cosine rounded to 3 decimals`);
      continue;
    }
    if (!s.stable) continue; // in flight: its row is wherever it passes
    const id = entryOf(s.row);
    if (!id) continue;
    if (s.token !== digits.get(id)) problems.push(`${where}: ${label.get(id)} shows ${s.token}, expected ${digits.get(id)}`);
    if (!seen.has(id)) seen.set(id, new Map());
    const byDigits = seen.get(id)!;
    if (!byDigits.has(s.token)) byDigits.set(s.token, new Set());
    byDigits.get(s.token)!.add(s.stage);
    if (!identified.has(s.stage)) identified.set(s.stage, new Set());
    identified.get(s.stage)!.add(id);
  }
  for (const [id, byDigits] of seen) {
    if (byDigits.size > 1) {
      problems.push(`${label.get(id)} shows different digits: ${[...byDigits].map(([d, st]) => `${d} in ${[...st].join(", ")}`).join("; ")}`);
    }
  }
  expect(problems, `cosines on screen\n${problems.join("\n")}`).toEqual([]);

  // the sampler saw the places the cosines are shown, per entry
  const sawIn = (stage: string, ids: string[], what: string) => {
    const got = identified.get(stage) ?? new Set<string>();
    const missing = ids.filter((id) => !got.has(id));
    expect(missing.map((id) => label.get(id)), `stage ${stageNo(stage)} shows the cosine of ${what}; identified: ${[...got].map((id) => label.get(id)).join(", ")}`).toEqual([]);
  };
  for (const st of STAGES_WITH_COSINES) expect(cosineCount.get(st) ?? 0, `stage ${stageNo(st)} shows cosines`).toBeGreaterThan(0);
  sawIn("similar", refs.slice(0, 3).map((r) => r.id), "the 3 closest stored questions");
  sawIn("prompt", cands.slice(0, 3).map((c) => c.id), "entries 1 to 3");
  const used = cands.find((c) => c.n === rec.done!.used_faq)!;
  sawIn("reply", [used.id, cands[0].id], `the used entry ${used.n} and the closest entry 1`);
});
