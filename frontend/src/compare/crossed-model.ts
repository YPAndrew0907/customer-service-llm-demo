import data from "./crossed.json" with { type: "json" };

export { data };
export const ATTITUDES = { positive: "love", negative: "hate" } as const;
export type Attitude = keyof typeof ATTITUDES;
export type Choices = { topicA: string; attitudeA: Attitude; topicB: string; attitudeB: Attitude; controlTopic: string };
export type Pair = (typeof data.pairs)[number];
export type Sample = (typeof data.samples)[number];
export const DEFAULT_CHOICES: Choices = { topicA: "dessert", attitudeA: "positive", topicB: "dessert", attitudeB: "negative", controlTopic: "dessert" };
export const mainPairs = data.pairs.filter((pair) => pair.kind === "main");
export const controlPairs = data.pairs.filter((pair) => pair.kind === "control");
const mainIndex = new Map(mainPairs.map((pair) => [[pair.topic_a, pair.attitude_a, pair.topic_b, pair.attitude_b].join("/"), pair]));
const controlIndex = new Map(controlPairs.map((pair) => [[pair.topic_a, pair.attitude_a, pair.topic_b].join("/"), pair]));
const sampleIndex = new Map(data.samples.map((sample) => [sample.sample_id, sample]));

export function readChoices(search: string): Choices {
  const params = new URLSearchParams(search);
  const topic = (key: "topicA" | "topicB" | "controlTopic") => {
    const value = params.get(key);
    return data.topics.some((item) => item.key === value) ? value! : DEFAULT_CHOICES[key];
  };
  const attitude = (key: "attitudeA" | "attitudeB"): Attitude => {
    const value = params.get(key);
    return value === "positive" || value === "negative" ? value : DEFAULT_CHOICES[key];
  };
  return { topicA: topic("topicA"), attitudeA: attitude("attitudeA"), topicB: topic("topicB"), attitudeB: attitude("attitudeB"), controlTopic: topic("controlTopic") };
}

export function choicesQuery(choices: Choices): string {
  const params = new URLSearchParams({ compare: "1", ...choices });
  return `?${params}`;
}

export function mainPair(choices: Choices): Pair {
  const pair = mainIndex.get([choices.topicA, choices.attitudeA, choices.topicB, choices.attitudeB].join("/"));
  if (!pair) throw new Error("The selected main pair is missing from the frozen experiment");
  return pair;
}

export function controlPair(choices: Choices): Pair {
  const pair = controlIndex.get([choices.topicA, choices.attitudeA, choices.controlTopic].join("/"));
  if (!pair) throw new Error("The selected control pair is missing from the frozen experiment");
  return pair;
}

export function sampleById(id: string): Sample {
  const sample = sampleIndex.get(id);
  if (!sample) throw new Error(`Missing saved sample ${id}`);
  return sample;
}

export function condition(pair: Pair): string {
  const topic = pair.topic_a === pair.topic_b ? "Same topic" : "Different topic";
  const attitude = pair.attitude_a === pair.attitude_b ? "same attitude" : "opposite attitude";
  return `${topic} · ${pair.kind === "main" ? attitude : "no attitude stated in B"}`;
}

export const percent = (value: number) => `${(value * 100).toFixed(1)}%`;
export const cosine = (value: number) => value.toFixed(3).replace("-", "−");
