import { useState } from "react";
import source from "./comparisons.json";
import "./Compare.css";

type Scores = Record<string, number>;
type Comparison = {
  id: string; topic: string; scenario: string; a: string; b: string;
  similarities: Record<string, number>;
  classifications: Record<string, { a: Scores; b: Scores }>;
};
const cases: Comparison[] = source.cases;
const TOPICS: Record<string, string> = { dessert: "Dessert", film: "Film", service: "Service", music: "Music", books: "Books" };
const CHANGES: Record<string, string> = {
  positive_paraphrase: "Reword it", direct_negation: "Add “not”",
  love_hate: "Change love to hate", unrelated_topic: "Change the topic",
};
const NOTES: Record<string, string> = {
  positive_paraphrase: "Same favorable preference, different wording.",
  direct_negation: "“Not like” does not necessarily mean “hate”.",
  love_hate: "Same subject, opposing feelings.",
  unrelated_topic: "A different topic, not an opposite feeling.",
};
const SENTENCE_MODELS = [
  { key: "minilm", name: "MiniLM", shortDetail: "General sentence model", detail: "General sentence model" },
  { key: "senticse", name: "SentiCSE", shortDetail: "Adapted for sentiment", detail: "Sentence model adapted for sentiment" },
];
const LABEL_ROWS = [
  { model: "twitter_sentiment", name: "Twitter sentiment", label: "positive", display: "Positive" },
  { model: "yelp", name: "Yelp sentiment", label: "positive", display: "Positive" },
  { model: "go_emotions", name: "GoEmotions", label: "love", display: "Love" },
  { model: "go_emotions", name: "GoEmotions", label: "disapproval", display: "Disapproval" },
];
const percent = (value: number) => `${(value * 100).toFixed(1)}%`;
const cosine = (value: number) => value.toFixed(3).replace("-", "−");

function startValue(key: string, options: Record<string, string>, fallback: string) {
  const requested = new URLSearchParams(window.location.search).get(key);
  return requested && Object.hasOwn(options, requested) ? requested : fallback;
}

export default function EarlierCompare() {
  const [topic, setTopic] = useState(() => startValue("topic", TOPICS, "dessert"));
  const [change, setChange] = useState(() => startValue("change", CHANGES, "direct_negation"));
  const selected = cases.find((item) => item.topic === topic && item.scenario === change)!;
  function choose(nextTopic: string, nextChange: string) {
    setTopic(nextTopic); setChange(nextChange);
    const params = new URLSearchParams(window.location.search);
    params.set("compare", "1"); params.set("topic", nextTopic); params.set("change", nextChange);
    window.history.replaceState(null, "", `${window.location.pathname}?${params}`);
  }
  return <main className="comparison-page">
    <header className="comparison-header">
      <a href="?compare=1" className="comparison-back">← Crossed experiment</a>
      <span className="comparison-recorded">{cases.length} saved pairs</span>
    </header>
    <div className="comparison-toolbar">
      <div className="comparison-intro">
        <h1>Earlier comparisons</h1>
        <p>Similarity and feeling answer different questions.</p>
      </div>
      <div className="comparison-selectors">
        <label>Topic<select value={topic} onChange={(event) => choose(event.target.value, change)} data-testid="compare-topic">
          {Object.entries(TOPICS).map(([value, title]) => <option key={value} value={value}>{title}</option>)}
        </select></label>
        <label>Wording change<select value={change} onChange={(event) => choose(topic, event.target.value)} data-testid="compare-change">
          {Object.entries(CHANGES).map(([value, title]) => <option key={value} value={value}>{title}</option>)}
        </select></label>
      </div>
    </div>
    <section className="comparison-pair" aria-label="The two sentences" data-testid="compare-pair">
      <div><span className="sentence-letter">Sentence A</span><p>{selected.a}</p></div>
      <div><span className="sentence-letter">Sentence B</span><p>{selected.b}</p></div>
    </section>
    <p className="comparison-change-note">{NOTES[change]}</p>
    <div className="comparison-results" key={selected.id}>
      <section aria-labelledby="similarity-heading">
        <h2 id="similarity-heading">Similarity</h2>
        <p className="comparison-explanation">One cosine compares the vectors for A and B.</p>
        <table className="comparison-table" data-testid="compare-similarities">
          <thead><tr><th scope="col">Sentence model</th><th scope="col" className="number">A ↔ B</th></tr></thead>
          <tbody>{SENTENCE_MODELS.map((model) => <tr key={model.key}>
            <th scope="row"><strong>{model.name}</strong><span className="model-purpose">{model.shortDetail}</span></th>
            <td className="number similarity-value">{cosine(selected.similarities[model.key])}</td>
          </tr>)}</tbody>
        </table>
        <p className="comparison-definition">Vectors are lists of numbers. Cosine ranges from −1 to 1; higher means closer directions.</p>
        <p className="comparison-caution">Cosine is not accuracy.</p>
      </section>
      <section aria-labelledby="labels-heading">
        <h2 id="labels-heading">Sentiment &amp; emotion</h2>
        <p className="comparison-explanation">Each model scores A and B separately.</p>
        <table className="comparison-table label-table" data-testid="compare-labels">
          <thead><tr><th scope="col">Model / label</th><th scope="col" className="number">A</th><th scope="col" className="number">B</th></tr></thead>
          <tbody>{LABEL_ROWS.map((row) => <tr key={`${row.model}-${row.label}`}>
            <th scope="row"><strong>{row.display}</strong><span className="model-purpose">{row.name}</span></th>
            <td className="number">{percent(selected.classifications[row.model].a[row.label])}</td>
            <td className="number">{percent(selected.classifications[row.model].b[row.label])}</td>
          </tr>)}</tbody>
        </table>
        <p className="comparison-caution">Model probabilities. GoEmotions labels can overlap.</p>
      </section>
    </div>
    <p className="comparison-scope">Individual pairs from the earlier five-topic experiment.</p>

    <details className="comparison-details support-example" id="refund-example">
      <summary>See it in a reply: same facts, different tone</summary>
      <p>Similarity selects facts; the highest emotion score selects our hand-written tone rule.</p>
      <div className="support-facts"><h3>The same facts supplied to both replies</h3><p>{source.support[0].answer}</p></div>
      <div className="support-pair">
        {source.support.map((run, index) => <article key={run.id}>
          <h3>{index === 0 ? "Calm request" : "Frustrated request"}</h3>
          <p className="support-request">{run.text}</p>
          <dl>
            <dt>Closest FAQ question</dt><dd>{run.question}</dd>
            <dt>Cosine with that FAQ question</dt><dd className="number">{cosine(run.cosine)}</dd>
            <dt>Highest emotion score</dt><dd>{run.topEmotion.label} · {percent(run.topEmotion.p)}</dd>
            <dt>Our tone instruction</dt><dd>{run.tone.text}</dd>
          </dl>
          <a className="watch-recording" href={`?fixture=${index === 0 ? "refund-calm" : "refund-upset"}&autorun=1`}>Watch the {index === 0 ? "calm" : "frustrated"} request →</a>
        </article>)}
      </div>
      <p className="comparison-caution">Each FAQ cosine compares a request with its closest FAQ question. Our rule uses the highest emotion score even below 50%; anger at {percent(source.support[1].topEmotion.p)} is tentative. The reply model can still make mistakes.</p>
      <p className="comparison-caution">The refund recordings use a different retrieval method and add a reply model.</p>
    </details>
    <footer className="comparison-footer">
      <details className="comparison-details"><summary>Methods, labels &amp; sources</summary>
        <h3>Saved experiment · {source.date}</h3>
        <p>These {cases.length} saved pairs cover four wording changes across five topics, without added surrounding text. Selecting an example does not run a model. This small, hand-written classroom set is not a representative test of language understanding. Values are rounded for display.</p>
        <h3>Sentence vectors</h3>
        <p>{SENTENCE_MODELS.map((model) => `${model.name}: ${model.detail.toLowerCase()}`).join(". ")}.</p>
        <p>Both models use their authors’ sentence-vector methods. MiniLM averages contextual token vectors and normalizes the result. SentiCSE uses its trained sentence output. Each cosine compares two vectors from the same model.</p>
        <p>A high cosine can coexist with a change in feeling; it does not measure understanding. The models differ in training data, size, and method, so these results do not isolate the effect of training goal.</p>
        <h3>Label probabilities</h3>
        <p>Separate classifiers score each sentence. These are model probabilities, not guaranteed truths. GoEmotions scores its labels independently, so they need not add to 100%.</p>
        <div className="all-labels-grid">
          {[["twitter_sentiment", "Twitter sentiment"], ["yelp", "Yelp sentiment"], ["go_emotions", "GoEmotions"]].map(([model, name]) => <section key={model} className="all-labels">
            <h4>{name}</h4>
            <table className="comparison-table"><thead><tr><th scope="col">Label</th><th scope="col" className="number">A</th><th scope="col" className="number">B</th></tr></thead>
              <tbody>{Object.keys(selected.classifications[model].a).map((label) => <tr key={label}><th scope="row">{label}</th><td className="number">{percent(selected.classifications[model].a[label])}</td><td className="number">{percent(selected.classifications[model].b[label])}</td></tr>)}</tbody>
            </table>
          </section>)}
        </div>
        <h3>Refund recordings</h3>
        <p>The recorded demo averages input word vectors for its FAQ comparison. RoBERTa GoEmotions scores emotions; Qwen writes replies. The public live demo uses smaller models, so its numbers and replies can differ.</p>
        <h3>Sources</h3>
        <ul>{source.models.map((model) => <li key={model.key}><a href={model.sources[0].url} target="_blank" rel="noreferrer">{model.name}</a><span className="model-source">{model.repo}</span></li>)}</ul>
        <p>Data: {source.source}. Each value comes from the saved run at the model revision linked above.</p>
        <a href={`data:application/json;charset=utf-8,${encodeURIComponent(JSON.stringify(source, null, 2))}`} download="capstone-sentence-comparisons.json">Download the displayed data and source hashes</a>
      </details>
    </footer>
  </main>;
}
