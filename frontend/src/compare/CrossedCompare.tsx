import { useEffect, useState } from "react";
import recordings from "./comparisons.json";
import { ATTITUDES, choicesQuery, condition, controlPair, cosine, data, mainPair, mainPairs, percent, readChoices, sampleById } from "./crossed-model";
import type { Attitude, Choices, Pair } from "./crossed-model";
import "./Compare.css";
import "./CrossedCompare.css";

const VECTOR_ROWS = [
  { key: "minilm", name: "MiniLM", description: "Sentence vector" },
  { key: "siebert", name: "SiEBERT", description: "Vectors inside a sentiment model" },
] as const;

function Cosines({ pair, testId }: { pair: Pair; testId: string }) {
  return <table className="comparison-table crossed-cosines" data-testid={testId}>
    <thead><tr><th scope="col">Model / vector</th><th scope="col" className="number">A ↔ B</th></tr></thead>
    <tbody>{VECTOR_ROWS.map((row) => <tr key={row.key}>
      <th scope="row"><strong>{row.name}</strong><span className="model-purpose">{row.description}</span></th>
      <td className="number similarity-value" data-testid={`${testId}-${row.key}`}>{cosine(pair.cosines[row.key])}</td>
    </tr>)}</tbody>
  </table>;
}

function NativeScores({ pair, testId }: { pair: Pair; testId: string }) {
  return <p className="crossed-native" data-testid={testId}>
    <span>SiEBERT positive probability</span>{" — "}
    <span className="native-value">A: <span data-testid={`${testId}-a`}>{percent(sampleById(pair.sample_a).sentiment.positive.probability)}</span></span>{" · "}
    <span className="native-value">B: <span data-testid={`${testId}-b`}>{percent(sampleById(pair.sample_b).sentiment.positive.probability)}</span></span>
  </p>;
}

export default function CrossedCompare() {
  const [choices, setChoices] = useState(() => readChoices(window.location.search));
  const pair = mainPair(choices);
  const control = controlPair(choices);
  useEffect(() => { window.history.replaceState(null, "", `${window.location.pathname}${choicesQuery(choices)}`); }, [choices]);
  function choose(change: Partial<Choices>) { setChoices((current) => ({ ...current, ...change })); }
  const attitudeOptions = Object.entries(ATTITUDES).map(([value, word]) => <option key={value} value={value}>{word}</option>);
  const nativeRows = [{ name: "A", sample: sampleById(pair.sample_a) }, { name: "B", sample: sampleById(pair.sample_b) }, { name: "Control B", sample: sampleById(control.sample_b) }];
  return <main className="comparison-page crossed-page">
    <header className="comparison-header">
      <a href="./">← Animated demo</a>
      <span className="comparison-recorded">{mainPairs.length} topic/attitude pairs</span>
    </header>
    <div className="crossed-title">
      <h1>Change the topic or attitude</h1>
      <a href="?compare=1&amp;experiment=cases">See 16 teaching pairs</a>
    </div>
    <section className="crossed-pair" aria-label="The two sentences" data-testid="compare-pair" data-pair-id={pair.pair_id}>
      <div className="crossed-sentence" role="group" aria-label={pair.text_a} data-testid="sentence-a" data-text={pair.text_a}>
        <span className="sentence-letter">Sentence A</span>
        <div className="crossed-words">
          <span>I</span>{" "}
          <select aria-label="Sentence A attitude" value={choices.attitudeA} onChange={(event) => choose({ attitudeA: event.target.value as Attitude })}>{attitudeOptions}</select>{" "}
          <select aria-label="Sentence A topic" value={choices.topicA} onChange={(event) => choose({ topicA: event.target.value })}>{data.topics.map((topic) => <option key={topic.key} value={topic.key}>{topic.subject}</option>)}</select>
        </div>
      </div>
      <div className="crossed-sentence" role="group" aria-label={pair.text_b} data-testid="sentence-b" data-text={pair.text_b}>
        <span className="sentence-letter">Sentence B</span>
        <div className="crossed-words">
          <select aria-label="Sentence B topic" value={choices.topicB} onChange={(event) => choose({ topicB: event.target.value })}>{data.topics.map((topic) => <option key={topic.key} value={topic.key}>{topic.capital}</option>)}</select>{" "}
          <span>is something I</span>{" "}
          <select aria-label="Sentence B attitude" value={choices.attitudeB} onChange={(event) => choose({ attitudeB: event.target.value as Attitude })}>{attitudeOptions}</select>
        </div>
      </div>
    </section>
    <p className="comparison-change-note" data-testid="pair-condition">{condition(pair)}</p>
    <section className="crossed-results" aria-labelledby="crossed-cosine-heading">
      <h2 id="crossed-cosine-heading">Vector cosine · A ↔ B</h2>
      <Cosines pair={pair} testId="compare-similarities" />
      <NativeScores pair={pair} testId="compare-positive" />
      <p className="comparison-definition">Vectors are lists of numbers. −1: opposite directions · 0: perpendicular · 1: same direction. Cosine is not accuracy.</p>
      <p className="comparison-scope">Saved scores for this pair.</p>
    </section>

    <details className="comparison-details crossed-details" data-testid="neutral-controls">
      <summary>Neutral controls</summary>
      <p>No attitude is stated in these facts. SiEBERT has only positive and negative labels, with no neutral output.</p>
      <label className="control-choice">Fact topic <select aria-label="Control topic" value={choices.controlTopic} onChange={(event) => choose({ controlTopic: event.target.value })}>{data.topics.map((topic) => <option key={topic.key} value={topic.key}>{topic.capital}</option>)}</select></label>
      <div className="control-pair" data-testid="control-pair" data-pair-id={control.pair_id}>
        <p><span className="sentence-letter">A · current anchor</span><span className="control-text" data-testid="control-a">{control.text_a}</span></p>
        <p><span className="sentence-letter">B · factual control</span><span className="control-text" data-testid="control-b">{control.text_b}</span></p>
      </div>
      <p className="comparison-change-note">{condition(control)}</p>
      <Cosines pair={control} testId="control-similarities" />
      <NativeScores pair={control} testId="control-positive" />
      <p>These are model outputs, not evidence of an attitude in the fact. A fact need not receive a zero cosine or a 50% probability.</p>
    </details>

    <details className="comparison-details support-example" id="refund-example">
      <summary>See it in a reply: same facts, different tone</summary>
      <p>Similarity selects facts; the highest emotion score selects our hand-written tone rule.</p>
      <div className="support-facts"><h3>The same facts supplied to both replies</h3><p>{recordings.support[0].answer}</p></div>
      <div className="support-pair">
        {recordings.support.map((run, index) => <article key={run.id}>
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
      <p className="comparison-caution">Each FAQ cosine compares a request with its closest FAQ question. Our rule uses the highest emotion score even below 50%; anger at {percent(recordings.support[1].topEmotion.p)} is tentative. The reply model can still make mistakes.</p>
      <p className="comparison-caution">Separate replay: other models, not MiniLM/SiEBERT.<br />Word vectors → facts; GoEmotions → tone; language model → reply.</p>
    </details>

    <footer className="comparison-footer">
      <details className="comparison-details" data-testid="crossed-methods">
        <summary>Methods, labels &amp; sources</summary>
        <h3>Saved experiment · {data.date}</h3>
        <p>The 100 main pairs cross five topics and two attitudes in each sentence template, using 20 unique opinion texts. Ten anchors also pair with five facts, giving 50 controls and 25 unique texts in total. Changing a word selects saved results; it does not run a model.</p>
        <p>The four main groups contain 10 same-topic/same-attitude, 10 same-topic/opposite-attitude, 40 different-topic/same-attitude, and 40 different-topic/opposite-attitude pairs. Group summaries are included in the data download. Reused sentences are not independent examples.</p>
        <h3>Two different vector methods</h3>
        <p>MiniLM uses its author-supported 384-number sentence vector: average the final token states covered by the attention mask, including non-padding special tokens, then L2-normalize.</p>
        <p>SiEBERT is a sentiment classifier. Its 1,024-number final contextual first-token vector (CLS) is an internal diagnostic, not a validated general sentence embedding. The vector choice and default example were fixed before this run; the saved secondary head representation is not used here.</p>
        <p>Both representations can encode topic and attitude. These five hand-written topics illustrate their behavior, not general understanding or model accuracy. Architecture, size, data, training objective and extraction differ, so the results do not isolate a causal effect of training goal. The design follows earlier exploration; it is not an untouched held-out benchmark.</p>
        <h3>Native SiEBERT probabilities</h3>
        <p>These are separate classifier outputs for each sentence, not cosine coordinates or guaranteed truths. The binary softmax gives positive and negative probabilities, with no neutral class. Facts are unscored controls.</p>
        <table className="comparison-table native-labels" data-testid="native-labels">
          <thead><tr><th scope="col">Current sentence</th><th scope="col" className="number">Positive</th><th scope="col" className="number">Negative</th></tr></thead>
          <tbody>{nativeRows.map(({ name, sample }) => <tr key={name}>
            <th scope="row"><strong>{name}</strong><span className="model-purpose">{sample.text}</span></th>
            <td className="number">{percent(sample.sentiment.positive.probability)}</td>
            <td className="number">{percent(sample.sentiment.negative.probability)}</td>
          </tr>)}</tbody>
        </table>
        <h3>Refund recordings</h3>
        <p>The recorded demo averages input word vectors for its FAQ comparison. RoBERTa GoEmotions scores emotions; Qwen writes replies. The public live demo uses smaller models, so its numbers and replies can differ.</p>
        <h3>Sources and frozen revisions</h3>
        <ul>{data.models.map((model) => <li key={model.key}><a href={`https://huggingface.co/${model.repo}/tree/${model.revision}`} target="_blank" rel="noreferrer">{model.display}</a><span className="model-source">{model.repo} · {model.revision}</span></li>)}</ul>
        <p>Protocol SHA-256: <span className="model-source">{data.sourceSha256["protocol.json"]}</span></p>
        <p>The download includes all 150 primary pairs, both native probabilities and logits for all 25 texts, extraction definitions, frozen model-file hashes and source hashes.</p>
        <a href={`data:application/json;charset=utf-8,${encodeURIComponent(JSON.stringify(data, null, 2))}`} download="capstone-crossed-comparisons.json">Download data and provenance</a>
        <p><a href="?compare=1&amp;experiment=earlier">More comparisons: earlier experiment</a></p>
      </details>
    </footer>
  </main>;
}
