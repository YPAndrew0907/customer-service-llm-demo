import type { VerifiedActualPairs } from "./actual-pairs-types";
import "./Compare.css";
import "./SentencePairs.css";

const cosine = (value: number) => value.toFixed(3).replace("-", "−");

// Data is exported only after the source completion and independent audit gates pass.
export default function SentencePairs({ data }: { data: VerifiedActualPairs }) {
  const pairs = new Map(data.pairs.map((pair) => [pair.pair_id, pair]));
  return <main className="comparison-page cases-page">
    <header className="comparison-header">
      <a href="?compare=1">← Interactive comparison</a>
      <span className="comparison-recorded">{data.n_pairs} teaching pairs</span>
    </header>
    <h1 id="cases-heading">Sentence pairs</h1>
    <p className="case-rounding">Cosines rounded to 3 decimals.</p>
    <table className="case-table" aria-labelledby="cases-heading" role="table" data-testid="case-table">
      <colgroup><col className="case-sentence-col" /><col className="case-sentence-col" /><col className="case-number-col" /><col className="case-number-col" /></colgroup>
      <thead role="rowgroup"><tr role="row">
        <th id="case-head-a" className="case-a-header" scope="col" role="columnheader"><span className="case-desktop-heading">Sentence A</span><span className="case-mobile-heading">Sentences A / B</span></th>
        <th id="case-head-b" className="case-b-header" scope="col" role="columnheader">Sentence B</th>
        <th id="case-head-minilm" className="case-number" scope="col" role="columnheader">MiniLM<span className="case-measure">Cosine</span><span className="case-vector-kind">Sentence vector</span></th>
        <th id="case-head-siebert" className="case-number" scope="col" role="columnheader">SiEBERT<span className="case-measure">Cosine</span><span className="case-vector-kind">Vectors inside a sentiment model</span></th>
      </tr></thead>
      {data.sections.map((section) => <tbody key={section.id} role="rowgroup" aria-labelledby={`case-section-${section.id}`}>
        <tr className="case-section" role="row"><th id={`case-section-${section.id}`} colSpan={4} scope="rowgroup" role="rowheader">{section.title}</th></tr>
        {section.pair_ids.map((id) => {
          const pair = pairs.get(id)!;
          return <tr className="case-data-row" key={id} role="row" data-testid={`case-row-${id}`} data-pair-id={id}>
            <td className="case-a" headers="case-head-a" role="cell" data-testid={`case-a-${id}`}>{pair.text_a}</td>
            <td className="case-b" headers="case-head-b" role="cell" data-testid={`case-b-${id}`}>{pair.text_b}</td>
            <td className="case-number case-minilm" headers="case-head-minilm" role="cell" data-testid={`case-minilm-${id}`}>{cosine(pair.cosines.minilm)}</td>
            <td className="case-number case-siebert" headers="case-head-siebert" role="cell" data-testid={`case-siebert-${id}`}>{cosine(pair.cosines.siebert)}</td>
          </tr>;
        })}
      </tbody>)}
    </table>
    <p className="comparison-caution">Negative cosine need not mean opposite feelings.</p>
    <footer className="comparison-footer">
      <details className="comparison-details" data-testid="case-methods">
        <summary>Methods &amp; sources</summary>
        <p>Each row shows one saved sentence pair, not an average. The {data.n_pairs} pairs reuse {data.n_unique_texts} unique texts. The sentences, order and vector methods were frozen before this run.</p>
        <p>MiniLM uses its author-supported 384-number sentence vector: attention-mask mean pooling of final token states, including non-padding special tokens, followed by L2 normalization.</p>
        <p>SiEBERT is a sentiment classifier. Its 1,024-number final contextual first-token vector (CLS) is an internal diagnostic, not a validated general sentence embedding. The secondary classifier-head representation is not used in this table.</p>
        <p>Cosine describes vector directions: −1 is opposite, 0 is perpendicular and 1 is the same direction. A negative value need not mean exactly opposite vectors. Cosine is not accuracy or proof of understanding; neither model measures only topic or only feeling.</p>
        <p>SiEBERT has positive and negative output classes, with no neutral class. Facts and ambiguous negations are excluded from correctness scoring. The download preserves both native classifier probabilities and the supplied correctness fields separately from cosine.</p>
        <p>These hand-written examples are descriptive. Model size, data, architecture, training objective and extraction differ, so they do not isolate a causal effect of training goal.</p>
        <ul>{data.models.map((model) => <li key={model.key}><a href={`https://huggingface.co/${model.repo}/tree/${model.revision}`} target="_blank" rel="noreferrer">{model.display}</a><span className="model-source">{model.repo} · {model.revision}</span></li>)}</ul>
        <p>Original protocol SHA-256 (local paths shortened in this download): <span className="model-source">{data.protocol_sha256}</span></p>
        <dl className="case-source-hashes">{Object.entries(data.sourceSha256).map(([name, hash]) => <div key={name}><dt>{name}</dt><dd>{hash}</dd></div>)}</dl>
        <a href={`data:application/json;charset=utf-8,${encodeURIComponent(JSON.stringify(data, null, 2))}`} download="capstone-sentence-pairs.json">Download the 16 pairs and provenance</a>
      </details>
    </footer>
  </main>;
}
