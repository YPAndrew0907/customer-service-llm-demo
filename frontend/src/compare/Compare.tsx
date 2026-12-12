import CrossedCompare from "./CrossedCompare";
import EarlierCompare from "./EarlierCompare";
import SentencePairs from "./SentencePairs";
import actualPairs from "./actual-pairs.json";

export default function Compare() {
  const experiment = new URLSearchParams(window.location.search).get("experiment");
  if (experiment === "cases") return <SentencePairs data={actualPairs} />;
  return experiment === "earlier" ? <EarlierCompare /> : <CrossedCompare />;
}
