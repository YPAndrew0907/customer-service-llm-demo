export type ActualPair = {
  pair_id: string;
  section: string;
  text_a: string;
  text_b: string;
  purpose: string;
  sample_a: string;
  sample_b: string;
  cosines: { minilm: number; siebert: number };
  native_sentiment: {
    a: Record<string, unknown> & { sample_id: string; text: string; positive: number; negative: number };
    b: Record<string, unknown> & { sample_id: string; text: string; positive: number; negative: number };
  };
};

// Supplied only by the exporter after its completion, independent-audit and source checks pass.
export type VerifiedActualPairs = {
  protocol_sha256: string;
  sections: { id: string; title: string; pair_ids: string[] }[];
  pairs: ActualPair[];
  models: { key: string; display: string; repo: string; revision: string; dimension: number }[];
  n_pairs: number;
  n_unique_texts: number;
  rows_are_individual_pair_scores: boolean;
  no_averages: boolean;
  sourceSha256: Record<string, string>;
  protocol: Record<string, unknown>;
  verification: { completion_file: string; audit_file: string; protocol_sha256: string };
};
