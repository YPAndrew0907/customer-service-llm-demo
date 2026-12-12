// Source of truth for the backend -> frontend contract. Mirrors backend/llmdemo/trace.py
// and backend/llmdemo/generate.py. See docs/TRACE_SCHEMA.md for the prose version.

export interface VecPreview {
  first: number[]; // leading components (dims_shown of them)
  norm: number;    // Euclidean norm of the full vector
}
export interface VecFull extends VecPreview {
  full: number[];  // all components, with the dimension reported by the run
}

export interface TokenInfo {
  index: number;          // position in the sequence, 0-based (0 is <s>)
  id: number;             // vocabulary id
  piece: string;          // raw byte-level BPE piece, e.g. "Ġlove"
  text: string;           // decoded text without the leading space, e.g. "love"
  leading_space: boolean; // piece began with Ġ (word boundary)
  is_special: boolean;    // <s>, </s>, <pad>, <unk>
  position_id: number;    // RoBERTa position id; first real token is 2
}

export interface EmbeddingStage {
  dims_shown: number;
  E_shape: [number, number]; // [vocabulary, hidden dimension]
  P_shape: [number, number]; // [position rows, hidden dimension]
  word: VecPreview[];        // per token: row of E
  position: VecPreview[];    // per token: row of P
  type: VecPreview;          // token-type row (same for all tokens)
  sum: VecPreview[];         // word + position + type
  out: VecPreview[];         // after LayerNorm (= input to layer 0)
  layer_norm: { eps: number; gamma_first: number[]; beta_first: number[]; per_token: { mu: number; sigma: number }[] }; // mu, sigma over the token's 768 summed components
  sample_rows: { id: number; piece: string; first: number[] }[]; // other vocabulary rows, for the big-matrix picture
}

export interface LayerInfo {
  index: number;                     // 0..11
  attention: number[][][] | null;    // [head][query][key] softmax weights (rows sum to 1)
  out: VecPreview[];                 // per token hidden state after this layer
  cos_to_input: number[];            // per token: cos(static input row, this layer's output)
}

export interface ReferenceSim {
  id: string;
  text: string;
  group: string | null;
  answer: string;                    // the FAQ topic's answer: the facts the reply gets when this entry is the match
  first: number[];
  norm: number;
  dot: number;
  cos: number;
  terms: [number, number, number][]; // [a_i, b_i, a_i*b_i] for the first dims_shown components
  learned?: boolean;                 // taught through POST /api/teach while the server runs (absent otherwise)
}
export interface Similarity {
  method: "mean_static";             // mean of input token embeddings, as on the slides
  query: VecPreview;
  references: ReferenceSim[];        // sorted by cos, descending
  n_references?: number;             // entries in the FAQ bank; references holds only the closest 48 (absent in older traces: use references.length)
  best: string;                      // id of references[0]
  threshold: number;                 // the old match line (local generator only); the hosted reply uses reference_gate
  matched: boolean;                  // references[0].cos >= threshold (local generator only)
  reference_gate?: number;           // the hosted reply receives the 48 closest phrasings as reference when references[0].cos >= this (absent in older traces: 0.5)
  n_topics?: number;                 // distinct `group` values among the 48 references (absent in older traces: count them)
  projection: {
    kind: "pca2";
    explained: number[];             // variance ratio of the two axes
    query: [number, number];
    refs: { id: string; xy: [number, number] }[];
  };
  projection_ab: {
    kind: "span_ab";                 // exact plane spanned by a and the best reference: their angle is exact, other refs are true shadows
    best: string;
    query: [number, number];
    refs: { id: string; xy: [number, number] }[];
  };
}

export interface PartialSum {
  label: string;
  terms: [number, number, number][]; // [w_j, x_j, w_j*x_j] for j < dims_shown
  rest: number;                      // sum of the remaining 768 - dims_shown products
  bias: number;
  z: number;                         // = sum(terms) + rest + bias
}
export interface EmotionStage {
  labels: string[];                  // 28 GoEmotions labels in model order
  threshold: number;                 // 0.5
  cls: VecFull;                      // <s> final hidden state (input to the head)
  dense: {
    W_shape: [number, number];       // [768, 768]
    W_first: number[][];             // top-left dims_shown x dims_shown block
    b_first: number[];
    pre_first: number[];             // (W cls + b) first components
    out: VecFull;                    // tanh(pre), the vector out_proj reads
  };
  out_proj: {
    W_shape: [number, number];       // [28, 768]
    W_first: number[][];             // 28 rows x dims_shown
    b: number[];                     // 28
  };
  z: number[];                       // 28 logits
  p: number[];                       // 28 sigmoid(z), independent per label (do NOT sum to 1)
  top: { label: string; z: number; p: number }[]; // sorted by p desc
  partial_sums: PartialSum[];        // for the top 5 labels
  selected: string[];                // labels with p >= threshold
}

export interface Trace {
  version: 1;
  input: { text: string; truncated: boolean; max_tokens: number; n_tokens_full?: number }; // n_tokens_full: the count before the max_tokens cut
  model: { encoder: string; hidden: number; layers: number; heads: number; vocab: number; labels: string[]; padding_idx: number; quantization?: string };
  tokens: TokenInfo[];
  embedding: EmbeddingStage;
  layers: LayerInfo[];
  sentence: {
    cls: VecFull;                                            // what the emotion head reads
    mean_static: VecFull & { pooled_token_indices: number[] }; // slide-faithful sentence vector used for similarity
  };
  similarity: Similarity;
  emotion: EmotionStage;
  timing: { encoder_ms: number };
}

// ---- hosted reply (SSE events from POST /api/reply): the page's reply model ----

/** One FAQ entry written into the user message, numbered as the model sees it. */
export interface ReplyCandidate {
  n: number;      // 1-based entry number in the user message
  id: string;
  group: string;
  text: string;   // the stored question
  answer: string;
  cos: number;
  learned?: boolean; // taught through POST /api/teach while the server runs (absent otherwise)
}
/** The tone rule the emotion scores chose; `text` appears verbatim in the system message. */
export interface ReplyTone { label: string; p: number; rule: string; text: string }
/** Sent before the provider call, so the page has the exact prompt even when the call fails. */
export interface ReplyPromptData {
  model: string;
  system: string;                 // the exact system message sent
  user: string;                   // the exact user message sent
  tone: ReplyTone;
  candidates: ReplyCandidate[];   // [] when best_cosine < gate
  best_cosine: number;
  gate: number;
  n_phrasings: number;            // how many closest phrasings were considered (48)
  n_references: number;           // phrasings in the whole FAQ bank
}
export interface ReplyDoneData {
  model: string;
  text: string;                   // the reply shown to the customer
  used_faq: number | null;        // 1-based entry number the model says it used, or null
  elapsed_ms: number;
}
/**
 * Why no reply came. The server sends limit, busy, not_configured, provider or timeout; the page adds
 * network (the server could not be reached, or the stream broke off before done or error).
 */
export type ReplyErrorKind = "limit" | "busy" | "not_configured" | "provider" | "timeout" | "network";
export interface ReplyErrorData { message: string; kind: ReplyErrorKind }

export type ReplyEvent =
  | { event: "prompt"; data: ReplyPromptData }
  | { event: "done"; data: ReplyDoneData }
  | { event: "error"; data: ReplyErrorData };

// ---- local generation (SSE events from POST /api/generate): used only by the unreferenced Full
// scenes and simple/T06Reply, which stay in the repository; the page does not use them ----
export interface GenTokenInfo { id: number; piece: string; token: string }
/** Literal prompt spans and their message roles; older recordings omit role and use the system message. */
export interface PromptParts {
  emotion: { label: string; p: number; text: string; role?: string } | null; // null when the score only chooses a tone rule
  tone: { rule: string; text: string; role?: string };
  facts: { id: string; group: string; question: string; text: string; role?: string } | null;
}
export interface GenPromptData {
  model: string;
  quantization?: string;             // "int8" or "int4": stored weights dequantized for float32 computation
  quantization_group_size?: number;
  messages: { role: string; content: string }[];
  system_prompt: string;
  assembled_prompt?: string;       // the fitted, augmented user message in compact deployments
  assembled_prompt_role?: string;
  prompt_parts?: PromptParts;        // literal spans of the actual message named by each part's role
  rendered: string | null;            // chat-template text (local only)
  prompt_tokens: GenTokenInfo[] | null;
  n_prompt_tokens?: number;
  max_prompt_tokens?: number;      // local: the prompt cap (1024 tokens)
  history_dropped?: number;        // local: oldest history turns left out to fit the cap
  user_truncated?: boolean;        // local: the end of the message itself was cut to fit
  seed?: number;                   // local: the seed used (drawn fresh when the request sent none)
  temperature?: number; top_k?: number; top_p?: number; max_new_tokens?: number; vocab?: number;
  arch?: GenArch;
}
export interface GenStepData {
  i: number;
  top: (GenTokenInfo & { logit: number; prob: number })[];
  chosen: GenTokenInfo & { logit: number; prob: number; rank: number; is_eos: boolean };
  stats: { logsumexp: number; max_logit: number; min_logit: number; vocab: number; temperature: number; nucleus_size?: number; nucleus_mass?: number };
  text_so_far: string;
}
export interface GenArch {
  hidden: number; layers: number; heads: number; kv_heads: number; head_dim: number; intermediate: number; vocab: number;
  tied_weights: boolean; norm: "rmsnorm"; norm_eps: number; positions: "rope"; rope_theta: number; activation: string; mlp: string;
}
export interface GenCandidate extends GenTokenInfo {
  rank: number;                      // 1 = most likely
  row_first: number[];               // first dims_shown components of this token's output row (= its embedding row, tied weights)
  terms: [number, number, number][]; // [w_j, h_j, w_j*h_j] for j < dims_shown
  rest: number;                      // the remaining products
  logit: number;                     // z = row · h  (= sum(terms) + rest)
  scaled: number;                    // z / T
  prob: number;                      // exp(scaled - logsumexp)
  in_nucleus: boolean;               // kept by the top-p cut
}
/** The whole calculation behind one reply token: the prefill forward pass of the local model, last position. */
export interface GenStepTraceData {
  model: string; arch: GenArch; n_tokens: number; dims_shown: number;
  quantization?: string;
  quantization_group_size?: number;
  embedding: { E_shape: [number, number]; rows: VecPreview[] };      // one per prompt token (same order as prompt_tokens)
  position: { kind: "rope"; theta: number; ids: number[]; note: string; prefix_len?: number };
  layers: { index: number; last: VecPreview; attention_last: number[][]; spread_head: number }[]; // last position: its vector after the layer, its attention row per head
  final_norm: { kind: "rmsnorm"; eps: number; pre: VecPreview; rms: number; gamma_first: number[]; h: VecFull };  // pre = output of the last layer; h_j = gamma_j * pre_j / rms (rms = sqrt(mean(pre^2) + eps)); h is what the output layer reads
  output: {
    W_shape: [number, number]; tied: boolean; temperature: number; top_p: number; top_k: number;
    logsumexp: number; vocab: number; nucleus: { size: number; mass: number };
    candidates: GenCandidate[];                              // top_k by probability, rank order
    chosen: GenTokenInfo & { rank: number; prob: number };   // identical to steps[0].chosen
  };
}
export interface GenDoneData { model: string; text: string; steps?: number; finish_reason: string; elapsed_ms: number }
export interface GenErrorData { message: string; status?: number }

export type GenEvent =
  | { event: "prompt"; data: GenPromptData }
  | { event: "step_trace"; data: GenStepTraceData }
  | { event: "step"; data: GenStepData }
  | { event: "done"; data: GenDoneData }
  | { event: "error"; data: GenErrorData };

export interface GenerateRequest {
  text: string;
  history?: { role: "user" | "assistant"; content: string }[];
  emotions?: { label: string; p: number }[];
  reference?: { id: string; text: string; cos: number; answer: string } | null; // the closest FAQ entry, only when the trace says matched
  temperature?: number; top_k?: number; top_p?: number; max_new_tokens?: number; seed?: number | null;
}
