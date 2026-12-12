import type { StageDef } from "./types";
import T01Words from "./simple/T01Words";
import T02Vector from "./simple/T02Vector";
import T03Similar from "./simple/T03Similar";
import T04Context from "./simple/T04Context";
import T05Feeling from "./simple/T05Feeling";
import T06Prompt from "./simple/T06Prompt";
import T07Reply from "./simple/T07Reply";

/** The one flow: five stages of the encoder's arithmetic, the system prompt it writes, the reply. */
export const STAGES: StageDef[] = [
  { id: "words", n: 1, title: "Words to numbers", question: "How does a sentence become numbers?", Component: T01Words },
  { id: "vector", n: 2, title: "One vector", question: "How do those numbers become one vector for the sentence?", Component: T02Vector },
  { id: "similar", n: 3, title: "Similarity", question: "Which stored questions is this sentence closest to?", Component: T03Similar },
  { id: "context", n: 4, title: "Context", question: "Does a word always get the same numbers?", Component: T04Context },
  { id: "feeling", n: 5, title: "Emotion", question: "How do the numbers become a feeling score?", Component: T05Feeling },
  { id: "prompt", n: 6, title: "System prompt", question: "What do the numbers write for the reply model?", Component: T06Prompt },
  { id: "reply", n: 7, title: "Reply", question: "What does the reply model answer?", Component: T07Reply },
];
