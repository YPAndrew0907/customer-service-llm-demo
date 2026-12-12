import type { ComponentType } from "react";
import type {
  GenDoneData, GenPromptData, GenStepData, GenStepTraceData, ReplyDoneData, ReplyErrorData, ReplyPromptData, Trace,
} from "../types/trace";

/**
 * The hosted reply of the current run (POST /api/reply). `prompt` arrives first, then either `done`
 * or `error`; a failed call keeps the prompt, so stage 6 can still show what was sent.
 */
export interface GenState {
  status: "idle" | "running" | "done" | "error";
  prompt?: ReplyPromptData;
  done?: ReplyDoneData;
  error?: ReplyErrorData;
}

export interface SeekRequest { f: number; n: number }

export interface SceneControls {
  playing: boolean;
  speed: number;              // timeScale: 1 or 2 (tests may pass another value through ?speed=)
  seek?: SeekRequest | null;  // jump to progress f (0..1); a new request object each time, so repeated jumps to the same place re-apply
  onComplete?: () => void;    // scene finished its timeline
  onProgress?: (progress: number, durationSec: number) => void;
}

export interface SceneProps {
  trace: Trace;
  gen: GenState;
  controls: SceneControls;
}

export interface StageDef {
  id: string;        // "words"
  n: number;         // 1..7
  title: string;     // "Words to numbers"
  question: string;  // the one-line question the scene answers, shown in the header
  Component: ComponentType<SceneProps>;
}

// ---- the local generator's state, for the unreferenced Full scenes and simple/T06Reply only ----

export interface LegacyGenState {
  status: "idle" | "running" | "done" | "error";
  prompt?: GenPromptData;
  trace?: GenStepTraceData; // the whole calculation behind the first token
  steps: GenStepData[];   // one per generated token
  text: string;           // reply so far
  done?: GenDoneData;
  error?: string;
}

export interface LegacySceneProps {
  trace: Trace;
  gen: LegacyGenState;
  controls: SceneControls;
}
