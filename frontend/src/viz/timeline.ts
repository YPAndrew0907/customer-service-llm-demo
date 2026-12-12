import gsap from "gsap";
import { useEffect, useLayoutEffect, useRef } from "react";
import type { SceneControls } from "../scenes/types";

export type TimelineBuilder = (tl: gsap.core.Timeline, root: SVGSVGElement) => void;

/**
 * Build a GSAP timeline over an SVG once per `deps`, and keep it in sync with the shared
 * play/pause/speed/seek controls. Scenes call this and only describe motion.
 */
export function useSceneTimeline(build: TimelineBuilder, deps: unknown[], controls: SceneControls) {
  const ref = useRef<SVGSVGElement>(null);
  const tlRef = useRef<gsap.core.Timeline | null>(null);
  const ctl = useRef(controls);
  ctl.current = controls;

  useLayoutEffect(() => {
    const root = ref.current;
    if (!root) return;
    const ctx = gsap.context(() => {
      const tl = gsap.timeline({
        paused: true,
        onComplete: () => ctl.current.onComplete?.(),
        onUpdate: () => ctl.current.onProgress?.(tl.progress(), tl.duration()),
      });
      build(tl, root);
      tlRef.current = tl;
      tl.timeScale(ctl.current.speed);
      if (ctl.current.playing) tl.play(0);
    }, root);
    return () => {
      ctx.revert();
      tlRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);

  // the seek effect is declared before the play effect so a pending jump (e.g. r = restart) is applied
  // before the play-from-the-end check runs
  useEffect(() => {
    const tl = tlRef.current;
    // suppressEvents: a seek to the end must not fire onComplete (that would advance the stage);
    // onUpdate is suppressed too, so report the new position by hand
    if (tl && controls.seek != null) {
      tl.progress(controls.seek.f, true);
      ctl.current.onProgress?.(tl.progress(), tl.duration());
    }
  }, [controls.seek]);

  useEffect(() => {
    const tl = tlRef.current;
    if (!tl) return;
    tl.timeScale(controls.speed);
    if (controls.playing) {
      if (tl.progress() >= 1) ctl.current.onComplete?.(); // playing from the end means: go on to the next stage
      else tl.play();
    } else tl.pause();
  }, [controls.playing, controls.speed, controls.seek]);

  return ref;
}

/** Placeholder scenes: finish after `ms` of play time so the stage rail auto-advances. */
export function useAutoComplete(controls: SceneControls, ms: number) {
  const ctl = useRef(controls);
  ctl.current = controls;
  useEffect(() => {
    if (!controls.playing) return;
    const id = window.setTimeout(() => ctl.current.onComplete?.(), ms / Math.max(controls.speed, 0.1));
    return () => window.clearTimeout(id);
  }, [controls.playing, controls.speed, ms]);
}

/**
 * For scenes whose content arrives over time (decoding): same controls wiring as useSceneTimeline,
 * but the scene keeps a handle to the timeline so it can append sub-timelines as data arrives.
 */
export function useLiveSceneTimeline(controls: SceneControls, closed = false) {
  const ref = useRef<SVGSVGElement>(null);
  const tlRef = useRef<gsap.core.Timeline | null>(null);
  const ctxRef = useRef<gsap.Context | null>(null);
  const ctl = useRef(controls);
  ctl.current = controls;

  useLayoutEffect(() => {
    const root = ref.current;
    if (!root) return;
    const ctx = gsap.context(() => {
      const tl = gsap.timeline({
        paused: !ctl.current.playing,
        onUpdate: () => ctl.current.onProgress?.(tl.progress(), tl.duration()),
      });
      tl.timeScale(ctl.current.speed);
      tlRef.current = tl;
    }, root);
    ctxRef.current = ctx;
    return () => {
      ctx.revert();
      tlRef.current = null;
      ctxRef.current = null;
    };
  }, []);

  useEffect(() => {
    const tl = tlRef.current;
    if (tl && controls.seek != null && tl.duration() > 0) {
      tl.progress(controls.seek.f, true);
      ctl.current.onProgress?.(tl.progress(), tl.duration());
    }
  }, [controls.seek]);

  useEffect(() => {
    const tl = tlRef.current;
    if (!tl) return;
    tl.timeScale(controls.speed);
    if (controls.playing) {
      // `closed`: every beat of the finished stream has been appended, so the end really is the end
      if (closed && tl.duration() > 0 && tl.progress() >= 1) ctl.current.onComplete?.();
      else tl.play();
    } else tl.pause();
  }, [controls.playing, controls.speed, controls.seek, closed]);

  /** Append a sub-timeline at the end; call controls.onComplete yourself when the data stream is done. */
  const append = (build: (tl: gsap.core.Timeline) => void) => {
    const tl = tlRef.current;
    const ctx = ctxRef.current;
    if (!tl || !ctx) return;
    const sub = gsap.timeline();
    // build inside the scene's gsap.context so the beat's tweens are reverted with the scene
    ctx.add(() => build(sub));
    tl.add(sub);
    if (ctl.current.playing && tl.paused()) tl.play();
  };

  return { ref, append, timeline: () => tlRef.current };
}
