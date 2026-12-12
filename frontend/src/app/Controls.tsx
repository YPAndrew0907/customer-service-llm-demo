interface Props {
  playing: boolean; onPlay: (p: boolean) => void;
  speed: number; onSpeed: (s: number) => void;
  progress: number; // 0..1 of the stage on screen
}

/** The playback speeds. The button steps to the next one and wraps from the last to the first; the up and down keys step without wrapping. */
export const SPEEDS = [1, 2, 4, 8] as const;

/** The speed one step up or down from `speed`, kept inside SPEEDS. */
export function stepSpeed(speed: number, dir: 1 | -1): number {
  const at = SPEEDS.findIndex((s) => s >= speed);
  const i = at < 0 ? SPEEDS.length - 1 : at;
  return SPEEDS[Math.min(SPEEDS.length - 1, Math.max(0, i + dir))];
}

/**
 * Playback row: Play / Pause, the speed, and how far the stage on screen has played (display only).
 * The keyboard shortcuts (space, the arrows) stay unlabelled: no tooltip names them.
 */
export default function Controls({ playing, onPlay, speed, onSpeed, progress }: Props) {
  const at = SPEEDS.findIndex((s) => s >= speed);
  const next = SPEEDS[at < 0 ? 0 : (at + 1) % SPEEDS.length];
  return (
    <div className="controls">
      <button data-testid="play" className="play" onClick={() => onPlay(!playing)}>{playing ? "Pause" : "Play"}</button>
      <button data-testid="speed" className="speed" onClick={() => onSpeed(next)} aria-label={`speed ${speed}×, change to ${next}×`}>{speed}×</button>
      <span className="progress" data-testid="progress" aria-hidden="true">
        <span style={{ width: `${(Math.min(1, Math.max(0, progress)) * 100).toFixed(2)}%` }} />
      </span>
    </div>
  );
}
