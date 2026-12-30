import { dimensions } from "./ultravision";

// One window of presented frames. Counters are differences, not totals.
export type Load = {
  slow: number;
  frames: number;
  dropped: number;
  // Share of dropped frames that still looks smooth. Default 5%.
  spare?: number;
};
export type Work = {
  motion: boolean;
  target: number;
  width: number;
  height: number;
  limit: number;
};
export type Relief = "keep" | "motion" | "original" | { target: number };

export const windowFrames = 60;
export const windowTime = 2000;
// Milliseconds of CPU submission, and how many slower frames a window allows.
export const slowSubmission = 12;
export const slowFrames = 12;

// A captured player repaints at the display rate, well above the film's own, so
// losing two repaints in five at 60 Hz still leaves 36 a second for 24 fps film.
export const liveSpare = 0.4;

export function overloaded({ slow, frames, dropped, spare = 0.05 }: Load) {
  return slow > slowFrames || (frames >= 30 && dropped / frames > spare);
}

// Give up the most expensive extra first. Every answer costs less than the
// current work and nothing here raises it again, so playback cannot oscillate.
export function relieve(load: Load, work: Work): Relief {
  if (!overloaded(load)) return "keep";
  if (work.motion) return "motion";
  const area = (target: number) => {
    const [w, h] = dimensions(work.width, work.height, target, work.limit);
    return w * h;
  };
  const current = area(work.target);
  let next: number | undefined;
  for (const target of [1440, 1080, 0])
    if (
      area(target) < current &&
      (next === undefined || area(target) > area(next))
    )
      next = target;
  if (next !== undefined) return { target: next };
  return "original";
}

export function reduction(motionOff: boolean, target?: number) {
  const parts = [
    motionOff && "interpolation off",
    target !== undefined && (target ? target + "p" : "source size") + " output",
  ].filter(Boolean);
  return parts.length ? "Reduced for smooth playback: " + parts.join(", ") : "";
}

// Media time between neighbouring frames gives the source cadence even when
// the display skips some of them. A lower quartile ignores the skipped ones.
export function sourceRate(steps: number[]) {
  const sorted = steps
    .filter((s) => s > 0.004 && s < 0.5)
    .sort((a, b) => a - b);
  if (sorted.length < 6) return;
  return 1 / sorted[Math.floor(sorted.length / 4)];
}
