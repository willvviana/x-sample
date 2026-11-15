import { useEffect, useState } from "react";

const KEY = "xsample.fidelity";

/** Fidelity (10..100 %): how much of the original a generation should preserve. */
export function useFidelity(): [number, (value: number) => void] {
  const [value, setValue] = useState<number>(() => {
    try {
      const stored = Number(window.localStorage.getItem(KEY));
      if (Number.isFinite(stored) && stored >= 10 && stored <= 100) return Math.round(stored);
    } catch {
      // Start from the default.
    }
    return 80;
  });
  useEffect(() => {
    try {
      window.localStorage.setItem(KEY, String(value));
    } catch {
      // The setting then lasts as long as the page.
    }
  }, [value]);
  return [
    value,
    (v: number) => {
      setValue(Math.max(10, Math.min(100, Math.round(v))));
    },
  ];
}

/** What the slider does for each kind of generation, in the engine's own terms. */
export function fidelityEffect(
  task: "music" | "instrument" | "vocals" | "transform",
  engine: "acestep" | "arranger",
  percent: number,
  hasReference = false,
): string {
  if (task === "transform" || (task === "music" && hasReference)) {
    const what = task === "transform" ? "the original" : "the reference";
    if (percent >= 75) {
      const steps = Math.round((0.55 + (percent / 100 - 0.75)) * 100);
      return `${String(steps)}% of the model's steps follow ${what} directly: the performance is kept, the sound changes.`;
    }
    const steps = Math.round(Math.min(1, 0.2 + ((percent / 100 - 0.1) * 0.8) / 0.64) * 100);
    return `${String(steps)}% of the model's steps follow ${what}'s structure and harmony; timbre and arrangement are free.`;
  }
  if (task === "music") return "Not used: there is no recording to preserve.";
  const level = (-(3 + (9 * percent) / 100)).toFixed(1);
  if (engine === "arranger") {
    const density =
      percent >= 85
        ? "sparse (held chords, long notes)"
        : percent >= 50
          ? "moving"
          : "busy (fills, extra register)";
    return `The part is ${density}, ${level} dB relative to the recording.`;
  }
  return `The model has no preservation setting for an added stem (the recording itself is untouched). Fidelity sets the request's wording and the stem's level: ${level} dB relative to the recording.`;
}
