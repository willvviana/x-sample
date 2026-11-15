import { useCallback, useEffect, useRef, useState } from "react";

/**
 * Plays WAV bytes rendered by the engine through Web Audio. The UI does no mixing: the
 * engine renders the preview (16-bit WAV) and this only decodes and plays it. The monitor
 * volume is a listening level for this browser tab; it is not part of the project or of exports.
 */
export interface Playback {
  playing: boolean;
  /** Seconds into the audio being played (wraps around when looping); null when stopped. */
  elapsed: number | null;
  error: string | undefined;
  /** Listening level, 0 to 1. */
  volume: number;
  setVolume: (volume: number) => void;
  play: (bytes: ArrayBuffer, options?: { loop?: boolean }) => Promise<void>;
  stop: () => void;
}

const VOLUME_KEY = "xsample.monitorVolume";

function storedVolume(): number {
  try {
    const value = Number(window.localStorage.getItem(VOLUME_KEY) ?? "1");
    return Number.isFinite(value) ? Math.min(1, Math.max(0, value)) : 1;
  } catch {
    return 1;
  }
}

export function usePlayback(onEnded?: () => void): Playback {
  const ctxRef = useRef<AudioContext>(undefined);
  const gainRef = useRef<GainNode>(undefined);
  const sourceRef = useRef<AudioBufferSourceNode>(undefined);
  const startedAt = useRef(0);
  const raf = useRef(0);
  const [playing, setPlaying] = useState(false);
  const [elapsed, setElapsed] = useState<number | null>(null);
  const [error, setError] = useState<string>();
  const [volume, setVolumeState] = useState(storedVolume);
  const volumeRef = useRef(volume);
  const endedRef = useRef(onEnded);

  useEffect(() => {
    endedRef.current = onEnded;
  }, [onEnded]);

  const setVolume = useCallback((next: number) => {
    const value = Math.min(1, Math.max(0, next));
    volumeRef.current = value;
    setVolumeState(value);
    if (gainRef.current) gainRef.current.gain.value = value;
    try {
      window.localStorage.setItem(VOLUME_KEY, String(value));
    } catch {
      // The level still applies to this page.
    }
  }, []);

  const halt = useCallback(() => {
    cancelAnimationFrame(raf.current);
    const source = sourceRef.current;
    sourceRef.current = undefined;
    if (source) {
      source.onended = null;
      try {
        source.stop();
      } catch {
        // already stopped
      }
    }
    setPlaying(false);
    setElapsed(null);
  }, []);

  const play = useCallback(
    async (bytes: ArrayBuffer, options?: { loop?: boolean }) => {
      halt();
      setError(undefined);
      try {
        const ctx = (ctxRef.current ??= new AudioContext());
        if (ctx.state === "suspended") await ctx.resume();
        const buffer = await ctx.decodeAudioData(bytes);
        let gain = gainRef.current;
        if (!gain) {
          gain = ctx.createGain();
          gain.connect(ctx.destination);
          gainRef.current = gain;
        }
        gain.gain.value = volumeRef.current;
        const source = ctx.createBufferSource();
        source.buffer = buffer;
        const loop = options?.loop === true && buffer.duration > 0;
        source.loop = loop;
        source.connect(gain);
        source.onended = () => {
          if (sourceRef.current === source) {
            halt();
            endedRef.current?.();
          }
        };
        sourceRef.current = source;
        startedAt.current = ctx.currentTime;
        source.start();
        setPlaying(true);
        const tick = () => {
          const since = ctx.currentTime - startedAt.current;
          setElapsed(loop ? since % buffer.duration : since);
          raf.current = requestAnimationFrame(tick);
        };
        tick();
      } catch (err) {
        halt();
        setError(err instanceof Error ? err.message : "Playback failed");
      }
    },
    [halt],
  );

  useEffect(
    () => () => {
      halt();
      void ctxRef.current?.close();
    },
    [halt],
  );

  return { playing, elapsed, error, volume, setVolume, play, stop: halt };
}
