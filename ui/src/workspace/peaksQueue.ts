/**
 * Runs at most `limit` tasks at once; the rest wait in order. A waiting task whose signal is
 * aborted leaves the queue without ever starting, and a running task gets its signal aborted by
 * its owner. This keeps a multitrack project (up to 16 stems per placement, each lane and
 * overview strip drawing its own clip) from sending all of its waveform requests together.
 */
export class LimitedQueue {
  private running = 0;
  private readonly waiting: (() => void)[] = [];

  constructor(private readonly limit: number) {}

  get active(): number {
    return this.running;
  }

  get queued(): number {
    return this.waiting.length;
  }

  run<T>(task: (signal: AbortSignal) => Promise<T>, signal: AbortSignal): Promise<T> {
    return new Promise<T>((resolve, reject) => {
      const cancelled = () => new DOMException("Request cancelled", "AbortError");
      if (signal.aborted) {
        reject(cancelled());
        return;
      }
      const start = () => {
        signal.removeEventListener("abort", leave);
        this.running += 1;
        task(signal)
          .then(resolve, reject)
          .finally(() => {
            this.running -= 1;
            this.waiting.shift()?.();
          });
      };
      const leave = () => {
        const at = this.waiting.indexOf(start);
        if (at >= 0) this.waiting.splice(at, 1);
        reject(cancelled());
      };
      if (this.running < this.limit) {
        start();
      } else {
        this.waiting.push(start);
        signal.addEventListener("abort", leave, { once: true });
      }
    });
  }
}

/** Waveform requests of the whole timeline share this queue. */
export const MAX_PEAKS_REQUESTS = 4;
export const peaksQueue = new LimitedQueue(MAX_PEAKS_REQUESTS);

export function isAbort(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}
