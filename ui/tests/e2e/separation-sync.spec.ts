import type { Page } from "@playwright/test";

import { expect, test } from "./fixtures";
import { AUTH, prepare, start } from "./separation-helpers";

// Synchronized playback of stem groups (S4e) on the isolated engine started with
// --enable-test-separators (Playwright project "separation"). Playback is one engine-rendered mix,
// so what is checked here is what the page asks for and what the engine returns for it.

interface View {
  tracks: { id: string }[];
  clips: { id: string; track_id: string; source_id: string }[];
  sources: { id: string; derived?: unknown }[];
}

async function view(page: Page): Promise<View> {
  return (await (await page.request.get("/api/project", { headers: AUTH })).json()) as View;
}

async function withStems(page: Page) {
  const prepared = await prepare(page, 4);
  await start(page, prepared.sourceId, "test-mid-side");
  await expect(page.getByTestId("stem-run")).toHaveCount(1);
  await page.getByTestId("place-at-start").check();
  await page.getByTestId("place-stems").click();
  await expect(page.getByTestId("stem-group")).toHaveCount(1);
  const v = await view(page);
  const trackOf = (isStem: boolean) =>
    v.clips
      .filter((c) => Boolean(v.sources.find((s) => s.id === c.source_id)?.derived) === isStem)
      .map((c) => c.track_id);
  return { ...prepared, stemTracks: trackOf(true), originalTracks: trackOf(false) };
}

async function mute(page: Page, trackIds: string[], muted: boolean) {
  for (const id of trackIds) {
    const response = await page.request.patch(`/api/project/tracks/${id}`, {
      headers: AUTH,
      data: { muted },
    });
    expect(response.ok()).toBe(true);
  }
}

/** The 16-bit samples of a WAV the engine rendered. */
function pcm16(wav: Buffer): Int16Array {
  let at = 12;
  while (at + 8 <= wav.length) {
    const id = wav.toString("ascii", at, at + 4);
    const size = wav.readUInt32LE(at + 4);
    if (id === "data") {
      const bytes = wav.subarray(at + 8, at + 8 + size);
      return new Int16Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length));
    }
    at += 8 + size + (size % 2);
  }
  throw new Error("no data chunk");
}

function seconds(text: string | null): number {
  const m = /^(\d+):(\d+\.\d+)$/.exec((text ?? "").trim());
  if (!m) throw new Error(`not a position: ${String(text)}`);
  return Number(m[1]) * 60 + Number(m[2]);
}

interface Render {
  start: number;
  end: number;
}

function recordRenders(page: Page): Render[] {
  const calls: Render[] = [];
  page.on("request", (r) => {
    const url = new URL(r.url());
    if (url.pathname === "/api/project/render") {
      calls.push({
        start: Number(url.searchParams.get("start")),
        end: Number(url.searchParams.get("end")),
      });
    }
  });
  return calls;
}

async function clickLane(page: Page, fraction: number) {
  const lane = page.locator('[data-testid^="lane-"]').last();
  await lane.scrollIntoViewIfNeeded();
  const box = await lane.boundingBox();
  if (!box) throw new Error("lane not visible");
  await page.mouse.click(box.x + box.width * fraction, box.y + box.height / 2);
}

async function flush(page: Page) {
  await page.evaluate(async () => {
    await fetch("/api/health");
    await new Promise<void>((done) => {
      requestAnimationFrame(() => {
        requestAnimationFrame(() => {
          done();
        });
      });
    });
  });
}

test("the stem group plays as the engine's mix and equals the parent from the playhead on", async ({
  page,
}) => {
  const setup = await withStems(page);
  const renders = recordRenders(page);
  await mute(page, setup.originalTracks, true); // only the stems are audible

  await clickLane(page, 0.4);
  const shown = seconds(await page.getByTestId("playhead-time").textContent());
  expect(shown, `playhead ${String(shown)}`).toBeGreaterThan(0.5);

  const body = page.waitForResponse((r) => new URL(r.url()).pathname === "/api/project/render");
  await page.getByTestId("play").click();
  const response = await body;
  const stems = pcm16(Buffer.from(await response.body()));
  await expect(page.getByTestId("play")).toHaveAttribute("aria-pressed", "true");
  await page.getByTestId("play").click();

  // The page asked for the window that starts at the playhead and ends at the end of the audio.
  expect(renders).toHaveLength(1);
  const asked = renders[0];
  if (!asked) throw new Error("no render request");
  expect(Number.isInteger(asked.start)).toBe(true);
  expect(Math.abs(asked.start / 44100 - shown)).toBeLessThan(0.0015);
  expect(asked.end).toBe(4 * 44100);
  expect(stems.length).toBe((asked.end - asked.start) * 2);

  // The same window of the original alone, rendered by the engine.
  await mute(page, setup.originalTracks, false);
  await mute(page, setup.stemTracks, true);
  const parent = await page.request.get(
    `/api/project/render?start=${String(asked.start)}&end=${String(asked.end)}`,
    { headers: AUTH },
  );
  expect(parent.ok()).toBe(true);
  const original = pcm16(Buffer.from(await parent.body()));
  expect(original.length).toBe(stems.length);
  let worst = 0;
  for (let i = 0; i < stems.length; i++) {
    worst = Math.max(worst, Math.abs((stems[i] ?? 0) - (original[i] ?? 0)));
  }
  // center + sides is the parent; two 16-bit roundings can differ by one step at most.
  expect(worst).toBeLessThanOrEqual(1);
  expect(original.some((v) => v !== 0)).toBe(true); // not a comparison of two silences
});

test("a selection plays exactly its range", async ({ page }) => {
  await withStems(page);
  const renders = recordRenders(page);
  const lane = page.locator('[data-testid^="lane-"]').last();
  await lane.scrollIntoViewIfNeeded();
  const box = await lane.boundingBox();
  if (!box) throw new Error("lane not visible");
  const y = box.y + box.height / 2;
  await page.mouse.move(box.x + box.width * 0.3, y);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.45, y, { steps: 4 });
  await page.mouse.move(box.x + box.width * 0.6, y, { steps: 4 });
  await page.mouse.up();
  const text = (await page.getByTestId("selection-range").textContent()) ?? "";
  const [from, to] = text.split("–").map((p) => seconds(p));
  if (from === undefined || to === undefined) throw new Error("no selection");

  await page.getByTestId("play").click();
  await expect.poll(() => renders.length).toBe(1);
  const asked = renders[0];
  expect(Math.abs((asked?.start ?? 0) / 44100 - from)).toBeLessThan(0.0015);
  expect(Math.abs((asked?.end ?? 0) / 44100 - to)).toBeLessThan(0.0015);
  await expect(page.getByTestId("play")).toHaveAttribute("aria-pressed", "true");
  await page.getByTestId("play").click();
});

test("cancelling while the preview is prepared aborts the request and plays nothing", async ({
  page,
}) => {
  await withStems(page);
  const renders = recordRenders(page);
  const aborted: string[] = [];
  page.on("requestfailed", (r) => {
    if (new URL(r.url()).pathname === "/api/project/render") aborted.push(r.url());
  });
  let release: () => void = () => undefined;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  let held: () => void = () => undefined;
  const reached = new Promise<void>((resolve) => {
    held = resolve;
  });
  await page.route("**/api/project/render?*", async (route) => {
    const response = await route.fetch();
    held();
    await gate;
    await route.fulfill({ response }).catch(() => undefined);
  });

  const play = page.getByTestId("play");
  await play.click();
  await reached;
  await expect(play).toHaveAttribute("aria-busy", "true");
  await expect(play).toContainText("Preparing");
  await expect(play).toHaveAttribute("aria-pressed", "false");

  await play.click(); // a second click cancels instead of asking again
  await expect.poll(() => aborted.length).toBe(1);
  await expect(play).toHaveAttribute("aria-busy", "false");
  expect(renders).toHaveLength(1);

  release(); // the late answer must not start anything
  await flush(page);
  await expect(play).toHaveAttribute("aria-pressed", "false");
  await expect(page.getByTestId("workspace-error")).toHaveCount(0);
  await expect(page.getByTestId("play")).toHaveText("Play");
});

test("moving the playhead while the preview is prepared cancels it", async ({ page }) => {
  await withStems(page);
  const aborted: string[] = [];
  page.on("requestfailed", (r) => {
    if (new URL(r.url()).pathname === "/api/project/render") aborted.push(r.url());
  });
  let release: () => void = () => undefined;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  let held: () => void = () => undefined;
  const reached = new Promise<void>((resolve) => {
    held = resolve;
  });
  await page.route("**/api/project/render?*", async (route) => {
    const response = await route.fetch();
    held();
    await gate;
    await route.fulfill({ response }).catch(() => undefined);
  });
  await page.getByTestId("play").click();
  await reached;
  await clickLane(page, 0.7);
  await expect.poll(() => aborted.length).toBe(1);
  release();
  await flush(page);
  await expect(page.getByTestId("play")).toHaveAttribute("aria-pressed", "false");
});

// Changed with the studio milestone: Pause used to be a stop. Now Stop is what returns to the
// start point, and Pause keeps the position.
test("stopping returns the playhead to where playback started; pausing keeps the position", async ({
  page,
}) => {
  await withStems(page);
  await clickLane(page, 0.25);
  const seconds = async () => {
    const [m, s] = ((await page.getByTestId("playhead-time").textContent()) ?? "").split(":");
    return Number(m) * 60 + Number(s);
  };
  const before = await page.getByTestId("playhead-time").textContent();
  const start = await seconds();
  await page.getByTestId("play").click();
  await expect(page.getByTestId("play")).toHaveAttribute("aria-pressed", "true");
  await page.getByTestId("stop").click();
  await expect(page.getByTestId("play")).toHaveAttribute("aria-pressed", "false");
  await expect(page.getByTestId("playhead-time")).toHaveText(before ?? "");

  await page.getByTestId("play").click();
  await expect(page.getByTestId("play")).toHaveAttribute("aria-pressed", "true");
  await expect.poll(seconds).toBeGreaterThan(start);
  await page.getByTestId("play").click();
  await expect(page.getByTestId("play")).toHaveAttribute("aria-pressed", "false");
  const paused = await seconds();
  expect(paused).toBeGreaterThan(start);
  await page.waitForTimeout(300);
  expect(await seconds()).toBe(paused);
});
