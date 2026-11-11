import type { Page } from "@playwright/test";

import { expect, test } from "./fixtures";
import { AUTH, prepare, start } from "./separation-helpers";

// Track mute, solo and gain (S4f) on the isolated engine started with --enable-test-separators.
// The engine decides what is audible; these tests check that the controls say the same thing,
// reach the engine in order, and never leave a stale preview or a half-applied state behind.

interface Track {
  id: string;
  name: string;
  muted: boolean;
  solo: boolean;
  gain: number;
}
interface View {
  revision: number;
  tracks: Track[];
  clips: { id: string; track_id: string; timeline_start: number; duration: number }[];
}

async function view(page: Page): Promise<View> {
  return (await (await page.request.get("/api/project", { headers: AUTH })).json()) as View;
}

async function withStems(page: Page, volume?: string) {
  const prepared = await prepare(page, 4, volume);
  await start(page, prepared.sourceId, "test-mid-side");
  await expect(page.getByTestId("stem-run")).toHaveCount(1);
  await page.getByTestId("place-at-start").check();
  await page.getByTestId("place-stems").click();
  await expect(page.getByTestId("stem-group")).toHaveCount(1);
  const tracks = (await view(page)).tracks;
  expect(tracks).toHaveLength(3);
  const pick = (i: number) => {
    const track = tracks[i];
    if (!track) throw new Error(`no track ${String(i)}`);
    return track.id;
  };
  // The original, then the two stems of the test double (centre and sides).
  return {
    ...prepared,
    ids: tracks.map((t) => t.id),
    original: pick(0),
    center: pick(1),
    sides: pick(2),
  };
}

/** 16-bit samples of the engine's own preview of the whole timeline. */
async function render(page: Page, end = 4 * 44100): Promise<Int16Array> {
  const response = await page.request.get(`/api/project/render?start=0&end=${String(end)}`, {
    headers: AUTH,
  });
  expect(response.ok()).toBe(true);
  const wav = Buffer.from(await response.body());
  let at = 12;
  while (at + 8 <= wav.length) {
    const size = wav.readUInt32LE(at + 4);
    if (wav.toString("ascii", at, at + 4) === "data") {
      const bytes = wav.subarray(at + 8, at + 8 + size);
      return new Int16Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length));
    }
    at += 8 + size + (size % 2);
  }
  throw new Error("no data chunk");
}

const peak = (samples: Int16Array) => samples.reduce((m, v) => Math.max(m, Math.abs(v)), 0);

test("mute and solo buttons show the state, reach the engine, and change what is rendered", async ({
  page,
}) => {
  const { original, center, sides } = await withStems(page);
  const summary = page.getByTestId("mix-summary");
  await expect(summary).toHaveText("All tracks are audible.");
  expect(peak(await render(page))).toBeGreaterThan(0);

  const muteOriginal = page.getByTestId(`mute-${original}`);
  await expect(muteOriginal).toHaveAttribute("aria-pressed", "false");
  await muteOriginal.click();
  await expect(muteOriginal).toHaveAttribute("aria-pressed", "true");
  await expect(summary).toContainText("Muted:");
  await expect(page.getByTestId(`track-label-${original}`)).toHaveAttribute("data-muted", "true");
  await expect.poll(async () => (await view(page)).tracks[0]?.muted).toBe(true);

  // Two tracks soloed together; the muted original is still silent.
  await page.getByTestId(`solo-${center}`).click();
  await page.getByTestId(`solo-${sides}`).click();
  await expect(summary).toContainText("Solo:");
  await expect(page.getByTestId(`track-label-${center}`)).toHaveAttribute("data-solo", "true");
  await expect(page.getByTestId(`track-label-${sides}`)).toHaveAttribute("data-solo", "true");
  await expect
    .poll(async () => (await view(page)).tracks.map((t) => t.solo))
    .toEqual([false, true, true]);
  expect(peak(await render(page))).toBeGreaterThan(0);

  // Solo does not override mute: soloing the muted original changes nothing audible, and the
  // page says why.
  await page.getByTestId(`solo-${original}`).click();
  await expect(summary).toContainText("mute wins over solo");
  await expect.poll(async () => (await view(page)).tracks[0]?.solo).toBe(true);
  expect(peak(await render(page))).toBeGreaterThan(0);

  // Muting every soloed track leaves nothing audible: the engine renders silence.
  await page.getByTestId(`mute-${center}`).click();
  await page.getByTestId(`mute-${sides}`).click();
  await expect(summary).toContainText("No track is audible.");
  await expect.poll(async () => peak(await render(page))).toBe(0);

  // Clearing solos and mutes brings everything back.
  for (const id of [original, center, sides]) {
    for (const kind of ["mute", "solo"] as const) {
      const button = page.getByTestId(`${kind}-${id}`);
      if ((await button.getAttribute("aria-pressed")) === "true") await button.click();
    }
  }
  await expect(summary).toHaveText("All tracks are audible.");
  await expect.poll(async () => peak(await render(page))).toBeGreaterThan(0);
});

test("every control works from the keyboard and announces its state", async ({ page }) => {
  const { center: id } = await withStems(page);
  const mute = page.getByTestId(`mute-${id}`);
  const solo = page.getByTestId(`solo-${id}`);
  const gain = page.getByTestId(`gain-${id}`);
  const reset = page.getByTestId(`gain-reset-${id}`);

  // The controls have names that say which track they act on.
  await expect(mute).toHaveAccessibleName(/^Mute .+/);
  await expect(solo).toHaveAccessibleName(/^Solo .+/);
  await expect(gain).toHaveAccessibleName(/^Gain of .+/);
  await expect(reset).toHaveAccessibleName(/^Reset gain of .+ to 0 dB$/);

  // Tab order inside one track: Mute, Solo, Gain slider, Reset (disabled at 0 dB, so skipped).
  await mute.focus();
  await page.keyboard.press("Tab");
  await expect(solo).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(gain).toBeFocused();

  await mute.focus();
  await page.keyboard.press("Space");
  await expect(mute).toHaveAttribute("aria-pressed", "true");
  await page.keyboard.press("Enter");
  await expect(mute).toHaveAttribute("aria-pressed", "false");
  await solo.focus();
  await page.keyboard.press("Enter");
  await expect(solo).toHaveAttribute("aria-pressed", "true");
  await page.keyboard.press("Space");
  await expect(solo).toHaveAttribute("aria-pressed", "false");

  await expect(gain).toHaveAttribute("aria-valuetext", "0.0 dB");
  await expect(reset).toBeDisabled();
  await gain.focus();
  await page.keyboard.press("ArrowLeft");
  await expect(gain).toHaveAttribute("aria-valuetext", "−0.5 dB");
  await expect
    .poll(async () => (await view(page)).tracks[1]?.gain)
    .toBeCloseTo(10 ** (-0.5 / 20), 6);
  await expect(reset).toBeEnabled();

  await page.keyboard.press("Home"); // the bottom of the slider is silence, not an error
  await expect(gain).toHaveAttribute("aria-valuetext", "−∞ dB (silent)");
  await expect.poll(async () => (await view(page)).tracks[1]?.gain).toBe(0);

  await page.keyboard.press("End"); // the top is +12 dB, below the engine's limit of x4
  await expect(gain).toHaveAttribute("aria-valuetext", "+12.0 dB");
  await expect.poll(async () => (await view(page)).tracks[1]?.gain).toBeCloseTo(10 ** (12 / 20), 6);

  await reset.focus();
  await page.keyboard.press("Enter");
  await expect(gain).toHaveAttribute("aria-valuetext", "0.0 dB");
  await expect.poll(async () => (await view(page)).tracks[1]?.gain).toBe(1);
  await expect(reset).toBeDisabled();
});

test("rapid changes are sent one at a time, in order, and end in the last value", async ({
  page,
}) => {
  const { center: id } = await withStems(page);
  let running = 0;
  let overlap = 0;
  const sent: unknown[] = [];
  page.on("request", (r) => {
    if (r.method() === "PATCH" && r.url().includes("/api/project/tracks/")) {
      running += 1;
      overlap = Math.max(overlap, running);
      sent.push(r.postDataJSON());
    }
  });
  const done = () => {
    running = Math.max(0, running - 1);
  };
  page.on("requestfinished", (r) => {
    if (r.method() === "PATCH") done();
  });
  page.on("requestfailed", (r) => {
    if (r.method() === "PATCH") done();
  });

  const before = (await view(page)).revision;
  const mute = page.getByTestId(`mute-${id}`);
  for (let i = 0; i < 7; i++) await mute.click({ noWaitAfter: true });
  const gain = page.getByTestId(`gain-${id}`);
  await gain.focus();
  for (let i = 0; i < 30; i++) await page.keyboard.press("ArrowRight");

  await expect(mute).toHaveAttribute("aria-pressed", "true"); // seven clicks: muted
  await expect(gain).toHaveAttribute("aria-valuetext", "+12.0 dB"); // thirty half-steps, clamped
  await expect.poll(async () => (await view(page)).tracks[1]?.muted).toBe(true);
  await expect.poll(async () => (await view(page)).tracks[1]?.gain).toBeCloseTo(10 ** (12 / 20), 6);
  expect(overlap).toBe(1); // never two requests at once
  const after = await view(page);
  expect(after.revision).toBeGreaterThan(before);
  // Nothing was lost on the way: the engine's final state is what the page shows.
  expect(after.tracks[1]).toMatchObject({ muted: true });
  expect(sent.length).toBeGreaterThan(0);
  await expect(page.getByTestId("workspace-error")).toHaveCount(0);
});

test("Play waits for a change that is still on its way, then renders the new mix", async ({
  page,
}) => {
  const { original, sides } = await withStems(page);
  const before = await render(page);

  let release: () => void = () => undefined;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  let patchSeen: () => void = () => undefined;
  const seen = new Promise<void>((resolve) => {
    patchSeen = resolve;
  });
  await page.route("**/api/project/tracks/*", async (route) => {
    if (route.request().method() !== "PATCH") return route.continue();
    patchSeen();
    await gate; // the change has not reached the engine yet
    return route.continue();
  });
  const renders: string[] = [];
  page.on("request", (r) => {
    if (new URL(r.url()).pathname === "/api/project/render") renders.push(r.url());
  });

  // Soloing the sides alone is a very different mix from the one before.
  await page.getByTestId(`solo-${sides}`).click();
  await seen;
  await page.getByTestId("play").click();
  await expect(page.getByTestId("play")).toHaveAttribute("aria-busy", "true");
  await page.waitForTimeout(400);
  expect(renders).toHaveLength(0); // no preview is asked for while the change is pending

  const response = page.waitForResponse((r) => new URL(r.url()).pathname === "/api/project/render");
  release();
  const body = Buffer.from(await (await response).body());
  expect(renders).toHaveLength(1);
  await expect(page.getByTestId("play")).toHaveAttribute("aria-pressed", "true");
  await page.getByTestId("play").click();

  // What was rendered is the mix with the change in it: same bytes as the engine's own render.
  const view2 = await view(page);
  expect(view2.tracks.find((t) => t.id === sides)?.solo).toBe(true);
  expect(view2.tracks.find((t) => t.id === original)?.solo).toBe(false);
  const asked = new URL(renders[0] ?? "", "http://x");
  const direct = await page.request.get(
    `/api/project/render?start=${asked.searchParams.get("start") ?? "0"}&end=${asked.searchParams.get("end") ?? "0"}`,
    { headers: AUTH },
  );
  expect(Buffer.compare(body, Buffer.from(await direct.body()))).toBe(0);
  expect(peak(before)).toBeGreaterThan(peak(await render(page)));
});

test("changing the mix stops playback or cancels the preview that was being prepared", async ({
  page,
}) => {
  const { original } = await withStems(page);
  const play = page.getByTestId("play");

  await play.click();
  await expect(play).toHaveAttribute("aria-pressed", "true");
  await page.getByTestId(`mute-${original}`).click();
  await expect(play).toHaveAttribute("aria-pressed", "false");
  await expect(page.getByTestId("mix-note")).toContainText("mix changed");
  await page.getByTestId(`mute-${original}`).click(); // back

  // While the engine is still rendering: the request is aborted and nothing starts.
  let release: () => void = () => undefined;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  let held: () => void = () => undefined;
  const reached = new Promise<void>((resolve) => {
    held = resolve;
  });
  const aborted: string[] = [];
  page.on("requestfailed", (r) => {
    if (new URL(r.url()).pathname === "/api/project/render") aborted.push(r.url());
  });
  await page.route("**/api/project/render?*", async (route) => {
    const response = await route.fetch();
    held();
    await gate;
    await route.fulfill({ response }).catch(() => undefined);
  });
  await play.click();
  await reached;
  await page.getByTestId(`solo-${original}`).click();
  await expect.poll(() => aborted.length).toBe(1);
  await expect(play).toHaveAttribute("aria-busy", "false");
  release();
  await page.evaluate(() => new Promise((done) => setTimeout(done, 200)));
  await expect(play).toHaveAttribute("aria-pressed", "false");
  await expect(page.getByTestId("workspace-error")).toHaveCount(0);
});

test("a mix that is too loud is reported, and stops being reported when it is not", async ({
  page,
}) => {
  const { ids, original } = await withStems(page, "6dB"); // a louder source so that x4 on every track clips
  for (const id of ids) {
    const r = await page.request.patch(`/api/project/tracks/${id}`, {
      headers: AUTH,
      data: { gain: 4 },
    });
    expect(r.ok()).toBe(true);
  }
  await expect(page.getByTestId(`gain-${original}`)).toHaveAttribute("aria-valuetext", "+12.0 dB");
  const play = page.getByTestId("play");
  await play.click();
  await expect(play).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByTestId("clip-warning")).toContainText("samples are clipped");
  await play.click();

  for (const id of ids) await page.getByTestId(`gain-reset-${id}`).click();
  // The original and its stems together are twice the original at unity: still clipping with this
  // source, so mute the original (stems alone are the original once).
  await page.getByTestId(`mute-${original}`).click();
  await expect(page.getByTestId("clip-warning")).toHaveCount(0); // a mix change clears the warning
  await play.click();
  await expect(play).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByTestId("clip-warning")).toHaveCount(0);
  await play.click();
});

test("a change queued for a project that is left is never sent to the next one", async ({
  page,
}) => {
  const { original, center, sides } = await withStems(page);
  const sentTo: string[] = [];
  let release: () => void = () => undefined;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  await page.route("**/api/project/tracks/*", async (route) => {
    if (route.request().method() !== "PATCH") return route.continue();
    sentTo.push(route.request().url());
    await gate;
    // Answered here, so it never reaches the engine of the project that replaced this one.
    return route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({ revision: 1 }),
    });
  });
  await page.getByTestId(`mute-${original}`).click(); // held on its way
  await expect.poll(() => sentTo.length).toBe(1);
  await page.getByTestId(`solo-${center}`).click(); // waits behind it
  await page.getByTestId(`mute-${sides}`).click(); // waits behind it

  // Leave the project (through the engine) and open a new one.
  await page.request.post("/api/project/close", { headers: AUTH });
  const created = await page.request.post("/api/projects", {
    headers: AUTH,
    data: { name: `Other ${String(Date.now())}`, sample_rate: 44100 },
  });
  expect(created.ok()).toBe(true);
  // Wait until the page has noticed that the project was replaced (its poll is 800 ms): the old
  // project's track controls are gone, so its queue has been closed.
  await expect(page.getByTestId(`mute-${original}`)).toHaveCount(0);
  const other = (await view(page)).tracks;
  release();
  await page.waitForTimeout(500);

  expect(sentTo).toHaveLength(1); // the two waiting changes were dropped, not redirected
  const now = await view(page);
  expect(now.tracks.map((t) => t.id)).toEqual(other.map((t) => t.id));
  expect(now.tracks.every((t) => !t.muted && !t.solo && t.gain === 1)).toBe(true);
  await expect(page.getByTestId("workspace-error")).toHaveCount(0);
});

test("mixer state and stem alignment survive a reload and closing and reopening the project", async ({
  page,
}) => {
  const { original, center, path } = await withStems(page);
  await page.getByTestId(`mute-${original}`).click();
  await page.getByTestId(`solo-${center}`).click();
  await page.getByTestId(`gain-${center}`).focus();
  await page.keyboard.press("ArrowLeft");
  await page.keyboard.press("ArrowLeft");
  await expect(page.getByTestId(`gain-${center}`)).toHaveAttribute("aria-valuetext", "−1.0 dB");
  await expect.poll(async () => (await view(page)).tracks[1]?.gain).toBeCloseTo(10 ** (-1 / 20), 6);
  const settled = await view(page);

  await page.reload();
  await expect(page.getByTestId(`mute-${original}`)).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByTestId(`solo-${center}`)).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByTestId(`gain-${center}`)).toHaveAttribute("aria-valuetext", "−1.0 dB");

  await page.request.post("/api/project/save", { headers: AUTH });
  await page.request.post("/api/project/close", { headers: AUTH });
  const reopened = await page.request.post("/api/projects/open", {
    headers: AUTH,
    data: { path },
  });
  expect(reopened.ok()).toBe(true);
  const again = await view(page);
  expect(again.tracks).toEqual(settled.tracks);
  // The clips did not move: the stems are still aligned sample for sample.
  expect(again.clips.map((c) => [c.track_id, c.timeline_start, c.duration])).toEqual(
    settled.clips.map((c) => [c.track_id, c.timeline_start, c.duration]),
  );
  const starts = new Set(again.clips.map((c) => c.timeline_start));
  expect(starts.size).toBe(1);
  await expect(page.getByTestId(`mute-${original}`)).toHaveAttribute("aria-pressed", "true");
});
