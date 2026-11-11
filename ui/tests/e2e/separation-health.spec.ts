import { appendFileSync, chmodSync, readFileSync, unlinkSync, writeFileSync } from "node:fs";
import { join } from "node:path";

import type { Locator, Page, Request } from "@playwright/test";

import { expect, test } from "./fixtures";
import { AUTH, prepare, start, tone } from "./separation-helpers";

// Multitrack waveforms and damaged-stem presentation (S4d) on the isolated engine started with
// --enable-test-separators (Playwright project "separation"). Files are damaged inside the
// throw-away project folders this spec creates, never anywhere else.

interface View {
  revision: number;
  tracks: { id: string; name: string; muted: boolean }[];
  clips: { id: string; track_id: string; source_id: string; timeline_start: number }[];
  sources: {
    id: string;
    original_name: string;
    status: string;
    stored_path: string;
    derived?: { stem: string } | null;
    media?: { peaks_path: string; path: string } | null;
  }[];
}

async function view(page: Page): Promise<View> {
  return (await (await page.request.get("/api/project", { headers: AUTH })).json()) as View;
}

interface PeaksCall {
  sourceId: string;
  start: number;
  end: number;
  columns: number;
}

/** Every waveform request the page makes, in order. */
function recordPeaks(page: Page): PeaksCall[] {
  const calls: PeaksCall[] = [];
  page.on("request", (r) => {
    const call = peaksCall(r);
    if (call) calls.push(call);
  });
  return calls;
}

function peaksCall(r: Request): PeaksCall | undefined {
  const url = new URL(r.url());
  const m = /\/api\/project\/sources\/([^/]+)\/peaks$/.exec(url.pathname);
  if (!m?.[1]) return undefined;
  return {
    sourceId: decodeURIComponent(m[1]),
    start: Number(url.searchParams.get("start")),
    end: Number(url.searchParams.get("end")),
    columns: Number(url.searchParams.get("columns")),
  };
}

function last(calls: PeaksCall[], sourceId: string): PeaksCall | undefined {
  return calls.filter((c) => c.sourceId === sourceId).at(-1);
}

/** What a clip's canvas holds: anything drawn at all, and how much of its height is covered. */
async function wave(clip: Locator): Promise<{ drawn: boolean; extent: number }> {
  return clip.locator("canvas").evaluate((c: HTMLCanvasElement) => {
    const ctx = c.getContext("2d");
    if (!ctx || c.width === 0 || c.height === 0) return { drawn: false, extent: 0 };
    const data = ctx.getImageData(0, 0, c.width, c.height).data;
    let top = c.height;
    let bottom = -1;
    for (let y = 0; y < c.height; y++) {
      for (let x = 0; x < c.width; x++) {
        if ((data[(y * c.width + x) * 4 + 3] ?? 0) > 0) {
          top = Math.min(top, y);
          bottom = Math.max(bottom, y);
          break;
        }
      }
    }
    return { drawn: bottom >= 0, extent: bottom >= 0 ? (bottom - top + 1) / c.height : 0 };
  });
}

/** Stems are stored read-only; these throw-away test projects are opened up before damaging one. */
function writable(file: string): string {
  chmodSync(file, 0o666);
  return file;
}

const clipOf = (page: Page, clipId: string) =>
  page.locator(`[data-testid="clip"][data-clip-id="${clipId}"]`);

interface Setup {
  path: string;
  sourceId: string;
  stems: { id: string; clipId: string; file: string; peaks: string; trackId: string }[];
}

/** A 4 s project with the two test-double stems on the timeline at sample 0. */
async function withStems(page: Page, seconds = 4): Promise<Setup> {
  const prepared = await prepare(page, seconds);
  await start(page, prepared.sourceId, "test-mid-side");
  await expect(page.getByTestId("stem-run")).toHaveCount(1);
  await page.getByTestId("place-at-start").check();
  await page.getByTestId("place-stems").click();
  await expect(page.getByTestId("stem-group")).toHaveCount(1);
  return { ...prepared, stems: await stemsOf(page) };
}

async function stemsOf(page: Page): Promise<Setup["stems"]> {
  const v = await view(page);
  return v.sources
    .filter((s) => s.derived)
    .map((s) => {
      const clip = v.clips.find((c) => c.source_id === s.id);
      return {
        id: s.id,
        clipId: clip?.id ?? "",
        trackId: clip?.track_id ?? "",
        file: s.stored_path,
        peaks: s.media?.peaks_path ?? "",
      };
    });
}

async function allDrawn(page: Page, setup: Setup) {
  for (const s of setup.stems) {
    await expect.poll(async () => (await wave(clipOf(page, s.clipId))).drawn).toBe(true);
  }
}

/** Stand-in for a full-height waveform, to tell a stale answer from the right one. */
function loud(body: { scale: number; min: number[][]; max: number[][] }) {
  return {
    ...body,
    min: body.min.map((ch) => ch.map(() => -body.scale)),
    max: body.max.map((ch) => ch.map(() => body.scale)),
  };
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

test("stem waveforms are drawn from the engine's peaks and line up sample for sample", async ({
  page,
}) => {
  const calls = recordPeaks(page);
  const setup = await withStems(page);
  await allDrawn(page, setup);
  const [a, b] = setup.stems;
  if (!a || !b) throw new Error("need two stems");

  const boxA = await clipOf(page, a.clipId).boundingBox();
  const boxB = await clipOf(page, b.clipId).boundingBox();
  if (!boxA || !boxB) throw new Error("clips not visible");
  expect(boxA.x).toBe(boxB.x);
  expect(boxA.width).toBe(boxB.width);

  // The same source range and column count was asked for both, from the clip's first sample.
  const ca = last(calls, a.id);
  const cb = last(calls, b.id);
  expect(ca).toBeDefined();
  expect({ ...ca, sourceId: "" }).toEqual({ ...cb, sourceId: "" });
  expect(ca?.start).toBe(0);
  expect(Math.abs((ca?.columns ?? 0) - boxA.width)).toBeLessThanOrEqual(1);
});

test("stems placed later on the timeline start where they were placed", async ({ page }) => {
  const calls = recordPeaks(page);
  const prepared = await prepare(page, 4);
  await start(page, prepared.sourceId, "test-mid-side");
  await expect(page.getByTestId("stem-run")).toHaveCount(1);
  const lane = page.locator('[data-testid^="lane-"]').first();
  const box = await lane.boundingBox();
  if (!box) throw new Error("lane not visible");
  await page.mouse.click(box.x + box.width * 0.5, box.y + box.height / 2);
  await page.getByTestId("place-stems").click();
  await expect(page.getByTestId("stem-group")).toHaveCount(1);
  const setup: Setup = { ...prepared, stems: await stemsOf(page) };
  await allDrawn(page, setup);
  const [a, b] = setup.stems;
  if (!a || !b) throw new Error("need two stems");
  const v = await view(page);
  const at = v.clips.find((c) => c.id === a.clipId)?.timeline_start ?? 0;
  expect(at).toBeGreaterThan(0);

  const boxA = await clipOf(page, a.clipId).boundingBox();
  const boxB = await clipOf(page, b.clipId).boundingBox();
  const laneBox = await page.getByTestId(`lane-${a.trackId}`).boundingBox();
  if (!boxA || !boxB || !laneBox) throw new Error("not visible");
  expect(boxA.x).toBe(boxB.x);
  expect(boxA.width).toBe(boxB.width);
  // Its left edge is the placement sample converted at the zoom the page shows.
  const scale = ((last(calls, a.id)?.end ?? 0) - (last(calls, a.id)?.start ?? 0)) / boxA.width;
  expect(Math.abs(boxA.x - laneBox.x - at / scale)).toBeLessThan(2);
  expect(last(calls, a.id)?.start).toBe(0);
});

test("zooming and scrolling keep the stems' waveforms aligned", async ({ page }) => {
  const calls = recordPeaks(page);
  const setup = await withStems(page, 6);
  await allDrawn(page, setup);
  const [a, b] = setup.stems;
  if (!a || !b) throw new Error("need two stems");

  const aligned = async () => {
    const boxA = await clipOf(page, a.clipId).boundingBox();
    const boxB = await clipOf(page, b.clipId).boundingBox();
    expect(boxA?.x).toBe(boxB?.x);
    expect(boxA?.width).toBe(boxB?.width);
  };

  for (let i = 0; i < 3; i++) await page.getByRole("button", { name: "Zoom in" }).click();
  const slider = page.getByLabel("Scroll timeline");
  await expect(slider).toBeEnabled();
  await slider.focus();
  await page.keyboard.press("End"); // scrolled to the far end
  const position = Number(await slider.inputValue());
  expect(position).toBeGreaterThan(0);

  // Both stems end up asked for the same window starting at the scroll position.
  await expect
    .poll(() => {
      const ca = last(calls, a.id);
      const cb = last(calls, b.id);
      return ca !== undefined && cb !== undefined && ca.start === position && cb.start === position;
    })
    .toBe(true);
  const ca = last(calls, a.id);
  const cb = last(calls, b.id);
  expect({ ...ca, sourceId: "" }).toEqual({ ...cb, sourceId: "" });
  await allDrawn(page, setup);
  await aligned();

  await page.getByRole("button", { name: "Fit" }).click();
  await allDrawn(page, setup);
  await aligned();
});

async function foldedAndOpen(page: Page) {
  await page.getByTestId("stem-group-toggle").click();
}

for (const kind of ["missing", "damaged", "needs_rebuild"] as const) {
  test(`a ${kind} stem gets a labelled placeholder, a group warning and no waveform request`, async ({
    page,
  }) => {
    const calls = recordPeaks(page);
    const setup = await withStems(page);
    await allDrawn(page, setup);
    const [bad, good] = setup.stems;
    if (!bad || !good) throw new Error("need two stems");

    if (kind === "missing") unlinkSync(join(setup.path, bad.file));
    else if (kind === "damaged")
      appendFileSync(writable(join(setup.path, bad.file)), Buffer.from([0]));
    else unlinkSync(join(setup.path, bad.peaks));

    const badClip = clipOf(page, bad.clipId);
    await expect(badClip).toHaveAttribute("data-health", kind);
    const label =
      kind === "missing" ? "Missing" : kind === "damaged" ? "Damaged" : "Rebuild needed";
    await expect(badClip.getByTestId("clip-problem")).toContainText(label);
    await expect(badClip).toHaveAttribute("aria-label", new RegExp(label));
    if (kind === "damaged") {
      // The engine's own wording, from its stem listing.
      await expect(badClip.getByTestId("clip-problem")).toContainText("its size changed");
    }

    // The healthy sibling keeps its waveform; nothing is drawn or invented for the bad one.
    await expect(clipOf(page, good.clipId)).toHaveAttribute("data-health", "ok");
    expect((await wave(clipOf(page, good.clipId))).drawn).toBe(true);
    expect((await wave(badClip)).drawn).toBe(false);

    await expect(page.getByTestId("stem-group-problems")).toContainText(
      "1 of 2 stems have a problem",
    );
    await expect(page.getByTestId("stem-group-problems")).toContainText(label);

    // No further waveform request is made for it (a failing one would also log a console error).
    const before = calls.filter((c) => c.sourceId === bad.id).length;
    const goodBefore = calls.filter((c) => c.sourceId === good.id).length;
    await page.getByRole("button", { name: "Zoom in" }).click();
    await expect
      .poll(() => calls.filter((c) => c.sourceId === good.id).length)
      .toBeGreaterThan(goodBefore);
    await flush(page);
    expect(calls.filter((c) => c.sourceId === bad.id).length).toBe(before);
  });
}

test("a folded group shows the warning and the placeholders in its overview", async ({ page }) => {
  const setup = await withStems(page);
  await allDrawn(page, setup);
  const [bad] = setup.stems;
  if (!bad) throw new Error("need a stem");
  await foldedAndOpen(page);
  await expect(page.getByTestId("overview-clip")).toHaveCount(2);

  unlinkSync(join(setup.path, bad.file));
  const overview = page.getByTestId("stem-group-overview");
  await expect(overview.locator('[data-health="missing"]')).toHaveCount(1);
  await expect(overview.locator('[data-health="ok"]')).toHaveCount(1);
  await expect(overview.getByTestId("clip-problem")).toHaveText("Missing");
  await expect(page.getByTestId("stem-group-problems")).toContainText("Missing");
  await expect(page.getByTestId("stem-group")).toHaveAttribute("data-collapsed", "true");
});

test("playback is off while an audible clip uses an unusable stem, and on again once it does not", async ({
  page,
}) => {
  const setup = await withStems(page);
  await allDrawn(page, setup);
  const [bad, good] = setup.stems;
  if (!bad || !good) throw new Error("need two stems");
  const renders: string[] = [];
  page.on("request", (r) => {
    if (r.url().includes("/api/project/render")) renders.push(r.url());
  });

  // Healthy project: playable, nothing blocked.
  await expect(page.getByTestId("play")).toBeEnabled();
  await expect(page.getByTestId("play-blocked")).toHaveCount(0);

  appendFileSync(writable(join(setup.path, bad.file)), Buffer.from([0]));
  const blocked = page.getByTestId("play-blocked");
  await expect(blocked).toBeVisible();
  await expect(blocked).toContainText(/tone\.wav - (center|sides)/);
  await expect(blocked).toContainText("Damaged (its size changed)");
  await expect(page.getByTestId("play")).toBeDisabled();
  await expect(page.getByTestId("play")).toHaveAttribute("aria-describedby", "play-blocked");
  await expect(blocked).toHaveAttribute("role", "status");

  // The shortcut obeys too: nothing is rendered or played.
  await page.getByTestId("timeline-body").focus();
  await page.keyboard.press("Space");
  await flush(page);
  await expect(page.getByTestId("play")).toHaveAttribute("aria-pressed", "false");
  expect(renders).toEqual([]);

  // Muting the track that uses it takes it out of the mix, as it does for the engine.
  expect(
    (
      await page.request.patch(`/api/project/tracks/${bad.trackId}`, {
        headers: AUTH,
        data: { muted: true },
      })
    ).ok(),
  ).toBe(true);
  await expect(page.getByTestId("play-blocked")).toHaveCount(0);
  await expect(page.getByTestId("play")).toBeEnabled();
  await page.getByTestId("play").click();
  await expect(page.getByTestId("play")).toHaveAttribute("aria-pressed", "true");
  await page.getByTestId("play").click();

  // Unmuted again it blocks; with its clip removed the damaged stem is simply unused.
  await page.request.patch(`/api/project/tracks/${bad.trackId}`, {
    headers: AUTH,
    data: { muted: false },
  });
  await expect(page.getByTestId("play")).toBeDisabled();
  await page.request.delete(`/api/project/clips/${bad.clipId}`, { headers: AUTH });
  await expect(page.getByTestId("play-blocked")).toHaveCount(0);
  await expect(page.getByTestId("play")).toBeEnabled();
  const v = await view(page);
  expect(v.sources.find((s) => s.id === bad.id)?.status).toBe("damaged"); // still damaged, unused
});

test("export follows the engine's own check, not the page's", async ({ page }) => {
  const setup = await withStems(page);
  await allDrawn(page, setup);
  const [bad] = setup.stems;
  if (!bad) throw new Error("need a stem");
  appendFileSync(writable(join(setup.path, bad.file)), Buffer.from([0]));
  await expect(page.getByTestId("play")).toBeDisabled();

  const response = await page.request.post("/api/project/exports", {
    headers: AUTH,
    data: { kind: "selection", start: 0, end: 88200, format: "wav", subtype: "PCM_16" },
  });
  // Refused up front or failed as a job: either way no audio is produced from the damaged stem.
  if (response.status() === 202) {
    const id = ((await response.json()) as { id: string }).id;
    await expect
      .poll(async () => {
        const job = (await (
          await page.request.get(`/api/jobs/${id}`, { headers: AUTH })
        ).json()) as { state: string };
        return job.state;
      })
      .toBe("failed");
    const job = await (await page.request.get(`/api/jobs/${id}`, { headers: AUTH })).text();
    expect(job).toMatch(/damaged/i);
  } else {
    expect(response.ok()).toBe(false);
    expect(await response.text()).toMatch(/damaged/i);
  }
  expect((await view(page)).revision).toBeGreaterThan(0);
});

test("a stem changed without changing its size is refused by the engine when played", async ({
  page,
}) => {
  const setup = await withStems(page);
  await allDrawn(page, setup);
  const [bad] = setup.stems;
  if (!bad) throw new Error("need a stem");
  // Same length, different bytes: only the engine's checksum can tell.
  const file = writable(join(setup.path, bad.file));
  const bytes = readFileSync(file);
  const i = bytes.length - 5;
  bytes[i] = (bytes[i] ?? 0) ^ 0xff;
  writeFileSync(file, bytes);

  await flush(page);
  await expect(page.getByTestId("play")).toBeEnabled(); // the cheap status cannot know
  await page.getByTestId("play").click();
  const error = page.getByTestId("workspace-error");
  await expect(error).toBeVisible();
  await expect(error).toContainText(/checksum|damaged/i);
  await expect(page.getByTestId("play")).toHaveAttribute("aria-pressed", "false");
});

test("healthy projects stay playable and show no warning", async ({ page }) => {
  const setup = await withStems(page);
  await allDrawn(page, setup);
  await expect(page.getByTestId("stem-group-problems")).toHaveCount(0);
  await expect(page.getByTestId("play-blocked")).toHaveCount(0);
  await page.getByTestId("play").click();
  await expect(page.getByTestId("play")).toHaveAttribute("aria-pressed", "true");
  await page.getByTestId("play").click();
});

test("sixteen lanes of waveforms never run more than four requests at once", async ({ page }) => {
  const prepared = await prepare(page, 4);
  await start(page, prepared.sourceId, "test-mid-side");
  await expect(page.getByTestId("stem-run")).toHaveCount(1);
  const listed = (await (
    await page.request.get("/api/project/stems", { headers: AUTH })
  ).json()) as {
    stems: { id: string }[];
  };
  for (let i = 0; i < 8; i++) {
    const placed = await page.request.post("/api/project/placements", {
      headers: AUTH,
      data: { at: 0, items: listed.stems.map((s) => ({ source_id: s.id })) },
    });
    expect(placed.ok()).toBe(true);
  }

  // Hold every waveform answer, count the requests that are really in flight, then load the page
  // once so that no revision change cancels and restarts anything.
  let inflight = 0;
  let peak = 0;
  const open = new Set<Request>();
  page.on("request", (r) => {
    if (!peaksCall(r)) return;
    open.add(r);
    inflight = open.size;
    peak = Math.max(peak, inflight);
  });
  const done = (r: Request) => {
    open.delete(r);
    inflight = open.size;
  };
  page.on("requestfinished", done);
  page.on("requestfailed", done);
  let release: () => void = () => undefined;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  await page.route("**/peaks?*", async (route) => {
    await gate;
    await route.continue();
  });
  await page.reload();
  await expect(page.getByTestId("workspace")).toBeVisible();

  await expect.poll(() => inflight).toBe(4);
  await flush(page);
  expect(inflight).toBe(4); // the other thirteen wait their turn
  expect(peak).toBe(4);

  release();
  await expect(page.getByTestId("clip")).toHaveCount(17);
  await expect
    .poll(async () => {
      let drawn = 0;
      for (const clip of await page.getByTestId("clip").all()) {
        if ((await wave(clip)).drawn) drawn += 1;
      }
      return drawn;
    })
    .toBe(17);
  expect(peak).toBeLessThanOrEqual(4);
});

test("a waveform request made obsolete by zooming is cancelled and its answer never shows", async ({
  page,
}) => {
  const setup = await withStems(page);
  await allDrawn(page, setup);
  const failed: string[] = [];
  page.on("requestfailed", (r) => {
    if (peaksCall(r)) failed.push(r.url());
  });

  let seen = 0;
  let release: () => void = () => undefined;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  let held: () => void = () => undefined;
  const reached = new Promise<void>((resolve) => {
    held = resolve;
  });
  await page.route("**/peaks?*", async (route) => {
    seen += 1;
    if (seen > 2) {
      await route.continue(); // after the two held answers everything flows
      return;
    }
    const response = await route.fetch();
    const body = (await response.json()) as { scale: number; min: number[][]; max: number[][] };
    held();
    await gate;
    // The answer to the old zoom claims to be full height; it must never be drawn.
    await route.fulfill({ response, json: loud(body) }).catch(() => undefined);
  });

  await page.getByRole("button", { name: "Zoom in" }).click(); // asks for new peaks: held
  await reached;
  await page.getByRole("button", { name: "Zoom in" }).click(); // supersedes them
  await expect.poll(() => failed.length).toBeGreaterThan(0); // the browser cancelled the old ones

  await allDrawn(page, setup);
  for (const s of setup.stems) {
    await expect.poll(async () => (await wave(clipOf(page, s.clipId))).extent).toBeLessThan(0.8);
  }
  release();
  await flush(page);
  for (const s of setup.stems) {
    expect((await wave(clipOf(page, s.clipId))).extent).toBeLessThan(0.8);
  }
});

test("an answer for a project that was closed while loading never reaches the next one", async ({
  page,
}) => {
  await withStems(page);
  let seen = 0;
  let release: () => void = () => undefined;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  let held: () => void = () => undefined;
  const reached = new Promise<void>((resolve) => {
    held = resolve;
  });
  await page.route("**/peaks?*", async (route) => {
    seen += 1;
    if (seen !== 1) {
      await route.continue();
      return;
    }
    const response = await route.fetch();
    const body = (await response.json()) as { scale: number; min: number[][]; max: number[][] };
    held();
    await gate;
    await route.fulfill({ response, json: loud(body) }).catch(() => undefined);
  });
  await page.getByRole("button", { name: "Zoom in" }).click();
  await reached;

  await page.getByTestId("close-project").click();
  await expect(page.getByTestId("project-start")).toBeVisible();
  expect(
    (
      await page.request.post("/api/projects", {
        headers: AUTH,
        data: { name: `Next ${String(Date.now())}`, sample_rate: 44100 },
      })
    ).ok(),
  ).toBe(true);
  await expect(page.getByTestId("workspace")).toBeVisible();
  const upload = await page.request.post("/api/project/import", {
    headers: AUTH,
    params: { filename: "tone.wav" },
    data: tone(4),
  });
  expect(upload.status()).toBe(202);
  const clip = page.getByTestId("clip");
  await expect(clip).toHaveCount(1);
  await expect.poll(async () => (await wave(clip)).drawn).toBe(true);

  release();
  await flush(page);
  expect((await wave(clip)).extent).toBeLessThan(0.8);
});

test("a stem that only lacks its waveform data still plays and says it needs a rebuild", async ({
  page,
}) => {
  const setup = await withStems(page);
  await allDrawn(page, setup);
  const [stem] = setup.stems;
  if (!stem) throw new Error("need a stem");
  unlinkSync(join(setup.path, stem.peaks));

  const clip = clipOf(page, stem.clipId);
  await expect(clip).toHaveAttribute("data-health", "needs_rebuild");
  await expect(clip.getByTestId("clip-problem")).toHaveText("Rebuild needed");
  await expect(page.getByTestId("rebuild-note")).toContainText("Playback is not affected");
  // The audio is intact, so nothing stops playback, and the engine really mixes it.
  await expect(page.getByTestId("play-blocked")).toHaveCount(0);
  await expect(page.getByTestId("play")).toBeEnabled();
  await page.getByTestId("play").click();
  await expect(page.getByTestId("play")).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByTestId("workspace-error")).toHaveCount(0);
  await page.getByTestId("play").click();
});

test("an original that only lacks its waveform data plays: the engine is asked, not guessed", async ({
  page,
}) => {
  const setup = await withStems(page);
  await allDrawn(page, setup);
  const v = await view(page);
  const original = v.sources.find((s) => !s.derived);
  const clip = v.clips.find((c) => c.source_id === original?.id);
  if (!original?.media || !clip) throw new Error("no original");
  const probes: string[] = [];
  page.on("request", (r) => {
    if (r.url().includes("/api/project/render")) probes.push(r.url());
  });
  unlinkSync(join(setup.path, original.media.peaks_path));

  await expect(clipOf(page, clip.id)).toHaveAttribute("data-health", "needs_rebuild");
  await expect.poll(() => probes.length).toBeGreaterThan(0); // the one-sample question
  await flush(page);
  await expect(page.getByTestId("play-blocked")).toHaveCount(0);
  await expect(page.getByTestId("play")).toBeEnabled();
  await page.getByTestId("play").click();
  await expect(page.getByTestId("play")).toHaveAttribute("aria-pressed", "true");
  await page.getByTestId("play").click();
});

test("an original whose decoded audio is gone blocks playback with the engine's own message", async ({
  page,
}) => {
  const setup = await withStems(page);
  await allDrawn(page, setup);
  const v = await view(page);
  const original = v.sources.find((s) => !s.derived);
  const clip = v.clips.find((c) => c.source_id === original?.id);
  if (!original?.media || !clip) throw new Error("no original");
  unlinkSync(join(setup.path, original.media.path));

  await expect(clipOf(page, clip.id)).toHaveAttribute("data-health", "needs_rebuild");
  const blocked = page.getByTestId("play-blocked");
  await expect(blocked).toBeVisible();
  await expect(blocked).toContainText("tone.wav");
  await expect(blocked).toContainText(/rebuild/i); // the engine's refusal text
  await expect(page.getByTestId("play")).toBeDisabled();
  // Muting its track takes it out of the mix and the question is moot.
  await page.request.patch(`/api/project/tracks/${clip.track_id}`, {
    headers: AUTH,
    data: { muted: true },
  });
  await expect(page.getByTestId("play-blocked")).toHaveCount(0);
  await expect(page.getByTestId("play")).toBeEnabled();
});
