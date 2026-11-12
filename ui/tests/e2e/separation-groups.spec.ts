import { readdirSync } from "node:fs";
import { join } from "node:path";

import type { Page } from "@playwright/test";

import { expect, test } from "./fixtures";
import { AUTH, prepare, start, stemCount } from "./separation-helpers";

// Stem groups and stem placement (S4c) on the isolated engine started with
// --enable-test-separators (Playwright project "separation").

interface Clip {
  id: string;
  track_id: string;
  source_id: string;
  source_in: number;
  timeline_start: number;
  duration: number;
}
interface View {
  revision: number;
  tracks: { id: string; name: string }[];
  clips: Clip[];
  sources: {
    id: string;
    derived?: { parent_source_id: string; provenance_key: string } | null;
    media?: { frames: number } | null;
  }[];
}

async function view(page: Page): Promise<View> {
  return (await (await page.request.get("/api/project", { headers: AUTH })).json()) as View;
}

const stemClips = (v: View) =>
  v.clips.filter((c) => v.sources.find((s) => s.id === c.source_id)?.derived);

/** "m:ss.mmm" as seconds. */
function seconds(text: string | null): number {
  const m = /^(\d+):(\d+\.\d+)$/.exec((text ?? "").trim());
  if (!m) throw new Error(`not a position: ${String(text)}`);
  return Number(m[1]) * 60 + Number(m[2]);
}

async function clickLane(page: Page, fraction: number) {
  const lane = page.locator('[data-testid^="lane-"]').first();
  const box = await lane.boundingBox();
  if (!box) throw new Error("lane not visible");
  await page.mouse.click(box.x + box.width * fraction, box.y + box.height / 2);
}

function recordPlacements(page: Page): number[] {
  const at: number[] = [];
  page.on("request", (r) => {
    if (r.method() === "POST" && r.url().endsWith("/api/project/placements")) {
      at.push((r.postDataJSON() as { at: number }).at);
    }
  });
  return at;
}

async function separated(page: Page, seconds_ = 4, model = "test-mid-side") {
  const prepared = await prepare(page, seconds_);
  await start(page, prepared.sourceId, model);
  await expect(page.getByTestId("stem-run")).toHaveCount(1);
  return prepared;
}

test("stems are placed at the playhead by default, sample-exact and in step", async ({ page }) => {
  await separated(page);
  const at = recordPlacements(page);
  await clickLane(page, 0.4);
  const shown = seconds(await page.getByTestId("playhead-time").textContent());
  expect(shown).toBeGreaterThan(0.5);

  await expect(page.getByTestId("place-at-playhead")).toBeChecked();
  await page.getByTestId("place-stems").click();
  await expect(page.getByTestId("place-message")).toContainText("Added 2 stems");
  expect(at).toHaveLength(1);
  const sample = at[0] ?? -1;
  expect(Number.isInteger(sample)).toBe(true);
  expect(Math.abs(sample / 44100 - shown)).toBeLessThan(0.0015);

  const v = await view(page);
  const clips = stemClips(v);
  expect(clips).toHaveLength(2);
  expect(new Set(clips.map((c) => c.track_id)).size).toBe(2);
  for (const c of clips) {
    expect(c.timeline_start).toBe(sample);
    expect(c.source_in).toBe(0);
    expect(c.duration).toBe(v.sources.find((s) => s.id === c.source_id)?.media?.frames);
  }
  expect(new Set(clips.map((c) => c.duration)).size).toBe(1);
});

test("the start-of-project option places the stems at sample 0 from any playhead", async ({
  page,
}) => {
  await separated(page);
  const at = recordPlacements(page);
  await clickLane(page, 0.6);
  await page.getByTestId("place-at-start").check();
  await page.getByTestId("place-stems").click();
  await expect(page.getByTestId("place-message")).toContainText("Added 2 stems at 0:00.000");
  expect(at).toEqual([0]);
  const clips = stemClips(await view(page));
  expect(clips.map((c) => c.timeline_start)).toEqual([0, 0]);
  expect(clips.map((c) => c.source_in)).toEqual([0, 0]);
});

test("the original is not added unless asked, with a loudness warning", async ({ page }) => {
  const { sourceId } = await separated(page);
  // The imported original already has a clip: the option says so and cannot add a second one.
  await expect(page.getByTestId("place-original")).toBeDisabled();
  await expect(page.getByTestId("place-original-note")).toContainText("already on the timeline");

  // With the original taken off the timeline the option is offered, with the warning.
  const before = await view(page);
  const originalClip = before.clips.find((c) => c.source_id === sourceId);
  if (!originalClip) throw new Error("no original clip");
  expect(
    (await page.request.delete(`/api/project/clips/${originalClip.id}`, { headers: AUTH })).ok(),
  ).toBe(true);
  await expect(page.getByTestId("place-original")).toBeEnabled();
  await expect(page.getByTestId("place-original")).not.toBeChecked();
  await expect(page.getByTestId("place-original-note")).toContainText("louder");
  await expect(page.getByTestId("place-original-note")).toContainText("clip");

  // Not ticked: only the stems are added.
  await page.getByTestId("place-at-start").check();
  await page.getByTestId("place-stems").click();
  await expect(page.getByTestId("place-message")).toContainText("Added 2 stems");
  expect((await view(page)).clips.some((c) => c.source_id === sourceId)).toBe(false);
});

test("the original is added with the stems, on its own track, when asked", async ({ page }) => {
  const { sourceId } = await separated(page);
  const before = await view(page);
  const originalClip = before.clips.find((c) => c.source_id === sourceId);
  if (!originalClip) throw new Error("no original clip");
  await page.request.delete(`/api/project/clips/${originalClip.id}`, { headers: AUTH });
  await expect(page.getByTestId("place-original")).toBeEnabled();

  await page.getByTestId("place-original").check();
  await page.getByTestId("place-at-start").check();
  await page.getByTestId("place-stems").click();
  await expect(page.getByTestId("place-message")).toContainText("Added 2 stems");
  const v = await view(page);
  const mine = v.clips.filter((c) => c.timeline_start === 0);
  expect(mine).toHaveLength(3);
  expect(new Set(mine.map((c) => c.track_id)).size).toBe(3);
  // The original is not part of the stem group.
  await expect(page.getByTestId("stem-group")).toHaveCount(1);
  await expect(page.getByTestId("stem-group-count")).toHaveText("2 stems");
});

test("placed stems appear as one group with honest labels and the engine's rights view", async ({
  page,
}) => {
  await separated(page);
  await page.getByTestId("place-stems").click();
  const group = page.getByTestId("stem-group");
  await expect(group).toHaveCount(1);
  await expect(page.getByTestId("stem-group-label")).toHaveText("tone.wav · test-mid-side");
  await expect(page.getByTestId("stem-group-count")).toHaveText("2 stems");
  await expect(group.locator('[data-testid^="lane-"]')).toHaveCount(2);
  await expect(group).toContainText("test double");
  await expect(page.getByTestId("stem-group-local-only")).toBeVisible();
  await expect(page.getByTestId("stem-group-local-only")).toHaveAttribute("title", /.+/);
  await expect(group).not.toContainText(/vocal|drum|bass|instrument/i);
  // The header never suggests that the stems are edited together (that is a later milestone).
  await expect(page.getByTestId("stem-group-help")).toHaveText(
    "Edits apply to one stem at a time.",
  );
  await expect(group).not.toContainText(/linked|all stems|together/i);
  // The run is now fully on the timeline: nothing left to add twice.
  await expect(page.getByTestId("place-stems")).toBeDisabled();
  await expect(page.getByTestId("stem-run")).toContainText("2 of 2 on the timeline");
});

test("a double click places the stems once", async ({ page }) => {
  await separated(page);
  const at = recordPlacements(page);
  await page.getByTestId("place-stems").dblclick();
  await expect(page.getByTestId("place-message")).toContainText("Added 2 stems");
  expect(at).toHaveLength(1);
  expect(stemClips(await view(page))).toHaveLength(2);
});

test("folding a group changes only the view: lanes hide, data, mix and playback stay", async ({
  page,
}) => {
  await separated(page);
  await page.getByTestId("place-at-start").check();
  await page.getByTestId("place-stems").click();
  const group = page.getByTestId("stem-group");
  await expect(group.locator('[data-testid^="lane-"]')).toHaveCount(2);

  const mix = async () => {
    const response = await page.request.get("/api/project/render?start=0&end=88200", {
      headers: AUTH,
    });
    return Buffer.from(await response.body()).toString("base64");
  };
  const mixBefore = await mix();
  expect(mixBefore.length).toBeGreaterThan(1000);
  const exportBefore = await exportBytes(page);
  // An export is recorded in the project, so the comparison starts after the first one.
  const manifestBefore = JSON.stringify(await view(page));

  const toggle = page.getByTestId("stem-group-toggle");
  await expect(toggle).toHaveAttribute("aria-expanded", "true");
  await toggle.click();
  await expect(toggle).toHaveAttribute("aria-expanded", "false");
  await expect(group).toHaveAttribute("data-collapsed", "true");
  await expect(group.locator('[data-testid^="lane-"]')).toHaveCount(0);
  await expect(page.getByTestId("stem-group-overview")).toBeVisible();
  // The overview draws the stems' waveforms (one small clip per stem).
  await expect(page.getByTestId("overview-clip")).toHaveCount(2);
  await expect(page.getByTestId("stem-group-label")).toBeVisible();
  await expect(page.getByTestId("stem-group-count")).toHaveText("2 stems");

  // Nothing in the project changed, and the engine renders the same mix.
  expect(JSON.stringify(await view(page))).toBe(manifestBefore);
  expect(await mix()).toBe(mixBefore);
  expect(await exportBytes(page)).toBe(exportBefore);

  // Playback still works with the group folded.
  await page.getByTestId("play").click();
  await expect(page.getByTestId("play")).toHaveAttribute("aria-pressed", "true");
  await expect
    .poll(async () => page.getByTestId("playhead-time").textContent(), { timeout: 5_000 })
    .not.toBe("0:00.000");
  await page.getByTestId("play").click();

  await toggle.click();
  await expect(group.locator('[data-testid^="lane-"]')).toHaveCount(2);
  await expect(page.getByTestId("stem-group-overview")).toHaveCount(0);
  const shape = (v: View) => JSON.stringify([v.tracks, v.clips, v.sources]);
  expect(shape(await view(page))).toBe(shape(JSON.parse(manifestBefore) as View));
});

test("the fold is remembered per project in this browser, never in the project", async ({
  page,
}) => {
  const { path } = await separated(page);
  await page.getByTestId("place-stems").click();
  await expect(page.getByTestId("stem-group")).toHaveCount(1);
  const revision = (await view(page)).revision;
  await page.getByTestId("stem-group-toggle").click();
  await expect(page.getByTestId("stem-group")).toHaveAttribute("data-collapsed", "true");
  expect((await view(page)).revision).toBe(revision); // folding is not an edit

  await page.reload();
  await expect(page.getByTestId("stem-group")).toHaveAttribute("data-collapsed", "true");

  // Another project with the very same audio and model has the same group id, but its own
  // preference: it starts unfolded and does not inherit this one.
  const groupId = await page.getByTestId("stem-group").getAttribute("data-group-id");
  expect(groupId).toBeTruthy();
  await page.getByTestId("close-project").click();
  await expect(page.getByTestId("project-start")).toBeVisible();
  const other = await page.request.post("/api/projects", {
    headers: AUTH,
    data: { name: `Twin ${String(Date.now())}`, sample_rate: 44100 },
  });
  expect(other.ok()).toBe(true);
  await expect(page.getByTestId("workspace")).toBeVisible();
  const second = await prepareInOpenProject(page, 4);
  await start(page, second, "test-mid-side");
  await expect(page.getByTestId("stem-run")).toHaveCount(1);
  await page.getByTestId("place-stems").click();
  await expect(page.getByTestId("stem-group")).toHaveCount(1);
  expect(await page.getByTestId("stem-group").getAttribute("data-group-id")).toBe(groupId);
  await expect(page.getByTestId("stem-group")).toHaveAttribute("data-collapsed", "false");

  // Back in the first project, its fold is still remembered.
  await page.getByTestId("close-project").click();
  await expect(page.getByTestId("project-start")).toBeVisible();
  const reopened = await page.request.post("/api/projects/open", { headers: AUTH, data: { path } });
  expect(reopened.ok()).toBe(true);
  await expect(page.getByTestId("stem-group")).toHaveAttribute("data-collapsed", "true");
  // The group is derived from what the manifest stores, so it has the same identity after a
  // save, close and reopen.
  await expect(page.getByTestId("stem-group")).toHaveAttribute("data-group-id", groupId ?? "");
});

async function prepareInOpenProject(page: Page, secondsLong: number): Promise<string> {
  const { tone } = await import("./separation-helpers");
  const upload = await page.request.post("/api/project/import", {
    headers: AUTH,
    params: { filename: "tone.wav" },
    data: tone(secondsLong),
  });
  expect(upload.status()).toBe(202);
  let id = "";
  await expect
    .poll(async () => {
      const v = await view(page);
      id = v.sources[0]?.id ?? "";
      return id !== "" && v.clips.length === 1;
    })
    .toBe(true);
  return id;
}

test("two runs of one source make two groups that never merge", async ({ page }) => {
  const { sourceId } = await separated(page, 2);
  await start(page, sourceId, "test-slow");
  await expect(page.getByTestId("stem-run")).toHaveCount(2, { timeout: 30_000 });

  const runs = page.getByTestId("stem-run");
  await expect(runs.nth(0).getByTestId("place-stems")).toBeEnabled();
  await runs.nth(0).getByTestId("place-stems").click();
  await expect(page.getByTestId("place-message")).toContainText("Added 2 stems");
  await expect(page.getByTestId("stem-group")).toHaveCount(1);

  await runs.nth(1).getByTestId("place-stems").click();
  await expect(page.getByTestId("stem-group")).toHaveCount(2);
  const ids = await page
    .getByTestId("stem-group")
    .evaluateAll((els) => els.map((e) => e.getAttribute("data-group-id")));
  expect(new Set(ids).size).toBe(2);
  await expect(page.getByTestId("stem-group-count")).toHaveText(["2 stems", "2 stems"]);
  const labels = await page.getByTestId("stem-group-label").allTextContents();
  expect(new Set(labels).size).toBe(2);
});

test("stems that vanished are refused with nothing placed, even from a stale view", async ({
  page,
}) => {
  await separated(page);
  // Freeze the page's project poll so that it still shows two stems to add.
  let release: () => void = () => undefined;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  let holding = true;
  await page.route("**/api/project", async (route) => {
    if (holding) await gate;
    await route.continue();
  });
  const list = (await (await page.request.get("/api/project/stems", { headers: AUTH })).json()) as {
    stems: { id: string }[];
  };
  const [gone] = list.stems;
  if (!gone) throw new Error("no stems");
  expect((await page.request.delete(`/api/project/stems/${gone.id}`, { headers: AUTH })).ok()).toBe(
    true,
  );
  await expect(page.getByTestId("place-stems")).toHaveText("Add 2 stems"); // the stale view

  holding = false; // the click's own fresh read of the project goes through; the poll stays held
  await page.getByTestId("place-stems").click();
  await expect(page.getByTestId("place-message")).toContainText("no longer in this project");
  await expect(page.getByTestId("place-message")).toContainText("Nothing was added");
  expect(stemClips(await view(page))).toHaveLength(0);
  release();
  await expect(page.getByTestId("place-stems")).toHaveText("Add 1 stem");
});

test("a placement answered after the project was closed shows nowhere", async ({ page }) => {
  await separated(page);
  let release: () => void = () => undefined;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  let reached: () => void = () => undefined;
  const held = new Promise<void>((resolve) => {
    reached = resolve;
  });
  await page.route("**/api/project/placements", async (route) => {
    const response = await route.fetch(); // the engine places the stems in the first project
    reached();
    await gate;
    await route.fulfill({ response });
  });
  await page.getByTestId("place-stems").click();
  await held;

  // The engine refuses to open a project while another is open, so the UI always passes through
  // the start screen and the panel is unmounted; the guards in StemPlacement are defence in depth
  // and this test pins the visible outcome only.
  await page.getByTestId("close-project").click();
  await expect(page.getByTestId("project-start")).toBeVisible();
  const other = await page.request.post("/api/projects", {
    headers: AUTH,
    data: { name: `Other ${String(Date.now())}`, sample_rate: 44100 },
  });
  expect(other.ok()).toBe(true);
  await expect(page.getByTestId("workspace")).toBeVisible();

  release();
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
  await expect(page.getByTestId("place-message")).toHaveCount(0);
  await expect(page.getByTestId("stem-group")).toHaveCount(0);
  expect(stemClips(await view(page))).toHaveLength(0);
  expect(await stemCount(page)).toBe(0);
});

async function selectOnFirstStemLane(page: Page, from: number, to: number) {
  const lane = page.getByTestId("stem-group").locator('[data-testid^="lane-"]').first();
  const box = await lane.boundingBox();
  if (!box) throw new Error("lane not visible");
  const y = box.y + box.height / 2;
  await page.mouse.move(box.x + box.width * from, y);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * ((from + to) / 2), y, { steps: 4 });
  await page.mouse.move(box.x + box.width * to, y, { steps: 4 });
  await page.mouse.up();
}

// Since S4k (ADR-0023) stems placed together are linked: a trim applies to every stem at the
// same samples by default, and to one stem only when the user turns that off.
test("trimming one stem trims its linked siblings identically, or only itself on request", async ({
  page,
}) => {
  await separated(page);
  await page.getByTestId("place-at-start").check();
  await page.getByTestId("place-stems").click();
  await expect(page.getByTestId("stem-group").locator('[data-testid^="lane-"]')).toHaveCount(2);
  const before = stemClips(await view(page));

  await selectOnFirstStemLane(page, 0.2, 0.6);
  await page.getByTestId("trim").click();
  await expect
    .poll(
      async () =>
        stemClips(await view(page)).filter((c) => c.duration !== before[0]?.duration).length,
    )
    .toBe(2);
  const linked = stemClips(await view(page));
  expect(new Set(linked.map((c) => `${String(c.timeline_start)}/${String(c.duration)}`)).size).toBe(
    1,
  );
  expect(new Set(linked.map((c) => c.source_in)).size).toBe(1);
  expect(linked[0]?.source_in).toBe(linked[0]?.timeline_start);

  // One stem only: its sibling is byte-for-byte what it was.
  await selectOnFirstStemLane(page, 0.3, 0.4);
  await page.getByTestId("edit-together").uncheck();
  await page.getByTestId("trim").click();
  await expect
    .poll(
      async () =>
        stemClips(await view(page)).filter((c) => c.duration !== linked[0]?.duration).length,
    )
    .toBe(1);
  const after = stemClips(await view(page));
  const kept = after.filter((c) => c.duration === linked[0]?.duration);
  expect(kept).toHaveLength(1);
  expect(kept[0]).toEqual(linked.find((c) => c.id === kept[0]?.id));
  await expect(page.getByTestId("stem-group-count")).toHaveText("2 stems");
});

test("group headers: keyboard, focus, no covered controls and no overflow at every width", async ({
  page,
}) => {
  await separated(page);
  await page.getByTestId("place-stems").click();
  const toggle = page.getByTestId("stem-group-toggle");
  await expect(toggle).toBeVisible();

  // Space on the toggle folds the group and does not start playback.
  await toggle.focus();
  await page.keyboard.press("Space");
  await expect(toggle).toHaveAttribute("aria-expanded", "false");
  await expect(toggle).toBeFocused();
  await expect(page.getByTestId("play")).toHaveAttribute("aria-pressed", "false");
  await page.keyboard.press("Enter");
  await expect(toggle).toHaveAttribute("aria-expanded", "true");
  await expect(page.getByTestId("play")).toHaveAttribute("aria-pressed", "false");
  await expect(toggle).toHaveAccessibleName(/Collapse stems: tone.wav · test-mid-side/);

  // Space on the timeline itself still plays and pauses.
  await page.getByTestId("timeline-body").focus();
  await page.keyboard.press("Space");
  await expect(page.getByTestId("play")).toHaveAttribute("aria-pressed", "true");
  await page.keyboard.press("Space");
  await expect(page.getByTestId("play")).toHaveAttribute("aria-pressed", "false");

  for (const width of [1920, 1366, 1024, 800, 390]) {
    await page.setViewportSize({ width, height: 900 });
    for (const folded of [false, true]) {
      const isFolded = (await toggle.getAttribute("aria-expanded")) === "false";
      if (isFolded !== folded) await toggle.click();
      await expect(page.getByTestId("stem-group-header")).toBeVisible();
      const problems = await page.evaluate(() => {
        const out: string[] = [];
        const vw = document.documentElement.clientWidth;
        if (document.documentElement.scrollWidth - vw > 0) out.push("horizontal scroll");
        const head = document.querySelector('[data-testid="stem-group-header"]');
        const r = head?.getBoundingClientRect();
        if (r && r.right > vw + 1) out.push("header wider than the window");
        const dock = document
          .querySelector('[data-testid="separation-panel"]')
          ?.getBoundingClientRect();
        if (
          r &&
          dock &&
          r.x < dock.right - 1 &&
          r.right > dock.x + 1 &&
          r.y < dock.bottom - 1 &&
          r.bottom > dock.y + 1
        ) {
          out.push("header under the panel");
        }
        return out;
      });
      expect(problems, `${String(width)}px folded=${String(folded)}`).toEqual([]);
    }
  }
});

async function exportBytes(page: Page): Promise<string> {
  const response = await page.request.post("/api/project/exports", {
    headers: AUTH,
    data: { kind: "selection", start: 0, end: 88200, format: "wav", subtype: "PCM_16" },
  });
  expect(response.status()).toBe(202);
  const id = ((await response.json()) as { id: string }).id;
  let filename = "";
  await expect
    .poll(async () => {
      const job = (await (await page.request.get(`/api/jobs/${id}`, { headers: AUTH })).json()) as {
        state: string;
        result?: { filename?: string } | null;
      };
      if (job.state === "failed") throw new Error("export failed");
      filename = job.result?.filename ?? "";
      return job.state;
    })
    .toBe("succeeded");
  const download = await page.request.get(`/api/project/exports/${filename}`, { headers: AUTH });
  expect(download.ok()).toBe(true);
  return Buffer.from(await download.body()).toString("base64");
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

/**
 * Holds the first read of the project's stem list (answering it later with a licensing view that
 * differs from the engine's: not a test double, publishable), and lets every later read through.
 * Resolves `held` when the first read reached the engine and `second` when the second read has
 * been delivered to the page.
 */
async function holdFirstStemRead(page: Page) {
  let reads = 0;
  let release: () => void = () => undefined;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  let markHeld: () => void = () => undefined;
  const held = new Promise<void>((resolve) => {
    markHeld = resolve;
  });
  let markSecond: () => void = () => undefined;
  const second = new Promise<void>((resolve) => {
    markSecond = resolve;
  });
  await page.route("**/api/project/stems", async (route) => {
    reads += 1;
    const mine = reads;
    const response = await route.fetch();
    if (mine === 1) {
      const body = (await response.json()) as { stems: Record<string, unknown>[] };
      markHeld();
      await gate;
      await route.fulfill({
        response,
        json: {
          ...body,
          stems: body.stems.map((s) => ({
            ...s,
            test_double: false,
            publishable: true,
            publishing_blockers: [],
          })),
        },
      });
      return;
    }
    await route.fulfill({ response });
    if (mine === 2) markSecond();
  });
  return { held, second, release };
}

test("an older stem read that arrives after a newer one does not replace it", async ({ page }) => {
  await separated(page);
  await page.getByTestId("place-stems").click();
  const group = page.getByTestId("stem-group");
  await expect(group).toContainText("test double");

  const hold = await holdFirstStemRead(page);
  await page.getByRole("button", { name: "Add track" }).click(); // revision n+1: read 1, held
  await hold.held;
  await page.getByRole("button", { name: "Add track" }).click(); // revision n+2: read 2 completes
  await hold.second;
  await expect(group).toContainText("test double");

  hold.release(); // the older answer (which says "not a test double") arrives last
  await flush(page);
  await expect(group).toContainText("test double");
  await expect(page.getByTestId("stem-group-local-only")).toBeVisible();
});

test("a stem read for a closed project never shows in the next one", async ({ page }) => {
  await separated(page);
  await page.getByTestId("place-stems").click();
  await expect(page.getByTestId("stem-group")).toContainText("test double");

  const hold = await holdFirstStemRead(page);
  await page.getByRole("button", { name: "Add track" }).click(); // read 1 for project A, held
  await hold.held;

  await page.getByTestId("close-project").click();
  await expect(page.getByTestId("project-start")).toBeVisible();
  const other = await page.request.post("/api/projects", {
    headers: AUTH,
    data: { name: `Next ${String(Date.now())}`, sample_rate: 44100 },
  });
  expect(other.ok()).toBe(true);
  await expect(page.getByTestId("workspace")).toBeVisible();
  const source = await prepareInOpenProject(page, 4);
  await start(page, source, "test-mid-side");
  await expect(page.getByTestId("stem-run")).toHaveCount(1);
  await page.getByTestId("place-stems").click();
  const group = page.getByTestId("stem-group");
  await expect(group).toContainText("test double");

  hold.release(); // project A's answer, which claims "not a test double", arrives now
  await flush(page);
  await expect(group).toContainText("test double");
  await expect(page.getByTestId("stem-group-local-only")).toBeVisible();
});

test("removing the last clip of a stem hides its group, not the stem or its media", async ({
  page,
}) => {
  const { path } = await separated(page);
  await page.getByTestId("place-stems").click();
  await expect(page.getByTestId("stem-group")).toHaveCount(1);
  const files = () => [
    readdirSync(join(path, "sources")).sort(),
    readdirSync(join(path, "analysis", "peaks")).sort(),
  ];
  const before = files();
  const stemsBefore = await stemCount(page);

  for (const clip of stemClips(await view(page))) {
    expect(
      (await page.request.delete(`/api/project/clips/${clip.id}`, { headers: AUTH })).ok(),
    ).toBe(true);
  }
  await expect(page.getByTestId("stem-group")).toHaveCount(0);
  expect(files()).toEqual(before);
  expect(await stemCount(page)).toBe(stemsBefore);
  // The stems can be put back with one click.
  await expect(page.getByTestId("place-stems")).toHaveText("Add 2 stems");
});

test("placing stems copies no media and the engine refuses bad requests whole", async ({
  page,
}) => {
  const { path } = await separated(page);
  const files = () => [
    readdirSync(join(path, "sources")).sort(),
    readdirSync(join(path, "analysis", "peaks")).sort(),
  ];
  const before = files();
  const listed = (await (
    await page.request.get("/api/project/stems", { headers: AUTH })
  ).json()) as { stems: { id: string }[] };
  const [s1, s2] = listed.stems;
  if (!s1 || !s2) throw new Error("need two stems");
  const unchanged = JSON.stringify(await view(page));
  const place = (ids: string[]) =>
    page.request.post("/api/project/placements", {
      headers: AUTH,
      data: { at: 0, items: ids.map((source_id) => ({ source_id })) },
    });

  // A request with one unknown source places nothing, not even its valid items.
  const bad = await place([s1.id, "src_000000000000"]);
  expect(bad.ok()).toBe(false);
  expect(JSON.stringify(await view(page))).toBe(unchanged);

  // A valid request creates clips only; no source or peak file is copied.
  const ok = await place([s1.id, s2.id]);
  expect(ok.ok()).toBe(true);
  expect(stemClips(await view(page))).toHaveLength(2);
  expect(files()).toEqual(before);

  // A stem that was deleted is refused the same way, and the rest of the request is not applied.
  await page.request.delete(`/api/project/clips/${stemClips(await view(page))[1]?.id ?? ""}`, {
    headers: AUTH,
  });
  expect((await page.request.delete(`/api/project/stems/${s2.id}`, { headers: AUTH })).ok()).toBe(
    true,
  );
  const afterDelete = JSON.stringify(await view(page));
  const gone = await place([s1.id, s2.id]);
  expect(gone.ok()).toBe(false);
  expect(JSON.stringify(await view(page))).toBe(afterDelete);
});

test("a stem of another project is refused and nothing is placed", async ({ page }) => {
  await separated(page);
  const listed = (await (
    await page.request.get("/api/project/stems", { headers: AUTH })
  ).json()) as { stems: { id: string }[] };
  const foreign = listed.stems.map((s) => s.id);
  await page.getByTestId("close-project").click();
  await expect(page.getByTestId("project-start")).toBeVisible();
  const other = await page.request.post("/api/projects", {
    headers: AUTH,
    data: { name: `Foreign ${String(Date.now())}`, sample_rate: 44100 },
  });
  expect(other.ok()).toBe(true);
  await expect(page.getByTestId("workspace")).toBeVisible();
  await prepareInOpenProject(page, 4); // the same audio, but never separated here
  const before = JSON.stringify(await view(page));
  const response = await page.request.post("/api/project/placements", {
    headers: AUTH,
    data: { at: 0, items: foreign.map((source_id) => ({ source_id })) },
  });
  expect(response.ok()).toBe(false);
  expect(JSON.stringify(await view(page))).toBe(before);
});
