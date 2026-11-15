import { execFileSync } from "node:child_process";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import type { Page } from "@playwright/test";

import { expect, test, TOKEN } from "./fixtures";

// A real 3 s tone made with FFmpeg; nothing here stands in for a model or a capture device.
function makeTone(): string {
  const dir = mkdtempSync(join(tmpdir(), "xsample-studio-"));
  const wav = join(dir, "tone.wav");
  execFileSync("ffmpeg", [
    ...["-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=330:duration=3"],
    ...["-ar", "48000", "-ac", "2", wav],
  ]);
  return wav;
}

async function open(page: Page) {
  await page.goto(`/#token=${TOKEN}`);
  await expect(page.getByTestId("project-start").or(page.getByTestId("workspace"))).toBeVisible({
    timeout: 15_000,
  });
}

async function createProject(page: Page, name: string) {
  await open(page);
  if (await page.getByTestId("workspace").isVisible()) {
    await page.waitForTimeout(1000);
    await page.getByTestId("close-project").click();
    await expect(page.getByTestId("project-start")).toBeVisible();
  }
  await page.getByTestId("project-name-input").fill(name);
  await page.getByTestId("create-project").click();
  await expect(page.getByTestId("project-name")).toHaveText(name);
}

async function importTone(page: Page) {
  await page.getByTestId("import-input").setInputFiles(makeTone());
  await expect(page.getByTestId("clip")).toHaveCount(1, { timeout: 30_000 });
}

async function laneBox(page: Page) {
  const box = await page.locator('[data-testid^="lane-"]').first().boundingBox();
  if (!box) throw new Error("lane not visible");
  return box;
}

const playheadText = (page: Page) => page.getByTestId("playhead-time").textContent();

test("the studio has five pages and each one opens", async ({ page, consoleErrors }) => {
  await createProject(page, `Nav ${String(Date.now())}`);
  for (const id of ["tab-create", "tab-sample", "tab-project", "tab-library", "tab-system"]) {
    await expect(page.getByTestId(id)).toBeVisible();
  }
  await expect(page.getByTestId("tab-project")).toHaveAttribute("aria-current", "page");

  await page.getByTestId("tab-create").click();
  await expect(page.getByTestId("create-page")).toBeVisible();
  await page.getByTestId("tab-sample").click();
  await expect(page.getByTestId("sample-page")).toBeVisible();
  await page.getByTestId("tab-library").click();
  await expect(page.getByTestId("library-page")).toBeVisible();
  await page.getByTestId("tab-system").click();
  await expect(page.getByTestId("library-page")).toHaveCount(0);
  await page.getByTestId("tab-project").click();
  await expect(page.getByTestId("workspace")).toBeVisible();
  expect(consoleErrors, consoleErrors.join(" | ")).toEqual([]);
});

test("Create keeps a brief in the browser and never offers generation it cannot do", async ({
  page,
  consoleErrors,
}) => {
  await open(page);
  await page.getByTestId("tab-create").click();
  await expect(page.getByTestId("create-status")).toHaveText("Generation unavailable");
  await expect(page.getByTestId("create-generate")).toBeDisabled();
  await expect(page.getByTestId("create-why")).toContainText("no generative model installed");
  await expect(page.getByTestId("create-capabilities").locator("li")).toHaveCount(7);

  await page.getByTestId("create-description").fill("slow brushed drums");
  await page.reload();
  await page.getByTestId("tab-create").click();
  await expect(page.getByTestId("create-description")).toHaveValue("slow brushed drums");
  await page.getByTestId("create-clear").click();
  await expect(page.getByTestId("create-description")).toHaveValue("");
  expect(consoleErrors, consoleErrors.join(" | ")).toEqual([]);
});

test("Sample: import, see the waveform, listen, add to the timeline, use as reference", async ({
  page,
  consoleErrors,
}) => {
  const name = `Sample ${String(Date.now())}`;
  await createProject(page, name);
  await page.getByTestId("tab-sample").click();
  await expect(page.getByTestId("sample-project")).toHaveText(name);
  await expect(page.getByTestId("sample-empty")).toBeVisible();

  await page.getByTestId("import-input").setInputFiles(makeTone());
  const card = page.getByTestId("sample-source");
  await expect(card).toHaveCount(1, { timeout: 30_000 });
  await expect(card).toContainText("tone.wav");
  await expect(card).toContainText("3.00 s");
  await expect(page.getByTestId("sample-wave")).toHaveAttribute("data-drawn", "true", {
    timeout: 10_000,
  });
  await expect
    .poll(() =>
      page.locator('[data-testid="sample-wave"] canvas').evaluate((el) => {
        const c = el as HTMLCanvasElement;
        const data = c.getContext("2d")?.getImageData(0, 0, c.width, c.height).data;
        return data ? data.some((v, i) => i % 4 === 3 && v > 0) : false;
      }),
    )
    .toBe(true);

  // Listening plays the source itself; a second click stops it.
  const listen = page.getByTestId("sample-audition");
  await listen.click();
  await expect(listen).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByTestId("sample-elapsed")).toBeVisible();
  await listen.click();
  await expect(listen).toHaveAttribute("aria-pressed", "false");

  await page.getByTestId("sample-place").click();
  await expect(page.getByTestId("sample-note")).toContainText("added to the end of the timeline");

  await page.getByTestId("sample-reference").click();
  await expect(page.getByTestId("create-reference")).toContainText("tone.wav");
  await expect(page.getByTestId("create-reference")).toContainText(name);

  // The editor shows the import and the placed copy: two tracks, six seconds.
  await page.getByTestId("tab-project").click();
  await expect(page.getByTestId("track-item")).toHaveCount(2);
  await expect(page.getByTestId("clip")).toHaveCount(2);
  expect(consoleErrors, consoleErrors.join(" | ")).toEqual([]);
});

test("Sample without a project asks for one instead of offering import", async ({ page }) => {
  await open(page);
  if (await page.getByTestId("workspace").isVisible()) {
    await page.waitForTimeout(1000);
    await page.getByTestId("close-project").click();
  }
  await page.getByTestId("tab-sample").click();
  await expect(page.getByTestId("start-hint")).toContainText("Samples live inside a project");
  await expect(page.getByTestId("import-input")).toHaveCount(0);
});

test("Editor: pause keeps the position, play continues from it, stop ends playback", async ({
  page,
  consoleErrors,
}) => {
  await createProject(page, `Pause ${String(Date.now())}`);
  await importTone(page);
  const play = page.getByTestId("play");
  await expect(page.getByTestId("stop")).toBeDisabled();
  await play.click();
  await expect(play).toHaveText("Pause");
  await expect.poll(() => playheadText(page), { timeout: 5_000 }).not.toBe("0:00.000");
  await page.waitForTimeout(400);
  await play.click();
  await expect(play).toHaveText("Play");
  const paused = await playheadText(page);
  expect(paused).not.toBe("0:00.000");
  await page.waitForTimeout(300);
  expect(await playheadText(page)).toBe(paused); // a pause, not a return to the start

  // Play again asks the engine for the mix from the paused position, not from zero.
  const request = page.waitForRequest((r) => r.url().includes("/api/project/render?"));
  await play.click();
  const start = Number(new URL((await request).url()).searchParams.get("start"));
  expect(start).toBeGreaterThan(0);
  await expect(play).toHaveText("Pause");
  await page.getByTestId("stop").click();
  await expect(play).toHaveText("Play");
  await expect(page.getByTestId("stop")).toBeDisabled();
  expect(await playheadText(page)).toBe(paused);

  // The listening volume is a browser setting: it sends nothing to the engine.
  let edits = 0;
  page.on("request", (r) => {
    if (r.method() !== "GET") edits += 1;
  });
  await page.getByTestId("monitor-volume").fill("40");
  await expect(page.getByTestId("monitor-volume")).toHaveValue("40");
  expect(edits).toBe(0);
  expect(consoleErrors, consoleErrors.join(" | ")).toEqual([]);
});

test("Editor: the whole mix can be exported without a selection", async ({
  page,
  consoleErrors,
}) => {
  const name = `Mix ${String(Date.now())}`;
  await createProject(page, name);
  await expect(page.getByTestId("export-mix")).toBeDisabled(); // nothing to export yet
  await importTone(page);
  await page.getByTestId("export-mix").click();
  const item = page.getByTestId("export-list").locator("li");
  await expect(item).toHaveCount(1, { timeout: 30_000 });
  await expect(item).toContainText("mix");
  await expect(item).toContainText("3.00 s");
  expect(consoleErrors, consoleErrors.join(" | ")).toEqual([]);
});

test("Editor shortcuts: space, S, undo, redo, delete; none of them while typing", async ({
  page,
  consoleErrors,
}) => {
  await createProject(page, `Keys ${String(Date.now())}`);
  await importTone(page);
  const play = page.getByTestId("play");
  const box = await laneBox(page);

  // With nothing focused, Space plays and pauses.
  await page.getByTestId("project-name").click();
  await page.keyboard.press("Space");
  await expect(play).toHaveAttribute("aria-pressed", "true");
  await page.keyboard.press("Space");
  await expect(play).toHaveAttribute("aria-pressed", "false");

  // Click puts the playhead in the clip and picks it; S splits there.
  await page.mouse.click(box.x + box.width * 0.5, box.y + box.height / 2);
  await page.keyboard.press("s");
  await expect(page.getByTestId("clip")).toHaveCount(2);
  await page.keyboard.press("Control+z");
  await expect(page.getByTestId("clip")).toHaveCount(1);
  await page.keyboard.press("Control+y");
  await expect(page.getByTestId("clip")).toHaveCount(2);
  await page.keyboard.press("Delete");
  await expect(page.getByTestId("clip")).toHaveCount(1);
  await page.keyboard.press("Control+z");
  await expect(page.getByTestId("clip")).toHaveCount(2);

  // In a text field the same keys are text.
  const field = page.getByLabel("Sample name");
  await field.click();
  await page.keyboard.type("s s");
  await page.keyboard.press("Delete");
  await expect(field).toHaveValue("s s");
  await expect(page.getByTestId("clip")).toHaveCount(2);
  await expect(play).toHaveAttribute("aria-pressed", "false");
  expect(consoleErrors, consoleErrors.join(" | ")).toEqual([]);
});

test("Editor: the Move tool drags a clip along its track, snapped, as one undoable edit", async ({
  page,
  consoleErrors,
}) => {
  await createProject(page, `Drag ${String(Date.now())}`);
  await importTone(page);
  const bar = page.locator(".project-bar");
  await expect(bar).toContainText("3.00 s");
  await page.getByTestId("tool-move").click();
  await expect(page.getByTestId("tool-move")).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByTestId("snap")).toBeChecked();

  const box = await laneBox(page);
  const y = box.y + box.height / 2;
  const moved = page.waitForRequest((r) => /\/clips\/[^/]+\/move$/.test(r.url()));
  await page.mouse.move(box.x + box.width * 0.3, y);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.45, y, { steps: 4 });
  await page.mouse.move(box.x + box.width * 0.6, y, { steps: 4 });
  await page.mouse.up();
  const body = (await moved).postDataJSON() as { timeline_start: number };
  // 30 % of a 3 s view is 0.9 s; snapping puts the clip on a multiple of 0.1 s (4800 samples).
  expect(body.timeline_start % 4800).toBe(0);
  expect(body.timeline_start).toBeGreaterThanOrEqual(4800 * 8);
  expect(body.timeline_start).toBeLessThanOrEqual(4800 * 10);
  await expect(bar).toContainText(`${(3 + body.timeline_start / 48000).toFixed(2)} s`);

  // The drag was one edit: a single undo puts the clip back.
  await page.getByTestId("undo").click();
  await expect(bar).toContainText("3.00 s");
  await expect(page.getByTestId("workspace-error")).toHaveCount(0);
  expect(consoleErrors, consoleErrors.join(" | ")).toEqual([]);
});

test("Library: search, rename the open project, open another one into the editor", async ({
  page,
  consoleErrors,
}) => {
  const stamp = String(Date.now());
  await createProject(page, `LibA ${stamp}`);
  await page.getByTestId("close-project").click();
  await expect(page.getByTestId("project-start")).toBeVisible();
  await createProject(page, `LibB ${stamp}`);
  await importTone(page);

  await page.getByTestId("tab-library").click();
  const projects = page.getByTestId("library-projects").locator("li");
  await page.getByTestId("library-search").fill(stamp);
  await expect(projects).toHaveCount(2);
  await expect(page.getByTestId("library-sources")).toHaveCount(0); // the search hides tone.wav
  await page.getByTestId("library-search").fill("tone");
  await expect(page.getByTestId("library-sources").locator("li")).toHaveCount(1);
  await expect(page.getByTestId("library-no-projects")).toBeVisible();

  await page.getByTestId("library-search").fill("");
  await page.getByTestId("library-rename-input").fill(`LibB renamed ${stamp}`);
  await page.getByTestId("library-rename").click();
  await expect(page.getByTestId("library-current").locator("h2")).toHaveText(
    `LibB renamed ${stamp}`,
  );

  await page.getByTestId("library-search").fill(`LibA ${stamp}`);
  await expect(projects).toHaveCount(1);
  await projects.getByTestId("library-open").click();
  await expect(page.getByTestId("project-name")).toHaveText(`LibA ${stamp}`);
  await expect(page.getByTestId("tab-project")).toHaveAttribute("aria-current", "page");
  expect(consoleErrors, consoleErrors.join(" | ")).toEqual([]);
});

test("the new pages have no horizontal scroll at common widths", async ({ page }) => {
  await createProject(page, `Wide ${String(Date.now())}`);
  await importTone(page);
  for (const tab of ["tab-create", "tab-sample", "tab-library", "tab-project"]) {
    await page.getByTestId(tab).click();
    for (const width of [1920, 1366, 1024, 800, 390]) {
      await page.setViewportSize({ width, height: 900 });
      await page.waitForTimeout(150);
      const overflow = await page.evaluate(
        () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
      );
      expect(overflow, `${tab} at ${String(width)} px`).toBeLessThanOrEqual(0);
    }
    await page.setViewportSize({ width: 1366, height: 900 });
  }
});
