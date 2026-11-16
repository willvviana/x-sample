import { execFileSync } from "node:child_process";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import type { Page } from "@playwright/test";

import { expect, test, TOKEN } from "./fixtures";

// Arranging in the Editor against the real engine: duplicate, copy/paste, moving a clip to
// another track, track order, a crossfade at a cut, and the playback meters. Each is checked
// by what the engine then stores.

const AUTH = { Authorization: `Bearer ${TOKEN}` };

interface View {
  tracks: { id: string; name: string }[];
  clips: {
    id: string;
    track_id: string;
    timeline_start: number;
    duration: number;
    fade_in: number;
    fade_out: number;
  }[];
  undo: { undo_label: string | null };
}

async function view(page: Page): Promise<View> {
  return (await (await page.request.get("/api/project", { headers: AUTH })).json()) as View;
}

test("duplicate, copy/paste, move to a track, track order, crossfade and meters", async ({
  page,
  consoleErrors,
}) => {
  const dir = mkdtempSync(join(tmpdir(), "xsample-arrange-"));
  const wav = join(dir, "tone.wav");
  execFileSync("ffmpeg", [
    ...["-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=330:duration=3"],
    ...["-ar", "48000", "-ac", "2", "-c:a", "pcm_s24le", wav],
  ]);
  await page.goto(`/#token=${TOKEN}`);
  await expect(page.getByTestId("project-start").or(page.getByTestId("workspace"))).toBeVisible({
    timeout: 15_000,
  });
  if (await page.getByTestId("workspace").isVisible()) {
    await page.waitForTimeout(1000);
    await page.getByTestId("close-project").click();
    await expect(page.getByTestId("project-start")).toBeVisible();
  }
  await page.getByTestId("project-name-input").fill(`Arrange ${String(Date.now())}`);
  await page.getByTestId("create-project").click();
  await page.getByTestId("import-input").setInputFiles(wav);
  await expect(page.getByTestId("clip")).toHaveCount(1, { timeout: 30_000 });
  const first = (await view(page)).clips[0];
  if (!first) throw new Error("no clip");

  // Crossfade at a cut (audio exists on both sides of it): the halves overlap by the fade.
  const cut = await page.request.post(`/api/project/clips/${first.id}/split`, {
    headers: AUTH,
    data: { at: 72000 },
  });
  expect(cut.status()).toBe(200);
  await expect(page.getByTestId("clip")).toHaveCount(2);
  await page.getByTestId("clip").first().click({ force: true });
  await page.getByTestId("crossfade-seconds").fill("0.25");
  await page.getByTestId("clip-crossfade").click();
  await expect.poll(async () => (await view(page)).clips[0]?.fade_out).toBe(12000);
  let v = await view(page);
  const [a, b] = [...v.clips].sort((x, y) => x.timeline_start - y.timeline_start);
  expect((a?.timeline_start ?? 0) + (a?.duration ?? 0) - (b?.timeline_start ?? 0)).toBe(12000);
  expect(b?.fade_in).toBe(12000);
  expect(v.undo.undo_label).toBe("clip.crossfade");
  // Undo the crossfade and the cut: one clip again.
  await page.getByTestId("undo").click();
  await expect.poll(async () => (await view(page)).clips[0]?.fade_out).toBe(0);
  await page.getByTestId("undo").click();
  await expect(page.getByTestId("clip")).toHaveCount(1);

  // Duplicate: a second clip right after the first, same length.
  await page.getByTestId("clip").first().click({ force: true });
  await page.getByTestId("clip-duplicate").click();
  await expect.poll(async () => (await view(page)).clips.length).toBe(2);
  v = await view(page);
  const copy = v.clips.find((c) => c.id !== first.id);
  expect(copy?.timeline_start).toBe(first.timeline_start + first.duration);
  expect(v.undo.undo_label).toBe("clip.duplicate");

  // A second track, paste the copied clip there at the playhead (0), then move it back.
  await page.getByRole("button", { name: "Add track" }).click();
  await expect.poll(async () => (await view(page)).tracks.length).toBe(2);
  v = await view(page);
  const second = v.tracks[1]?.id ?? "";
  await page.getByTestId("clip").first().click({ force: true });
  await page.getByTestId("clip-copy").click();
  await page.getByTestId("arrange-track").selectOption(second);
  await page.getByTestId("clip-paste").click();
  await expect.poll(async () => (await view(page)).clips.length).toBe(3);
  v = await view(page);
  const pasted = v.clips.find((c) => c.track_id === second);
  expect(pasted?.duration).toBe(first.duration);

  // Move the original clip to the second track: refused while it would overlap the paste.
  await page.getByTestId("clip").first().click({ force: true });
  await page.getByTestId("arrange-track").selectOption(second);
  await page.getByTestId("clip-move-track").click();
  await expect(page.getByRole("alert").filter({ hasText: "overlap" }).first()).toBeVisible();

  // Track order: the second track moves up.
  await page.getByTestId("track-up").nth(1).click();
  await expect.poll(async () => (await view(page)).tracks[0]?.id).toBe(second);

  // Meters appear while the mix plays and show a level.
  await page.getByTestId("play").click();
  await expect(page.getByTestId("meters")).toBeVisible({ timeout: 15_000 });
  await expect
    .poll(async () => Number(await page.getByTestId("meter-master-l").getAttribute("data-db")))
    .toBeGreaterThan(-20);
  await page.getByTestId("play").click();
  // The refused move answered 422, which the browser logs; nothing else may.
  expect(consoleErrors.filter((e) => !e.includes("status of 422"))).toEqual([]);
});
