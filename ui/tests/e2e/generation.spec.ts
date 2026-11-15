import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import type { Page } from "@playwright/test";

import { expect, test, TOKEN } from "./fixtures";

// The e2e engine has an empty data folder: no generation runtime and no model. These tests
// cover what the studio says and does without one, and the take workflow with a take file
// written by the test (a real FFmpeg tone, labelled as a test fixture). Real generation is
// covered by `pytest -m generation` and tools/accept_generation.py.

const AUTH = { Authorization: `Bearer ${TOKEN}` };

function makeTone(name: string, frequency: number): string {
  const dir = mkdtempSync(join(tmpdir(), "xsample-generation-"));
  const wav = join(dir, name);
  execFileSync("ffmpeg", [
    ...["-y", "-loglevel", "error", "-f", "lavfi"],
    ...["-i", `sine=frequency=${String(frequency)}:duration=3`],
    ...["-ar", "48000", "-ac", "2", "-c:a", "pcm_s24le", wav],
  ]);
  return wav;
}

async function projectWithTone(page: Page, name: string) {
  await page.goto(`/#token=${TOKEN}`);
  await expect(page.getByTestId("project-start").or(page.getByTestId("workspace"))).toBeVisible({
    timeout: 15_000,
  });
  if (await page.getByTestId("workspace").isVisible()) {
    await page.waitForTimeout(1000);
    await page.getByTestId("close-project").click();
    await expect(page.getByTestId("project-start")).toBeVisible();
  }
  await page.getByTestId("project-name-input").fill(name);
  await page.getByTestId("create-project").click();
  await expect(page.getByTestId("project-name")).toHaveText(name);
  await page.getByTestId("import-input").setInputFiles(makeTone("tone.wav", 330));
  await expect(page.getByTestId("clip")).toHaveCount(1, { timeout: 30_000 });
}

interface View {
  path: string;
  revision: number;
  sources: { id: string; origin: string }[];
  tracks: { id: string; name: string }[];
  clips: { track_id: string; timeline_start: number }[];
}

async function view(page: Page): Promise<View> {
  const r = await page.request.get("/api/project", { headers: AUTH });
  expect(r.ok()).toBe(true);
  return (await r.json()) as View;
}

test("without a model the AI studio offers nothing it cannot do and says why", async ({
  page,
  consoleErrors,
}) => {
  await projectWithTone(page, `Gen none ${String(Date.now())}`);
  const studio = page.getByTestId("ai-studio");
  await expect(studio).toBeVisible();
  await expect(studio).toContainText("Nothing is uploaded");
  await expect(page.getByTestId("ai-add-instrument")).toBeDisabled();
  await expect(page.getByTestId("ai-instrument")).toContainText("not installed");
  await page.getByTestId("ai-tab-vocals").click();
  await expect(page.getByTestId("ai-add-vocals")).toBeDisabled();
  await expect(page.getByTestId("ai-write-lyrics")).toBeDisabled();
  await page.getByTestId("ai-tab-transform").click();
  await page.getByTestId("ai-style").fill("acoustic jazz");
  await expect(page.getByTestId("ai-transform-go")).toBeDisabled();
  await expect(page.getByTestId("takes-empty")).toBeVisible();

  // The engine refuses too: the disabled buttons are not the only guard.
  const before = await view(page);
  const r = await page.request.post("/api/project/generations", {
    headers: AUTH,
    data: { task: "transform", prompt: "jazz", source_id: before.sources[0]?.id },
  });
  expect(r.status()).toBe(409);
  expect(((await r.json()) as { detail: string }).detail).toContain("not installed");
  expect((await view(page)).revision).toBe(before.revision);
  expect(consoleErrors).toEqual([]);
});

test("fidelity is one setting: it explains its effect per task and is remembered", async ({
  page,
}) => {
  await projectWithTone(page, `Gen fidelity ${String(Date.now())}`);
  const slider = page.getByTestId("ai-fidelity");
  await expect(page.getByTestId("ai-fidelity-value")).toHaveText("80%");
  await slider.fill("100");
  await page.getByTestId("ai-tab-transform").click();
  await expect(page.getByTestId("ai-fidelity-effect")).toContainText(
    "80% of the model's steps follow the original directly",
  );
  await slider.fill("40");
  await expect(page.getByTestId("ai-fidelity-value")).toHaveText("40%");
  await expect(page.getByTestId("ai-fidelity-effect")).toContainText(
    /5[78]% of the model's steps follow the original's structure and harmony/,
  );
  await page.getByTestId("ai-tab-instrument").click();
  await expect(page.getByTestId("ai-fidelity-effect")).toContainText("-6.6 dB");

  await page.reload();
  await expect(page.getByTestId("ai-fidelity-value")).toHaveText("40%");
  await page.evaluate(() => {
    window.localStorage.removeItem("xsample.fidelity");
  });
});

test("the ask box turns plain requests into a visible request and starts nothing by itself", async ({
  page,
}) => {
  await projectWithTone(page, `Gen ask ${String(Date.now())}`);
  const before = await view(page);
  const posts: string[] = [];
  page.on("request", (r) => {
    if (r.method() === "POST" && r.url().endsWith("/api/project/generations")) posts.push(r.url());
  });
  const ask = async (text: string) => {
    await page.getByTestId("ai-ask").fill(text);
    await page.getByTestId("ai-ask-go").click();
  };
  await ask("Add a violin melody at 60% fidelity");
  await expect(page.getByTestId("ai-answer")).toContainText("Add violin to the recording");
  await expect(page.getByTestId("ai-answer")).toContainText("fidelity 60%");
  await expect(page.getByTestId("ai-answer")).toContainText("not a language model");
  await expect(page.getByTestId("ai-answer-run")).toBeVisible();
  await expect(page.getByTestId("ai-fidelity-value")).toHaveText("60%");

  await ask("Turn this recording into R&B");
  await expect(page.getByTestId("ai-answer")).toContainText("Transform the recording into: R&B");

  await ask("Replace the existing vocal performance");
  await expect(page.getByTestId("ai-answer")).toContainText("needs stem separation");
  await expect(page.getByTestId("ai-answer-run")).toHaveCount(0);

  await ask("separate the vocals");
  await expect(page.getByTestId("ai-answer")).toContainText("Stem separation is not available");

  await ask("Generate romantic lyrics with natural rhymes");
  await expect(page.getByTestId("ai-lyrics-prompt")).toHaveValue(/romantic lyrics/);

  await ask("mute the drums");
  await expect(page.getByTestId("ai-answer")).toContainText("command box");

  expect(posts).toEqual([]);
  expect((await view(page)).revision).toBe(before.revision);
  await page.evaluate(() => {
    window.localStorage.removeItem("xsample.fidelity");
  });
});

test("a take is listened to, added to the Editor on its own track, and discarded", async ({
  page,
  consoleErrors,
}) => {
  await projectWithTone(page, `Gen take ${String(Date.now())}`);
  const before = await view(page);
  const sourceId = before.sources[0]?.id;
  const runId = "f".repeat(32);
  const folder = join(before.path, "generated", runId);
  mkdirSync(folder, { recursive: true });
  execFileSync("ffmpeg", [
    ...["-y", "-loglevel", "error", "-i", makeTone("take.wav", 550)],
    ...["-c:a", "pcm_s24le", join(folder, "take.wav")],
  ]);
  writeFileSync(
    join(folder, "take.json"),
    JSON.stringify({
      id: runId,
      task: "instrument",
      engine: "arranger",
      title: "Piano (test fixture)",
      prompt: "",
      lyrics: "",
      instrument: "piano",
      vocal_kind: null,
      fidelity: 0.8,
      fidelity_mapping: "density 'moving'",
      seed: 1,
      source_id: sourceId,
      reference_source_id: null,
      device: "cpu",
      created_at: "2026-11-15T10:00:00+00:00",
      notes: ["Written by the e2e test, not by a model."],
      model: { name: "e2e test fixture", kind: "an FFmpeg tone", license: "n/a" },
      measurements: {
        sample_rate: 48000,
        channels: 2,
        frames: 144000,
        duration_s: 3.0,
        peak: 0.125,
        peak_dbfs: -18.06,
        rms: 0.088,
        rms_dbfs: -21.1,
        clipped_samples: 0,
        silent_seconds: 0,
        silent_fraction: 0,
        non_finite_blocks: 0,
      },
      timings: { wall_s: 1.0, audio_s: 3.0 },
      file: "take.wav",
    }),
  );

  const take = page.getByTestId("take");
  await expect(take).toHaveCount(1, { timeout: 10_000 });
  await expect(take.getByTestId("take-title")).toHaveText("Piano (test fixture)");
  await expect(take).toContainText("e2e test fixture");
  await expect(take).toContainText("fidelity 80%");

  const audio = page.waitForResponse((r) => r.url().endsWith(`/generations/${runId}/audio`));
  await take.getByTestId("take-play").click();
  expect((await audio).status()).toBe(200);
  await expect(take.getByTestId("take-play")).toHaveText("Stop");
  await take.getByTestId("take-play").click();
  await expect(take.getByTestId("take-play")).toHaveText("Listen");

  await take.locator("summary").click();
  await expect(take.getByTestId("take-measured")).toContainText("0 clipped samples");
  await expect(take).toContainText("Nobody has listened to this take for you");

  await take.getByTestId("take-accept").click();
  await expect(page.getByTestId("clip")).toHaveCount(2, { timeout: 30_000 });
  await expect(take).toContainText("in the Editor");
  const after = await view(page);
  expect(after.sources.filter((s) => s.origin === "generated")).toHaveLength(1);
  const track = after.tracks.find((t) => t.name === "Piano (test fixture)");
  expect(track).toBeDefined();
  expect(after.clips.find((c) => c.track_id === track?.id)?.timeline_start).toBe(0);

  await take.getByTestId("take-discard").click();
  await expect(page.getByTestId("take")).toHaveCount(0);
  // Discarding the take keeps what was added to the Editor.
  await expect(page.getByTestId("clip")).toHaveCount(2);
  // The accepted audio is ordinary project content: undo removes its clip.
  await page.getByTestId("undo").click();
  await expect(page.getByTestId("clip")).toHaveCount(1);
  expect(consoleErrors).toEqual([]);
});
