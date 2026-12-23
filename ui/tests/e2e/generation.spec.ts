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

test("Create reads the brief, and a composition take becomes separate tracks in the Editor", async ({
  page,
  consoleErrors,
}) => {
  await projectWithTone(page, `Composition ${String(Date.now())}`);
  const before = await view(page);
  const runId = "e".repeat(32);
  const folder = join(before.path, "generated", runId);
  mkdirSync(join(folder, "stems"), { recursive: true });
  const measurements = {
    ...{ sample_rate: 48000, channels: 2, frames: 144000, duration_s: 3.0, peak: 0.125 },
    ...{ peak_dbfs: -18.06, rms: 0.088, rms_dbfs: -21.1, clipped_samples: 0 },
    ...{ silent_seconds: 0, silent_fraction: 0, non_finite_blocks: 0 },
  };
  const parts = [
    { slug: "piano", name: "Piano", hz: 440 },
    { slug: "violin", name: "Violin", hz: 660 },
    { slug: "bass", name: "Bass", hz: 110 },
  ];
  for (const part of parts) {
    execFileSync("ffmpeg", [
      ...["-y", "-loglevel", "error", "-i", makeTone(`${part.slug}.wav`, part.hz)],
      ...["-c:a", "pcm_s24le", join(folder, "stems", `${part.slug}.wav`)],
    ]);
  }
  execFileSync("ffmpeg", [
    ...["-y", "-loglevel", "error", "-i", makeTone("mix.wav", 550)],
    ...["-c:a", "pcm_s24le", join(folder, "take.wav")],
  ]);
  writeFileSync(
    join(folder, "take.json"),
    JSON.stringify({
      id: runId,
      task: "composition",
      engine: "composer",
      title: "Test piece (test fixture)",
      prompt: "a test",
      lyrics: "",
      instrument: null,
      vocal_kind: null,
      fidelity: 1.0,
      seed: 3,
      source_id: null,
      reference_source_id: null,
      device: "cpu",
      created_at: "2026-11-15T10:00:00+00:00",
      notes: ["Written by the e2e test, not by the composer."],
      model: { name: "e2e test fixture", kind: "FFmpeg tones", license: "n/a" },
      composition: {
        ...{ bpm: 76, key: "D minor", meter: "4/4", style: "ballad", bars: 2 },
        sections: [{ name: "Main theme", role: "theme", start_s: 0.3, end_s: 3.0 }],
      },
      parts: parts.map((part) => ({
        ...{ slug: part.slug, name: part.name, file: `stems/${part.slug}.wav`, notes: 4 },
        ...{ gain_db: -3, pan: 64, reverb_send: 40, highpass_hz: 30, measurements },
      })),
      measurements,
      timings: { wall_s: 1.0, audio_s: 3.0 },
      file: "take.wav",
    }),
  );

  await page.getByTestId("tab-create").click();
  await page
    .getByTestId("create-description")
    .fill("A 3-minute emotional R&B instrumental with piano, violin, warm bass and subtle drums");
  const understood = page.getByTestId("create-understood");
  await expect(understood).toContainText("genre R&B");
  await expect(understood).toContainText("length 180 s");
  await expect(understood).toContainText("instruments piano, violin, bass, drums");
  await expect(understood).toContainText("not a language model");
  // No runtime in the e2e engine: nothing is offered.
  await expect(page.getByTestId("create-generate")).toBeDisabled();

  const take = page.getByTestId("take");
  await expect(take).toHaveCount(1, { timeout: 10_000 });
  await expect(take.getByTestId("take-composition")).toContainText("D minor, 76 bpm");
  await expect(take.getByTestId("take-composition")).toContainText("Piano, Violin, Bass");
  await expect(take.getByTestId("take-accept")).toHaveText("Add 3 tracks to the Editor");
  await take.getByTestId("take-accept").click();
  // Accepting a composition opens the Editor with one track per instrument, in order.
  await expect(page.getByTestId("workspace")).toBeVisible({ timeout: 60_000 });
  await expect(page.getByTestId("clip")).toHaveCount(4, { timeout: 30_000 });
  const after = await view(page);
  expect(after.tracks.map((t) => t.name).slice(-3)).toEqual(["Piano", "Violin", "Bass"]);
  expect(after.sources.filter((s) => s.origin === "generated")).toHaveLength(3);
  await page.getByTestId("tab-create").click();
  await page.getByTestId("create-clear").click();
  expect(consoleErrors, consoleErrors.join(" | ")).toEqual([]);
});

test("Create offers an optional worship songwriting direction from the engine's list", async ({
  page,
  consoleErrors,
}) => {
  await projectWithTone(page, `Worship ${String(Date.now())}`);
  await page.getByTestId("tab-create").click();
  await page.getByTestId("create-vocals").selectOption("lead");
  await page.getByText("Lyrics & voice settings", { exact: true }).click();
  const direction = page.getByTestId("create-direction");
  await expect(direction).toHaveValue("none");
  await expect(page.getByTestId("create-worship")).toHaveCount(0);
  await direction.selectOption("worship");
  const style = page.getByTestId("create-worship-style");
  await expect(style.locator("option")).toHaveCount(7);
  await expect(style.locator("option", { hasText: "Christian R&B" })).toHaveCount(1);
  await style.selectOption("christian_rnb");
  await expect(page.getByTestId("create-passage")).toHaveValue("Psalm 23");
  await expect(page.locator("#create-passages option")).toHaveCount(7);
  await expect(page.locator('#create-passages option[value="Psalm 71"]')).toHaveCount(1);
  await expect(page.getByTestId("create-worship")).toContainText("no Bible translation is");
  // No language model in the e2e engine: writing lyrics is not offered.
  await expect(page.getByTestId("create-write-lyrics")).toBeDisabled();
  // Back to no direction: the extra fields go away; other genres stay as they were.
  await direction.selectOption("none");
  await expect(page.getByTestId("create-worship")).toHaveCount(0);
  expect(consoleErrors).toEqual([]);
});

test("ECOA piano presets keep draft lyrics and separate backing from a stereo song", async ({
  page,
  consoleErrors,
}) => {
  await projectWithTone(page, `Piano ${String(Date.now())}`);
  await page.getByTestId("tab-create").click();
  const song = page.getByRole("button", { name: "R&B piano · Song" });
  await song.click();
  await expect(page.getByTestId("create-vocals")).toHaveValue("lead");
  await page.getByText("Lyrics & voice settings", { exact: true }).click();
  await page.getByLabel("Rhyme in new lyrics").selectOption("ABAB");
  await page.getByTestId("create-lyrics").fill("Draft only");
  await page.getByRole("button", { name: "R&B piano · Backing" }).click();
  await expect(page.getByTestId("create-tempo")).toHaveValue("90");
  await expect(page.getByTestId("create-vocal-focus")).toBeChecked();
  await expect(page.getByTestId("create-phrased")).toBeChecked();
  await song.click();
  await expect(page.getByTestId("create-lyrics")).toHaveValue("Draft only");
  await expect(page.getByLabel("Rhyme in new lyrics")).toHaveValue("ABAB");
  expect(consoleErrors).toEqual([]);
});

test("Create loads project lyrics with the full reference at 80 percent", async ({
  page,
  consoleErrors,
}) => {
  await projectWithTone(page, `Sample ${String(Date.now())}`);
  const result = await page.request.put("/api/project/lyrics", {
    headers: AUTH,
    data: { text: "[Verse]\nDraft only" },
  });
  expect(result.ok()).toBeTruthy();
  await page.reload();
  await page.getByTestId("tab-create").click();
  await page.getByRole("button", { name: /Use project lyrics/ }).click();
  await expect(page.getByTestId("create-fidelity")).toHaveValue("80");
  await expect(page.getByTestId("create-lyrics")).toHaveValue("[Verse]\nDraft only");
  await expect(page.getByLabel("Subgenre")).toHaveValue("Contemporary R&B");
  await page.getByLabel(/Separate lead over/).check();
  expect(consoleErrors).toEqual([]);
});
