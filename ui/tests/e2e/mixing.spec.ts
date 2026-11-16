import { execFileSync } from "node:child_process";
import { mkdtempSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import type { Page } from "@playwright/test";

import { expect, test, TOKEN } from "./fixtures";

// Mixing in the Editor (ADR-0027) against the real engine: every control is checked by what
// the engine then stores and renders, not by the control's own state.

const AUTH = { Authorization: `Bearer ${TOKEN}` };

interface View {
  path: string;
  length_samples: number;
  master: { gain: number };
  tracks: {
    id: string;
    pan: number;
    effects: { reverb: { mix: number }; eq: { high_db: number }; compressor: { enabled: boolean } };
  }[];
  clips: { id: string; gain: number; fade_in: number; fade_out: number }[];
  exports: {
    filename: string;
    format: string;
    subtype: string;
    processing: { output: { loudness: { integrated_lufs: number }; mastering?: object } };
  }[];
}

async function view(page: Page): Promise<View> {
  return (await (await page.request.get("/api/project", { headers: AUTH })).json()) as View;
}

/** Peak of each channel of the engine's preview of the first second (16-bit WAV). */
async function previewPeaks(page: Page): Promise<[number, number]> {
  const r = await page.request.get("/api/project/render?start=0&end=48000", { headers: AUTH });
  expect(r.status()).toBe(200);
  const body = await r.body();
  const data = body.subarray(body.indexOf("data") + 8);
  let left = 0;
  let right = 0;
  for (let i = 0; i + 3 < data.length; i += 4) {
    left = Math.max(left, Math.abs(data.readInt16LE(i)));
    right = Math.max(right, Math.abs(data.readInt16LE(i + 2)));
  }
  return [left / 32768, right / 32768];
}

test("pan, effects, clip fades, master gain and a mastered MP3 export work from the Editor", async ({
  page,
  consoleErrors,
}) => {
  const dir = mkdtempSync(join(tmpdir(), "xsample-mixing-"));
  const wav = join(dir, "tone.wav");
  execFileSync("ffmpeg", [
    ...["-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=330:duration=4"],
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
  const name = `Mixing ${String(Date.now())}`;
  await page.getByTestId("project-name-input").fill(name);
  await page.getByTestId("create-project").click();
  await expect(page.getByTestId("project-name")).toHaveText(name);
  await page.getByTestId("import-input").setInputFiles(wav);
  await expect(page.getByTestId("clip")).toHaveCount(1, { timeout: 30_000 });

  const start = await view(page);
  const track = start.tracks[0]?.id ?? "";
  const [dryLeft, dryRight] = await previewPeaks(page);
  expect(dryLeft).toBeGreaterThan(0.05);
  expect(dryRight).toBeCloseTo(dryLeft, 3);

  // Pan fully left: the right channel of the engine's render is silent.
  await page.getByTestId(`pan-${track}`).fill("-100");
  await expect(page.getByTestId(`pan-readout-${track}`)).toHaveText("100% left");
  await expect.poll(async () => (await view(page)).tracks[0]?.pan).toBe(-1);
  const [panLeft, panRight] = await previewPeaks(page);
  expect(panRight).toBe(0);
  expect(panLeft).toBeCloseTo(dryLeft, 3);
  await page.getByTestId(`pan-${track}`).fill("0");
  await expect.poll(async () => (await view(page)).tracks[0]?.pan).toBe(0);

  // Effects: reverb, a treble cut and the compressor reach the engine and are named.
  await expect(page.getByTestId(`fx-summary-${track}`)).toHaveText("Effects: none");
  await page.getByTestId(`fx-summary-${track}`).click();
  await page.getByTestId(`reverb-mix-${track}`).fill("0.5");
  await page.getByTestId(`eq-high-${track}`).fill("-6");
  await page.getByTestId(`comp-on-${track}`).check();
  await expect(page.getByTestId(`fx-summary-${track}`)).toHaveText(
    "Effects: EQ, compressor, reverb",
  );
  await expect
    .poll(async () => {
      const fx = (await view(page)).tracks[0]?.effects;
      return [fx?.reverb.mix, fx?.eq.high_db, fx?.compressor.enabled];
    })
    .toEqual([0.5, -6, true]);
  const [wetLeft] = await previewPeaks(page);
  expect(Math.abs(wetLeft - dryLeft)).toBeGreaterThan(0.005);
  await page.getByTestId(`fx-reset-${track}`).click();
  await expect(page.getByTestId(`fx-summary-${track}`)).toHaveText("Effects: none");
  await expect.poll(async () => (await view(page)).tracks[0]?.effects.reverb.mix).toBe(0);
  expect((await previewPeaks(page))[0]).toBeCloseTo(dryLeft, 4);

  // Clip gain and fades.
  await page.getByTestId("clip").first().click({ force: true });
  await expect(page.getByTestId("clip-mix")).toBeVisible();
  await page.getByTestId("clip-fade-out").fill("1.5");
  await page.getByTestId("clip-fade-out").blur();
  await expect.poll(async () => (await view(page)).clips[0]?.fade_out).toBe(72000);
  await page.getByTestId("clip-gain").fill("-6");
  await expect(page.getByTestId("clip-gain-readout")).toHaveText("−6.0 dB");
  await expect.poll(async () => (await view(page)).clips[0]?.gain).toBeCloseTo(0.501, 3);
  expect((await previewPeaks(page))[0]).toBeCloseTo(dryLeft * 0.501, 2);

  // Master gain.
  await page.getByTestId("master-gain").fill("-6");
  await expect(page.getByTestId("master-gain-readout")).toHaveText("−6.0 dB");
  await expect.poll(async () => (await view(page)).master.gain).toBeCloseTo(0.501, 3);
  expect((await previewPeaks(page))[0]).toBeCloseTo(dryLeft * 0.251, 2);

  // Undo takes the master gain back; redo restores it.
  await page.getByTestId("undo").click();
  await expect.poll(async () => (await view(page)).master.gain).toBe(1);
  await page.getByTestId("redo").click();
  await expect.poll(async () => (await view(page)).master.gain).toBeCloseTo(0.501, 3);

  // A mastered MP3 export: a real file at the target loudness, shown with its measurement.
  await page.getByTestId("export-format").selectOption("mp3");
  await page.getByTestId("export-master").check();
  await page.getByTestId("export-mix").click();
  await expect(page.getByTestId("export-list").locator("li")).toHaveCount(1, { timeout: 60_000 });
  const done = await view(page);
  const record = done.exports[0];
  expect(record?.format).toBe("mp3");
  expect(record?.subtype).toBe("MP3_320");
  expect(record?.filename.endsWith(".mp3")).toBe(true);
  expect(record?.processing.output.mastering).toBeTruthy();
  const lufs = record?.processing.output.loudness.integrated_lufs ?? 0;
  expect(Math.abs(lufs + 14)).toBeLessThan(1.5);
  await expect(page.getByTestId("export-loudness")).toContainText("mastered");
  await expect(page.getByTestId("export-loudness")).toContainText("LUFS");
  expect(statSync(join(done.path, "exports", record?.filename ?? "")).size).toBeGreaterThan(50_000);

  // Close and reopen: everything is as it was left.
  await page.getByTestId("close-project").click();
  await expect(page.getByTestId("project-start")).toBeVisible();
  const reopened = await page.request.post("/api/projects/open", {
    headers: AUTH,
    data: { path: done.path },
  });
  expect(reopened.status()).toBe(200);
  const again = (await reopened.json()) as View;
  expect(again.master.gain).toBeCloseTo(0.501, 3);
  expect(again.clips[0]?.fade_out).toBe(72000);
  expect(again.clips[0]?.gain).toBeCloseTo(0.501, 3);
  expect(consoleErrors).toEqual([]);
});
