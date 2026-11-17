import { execFileSync } from "node:child_process";
import { mkdtempSync, readdirSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { expect, test, TOKEN } from "./fixtures";

// Reference comparison (ADR-0031) against the real engine: the reference is named by its
// path, measured by a worker, compared with the mix, played back for A/B, and never touched.

const AUTH = { Authorization: `Bearer ${TOKEN}` };

function tone(path: string, freq: number, volume: string, codec: string[]): void {
  execFileSync("ffmpeg", [
    ...[
      "-y",
      "-loglevel",
      "error",
      "-f",
      "lavfi",
      "-i",
      `sine=frequency=${String(freq)}:duration=6`,
    ],
    ...["-af", `volume=${volume}`, "-ar", "48000", "-ac", "2", ...codec, path],
  ]);
}

test("a reference is compared with the mix, played matched and left untouched", async ({
  page,
  consoleErrors,
}) => {
  const dir = mkdtempSync(join(tmpdir(), "xsample-reference-"));
  const wav = join(dir, "mix.wav");
  tone(wav, 220, "0.2", ["-c:a", "pcm_s24le"]);
  const refDir = mkdtempSync(join(tmpdir(), "xsample-reference-src-"));
  const ref = join(refDir, "Reference song.mp3");
  tone(ref, 440, "0.8", ["-c:a", "libmp3lame", "-b:a", "192k"]);
  const before = statSync(ref).mtimeMs;

  await page.goto(`/#token=${TOKEN}`);
  await expect(page.getByTestId("project-start").or(page.getByTestId("workspace"))).toBeVisible({
    timeout: 15_000,
  });
  if (await page.getByTestId("workspace").isVisible()) {
    await page.waitForTimeout(1000);
    await page.getByTestId("close-project").click();
    await expect(page.getByTestId("project-start")).toBeVisible();
  }
  await page.getByTestId("project-name-input").fill(`Reference ${String(Date.now())}`);
  await page.getByTestId("create-project").click();
  await page.getByTestId("import-input").setInputFiles(wav);
  await expect(page.getByTestId("clip")).toHaveCount(1, { timeout: 30_000 });

  const panel = page.getByTestId("reference-panel");
  await panel.getByTestId("reference-path").fill(ref);
  await panel.getByRole("button", { name: "Compare" }).click();
  await expect(panel.getByTestId("reference-table")).toBeVisible({ timeout: 60_000 });
  await expect(panel.getByTestId("reference-select")).toContainText("Reference song");
  await expect(panel.getByTestId("reference-table")).toContainText("Integrated loudness");
  await expect(panel.getByTestId("reference-balance")).toContainText("not measurable");
  await expect(panel.getByTestId("reference-suggestions")).toContainText("Export mastered at");

  // B: the reference comes back as audio at the mix's loudness.
  const listed = (await (
    await page.request.get("/api/project/references", { headers: AUTH })
  ).json()) as { id: string }[];
  const id = listed[0]?.id ?? "";
  const audio = await page.request.get(`/api/project/references/${id}/audio?seconds=2`, {
    headers: AUTH,
  });
  expect(audio.status()).toBe(200);
  expect((await audio.body()).subarray(0, 4).toString()).toBe("RIFF");
  await panel.getByRole("button", { name: "B: play reference (matched)" }).click();
  await panel.getByRole("button", { name: "A: play mix" }).click();

  // The comparison survives a reload; forgetting it leaves the reference file alone.
  await page.reload();
  await expect(page.getByTestId("reference-table")).toBeVisible({ timeout: 15_000 });
  await page.getByTestId("reference-panel").getByRole("button", { name: "Forget" }).click();
  await expect(page.getByTestId("reference-table")).toHaveCount(0);
  expect(readdirSync(refDir)).toEqual(["Reference song.mp3"]);
  expect(statSync(ref).mtimeMs).toBe(before);
  expect(consoleErrors).toEqual([]);
});
