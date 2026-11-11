import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import type { Page } from "@playwright/test";

import { expect, TOKEN } from "./fixtures";

// These tests run against the isolated engine that was started with --enable-test-separators
// (Playwright project "separation", port 8767). The default engine never exposes them.
// The test double splits a signal into centre and sides; nothing here pretends it separates
// vocals or instruments.

export const AUTH = { Authorization: `Bearer ${TOKEN}` };
export const STATUS = "separation-status";

export function tone(seconds: number, volume?: string): Buffer {
  const dir = mkdtempSync(join(tmpdir(), "xsample-sep-"));
  const wav = join(dir, "tone.wav");
  execFileSync("ffmpeg", [
    "-y",
    "-loglevel",
    "error",
    "-f",
    "lavfi",
    "-i",
    `sine=frequency=440:duration=${String(seconds)}`,
    ...(volume ? ["-af", `volume=${volume}`] : []),
    "-ar",
    "44100",
    "-ac",
    "2",
    wav,
  ]);
  return readFileSync(wav);
}

export interface Prepared {
  sourceId: string;
  path: string;
}

// The test double needs the project rate to equal its own (44.1 kHz), and the UI's project
// form defaults to 48 kHz, so the project is made through the engine API and then opened.
export async function prepare(page: Page, seconds: number, volume?: string): Promise<Prepared> {
  const closed = await page.request.post("/api/project/close", { headers: AUTH });
  expect(closed.status()).toBe(204);
  const created = await page.request.post("/api/projects", {
    headers: AUTH,
    data: { name: `Sep ${String(Date.now())}`, sample_rate: 44100 },
  });
  expect(created.ok()).toBe(true);
  const path = ((await created.json()) as { path: string }).path;
  const upload = await page.request.post("/api/project/import", {
    headers: AUTH,
    params: { filename: "tone.wav" },
    data: tone(seconds, volume),
  });
  expect(upload.status()).toBe(202);
  let sourceId = "";
  await expect
    .poll(async () => {
      const view = (await (await page.request.get("/api/project", { headers: AUTH })).json()) as {
        sources: { id: string }[];
        clips: unknown[];
      };
      sourceId = view.sources[0]?.id ?? "";
      return sourceId !== "" && view.clips.length === 1;
    })
    .toBe(true);
  await page.goto(`/#token=${TOKEN}`);
  await expect(page.getByTestId("workspace")).toBeVisible();
  return { sourceId, path };
}

export async function start(page: Page, sourceId: string, model: string): Promise<string> {
  const response = await page.request.post(`/api/project/sources/${sourceId}/separate`, {
    headers: AUTH,
    data: { model_id: model, purpose: "local_edit" },
  });
  expect(response.status()).toBe(202);
  return ((await response.json()) as { id: string }).id;
}

export async function stemCount(page: Page): Promise<number> {
  const response = await page.request.get("/api/project/stems", { headers: AUTH });
  return ((await response.json()) as { stems: unknown[] }).stems.length;
}

export async function cancelViaApi(page: Page, jobId: string) {
  await page.request.post(`/api/jobs/${jobId}/cancel`, { headers: AUTH });
}

export interface JobBody {
  state: string;
  phase: string;
  complete: boolean;
  progress: number;
  message: string | null;
  stems: string[];
  promotion: { status: string; added: string[]; existing: string[] };
  [key: string]: unknown;
}
