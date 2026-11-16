import type { Page } from "@playwright/test";

import { expect, test } from "./fixtures";
import { AUTH, prepare, start } from "./separation-helpers";

// The command interpreter (ADR-0015, first slice): a fixed grammar, a plan the user runs, a
// report read back from the project, and honest refusals. It is not a language model.

interface View {
  revision: number;
  tracks: { id: string; name: string; muted: boolean; gain: number }[];
  clips: { id: string }[];
}

async function view(page: Page): Promise<View> {
  return (await (await page.request.get("/api/project", { headers: AUTH })).json()) as View;
}

async function ask(page: Page, text: string) {
  await page.getByTestId("assistant-input").fill(text);
  await page.getByTestId("assistant-plan").click();
  await expect(page.getByTestId("assistant-plan-result")).toBeVisible();
}

test("a command is planned first, runs only on request, and reports the project's state", async ({
  page,
}) => {
  await prepare(page, 3);
  await expect(page.getByTestId("assistant-kind")).toContainText("not a language model");
  // Without the language model files the Assistant says so and offers no request field.
  await expect(page.getByTestId("llm-kind")).toContainText("not installed");
  await expect(page.getByTestId("llm-input")).toHaveCount(0);
  const before = await view(page);

  await ask(page, "turn tone down by 6 dB, then add a track called Notes");
  await expect(page.getByTestId("assistant-steps").locator("li")).toHaveText([
    "Change the gain of 'tone' by -6.0 dB, to -6.0 dB",
    "Add an empty track called 'Notes'",
  ]);
  expect((await view(page)).revision).toBe(before.revision); // planning changed nothing

  await page.getByTestId("assistant-run").click();
  const report = page.getByTestId("assistant-report");
  await expect(report).toContainText("Done. The project now says:");
  await expect(report).toContainText("-6.0 dB");
  await expect(report).toContainText("track 'Notes' added; the project has 2 tracks");

  const after = await view(page);
  expect(after.revision).toBe(before.revision + 1);
  expect(after.tracks.map((t) => t.name)).toEqual(["tone", "Notes"]);
  expect(20 * Math.log10(after.tracks[0]?.gain ?? 0)).toBeCloseTo(-6, 5);

  // One command is one undo step.
  await expect(page.getByTestId("undo")).toHaveAttribute("title", "Undo command");
  await page.getByTestId("undo").click();
  await expect.poll(async () => (await view(page)).tracks.length).toBe(1);
  expect((await view(page)).tracks[0]?.gain).toBe(1);
});

test("requests the command box cannot do are refused with the reason and change nothing", async ({
  page,
}) => {
  await prepare(page, 3);
  const before = await view(page);
  const cases: [string, string][] = [
    ["make it sound like R&B", "not understood as a transformation"],
    ["remove the vocals", "separation model"],
    ["generate a chorus melody", "not understood as a generation request"],
    ["mute tone; change the tempo to 90 bpm", "time-stretching"],
  ];
  for (const [text, reason] of cases) {
    await ask(page, text);
    await expect(page.getByTestId("assistant-unsupported")).toContainText("Nothing was changed");
    await expect(page.getByTestId("assistant-unsupported")).toContainText(reason);
    await expect(page.getByTestId("assistant-run")).toHaveCount(0);
  }
  await ask(page, "mute guitar");
  await expect(page.getByTestId("assistant-clarification")).toContainText(
    "There is no track called 'guitar'",
  );
  expect((await view(page)).revision).toBe(before.revision);
});

test("a command on the selected, linked stems splits them together", async ({ page }) => {
  const prepared = await prepare(page, 4);
  await start(page, prepared.sourceId, "test-mid-side");
  await expect(page.getByTestId("separation-stem")).toHaveCount(2);
  await page.getByTestId("place-at-start").check();
  await page.getByTestId("place-stems").click();
  await expect(page.getByTestId("stem-group")).toHaveCount(1);

  const lane = page.locator('[data-testid^="lane-"]').last();
  const box = await lane.boundingBox();
  if (!box) throw new Error("lane not visible");
  await page.mouse.click(box.x + box.width * 0.5, box.y + box.height / 2);
  await ask(page, "split here");
  await expect(page.getByTestId("assistant-steps")).toContainText("Split the clip");
  await page.getByTestId("assistant-run").click();
  await expect(page.getByTestId("assistant-report")).toContainText("2 clip(s) cut at sample");
  expect((await view(page)).clips).toHaveLength(5);
});
