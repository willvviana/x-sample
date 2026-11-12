import type { Page } from "@playwright/test";

import { expect, test } from "./fixtures";
import { AUTH, prepare, start } from "./separation-helpers";

// Undo and redo (ADR-0024) from the page, on linked test-double stems.

interface View {
  clips: { id: string; source_id: string; timeline_start: number }[];
  sources: { id: string; derived?: object | null }[];
  undo: { can_undo: boolean; undo_label: string | null };
}

async function view(page: Page): Promise<View> {
  return (await (await page.request.get("/api/project", { headers: AUTH })).json()) as View;
}
const stemStarts = (v: View) =>
  v.clips
    .filter((c) => v.sources.find((s) => s.id === c.source_id)?.derived)
    .map((c) => c.timeline_start);

async function linkedStems(page: Page) {
  const prepared = await prepare(page, 4);
  await start(page, prepared.sourceId, "test-mid-side");
  await expect(page.getByTestId("separation-stem")).toHaveCount(2);
  await page.getByTestId("place-at-start").check();
  await page.getByTestId("place-stems").click();
  await expect(page.getByTestId("stem-group")).toHaveCount(1);
}

async function clickStemLane(page: Page, fraction: number) {
  const lane = page.locator('[data-testid^="lane-"]').last();
  const box = await lane.boundingBox();
  if (!box) throw new Error("lane not visible");
  await page.mouse.click(box.x + box.width * fraction, box.y + box.height / 2);
}

test("a linked move is undone and redone for the whole group", async ({ page }) => {
  await linkedStems(page);
  await expect(page.getByTestId("undo")).toHaveAttribute("title", "Undo add to timeline");
  await expect(page.getByTestId("redo")).toBeDisabled();

  await clickStemLane(page, 0.25);
  await page.getByTestId("move-to-playhead").click();
  await expect(page.getByTestId("undo")).toHaveAttribute("title", "Undo move clip");
  const moved = stemStarts(await view(page));
  expect(new Set(moved).size).toBe(1);
  expect(moved[0]).toBeGreaterThan(0);

  await page.getByTestId("undo").click();
  await expect(page.getByTestId("redo")).toHaveAttribute("title", "Redo move clip");
  expect(stemStarts(await view(page))).toEqual([0, 0]);

  await page.getByTestId("redo").click();
  await expect(page.getByTestId("redo")).toBeDisabled();
  expect(stemStarts(await view(page))).toEqual(moved);
});

test("undo is still available after the page is reloaded", async ({ page }) => {
  await linkedStems(page);
  await clickStemLane(page, 0.5);
  await page.getByTestId("split-at-playhead").click();
  await expect(page.getByTestId("undo")).toHaveAttribute("title", "Undo split");
  expect(stemStarts(await view(page))).toHaveLength(4);

  await page.reload();
  await expect(page.getByTestId("workspace")).toBeVisible();
  await expect(page.getByTestId("undo")).toHaveAttribute("title", "Undo split");
  await page.getByTestId("undo").click();
  await expect(page.getByTestId("undo")).toHaveAttribute("title", "Undo add to timeline");
  expect(stemStarts(await view(page))).toEqual([0, 0]);
});
