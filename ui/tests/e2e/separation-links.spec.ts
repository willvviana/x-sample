import type { Page } from "@playwright/test";

import { expect, test } from "./fixtures";
import { AUTH, prepare, start } from "./separation-helpers";

// Group-linked editing (S4k): stems placed together are moved and split together, at one sample.
// The stems come from the mid/side test double; nothing here is a real separation.

interface Clip {
  id: string;
  track_id: string;
  source_id: string;
  source_in: number;
  timeline_start: number;
  duration: number;
  link_id: string | null;
}
interface View {
  clips: Clip[];
  sources: { id: string; derived?: object | null }[];
}

async function view(page: Page): Promise<View> {
  return (await (await page.request.get("/api/project", { headers: AUTH })).json()) as View;
}
const stemClips = (v: View) =>
  v.clips.filter((c) => v.sources.find((s) => s.id === c.source_id)?.derived);
const originals = (v: View) =>
  v.clips.filter((c) => !v.sources.find((s) => s.id === c.source_id)?.derived);

async function linkedStems(page: Page) {
  const prepared = await prepare(page, 4);
  await start(page, prepared.sourceId, "test-mid-side");
  await expect(page.getByTestId("separation-stem")).toHaveCount(2);
  await page.getByTestId("place-at-start").check();
  await page.getByTestId("place-stems").click();
  await expect(page.getByTestId("stem-group")).toHaveCount(1);
}

/** Click a stem lane: picks its clip and puts the playhead there. */
async function clickStemLane(page: Page, fraction: number) {
  const lane = page.locator('[data-testid^="lane-"]').last();
  const box = await lane.boundingBox();
  if (!box) throw new Error("lane not visible");
  await page.mouse.click(box.x + box.width * fraction, box.y + box.height / 2);
  await expect(page.getByTestId("link-state")).toHaveText("Linked with 1 other clip");
}

test("splitting one stem cuts every linked stem at the same sample", async ({ page }) => {
  await linkedStems(page);
  await clickStemLane(page, 0.5);
  await page.getByTestId("split-at-playhead").click();
  await expect.poll(async () => stemClips(await view(page)).length).toBe(4);

  const clips = stemClips(await view(page));
  const lefts = clips.filter((c) => c.timeline_start === 0);
  const rights = clips.filter((c) => c.timeline_start !== 0);
  expect(lefts).toHaveLength(2);
  expect(rights).toHaveLength(2);
  expect(new Set(rights.map((c) => c.timeline_start)).size).toBe(1);
  expect(new Set(rights.map((c) => c.source_in)).size).toBe(1);
  expect(rights[0]?.source_in).toBe(rights[0]?.timeline_start);
  expect(new Set(lefts.map((c) => c.duration))).toEqual(new Set([rights[0]?.timeline_start]));
  expect(new Set(lefts.map((c) => c.link_id)).size).toBe(1);
  expect(new Set(rights.map((c) => c.link_id)).size).toBe(1);
  expect(lefts[0]?.link_id).not.toBe(rights[0]?.link_id);
  expect(originals(await view(page))).toHaveLength(1);
});

test("moving one stem moves the group; unticking the box moves one clip only", async ({ page }) => {
  await linkedStems(page);
  await clickStemLane(page, 0.25);
  await page.getByTestId("move-to-playhead").click();
  await expect.poll(async () => stemClips(await view(page))[0]?.timeline_start).toBeGreaterThan(0);
  let v = await view(page);
  const moved = stemClips(v).map((c) => c.timeline_start);
  expect(new Set(moved).size).toBe(1);
  expect(originals(v)[0]?.timeline_start).toBe(0);

  await clickStemLane(page, 0.6);
  await page.getByTestId("edit-together").uncheck();
  await expect(page.getByTestId("link-help")).toContainText("this clip only");
  await page.getByTestId("move-to-playhead").click();
  await expect
    .poll(async () => new Set(stemClips(await view(page)).map((c) => c.timeline_start)).size)
    .toBe(2);
  v = await view(page);
  expect(new Set(stemClips(v).map((c) => c.link_id)).size).toBe(1);
  expect(stemClips(v).filter((c) => c.timeline_start === moved[0])).toHaveLength(1);
});

test("unlink and link again", async ({ page }) => {
  await linkedStems(page);
  await clickStemLane(page, 0.3);
  await page.getByTestId("unlink").click();
  await expect(page.getByTestId("link-state")).toHaveText("Not linked");
  expect(stemClips(await view(page)).every((c) => c.link_id === null)).toBe(true);

  // Everything that covers the same range can be linked again (here the original as well).
  await page.getByTestId("link-aligned").click();
  await expect(page.getByTestId("link-state")).toContainText("Linked with");
  const v = await view(page);
  expect(new Set(v.clips.map((c) => c.link_id)).size).toBe(1);
  expect(v.clips[0]?.link_id).not.toBeNull();
});

test("a refused linked edit changes nothing and says why", async ({ page }) => {
  await linkedStems(page);
  await clickStemLane(page, 0.5);
  const before = await view(page);
  await page.route("**/api/project/clips/*/split", async (route) => {
    // Ask the engine for a cut outside the clip: its refusal is what the page must show.
    const response = await route.fetch({ postData: JSON.stringify({ at: 0, linked: true }) });
    await route.fulfill({ response });
  });
  await page.getByTestId("split-at-playhead").click();
  await expect(page.getByRole("alert").filter({ hasText: "split point" })).toBeVisible();
  expect((await view(page)).clips).toEqual(before.clips);
});
