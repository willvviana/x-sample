import type { Page } from "@playwright/test";

import { expect, test } from "./fixtures";
import { AUTH, prepare, start } from "./separation-helpers";

// Export check (S4i) and preview limit (S4j). Local export is never restricted; publishing is
// described from the engine's model-license facts. The only stems are the mid/side test double.

async function selectOnLane(page: Page, which: "first" | "last", from: number, to: number) {
  const lanes = page.locator('[data-testid^="lane-"]');
  const lane = which === "first" ? lanes.first() : lanes.last();
  const box = await lane.boundingBox();
  if (!box) throw new Error("lane not visible");
  const y = box.y + box.height / 2;
  await page.mouse.move(box.x + box.width * from, y);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * ((from + to) / 2), y, { steps: 4 });
  await page.mouse.move(box.x + box.width * to, y, { steps: 4 });
  await page.mouse.up();
}

test("ordinary audio: saving is allowed and publishing is neither blocked nor declared cleared", async ({
  page,
}) => {
  await prepare(page, 3);
  await selectOnLane(page, "first", 0.2, 0.6);
  const verdict = page.getByTestId("export-verdict").first();
  await expect(verdict.getByTestId("verdict-local")).toHaveText("Save to this computer: allowed");
  await expect(verdict.getByTestId("verdict-publishing")).toHaveText(
    "Publish commercially: no model-license blocker found",
  );
  await expect(verdict.getByTestId("verdict-note")).toContainText("does not check your rights");
  await expect(verdict).not.toContainText(/cleared|safe to publish|royalty/i);
});

test("a test-double stem blocks publishing with the engine's reasons; local export still works", async ({
  page,
}) => {
  const prepared = await prepare(page, 3);
  await start(page, prepared.sourceId, "test-mid-side");
  await expect(page.getByTestId("separation-stem")).toHaveCount(2);
  await page.getByTestId("place-at-start").check();
  await page.getByTestId("place-stems").click();
  await expect(page.getByTestId("stem-group")).toHaveCount(1);

  await selectOnLane(page, "last", 0.2, 0.6);
  const verdict = page.getByTestId("export-verdict").first();
  await expect(verdict.getByTestId("verdict-local")).toHaveText("Save to this computer: allowed");
  await expect(verdict.getByTestId("verdict-publishing")).toHaveText(
    "Publish commercially: blocked",
  );
  const stems = (
    (await (await page.request.get("/api/project/stems", { headers: AUTH })).json()) as {
      stems: { name: string; publishing_blockers: string[] }[];
    }
  ).stems;
  for (const stem of stems) {
    for (const blocker of stem.publishing_blockers) {
      await expect(verdict.getByTestId("verdict-reasons")).toContainText(
        `${stem.name}: ${blocker}`,
      );
    }
  }

  await page.getByTestId("export-selection").click();
  await expect(page.getByTestId("export-list").locator("li")).toHaveCount(1, { timeout: 30_000 });
  await expect(page.getByTestId("export-clipping")).toHaveCount(0);
});

test("an export that clipped says so on the exported file", async ({ page }) => {
  await prepare(page, 3, "6");
  const view = (await (await page.request.get("/api/project", { headers: AUTH })).json()) as {
    tracks: { id: string }[];
  };
  const track = view.tracks[0]?.id ?? "";
  const louder = await page.request.patch(`/api/project/tracks/${track}`, {
    headers: AUTH,
    data: { gain: 4 },
  });
  expect(louder.ok()).toBe(true);
  await page.reload();
  await expect(page.getByTestId("workspace")).toBeVisible();
  await selectOnLane(page, "first", 0.2, 0.6);
  await page.getByTestId("export-selection").click();
  await expect(page.getByTestId("export-clipping")).toContainText(/samples were clipped \(peak/, {
    timeout: 30_000,
  });
});

test("a preview longer than the limit says what plays and continues from the window end", async ({
  page,
}) => {
  await prepare(page, 123);
  const asked: { start: number; end: number }[] = [];
  page.on("request", (r) => {
    const url = new URL(r.url());
    if (url.pathname === "/api/project/render") {
      asked.push({
        start: Number(url.searchParams.get("start")),
        end: Number(url.searchParams.get("end")),
      });
    }
  });
  await expect(page.getByTestId("preview-limit")).toHaveCount(0);
  await page.getByTestId("play").click();
  await expect(page.getByTestId("preview-limit")).toHaveText(
    "Previews are limited to 120 seconds: playing 0.00 s to 120.00 s of 123.00 s. " +
      "Press Play again when it ends to continue from there. Export is not limited.",
  );
  await expect.poll(() => asked.length).toBe(1);
  expect(asked[0]).toEqual({ start: 0, end: 120 * 44100 });
  await expect(page.getByTestId("play")).toHaveAttribute("aria-pressed", "true");
  await page.getByTestId("play").click();
});

test("a release sheet records metadata and the publishing facts, and clears nothing", async ({
  page,
}) => {
  const prepared = await prepare(page, 3);
  await selectOnLane(page, "first", 0.2, 0.6);
  await page.getByTestId("export-selection").click();
  await expect(page.getByTestId("export-list").locator("li")).toHaveCount(1, { timeout: 30_000 });

  await page.getByTestId("release-open").click();
  await expect(page.getByTestId("release-save")).toBeDisabled(); // no artist yet
  await page.getByTestId("release-artist").fill("W");
  await page.getByTestId("release-type").selectOption("album");
  await expect(page.getByTestId("release-save")).toBeDisabled(); // an album needs name and number
  await page.getByTestId("release-album").fill("First LP");
  await page.getByTestId("release-track").fill("2");
  await page.getByTestId("release-save").click();
  const result = page.getByTestId("release-result");
  await expect(result).toContainText("No model-license blocker found");
  await expect(result).toContainText("were not confirmed by the user");
  await expect(result).toContainText("not a legal clearance");
  await expect(result).not.toContainText(/is cleared|safe to publish/i);

  // The same project with test-double stems in the mix: the next export is blocked.
  await start(page, prepared.sourceId, "test-mid-side");
  await expect(page.getByTestId("separation-stem")).toHaveCount(2);
  await page.getByTestId("place-at-start").check();
  await page.getByTestId("place-stems").click();
  await expect(page.getByTestId("stem-group")).toHaveCount(1);
  await selectOnLane(page, "last", 0.2, 0.6);
  await page.getByTestId("export-selection").click();
  await expect(page.getByTestId("export-list").locator("li")).toHaveCount(2, { timeout: 30_000 });
  const second = page.getByTestId("export-list").locator("li").nth(1);
  await second.getByTestId("release-open").click();
  await second.getByTestId("release-artist").fill("W");
  await second.getByTestId("release-rights").check();
  await second.getByTestId("release-save").click();
  await expect(second.getByTestId("release-result")).toContainText(
    "Publishing is blocked by a model license",
  );
  await expect(second.getByTestId("release-reasons")).toContainText("test double");
  await expect(second.getByTestId("release-result")).toContainText("did not verify");
});
