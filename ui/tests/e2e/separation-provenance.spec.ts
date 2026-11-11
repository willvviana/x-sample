import type { Page } from "@playwright/test";

import { expect, test } from "./fixtures";
import { AUTH, prepare, start } from "./separation-helpers";

// Provenance and license indicators (S4g). The engine only has the mid/side test double, so the
// cases for a real model are the engine's own listing rewritten in the route (a test fixture, said
// so here): what matters is that the page repeats the engine's facts and never claims more.

interface StemRow {
  id: string;
  name: string;
  publishable: boolean;
  publishing_blockers: string[];
  license: { clearance: string };
  provenance: { model_id: string; backend: string; overlap: number; parent_pcm_sha256: string };
  sha256: string;
  integrity: { status: string };
}

async function withStems(page: Page) {
  const prepared = await prepare(page, 3);
  await start(page, prepared.sourceId, "test-mid-side");
  await expect(page.getByTestId("separation-stem")).toHaveCount(2);
  await page.getByTestId("place-at-start").check();
  await page.getByTestId("place-stems").click();
  await expect(page.getByTestId("stem-group")).toHaveCount(1);
}

async function engineStems(page: Page): Promise<StemRow[]> {
  const r = await page.request.get("/api/project/stems", { headers: AUTH });
  return ((await r.json()) as { stems: StemRow[] }).stems;
}

const OVERCLAIMS = /vocal|drum|bass line|instrument|isolated|clean separation/i;

test("the test double is labelled as such, with the engine's license and publishing facts", async ({
  page,
}) => {
  await withStems(page);
  const stems = await engineStems(page);
  const panel = page.getByTestId("separation-stem");
  await expect(panel).toHaveCount(2);

  for (const [i, stem] of stems.entries()) {
    const row = panel.nth(i);
    await expect(row.getByTestId("stem-origin")).toHaveText("Test double, not real separation");
    await expect(row.getByTestId("stem-clearance")).toHaveText(
      `Model license ${stem.license.clearance}`,
    );
    await expect(row.getByTestId("stem-publishing")).toHaveText(
      stem.publishable ? "Can be published" : "Local use only",
    );
    for (const blocker of stem.publishing_blockers) {
      await expect(row.getByTestId("stem-blockers")).toContainText(blocker);
    }
    await expect(row.getByTestId("stem-details")).not.toHaveAttribute("open", "");
    await expect(row).not.toContainText(OVERCLAIMS);
  }

  // The details drawer opens from the keyboard and lists the engine's identity and hashes.
  const first = panel.first();
  const stem = stems[0];
  if (!stem) throw new Error("no stem");
  await first.getByText(/^Details of /).focus();
  await page.keyboard.press("Enter");
  const facts = first.getByTestId("stem-details");
  await expect(facts).toHaveAttribute("open", "");
  await expect(facts).toContainText(stem.provenance.model_id);
  await expect(facts).toContainText(stem.provenance.backend);
  await expect(facts).toContainText(`${String(Math.round(stem.provenance.overlap * 100))}%`);
  await expect(facts).toContainText(stem.provenance.parent_pcm_sha256.slice(0, 16));
  await expect(facts).toContainText(stem.sha256.slice(0, 16));
  await expect(facts).toContainText(stem.integrity.status);
  await expect(facts).toContainText("Test double (not a real separator)");

  // Every stem track in the Tracks panel carries the same badges.
  const onTracks = page.getByTestId("tracks-panel").getByTestId("stem-provenance");
  await expect(onTracks).toHaveCount(2);
  await expect(onTracks.first().getByTestId("stem-origin")).toHaveText(
    "Test double, not real separation",
  );
});

async function rewrite(
  page: Page,
  change: (s: Record<string, unknown>) => Record<string, unknown>,
) {
  await page.route("**/api/project/stems*", async (route) => {
    if (route.request().method() !== "GET") return route.continue();
    const response = await route.fetch();
    const body = (await response.json()) as { stems: Record<string, unknown>[] };
    return route.fulfill({ response, json: { ...body, stems: body.stems.map(change) } });
  });
}

test("a cleared, publishable model output says so and no longer says test double", async ({
  page,
}) => {
  await rewrite(page, (s) => ({
    ...s,
    test_double: false,
    genuine_separation: true,
    publishable: true,
    publishing_blockers: [],
    license: { ...(s.license as object), clearance: "cleared" },
    provenance: { ...(s.provenance as object), model_id: "fixture-model", model_version: "9.1" },
  }));
  await withStems(page);
  const row = page.getByTestId("separation-stem").first();
  await expect(row.getByTestId("stem-origin")).toHaveText("Separated by fixture-model 9.1");
  await expect(row.getByTestId("stem-clearance")).toHaveText("Model license cleared");
  await expect(row.getByTestId("stem-publishing")).toHaveText("Can be published");
  await expect(row.getByTestId("stem-blockers")).toHaveCount(0);
  await expect(row).not.toContainText("Test double");
});

test("unresolved and restricted licenses and their blockers are shown as the engine reports them", async ({
  page,
}) => {
  await rewrite(page, (s) => ({
    ...s,
    test_double: false,
    genuine_separation: true,
    publishable: false,
    publishing_blockers: [
      s.name === "center" ? "Terms not reviewed." : "Weights forbid commercial use.",
    ],
    license: {
      ...(s.license as object),
      clearance: s.name === "center" ? "unresolved" : "restricted",
    },
  }));
  await withStems(page);
  const rows = page.getByTestId("separation-stem");
  const texts = await rows.getByTestId("stem-clearance").allTextContents();
  expect(texts.every((t) => /unresolved|restricted/.test(t))).toBe(true);
  await expect(rows.first().getByTestId("stem-publishing")).toHaveText("Local use only");
  await expect(rows.first().getByTestId("stem-blockers")).toContainText(/Terms|Weights/);
});
