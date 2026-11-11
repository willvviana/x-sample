import { expect, test } from "./fixtures";
import { prepare, start } from "./separation-helpers";

// Stem management (S4h): Remove edits the manifest only and is refused while the stem is used;
// Verify re-hashes the files through the engine's own listing.

async function withStems(page: import("@playwright/test").Page, place: boolean) {
  const prepared = await prepare(page, 3);
  await start(page, prepared.sourceId, "test-mid-side");
  await expect(page.getByTestId("separation-stem")).toHaveCount(2);
  if (place) {
    await page.getByTestId("place-at-start").check();
    await page.getByTestId("place-stems").click();
    await expect(page.getByTestId("stem-group")).toHaveCount(1);
  }
}

test("an unused stem can be removed and the list updates", async ({ page }) => {
  await withStems(page, false);
  const rows = page.getByTestId("separation-stem");
  const button = rows.first().getByRole("button", { name: /^Remove / });
  await expect(button).toBeEnabled();
  await button.click();
  await expect(page.getByTestId("stems-message")).toContainText("files stay on disk");
  await expect(rows).toHaveCount(1);
});

test("a stem in use cannot be removed and the page says what uses it", async ({ page }) => {
  await withStems(page, true);
  const rows = page.getByTestId("separation-stem");
  await expect(rows.first().getByRole("button", { name: /^Remove / })).toBeDisabled();
  await expect(rows.first().getByText(/Still used by 1 clip/)).toBeVisible();
});

test("a refusal from the engine is shown and nothing changes", async ({ page }) => {
  // A stale listing says "removable"; the engine's own check (409) decides.
  await page.route("**/api/project/stems*", async (route) => {
    if (route.request().method() !== "GET") return route.continue();
    const response = await route.fetch();
    const body = (await response.json()) as { stems: Record<string, unknown>[] };
    return route.fulfill({
      response,
      json: { ...body, stems: body.stems.map((s) => ({ ...s, removable: true })) },
    });
  });
  await withStems(page, true);
  const rows = page.getByTestId("separation-stem");
  await rows
    .first()
    .getByRole("button", { name: /^Remove / })
    .click();
  await expect(page.getByTestId("stems-message")).toContainText(/clip/);
  await expect(page.getByTestId("stems-message")).toHaveAttribute("role", "alert");
  await expect(rows).toHaveCount(2);
  await expect(page.getByTestId("stem-group")).toHaveCount(1);
});

test("Verify asks the engine to check the files and reports the result", async ({ page }) => {
  await withStems(page, false);
  const asked = page.waitForRequest(
    (r) => r.url().includes("/api/project/stems?") && r.url().includes("verify=true"),
  );
  await page.getByTestId("stems-verify").click();
  await asked;
  await expect(page.getByTestId("stems-message")).toContainText(
    "Verified: every stem file matches",
  );
});
