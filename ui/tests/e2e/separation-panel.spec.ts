import type { Page } from "@playwright/test";

import { expect, test } from "./fixtures";
import { AUTH, prepare, start, STATUS, stemCount, tone } from "./separation-helpers";

// The separation panel (S4b) on the isolated engine that was started with
// --enable-test-separators (Playwright project "separation"). The default engine's view of the
// panel is tested in workspace.spec.ts.

const PANEL = "separation-panel";

interface ModelBody {
  id: string;
  test_double: boolean;
  genuine_separation: boolean;
  backends: { id: string; supported_by_model: boolean; verified_for_model: boolean }[];
  license: {
    commercial_use: string;
    purposes: Record<string, { allowed: boolean; reasons: string[] }>;
    [key: string]: unknown;
  };
  [key: string]: unknown;
}

async function engineModels(page: Page): Promise<ModelBody[]> {
  const list = (await (
    await page.request.get("/api/separation/models", { headers: AUTH })
  ).json()) as { models: ModelBody[] };
  return list.models;
}

interface Extra {
  id: string;
  genuine: boolean;
  commercial: string;
  publishingAllowed: boolean;
}

// Models the engine does not have: used only to drive the panel's handling of a model that
// claims genuine separation or commercial rights. They exist in this test code alone and never
// reach the engine.
async function withExtraModels(page: Page, extras: Extra[]) {
  await page.route("**/api/separation/models", async (route) => {
    const response = await route.fetch();
    const body = (await response.json()) as { models: ModelBody[] };
    const base = body.models.find((m) => m.id === "test-mid-side");
    if (!base) throw new Error("the test engine lists no test-mid-side");
    for (const extra of extras) {
      const model: ModelBody = structuredClone(base);
      Object.assign(model, {
        id: extra.id,
        test_double: false,
        genuine_separation: extra.genuine,
      });
      model.license.commercial_use = extra.commercial;
      model.license.purposes.publishing = { allowed: extra.publishingAllowed, reasons: [] };
      body.models.push(model);
    }
    await route.fulfill({ response, json: body });
  });
}

const withCommercialModel = (page: Page) =>
  withExtraModels(page, [
    { id: "pretend-real", genuine: true, commercial: "confirmed", publishingAllowed: true },
  ]);

test("the panel describes the engine's models and tells a test double from real separation", async ({
  page,
}) => {
  await prepare(page, 2);
  await withCommercialModel(page);
  await page.reload();
  await expect(page.getByTestId("separation-model-select")).toBeVisible();

  await page.getByTestId("separation-model-select").selectOption("test-mid-side");
  await expect(page.getByTestId("separation-model-kind")).toHaveAttribute(
    "data-kind",
    "test_double",
  );
  await expect(page.getByTestId("separation-model-kind")).toContainText("Not real separation");
  await expect(page.getByTestId("separation-model-stems")).toHaveText("center, sides");
  await expect(page.getByTestId("separation-model-license")).toContainText("Clearance");
  await expect(page.getByTestId("separation-model-note")).toContainText(
    "does not separate vocals or instruments",
  );
  // The synthetic output is never given an instrument name by the panel itself.
  for (const id of [
    "separation-model-kind",
    "separation-model-stems",
    "separation-model-license",
  ]) {
    await expect(page.getByTestId(id)).not.toContainText(/vocal|drum|bass|instrument/i);
  }

  await page.getByTestId("separation-model-select").selectOption("pretend-real");
  await expect(page.getByTestId("separation-model-kind")).toHaveAttribute(
    "data-kind",
    "separation",
  );
  await expect(page.getByTestId("separation-model-kind")).toHaveText("Separation model");
});

test("sources offered are the project's original audio; backends follow the engine's report", async ({
  page,
}) => {
  const { sourceId } = await prepare(page, 2);
  const source = page.getByTestId("separation-source");
  await expect(source.locator("option")).toHaveCount(1);
  await expect(source.locator("option")).toHaveText("tone.wav");

  // After a separation the stems are sources too, but are never offered as input.
  await start(page, sourceId, "test-mid-side");
  await expect(page.getByTestId("separation-stem")).toHaveCount(2);
  await expect(source.locator("option")).toHaveCount(1);

  const [model] = await engineModels(page);
  if (!model) throw new Error("no model");
  for (const b of model.backends) {
    const usable =
      b.id === "cpu" ? b.supported_by_model : b.supported_by_model && b.verified_for_model;
    const option = page.getByTestId("separation-backend").locator(`option[value="${b.id}"]`);
    // (An <option> is checked by property: Playwright's enabled/disabled does not cover it.)
    await expect(option).toHaveJSProperty("disabled", !usable);
  }
});

test("publishing is disabled with a reason while no model has verified commercial rights", async ({
  page,
}) => {
  await prepare(page, 2);
  await expect(page.getByTestId("separation-purpose-local_edit")).toBeChecked();
  await expect(page.getByTestId("separation-purpose-publishing")).toBeDisabled();
  await expect(page.getByTestId("separation-publishing-note")).toContainText(
    "commercial-use rights are verified",
  );
  await expect(page.getByTestId("separation-publishing-note")).toContainText("not affected");
  await expect(page.getByTestId("separation-start")).toBeEnabled();
  await expect(page.getByTestId("separation-start-blockers")).toHaveCount(0);
});

test("with a model that has verified rights, publishing is offered and the engine decides", async ({
  page,
}) => {
  const { sourceId } = await prepare(page, 2);
  await withCommercialModel(page);
  await page.reload();
  await page.getByTestId("separation-model-select").selectOption("pretend-real");
  await expect(page.getByTestId("separation-purpose-publishing")).toBeEnabled();
  await page.getByTestId("separation-purpose-publishing").check();

  // The model does not exist in the engine, so the engine refuses: its words are shown as sent.
  const bodies: unknown[] = [];
  await page.route(`**/api/project/sources/${sourceId}/separate`, async (route) => {
    bodies.push(route.request().postDataJSON());
    await route.fulfill({
      status: 403,
      contentType: "application/json",
      body: JSON.stringify({ detail: "This model is not cleared for publishing." }),
    });
  });
  await page.getByTestId("separation-start").click();
  await expect(page.getByTestId("separation-start-error")).toHaveText(
    "This model is not cleared for publishing.",
  );
  expect(bodies).toEqual([{ model_id: "pretend-real", purpose: "publishing", backend: "cpu" }]);
  await expect(page.getByTestId(STATUS)).toHaveCount(0);
  await expect(page.getByTestId("separation-start")).toBeEnabled();

  // Switching to the double: the engine's own verdict blocks publishing and says why.
  await page.getByTestId("separation-model-select").selectOption("test-mid-side");
  await expect(page.getByTestId("separation-start")).toBeDisabled();
  await expect(page.getByTestId("separation-purpose-reasons")).toBeVisible();
  await expect(page.getByTestId("separation-start-blockers")).not.toBeEmpty();
});

test("start from the panel follows a short job from its first moment", async ({ page }) => {
  await prepare(page, 2);
  // The job list is empty for the whole test, so the job cannot have been found by discovery:
  // only the id returned by the start request can have led the status to it.
  await page.route("**/api/jobs", async (route) => {
    if (route.request().method() !== "GET") {
      await route.continue();
      return;
    }
    await route.fulfill({ json: [] });
  });
  await page.getByTestId("separation-model-select").selectOption("test-mid-side");
  await page.getByTestId("separation-start").click();
  await expect(page.getByTestId(STATUS)).toHaveAttribute("data-phase", "promoted");
  await expect(page.getByTestId("separation-text")).toHaveText(
    "Stems added to the project (2 added).",
  );
  await expect(page.getByTestId("separation-stem")).toHaveCount(2);
  await expect(page.getByTestId("separation-stems")).toContainText("test double");
  expect(await stemCount(page)).toBe(2);
});

test("a real run from the Start button to the cancelled outcome", async ({ page }) => {
  await prepare(page, 40);
  await page.getByTestId("separation-model-select").selectOption("test-slow");
  let startRequests = 0;
  let cancelRequests = 0;
  page.on("request", (r) => {
    if (r.method() === "POST" && r.url().endsWith("/separate")) startRequests += 1;
    if (r.method() === "POST" && /\/api\/jobs\/[^/]+\/cancel$/.test(r.url())) cancelRequests += 1;
  });
  await page.getByTestId("separation-start").dblclick(); // two clicks, one request
  await expect(page.getByTestId(STATUS)).toHaveAttribute("data-phase", "processing");
  await expect(page.getByTestId("separation-text")).toContainText(/\d+%/);
  // While it runs, a second run cannot be started.
  await expect(page.getByTestId("separation-start")).toBeDisabled();
  await expect(page.getByTestId("separation-start-blockers")).toContainText("already running");

  await page.getByTestId("separation-cancel").dblclick();
  await expect(page.getByTestId(STATUS)).toHaveAttribute("data-phase", "cancelled");
  expect(startRequests).toBe(1);
  expect(cancelRequests).toBe(1);
  expect(await stemCount(page)).toBe(0);
  await expect(page.getByTestId("separation-stems-empty")).toBeVisible();
  // After the outcome a new run may start.
  await expect(page.getByTestId("separation-start")).toBeEnabled();
});

test("the engine's refusal is shown as sent, without paths", async ({ page }) => {
  const { sourceId } = await prepare(page, 2);
  await page.route(`**/api/project/sources/${sourceId}/separate`, async (route) => {
    await route.fulfill({
      status: 507,
      contentType: "application/json",
      body: JSON.stringify({
        detail: String.raw`Not enough disk space on C:\Work\x\proj for the stems`,
      }),
    });
  });
  await page.getByTestId("separation-start").click();
  await expect(page.getByTestId("separation-start-error")).toHaveText(
    "Not enough disk space on [path] for the stems",
  );
  await expect(page.getByTestId(STATUS)).toHaveCount(0);
});

test("models failing to load and an unreachable engine are shown and recoverable", async ({
  page,
}) => {
  await prepare(page, 2);
  await page.route("**/api/separation/models", (route) => route.abort("failed"));
  await page.reload();
  await expect(page.getByTestId("separation-models-error")).toBeVisible();
  await expect(page.getByTestId("separation-start")).toHaveCount(0);

  await page.unroute("**/api/separation/models");
  await page.getByRole("button", { name: "Try again" }).click();
  await expect(page.getByTestId("separation-models-error")).toHaveCount(0);
  await expect(page.getByTestId("separation-start")).toBeEnabled();

  // The start request itself fails to reach the engine: an error, no job, Start usable again.
  await page.route("**/separate", (route) => route.abort("failed"));
  await page.getByTestId("separation-start").click();
  await expect(page.getByTestId("separation-start-error")).toBeVisible();
  await expect(page.getByTestId(STATUS)).toHaveCount(0);
  await expect(page.getByTestId("separation-start")).toBeEnabled();
});

test("choices survive a project switch; a start answered after the switch is ignored", async ({
  page,
}) => {
  const { sourceId } = await prepare(page, 12);
  await page.getByTestId("separation-model-select").selectOption("test-slow");

  // Hold the start answer: the engine starts the job, the browser gets the answer later.
  let release: () => void = () => undefined;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  let answered: () => void = () => undefined;
  const reached = new Promise<void>((resolve) => {
    answered = resolve;
  });
  await page.route(`**/api/project/sources/${sourceId}/separate`, async (route) => {
    const response = await route.fetch();
    answered();
    await gate;
    await route.fulfill({ response });
  });
  await page.getByTestId("separation-start").click();
  await reached;

  await page.getByTestId("close-project").click();
  await expect(page.getByTestId("project-start")).toBeVisible();
  const other = await page.request.post("/api/projects", {
    headers: AUTH,
    data: { name: `Other ${String(Date.now())}`, sample_rate: 44100 },
  });
  expect(other.ok()).toBe(true);
  await expect(page.getByTestId("workspace")).toBeVisible();

  // The choices are still the user's; the new project has no source yet.
  await expect(page.getByTestId("separation-model-select")).toHaveValue("test-slow");
  await expect(page.getByTestId("separation-no-source")).toBeVisible();

  release();
  // A later round trip by the page itself returns only after it processed the held answer;
  // two animation frames then let React render.
  await page.evaluate(async () => {
    await fetch("/api/health");
    await new Promise<void>((done) => {
      requestAnimationFrame(() => {
        requestAnimationFrame(() => {
          done();
        });
      });
    });
  });
  await expect(page.getByTestId(STATUS)).toHaveCount(0);
  await expect(page.getByTestId("separation-stem")).toHaveCount(0);
  expect(await stemCount(page)).toBe(0);
});

test("the folded state survives a project switch", async ({ page }) => {
  await prepare(page, 2);
  await page.getByTestId("separation-toggle").click();
  await expect(page.getByTestId("separation-toggle")).toHaveAttribute("aria-expanded", "false");

  await page.getByTestId("close-project").click();
  await expect(page.getByTestId("project-start")).toBeVisible();
  const other = await page.request.post("/api/projects", {
    headers: AUTH,
    data: { name: `Other ${String(Date.now())}`, sample_rate: 44100 },
  });
  expect(other.ok()).toBe(true);
  await expect(page.getByTestId("workspace")).toBeVisible();
  await expect(page.getByTestId("separation-toggle")).toHaveAttribute("aria-expanded", "false");
});

test("the panel folds away, keeps announcing a running job and works from the keyboard", async ({
  page,
}) => {
  await prepare(page, 40);
  await page.getByTestId("separation-model-select").selectOption("test-slow");
  await page.getByTestId("separation-start").click();
  await expect(page.getByTestId(STATUS)).toHaveAttribute("data-phase", "processing");

  const toggle = page.getByTestId("separation-toggle");
  await toggle.focus();
  await page.keyboard.press("Enter");
  await expect(toggle).toHaveAttribute("aria-expanded", "false");
  await expect(page.getByTestId("separation-start")).toBeHidden();
  await expect(page.getByTestId("separation-rail-status")).toHaveAttribute(
    "data-phase",
    "processing",
  );
  // The folded panel still announces the job (a live region, not visible).
  await expect(page.getByTestId(PANEL).getByRole("status")).toContainText(/\d+%/);

  await page.keyboard.press("Space");
  await expect(toggle).toHaveAttribute("aria-expanded", "true");
  await expect(page.getByTestId(STATUS)).toBeVisible();
  await expect(page.getByTestId("separation-rail-status")).toHaveCount(0);

  await page.getByTestId("separation-cancel").click();
  await expect(page.getByTestId(STATUS)).toHaveAttribute("data-phase", "cancelled");
});

test("layout: dock on the right when wide, above the editor when narrow", async ({ page }) => {
  await prepare(page, 2);
  const boxes = async () => {
    const dock = await page.getByTestId(PANEL).boundingBox();
    const editor = await page.getByTestId("workspace").boundingBox();
    if (!dock || !editor) throw new Error("layout boxes missing");
    return { dock, editor };
  };
  const overflow = () =>
    page.evaluate(
      () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
    );

  await page.setViewportSize({ width: 1440, height: 900 });
  await expect(page.getByTestId("separation-start")).toBeVisible();
  let { dock, editor } = await boxes();
  expect(dock.x).toBeGreaterThanOrEqual(editor.x + editor.width - 1);
  expect(await overflow()).toBeLessThanOrEqual(0);

  // Folded, the dock becomes a narrow rail.
  await page.getByTestId("separation-toggle").click();
  await expect(page.getByTestId("separation-start")).toBeHidden();
  ({ dock } = await boxes());
  expect(dock.width).toBeLessThan(80);
  await page.getByTestId("separation-toggle").click();

  await page.setViewportSize({ width: 800, height: 900 });
  await expect(page.getByTestId("separation-start")).toBeVisible();
  ({ dock, editor } = await boxes());
  expect(dock.y + dock.height).toBeLessThanOrEqual(editor.y + 1);
  expect(await overflow()).toBeLessThanOrEqual(0);

  await page.setViewportSize({ width: 390, height: 800 });
  await expect(page.getByTestId("separation-start")).toBeVisible();
  expect(await overflow()).toBeLessThanOrEqual(0);
  await page.getByTestId("separation-toggle").click();
  await expect(page.getByTestId("separation-start")).toBeHidden();
  expect(await overflow()).toBeLessThanOrEqual(0);
});

test.describe("a phone-width window", () => {
  // The viewport is set through the test options, so the page still comes from ./fixtures
  // (network isolation, console-error guard, same origin and token as every other test).
  test.use({ viewport: { width: 390, height: 800 } });

  test("starts with the panel folded", async ({ page }) => {
    await prepare(page, 2);
    await expect(page.getByTestId("separation-toggle")).toHaveAttribute("aria-expanded", "false");
    await expect(page.getByTestId("separation-start")).toBeHidden();
    await page.getByTestId("separation-toggle").click();
    await expect(page.getByTestId("separation-start")).toBeVisible();
  });
});

// ---------------------------------------------------------------------------------------------
// Project switching, stem-list synchronisation, rights and layout (S4b verification)
// ---------------------------------------------------------------------------------------------

interface SourceRow {
  id: string;
  original_name: string;
}

async function projectSources(page: Page): Promise<SourceRow[]> {
  const view = (await (await page.request.get("/api/project", { headers: AUTH })).json()) as {
    sources: SourceRow[];
  };
  return view.sources;
}

async function importTone(page: Page, filename: string, seconds: number): Promise<string> {
  const before = (await projectSources(page)).length;
  const upload = await page.request.post("/api/project/import", {
    headers: AUTH,
    params: { filename },
    data: tone(seconds),
  });
  expect(upload.status()).toBe(202);
  let id = "";
  await expect
    .poll(async () => {
      const sources = await projectSources(page);
      id = sources.find((s) => s.original_name === filename)?.id ?? "";
      return sources.length === before + 1 && id !== "";
    })
    .toBe(true);
  return id;
}

async function openOtherProject(page: Page, name: string) {
  await page.getByTestId("close-project").click();
  await expect(page.getByTestId("project-start")).toBeVisible();
  const created = await page.request.post("/api/projects", {
    headers: AUTH,
    data: { name, sample_rate: 44100 },
  });
  expect(created.ok()).toBe(true);
  await expect(page.getByTestId("workspace")).toBeVisible();
}

test("every choice is revalidated after a project switch; Start never uses the old project's source", async ({
  page,
}) => {
  await prepare(page, 2);
  await withExtraModels(page, [
    { id: "pretend-real", genuine: true, commercial: "confirmed", publishingAllowed: true },
  ]);
  await page.reload();
  const first = await importTone(page, "second.wav", 3);
  await expect(page.getByTestId("separation-source").locator("option")).toHaveCount(2);

  // The user's choices in the first project: its second source, a model, publishing.
  await page.getByTestId("separation-source").selectOption(first);
  await page.getByTestId("separation-model-select").selectOption("pretend-real");
  await page.getByTestId("separation-purpose-publishing").check();
  await expect(page.getByTestId("separation-source")).toHaveValue(first);

  await openOtherProject(page, `Other ${String(Date.now())}`);
  // No audio yet: nothing to start, whatever was chosen before.
  await expect(page.getByTestId("separation-no-source")).toBeVisible();
  await expect(page.getByTestId("separation-start")).toBeDisabled();
  await expect(page.getByTestId("separation-start-blockers")).toContainText("no audio");

  // The new project holds the very same file as the old choice (same content, same id) after
  // another one. The old choice must not carry over: the first source is the one shown.
  const mine = await importTone(page, "other.wav", 1);
  const same = await importTone(page, "second.wav", 3);
  expect(same).toBe(first);
  await expect(page.getByTestId("separation-source").locator("option")).toHaveCount(2);
  const urls: string[] = [];
  await page.route("**/api/project/sources/*/separate", async (route) => {
    urls.push(route.request().url());
    await route.fulfill({
      status: 403,
      contentType: "application/json",
      body: JSON.stringify({ detail: "refused for the test" }),
    });
  });
  const shown = await page.getByTestId("separation-source").inputValue();
  expect(shown).toBe(mine);
  // Model and purpose carry over only because the engine still lists them and allows them.
  await expect(page.getByTestId("separation-model-select")).toHaveValue("pretend-real");
  await expect(page.getByTestId("separation-purpose-publishing")).toBeChecked();
  await page.getByTestId("separation-start").click();
  await expect(page.getByTestId("separation-start-error")).toHaveText("refused for the test");
  expect(urls).toHaveLength(1);
  expect(urls[0]).toContain(`/sources/${mine}/separate`);
});

test("the stem list follows the project: removal and replacement with an unchanged source count", async ({
  page,
}) => {
  const { sourceId } = await prepare(page, 2);
  await start(page, sourceId, "test-mid-side");
  await expect(page.getByTestId("separation-stem")).toHaveCount(2);

  const stems = async () => {
    const list = (await (
      await page.request.get("/api/project/stems", { headers: AUTH })
    ).json()) as { stems: { id: string; name: string }[] };
    return list.stems;
  };
  const [gone] = await stems();
  if (!gone) throw new Error("no stem");

  // Remove one stem and add one unrelated source while the page's project poll is held, so the
  // page sees only the end state: the same number of sources as before, a different stem list.
  let release: () => void = () => undefined;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  await page.route("**/api/project", async (route) => {
    await gate;
    await route.continue();
  });
  const countBefore = (await projectSources(page)).length;
  const removed = await page.request.delete(`/api/project/stems/${gone.id}`, { headers: AUTH });
  expect(removed.ok()).toBe(true);
  await importTone(page, "unrelated.wav", 1);
  expect((await projectSources(page)).length).toBe(countBefore);
  release();

  await expect(page.getByTestId("separation-stem")).toHaveCount(1);
  await expect(page.getByTestId("separation-stems")).not.toContainText(gone.name);
});

test("an older stem-list answer never replaces a newer one", async ({ page }) => {
  const { sourceId } = await prepare(page, 2);
  await start(page, sourceId, "test-mid-side");
  await expect(page.getByTestId("separation-stem")).toHaveCount(2);

  let release: () => void = () => undefined;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  let reached: () => void = () => undefined;
  const held = new Promise<void>((resolve) => {
    reached = resolve;
  });
  let first = true;
  let heldStems = 0;
  await page.route("**/api/project/stems?*", async (route) => {
    if (!first) {
      await route.continue();
      return;
    }
    first = false;
    const response = await route.fetch(); // the engine's answer now: still two stems
    heldStems = ((await response.json()) as { stems: unknown[] }).stems.length;
    reached();
    await gate; // ...delivered only later
    await route.fulfill({ response });
  });

  // A project edit makes the panel re-read; its answer is the one held back.
  await importTone(page, "trigger.wav", 1);
  await held;
  expect(heldStems).toBe(2);

  // Meanwhile a stem is removed; the panel re-reads again and shows the newer state.
  const list = (await (await page.request.get("/api/project/stems", { headers: AUTH })).json()) as {
    stems: { id: string }[];
  };
  const [one] = list.stems;
  if (!one) throw new Error("no stem");
  expect((await page.request.delete(`/api/project/stems/${one.id}`, { headers: AUTH })).ok()).toBe(
    true,
  );
  await expect(page.getByTestId("separation-stem")).toHaveCount(1);

  release();
  await page.evaluate(async () => {
    await fetch("/api/health");
    await new Promise<void>((done) => {
      requestAnimationFrame(() => {
        requestAnimationFrame(() => {
          done();
        });
      });
    });
  });
  await expect(page.getByTestId("separation-stem")).toHaveCount(1);
});

test("publishing needs the selected model's own commercial rights confirmed", async ({ page }) => {
  await prepare(page, 2);
  await withExtraModels(page, [
    { id: "loose-rights", genuine: true, commercial: "unresolved", publishingAllowed: true },
  ]);
  await page.reload();
  // Allowed by the verdict, but commercial use is not confirmed: publishing is not on offer.
  await expect(page.getByTestId("separation-purpose-publishing")).toBeDisabled();
  await expect(page.getByTestId("separation-publishing-note")).toContainText(
    "commercial-use rights are verified",
  );

  // With a second model that is confirmed, publishing is offered, and the unconfirmed model
  // still cannot be started for it.
  await page.unroute("**/api/separation/models");
  await withExtraModels(page, [
    { id: "loose-rights", genuine: true, commercial: "unresolved", publishingAllowed: true },
    { id: "pretend-real", genuine: true, commercial: "confirmed", publishingAllowed: true },
  ]);
  await page.reload();
  await expect(page.getByTestId("separation-purpose-publishing")).toBeEnabled();
  await page.getByTestId("separation-purpose-publishing").check();
  await page.getByTestId("separation-model-select").selectOption("loose-rights");
  await expect(page.getByTestId("separation-start")).toBeDisabled();
  await expect(page.getByTestId("separation-start-blockers")).toContainText(
    "has not confirmed commercial-use rights",
  );
  await page.getByTestId("separation-model-select").selectOption("pretend-real");
  await expect(page.getByTestId("separation-start")).toBeEnabled();
});

test("with only test doubles installed, nothing claims real separation", async ({ page }) => {
  await prepare(page, 2);
  const models = await engineModels(page);
  expect(models.every((m) => m.test_double && !m.genuine_separation)).toBe(true);
  for (const m of models) {
    await page.getByTestId("separation-model-select").selectOption(m.id);
    await expect(page.getByTestId("separation-model-kind")).toHaveAttribute(
      "data-kind",
      "test_double",
    );
    await expect(page.getByTestId("separation-model-kind")).toContainText("Not real separation");
  }
  // Everything the panel itself writes (outside the engine's quoted note) avoids the words.
  const text = await page.getByTestId(PANEL).innerText();
  const own = text.replace(/does not separate vocals or instruments/gi, "");
  expect(own).not.toMatch(/vocals|drums|instruments/i);
});

test("the panel never covers an editor control, at wide, tablet and phone widths", async ({
  page,
}) => {
  await prepare(page, 2);
  const controls = ["close-project", "tab-system", "tab-project"];
  const covered = async () =>
    page.evaluate((ids) => {
      const out: string[] = [];
      const dock = document.querySelector('[data-testid="separation-panel"]');
      for (const id of ids) {
        const el = document.querySelector(`[data-testid="${id}"]`);
        if (!el) continue;
        const r = el.getBoundingClientRect();
        const top = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2);
        if (top && dock?.contains(top) && !el.contains(top)) out.push(id);
      }
      // No editor panel may overlap the dock either.
      const d = dock?.getBoundingClientRect();
      for (const panel of document.querySelectorAll(".workspace > .panel")) {
        const r = panel.getBoundingClientRect();
        if (
          d &&
          r.width > 0 &&
          r.x < d.right - 1 &&
          r.right > d.x + 1 &&
          r.y < d.bottom - 1 &&
          r.bottom > d.y + 1
        ) {
          out.push(`panel ${panel.getAttribute("aria-label") ?? panel.className}`);
        }
      }
      return out;
    }, controls);

  for (const width of [1920, 1440, 1024, 800, 390]) {
    await page.setViewportSize({ width, height: 900 });
    await expect(page.getByTestId("separation-toggle")).toBeVisible();
    for (const open of [true, false]) {
      const isOpen =
        (await page.getByTestId("separation-toggle").getAttribute("aria-expanded")) === "true";
      if (isOpen !== open) await page.getByTestId("separation-toggle").click();
      expect(await covered(), `covered at ${String(width)}px, open=${String(open)}`).toEqual([]);
    }
  }
});

test("focus stays on the toggle, hidden content is not focusable and the status is announced", async ({
  page,
}) => {
  await prepare(page, 2);
  const toggle = page.getByTestId("separation-toggle");
  await toggle.focus();
  await page.keyboard.press("Enter");
  await expect(toggle).toHaveAttribute("aria-expanded", "false");
  await expect(toggle).toBeFocused();

  // Folded: tabbing never lands inside the hidden form.
  for (let i = 0; i < 40; i++) {
    await page.keyboard.press("Tab");
    const inside = await page.evaluate(
      () =>
        document
          .querySelector('[data-testid="separation-panel"] .sep-body')
          ?.contains(document.activeElement) ?? false,
    );
    expect(inside).toBe(false);
  }

  await toggle.focus();
  await page.keyboard.press("Space");
  await expect(toggle).toHaveAttribute("aria-expanded", "true");
  await expect(toggle).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(page.getByTestId("separation-source")).toBeFocused();

  // A completed run is announced through a live region; the form fields have labels.
  await page.getByTestId("separation-model-select").selectOption("test-mid-side");
  await page.getByTestId("separation-start").click();
  await expect(page.getByTestId("separation-text")).toHaveText(
    "Stems added to the project (2 added).",
  );
  await expect(page.getByTestId("separation-text")).toHaveAttribute("aria-live", "polite");
  await expect(page.getByTestId(PANEL).getByRole("combobox", { name: "Source" })).toBeVisible();
  await expect(page.getByTestId(PANEL).getByRole("combobox", { name: "Model" })).toBeVisible();
  await expect(page.getByTestId(PANEL).getByRole("combobox", { name: "Backend" })).toBeVisible();
  await expect(page.getByTestId(PANEL).getByRole("group", { name: "Purpose" })).toBeVisible();
});
