import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import type { Page, Route } from "@playwright/test";

import { expect, test, TOKEN } from "./fixtures";

// These tests run against the isolated engine that was started with --enable-test-separators
// (Playwright project "separation", port 8767). The default engine never exposes them.
// The test double splits a signal into centre and sides; nothing here pretends it separates
// vocals or instruments.

const AUTH = { Authorization: `Bearer ${TOKEN}` };
const STATUS = "separation-status";

function tone(seconds: number): Buffer {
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
    "-ar",
    "44100",
    "-ac",
    "2",
    wav,
  ]);
  return readFileSync(wav);
}

interface Prepared {
  sourceId: string;
  path: string;
}

// The test double needs the project rate to equal its own (44.1 kHz), and the UI's project
// form defaults to 48 kHz, so the project is made through the engine API and then opened.
async function prepare(page: Page, seconds: number): Promise<Prepared> {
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
    data: tone(seconds),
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

async function start(page: Page, sourceId: string, model: string): Promise<string> {
  const response = await page.request.post(`/api/project/sources/${sourceId}/separate`, {
    headers: AUTH,
    data: { model_id: model, purpose: "local_edit" },
  });
  expect(response.status()).toBe(202);
  return ((await response.json()) as { id: string }).id;
}

async function stemCount(page: Page): Promise<number> {
  const response = await page.request.get("/api/project/stems", { headers: AUTH });
  return ((await response.json()) as { stems: unknown[] }).stems.length;
}

async function cancelViaApi(page: Page, jobId: string) {
  await page.request.post(`/api/jobs/${jobId}/cancel`, { headers: AUTH });
}

interface JobBody {
  state: string;
  phase: string;
  complete: boolean;
  progress: number;
  message: string | null;
  stems: string[];
  promotion: { status: string; added: string[]; existing: string[] };
  [key: string]: unknown;
}

// The editor discovers a running separation from the job list it already polls (a job the
// panel starts in S4b is followed from the first moment instead). The test double finishes in
// a fraction of a poll interval, so until the UI has asked for the job, the list it sees shows
// it as still running. That makes "found while running" deterministic; everything after that
// first request is the engine's real answer.
async function showAsRunningUntilAdopted(page: Page) {
  let adopted = false;
  // Jobs of earlier tests share this engine (same machine, same clock): only one created
  // after this point is ours.
  const installedAt = Date.now() / 1000;
  page.on("request", (r) => {
    if (r.url().includes("/api/separation/jobs/")) adopted = true;
  });
  await page.route("**/api/jobs", async (route) => {
    if (route.request().method() !== "GET") {
      await route.continue();
      return;
    }
    const response = await route.fetch();
    const jobs = (await response.json()) as { created_at: number; kind: string; state: string }[];
    if (!adopted) {
      for (const job of jobs) {
        if (
          job.created_at >= installedAt &&
          job.kind === "separate_audio" &&
          ["succeeded", "failed"].includes(job.state)
        ) {
          job.state = "running";
        }
      }
    }
    await route.fulfill({ response, json: jobs });
  });
}

const JOB_ROUTE = "**/api/separation/jobs/*";

test("the separation engine lists the development test models; they are not separation", async ({
  page,
}) => {
  await page.goto(`/#token=${TOKEN}`);
  const list = (await (
    await page.request.get("/api/separation/models", { headers: AUTH })
  ).json()) as {
    test_models_enabled: boolean;
    models: { id: string; genuine_separation: boolean; test_double: boolean }[];
  };
  expect(list.test_models_enabled).toBe(true);
  expect(list.models.map((m) => m.id)).toContain("test-mid-side");
  for (const m of list.models) {
    expect(m.test_double).toBe(true);
    expect(m.genuine_separation).toBe(false);
  }
});

test("progress, pending promotion and completion are shown as separate stages", async ({
  page,
  consoleErrors,
}) => {
  const { sourceId } = await prepare(page, 4);
  await showAsRunningUntilAdopted(page);

  // The engine really runs the job. The responses are held at each stage so that the
  // intermediate states can be asserted deterministically instead of being raced.
  let stage: "processing" | "pending" | "live" = "processing";
  await page.route(JOB_ROUTE, async (route: Route) => {
    const response = await route.fetch();
    const body = (await response.json()) as JobBody;
    if (stage === "processing") {
      Object.assign(body, {
        state: "running",
        phase: "processing",
        complete: false,
        progress: 0.4,
        message: "Separating (5/12)",
        stems: [],
        promotion: { status: "not_applicable", added: [], existing: [], repaired: [], adopted: [] },
      });
    } else if (stage === "pending" && body.phase === "promoted") {
      Object.assign(body, {
        phase: "promotion_pending",
        complete: false,
        promotion: { status: "pending", added: [], existing: [], repaired: [], adopted: [] },
      });
    }
    await route.fulfill({ response, json: body });
  });

  const jobId = await start(page, sourceId, "test-mid-side");
  const status = page.getByTestId(STATUS);

  // 1. processing: progress and Cancel, no Dismiss.
  await expect(status).toHaveAttribute("data-phase", "processing");
  await expect(page.getByTestId("separation-text")).toContainText("40%");
  await expect(page.getByTestId("separation-progress")).toHaveAttribute("aria-valuenow", "40");
  await expect(page.getByTestId("separation-cancel")).toBeVisible();
  await expect(page.getByTestId("separation-dismiss")).toHaveCount(0);
  await expect(page.getByTestId("separation-model")).toContainText("test-mid-side");
  await expect(page.getByTestId("separation-model")).toContainText(
    "does not separate vocals or instruments",
  );

  // 2. the engine has finished processing, the stems are not in the project yet: not finished.
  stage = "pending";
  await expect(status).toHaveAttribute("data-phase", "promotion_pending");
  await expect(page.getByTestId("separation-text")).toContainText("Adding the stems");
  await expect(page.getByTestId("separation-text")).not.toContainText("Stems added");
  await expect(page.getByTestId("separation-dismiss")).toHaveCount(0);
  await expect(page.getByTestId("separation-cancel")).toHaveCount(0);
  // The engine itself (not a held response) shows the stems arrive in the project.
  await expect.poll(() => stemCount(page)).toBe(2);

  // 3. promoted: only now is the workflow reported as complete.
  stage = "live";
  await expect(status).toHaveAttribute("data-phase", "promoted");
  await expect(page.getByTestId("separation-text")).toHaveText(
    "Stems added to the project (2 added).",
  );
  await expect(page.getByTestId("separation-dismiss")).toBeVisible();
  await expect(page.getByTestId("separation-cancel")).toHaveCount(0);

  await page.getByTestId("separation-dismiss").click();
  await expect(status).toHaveCount(0);

  const final = (await (
    await page.request.get(`/api/separation/jobs/${jobId}`, { headers: AUTH })
  ).json()) as JobBody;
  expect(final.phase).toBe("promoted");
  expect(consoleErrors, consoleErrors.join(" | ")).toEqual([]);
});

test("an idle editor makes no separation requests, and polling stops at the end", async ({
  page,
}) => {
  const requests: string[] = [];
  page.on("request", (r) => {
    if (r.url().includes("/api/separation/jobs/")) requests.push(r.url());
  });
  const { sourceId } = await prepare(page, 2);
  await showAsRunningUntilAdopted(page);

  // Two full cycles of the workspace's own job poll with nothing running.
  for (let i = 0; i < 2; i++) await page.waitForResponse("**/api/jobs");
  expect(requests).toEqual([]);

  const jobId = await start(page, sourceId, "test-mid-side");
  await expect(page.getByTestId(STATUS)).toHaveAttribute("data-phase", "promoted");
  const settled = requests.length;
  expect(settled).toBeGreaterThan(0);
  expect(requests.every((u) => u.endsWith(jobId))).toBe(true);

  for (let i = 0; i < 2; i++) await page.waitForResponse("**/api/jobs");
  expect(requests.length).toBe(settled);
});

test("cancelling sends one request, shows the cancelled outcome and leaves the project unchanged", async ({
  page,
}) => {
  const { sourceId } = await prepare(page, 40);
  let cancelRequests = 0;
  page.on("request", (r) => {
    if (r.method() === "POST" && /\/api\/jobs\/[^/]+\/cancel$/.test(r.url())) cancelRequests += 1;
  });

  await start(page, sourceId, "test-slow");
  const cancel = page.getByTestId("separation-cancel");
  await expect(cancel).toBeVisible();
  await cancel.dblclick(); // two clicks in a row must still be one request

  await expect(page.getByTestId("separation-cancel")).toHaveCount(0);
  await expect(page.getByTestId(STATUS)).toHaveAttribute("data-phase", "cancelled");
  await expect(page.getByTestId("separation-text")).toHaveText(
    "Cancelled. The project is unchanged.",
  );
  expect(cancelRequests).toBe(1);
  expect(await stemCount(page)).toBe(0);

  await page.getByTestId("separation-dismiss").click();
  await expect(page.getByTestId(STATUS)).toHaveCount(0);
});

test("a failing model shows the engine's error and no success", async ({ page }) => {
  const { sourceId } = await prepare(page, 3);
  await showAsRunningUntilAdopted(page);
  await start(page, sourceId, "test-nan");

  const status = page.getByTestId(STATUS);
  await expect(status).toHaveAttribute("data-phase", "failed");
  await expect(status).toHaveClass(/tone-bad/);
  await expect(page.getByTestId("separation-text")).not.toContainText("added");
  await expect(page.getByTestId("separation-text")).not.toBeEmpty();
  await expect(page.getByTestId("separation-dismiss")).toBeVisible();
  await expect(page.getByTestId("separation-cancel")).toHaveCount(0);
  expect(await stemCount(page)).toBe(0);
});

test("a failed promotion is reported as such, not as success", async ({ page }) => {
  const { sourceId } = await prepare(page, 3);
  await showAsRunningUntilAdopted(page);
  await page.route(JOB_ROUTE, async (route) => {
    const response = await route.fetch();
    const body = (await response.json()) as JobBody;
    if (body.phase === "promoted") {
      Object.assign(body, {
        phase: "promotion_failed",
        promotion: {
          status: "failed",
          added: [],
          existing: [],
          repaired: [],
          adopted: [],
          error: "The audio changed while it was being separated",
        },
      });
    }
    await route.fulfill({ response, json: body });
  });
  await start(page, sourceId, "test-mid-side");
  await expect(page.getByTestId(STATUS)).toHaveAttribute("data-phase", "promotion_failed");
  await expect(page.getByTestId("separation-text")).toHaveText(
    "The audio changed while it was being separated",
  );
  await expect(page.getByTestId("separation-dismiss")).toBeVisible();
});

test("when the engine forgets the job the status says so and can be dismissed", async ({
  page,
}) => {
  const { sourceId } = await prepare(page, 40);
  let seen = false;
  await page.route(JOB_ROUTE, async (route) => {
    if (seen) {
      await route.fulfill({
        status: 404,
        contentType: "application/json",
        body: JSON.stringify({ detail: "Separation job not found" }),
      });
      return;
    }
    seen = true;
    await route.continue();
  });
  const jobId = await start(page, sourceId, "test-slow");

  await expect(page.getByTestId("separation-connection")).toContainText("no longer has this job");
  await expect(page.getByTestId("separation-cancel")).toHaveCount(0);
  await expect(page.getByTestId("separation-dismiss")).toBeVisible();
  await page.getByTestId("separation-dismiss").click();
  await expect(page.getByTestId(STATUS)).toHaveCount(0);
  await cancelViaApi(page, jobId);
});

test("temporary network failures are retried and the status recovers", async ({ page }) => {
  const { sourceId } = await prepare(page, 40);
  let calls = 0;
  await page.route(JOB_ROUTE, async (route) => {
    calls += 1;
    if (calls >= 2 && calls <= 3) {
      await route.abort("failed");
      return;
    }
    await route.continue();
  });
  const jobId = await start(page, sourceId, "test-slow");

  await expect(page.getByTestId("separation-connection")).toContainText("trying again");
  await expect(page.getByTestId("separation-connection")).toHaveCount(0);
  await expect(page.getByTestId(STATUS)).toHaveAttribute("data-phase", "processing");
  expect(calls).toBeGreaterThan(3);

  await page.getByTestId("separation-cancel").click();
  await expect(page.getByTestId(STATUS)).toHaveAttribute("data-phase", "cancelled");
  await cancelViaApi(page, jobId);
});

test("closing the project during a run: the stems are discarded and reopening says so", async ({
  page,
}) => {
  const { sourceId, path } = await prepare(page, 12);
  const jobId = await start(page, sourceId, "test-slow");
  await expect(page.getByTestId(STATUS)).toHaveAttribute("data-phase", "processing");

  await page.getByTestId("close-project").click();
  await expect(page.getByTestId("project-start")).toBeVisible();

  // The engine finishes the run with no project open; its view is still available.
  // The slow test double works through 12 s of audio in real time, so this waits for the
  // engine to finish real work; it is bounded by that duration, not a guess at timing.
  await expect
    .poll(
      async () =>
        (
          (await (
            await page.request.get(`/api/separation/jobs/${jobId}`, { headers: AUTH })
          ).json()) as JobBody
        ).phase,
      { timeout: 30_000 },
    )
    .toBe("discarded");

  const reopened = await page.request.post("/api/projects/open", {
    headers: AUTH,
    data: { path },
  });
  expect(reopened.ok()).toBe(true);
  await expect(page.getByTestId(STATUS)).toHaveAttribute("data-phase", "discarded");
  await expect(page.getByTestId("separation-text")).toContainText("discarded");
  await expect(page.getByTestId("separation-dismiss")).toBeVisible();
  expect(await stemCount(page)).toBe(0);
});

test("a different project never shows or inherits the previous project's job", async ({ page }) => {
  const { sourceId } = await prepare(page, 12);
  const jobId = await start(page, sourceId, "test-slow");
  await expect(page.getByTestId(STATUS)).toHaveAttribute("data-phase", "processing");

  await page.getByTestId("close-project").click();
  await expect(page.getByTestId("project-start")).toBeVisible();
  const other = await page.request.post("/api/projects", {
    headers: AUTH,
    data: { name: `Other ${String(Date.now())}`, sample_rate: 44100 },
  });
  expect(other.ok()).toBe(true);

  await expect(page.getByTestId("workspace")).toBeVisible();
  await expect(page.getByTestId(STATUS)).toHaveCount(0);
  // The old job answers 404 while this project is open; the UI neither shows nor retries it.
  const old = await page.request.get(`/api/separation/jobs/${jobId}`, { headers: AUTH });
  expect(old.status()).toBe(404);
  expect(await stemCount(page)).toBe(0);
});

test("a job found after a page reload is followed to completion", async ({ page }) => {
  const { sourceId } = await prepare(page, 12);
  await start(page, sourceId, "test-slow");
  await expect(page.getByTestId(STATUS)).toHaveAttribute("data-phase", "processing");

  await page.reload();
  await expect(page.getByTestId(STATUS)).toHaveAttribute("data-phase", "processing");
  await expect(page.getByTestId(STATUS)).toHaveAttribute("data-phase", "promoted", {
    timeout: 45_000,
  });
  expect(await stemCount(page)).toBe(2);
});

// The only job tests with no response rewriting at all: the engine's own job list and job
// snapshots drive the UI from discovery to the terminal outcome.
test("real engine path without interception: create, discover, progress, promote, finish", async ({
  page,
}) => {
  const { sourceId } = await prepare(page, 12);

  const snapshots: { phase: string; complete: boolean }[] = [];
  const jobRequests: string[] = [];
  page.on("request", (r) => {
    if (r.url().includes("/api/separation/jobs/")) jobRequests.push(r.url());
  });
  page.on("response", (r) => {
    if (!r.url().includes("/api/separation/jobs/")) return;
    void r
      .json()
      .then((body: JobBody) => snapshots.push({ phase: body.phase, complete: body.complete }));
  });

  const jobId = await start(page, sourceId, "test-slow");
  const status = page.getByTestId(STATUS);
  await expect(status).toHaveAttribute("data-phase", "processing");
  await expect(page.getByTestId("separation-text")).toContainText(/\d+%/);
  await expect(page.getByTestId("separation-progress")).toHaveAttribute("aria-valuenow", /^\d+$/);

  // The slow double works through 12 s of audio in real time; this waits for that real work.
  await expect(status).toHaveAttribute("data-phase", "promoted", { timeout: 45_000 });
  await expect(page.getByTestId("separation-text")).toHaveText(
    "Stems added to the project (2 added).",
  );
  expect(await stemCount(page)).toBe(2);
  expect(jobRequests.every((u) => u.endsWith(jobId))).toBe(true);

  // Whatever the engine reported along the way: complete is true only for a terminal phase,
  // and a pending promotion was never complete.
  const terminal = ["promoted", "discarded", "failed", "cancelled", "promotion_failed"];
  expect(snapshots.length).toBeGreaterThan(1);
  for (const s of snapshots) expect(s.complete).toBe(terminal.includes(s.phase));

  // Polling has stopped: the job list keeps cycling, the job is not asked for again.
  await page.waitForResponse("**/api/jobs");
  const settled = jobRequests.length;
  for (let i = 0; i < 2; i++) await page.waitForResponse("**/api/jobs");
  expect(jobRequests.length).toBe(settled);
});

test("leaving the editor stops polling", async ({ page }) => {
  const { sourceId } = await prepare(page, 12);
  const jobRequests: string[] = [];
  page.on("request", (r) => {
    if (r.url().includes("/api/separation/jobs/")) jobRequests.push(r.url());
  });
  const jobId = await start(page, sourceId, "test-slow");
  await expect(page.getByTestId(STATUS)).toHaveAttribute("data-phase", "processing");

  // The System tab unmounts the editor. The dashboard keeps polling the job list, which is
  // the clock for "nothing else was asked for".
  await page.getByTestId("tab-system").click();
  await expect(page.getByTestId(STATUS)).toHaveCount(0);
  await page.waitForResponse("**/api/jobs");
  const settled = jobRequests.length;
  for (let i = 0; i < 3; i++) await page.waitForResponse("**/api/jobs");
  expect(jobRequests.length).toBe(settled);
  await cancelViaApi(page, jobId);
});

test("a response that arrives after another project was opened is ignored", async ({ page }) => {
  const { sourceId } = await prepare(page, 12);
  let release: () => void = () => undefined;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  let held: Promise<void> | undefined;
  let markDelivered: () => void = () => undefined;
  let markFetched: () => void = () => undefined;
  let firstStatus = 0;
  const fetched = new Promise<void>((resolve) => {
    markFetched = resolve;
  });
  const delivered = new Promise<void>((resolve) => {
    markDelivered = resolve;
  });
  await page.route(JOB_ROUTE, async (route) => {
    // The engine answers for the old project now; the browser receives it only later.
    const response = await route.fetch();
    const first = held === undefined;
    if (first) {
      firstStatus = response.status();
      markFetched();
    }
    held ??= gate;
    await held;
    await route.fulfill({ response });
    if (first) markDelivered();
  });
  const jobId = await start(page, sourceId, "test-slow");
  // The engine has answered the first poll for the old project; the page does not have it yet.
  await fetched;
  expect(firstStatus).toBe(200);
  await expect(page.getByTestId(STATUS)).toHaveCount(0);

  await page.getByTestId("close-project").click();
  await expect(page.getByTestId("project-start")).toBeVisible();
  const other = await page.request.post("/api/projects", {
    headers: AUTH,
    data: { name: `Other ${String(Date.now())}`, sample_rate: 44100 },
  });
  expect(other.ok()).toBe(true);
  await expect(page.getByTestId("workspace")).toBeVisible();

  release();
  await delivered;
  // The held response has been handed to the page. A later round trip made by the page itself
  // returns only after the page has processed it, and two animation frames then let React render.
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
  await cancelViaApi(page, jobId).catch(() => undefined);
});
