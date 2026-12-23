import { defineConfig, devices } from "@playwright/test";

export const E2E_PORT = Number(process.env.XSAMPLE_E2E_PORT ?? 8766);
// A second, isolated engine for the workflows that need the development-only test
// separators. The default engine (and the default application) keeps them disabled.
export const SEPARATION_PORT = E2E_PORT + 1;
export const E2E_TOKEN = "e2e-token-not-secret-0123456789abcdef";

const engine = (port: number, dataDir: string, flags: string) =>
  // --timing-log: per-request durations and project-lock waits (engine xsample.timing), kept
  // outside the data directory so a run's log survives the next run's cleanup once (.prev).
  `uv run --project ../engine python -m xsample.cli serve --port ${String(port)} --ui-dist dist --data-dir ${dataDir} --projects-dir ${dataDir}/projects ${flags} --log-level warning --timing-log timing-logs/engine-${String(port)}.jsonl`;

// The engines serve the production build (same origin, strict CSP) with throwaway data
// directories. Playwright starts the web servers in order and waits for each to answer, so the
// second one finds the build that the first one produced.
export default defineConfig({
  testDir: "tests/e2e",
  timeout: 60_000,
  fullyParallel: false,
  workers: 1,
  retries: 0,
  reporter: [["list"], ["html", { open: "never" }]],
  projects: [
    {
      name: "chromium",
      testIgnore:
        /separation(-panel|-groups|-health|-sync|-mixer|-provenance|-stems|-links|-export|-undo|-assistant)?\.spec\.ts/,
      use: { ...devices["Desktop Chrome"], baseURL: `http://127.0.0.1:${String(E2E_PORT)}` },
    },
    {
      // Engine started with --enable-test-separators; only separation tests run against it.
      name: "separation",
      testMatch:
        /separation(-panel|-groups|-health|-sync|-mixer|-provenance|-stems|-links|-export|-undo|-assistant)?\.spec\.ts/,
      use: {
        ...devices["Desktop Chrome"],
        baseURL: `http://127.0.0.1:${String(SEPARATION_PORT)}`,
        trace: "retain-on-failure",
      },
    },
    {
      // Pure logic, no browser and no engine traffic.
      name: "unit",
      testDir: "tests/unit",
      testMatch: /.*\.spec\.ts/,
    },
  ],
  webServer: [
    {
      // Fresh data dir each run so probes are executed, not served from a previous cache.
      command: [
        `node -e "require('fs').rmSync('.e2e-data',{recursive:true,force:true})"`,
        "npm run build",
        engine(E2E_PORT, ".e2e-data", "--enable-test-tasks"),
      ].join(" && "),
      url: `http://127.0.0.1:${String(E2E_PORT)}/api/health`,
      env: { XSAMPLE_TOKEN: E2E_TOKEN },
      reuseExistingServer: false,
      timeout: 180_000,
      stdout: "pipe",
      stderr: "pipe",
    },
    {
      command: engine(SEPARATION_PORT, ".e2e-data/separation", "--enable-test-separators"),
      url: `http://127.0.0.1:${String(SEPARATION_PORT)}/api/health`,
      env: { XSAMPLE_TOKEN: E2E_TOKEN },
      reuseExistingServer: false,
      timeout: 60_000,
      stdout: "pipe",
      stderr: "pipe",
    },
  ],
});
