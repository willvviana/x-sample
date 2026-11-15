import { useCallback, useEffect, useState } from "react";

import type { EngineClient, SystemInfo } from "../api/client";
import { isActive } from "../jobs";
import { PAGES, type Page } from "../pages/pages";
import { usePolling } from "../usePolling";
import { Workspace } from "../workspace/Workspace";
import { BackendsPanel } from "./BackendsPanel";
import { JobsPanel } from "./JobsPanel";
import { SystemPanel } from "./SystemPanel";

interface Props {
  client: EngineClient;
  onUnauthorized: () => void;
}

/** Stroke icons drawn here; no icon font or external asset is loaded. */
const ICONS: Record<Page, string> = {
  create: "M12 3v4M12 17v4M3 12h4M17 12h4M6 6l2.5 2.5M15.5 15.5 18 18M18 6l-2.5 2.5M8.5 15.5 6 18",
  sample: "M4 12h2M8 7v10M12 4v16M16 8v8M20 11v2",
  editor: "M3 6h18M3 12h18M3 18h18M8 4v4M15 10v4M11 16v4",
  library: "M4 5h4v14H4zM10 5h4v14h-4zM16.5 6l3.5 1-3 12-3.5-1z",
  system: "M5 5h14v10H5zM9 19h6M12 15v4",
};

export function Dashboard({ client, onUnauthorized }: Props) {
  // The editor is the default: it opens the project chooser when nothing is open.
  const [page, setPage] = useState<Page>("editor");
  const loadSystem = useCallback(() => client.system(), [client]);
  const loadJobs = useCallback(() => client.jobs(), [client]);
  const loadProbes = useCallback(() => client.probes(), [client]);

  const jobs = usePolling(loadJobs, 600);
  const anyActive = jobs.data?.some(isActive) ?? false;
  const system = usePolling<SystemInfo>(loadSystem, anyActive ? 1500 : 5000);
  const probes = usePolling(loadProbes, anyActive ? 1500 : 5000);

  const unauthorized = [system.error, jobs.error, probes.error].some((e) => e?.status === 401);
  useEffect(() => {
    if (unauthorized) onUnauthorized();
  }, [unauthorized, onUnauthorized]);

  const unreachable = system.error?.status === 0;
  const refreshAll = useCallback(() => {
    jobs.refresh();
    system.refresh();
    probes.refresh();
  }, [jobs, system, probes]);

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="logo" aria-hidden="true">
            ◢◣
          </span>
          <h1>X-Sample</h1>
          <span className="muted brand-note">local music studio</span>
        </div>
        <nav className="tabs" aria-label="Sections">
          {PAGES.map((item) => (
            <button
              key={item.id}
              type="button"
              className={page === item.id ? "tab active" : "tab"}
              aria-current={page === item.id ? "page" : undefined}
              title={item.hint}
              onClick={() => {
                setPage(item.id);
              }}
              data-testid={item.testId}
            >
              <svg
                className="tab-icon"
                viewBox="0 0 24 24"
                width="16"
                height="16"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <path d={ICONS[item.id]} />
              </svg>
              {item.label}
            </button>
          ))}
        </nav>
        <div
          className={`connection ${unreachable ? "bad" : system.data ? "ok" : "pending"}`}
          data-testid="connection"
        >
          {unreachable
            ? "Engine unreachable"
            : system.data
              ? `Engine ${system.data.engine_version} · local`
              : "Connecting…"}
        </div>
      </header>
      {page !== "system" && (
        <main>
          <Workspace
            client={client}
            onUnauthorized={onUnauthorized}
            page={page}
            onNavigate={setPage}
          />
        </main>
      )}
      <main className="grid" hidden={page !== "system"}>
        <SystemPanel system={system.data} />
        <BackendsPanel
          client={client}
          system={system.data}
          probes={probes.data ?? []}
          jobs={jobs.data ?? []}
          onChanged={refreshAll}
        />
        <JobsPanel
          client={client}
          system={system.data}
          jobs={jobs.data ?? []}
          onChanged={refreshAll}
        />
      </main>
    </div>
  );
}
