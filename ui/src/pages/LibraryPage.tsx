import { useCallback, useMemo, useState, type SyntheticEvent } from "react";

import type { EngineClient, ProjectList, ProjectView } from "../api/client";
import { usePolling } from "../usePolling";
import { formatDuration } from "../workspace/time";
import type { StudioPage } from "./pages";

interface Props {
  client: EngineClient;
  project: ProjectView | undefined;
  /** An import, export, recording or analysis is running: the project cannot be closed. */
  busy: boolean;
  error: string | undefined;
  onError: (message: string) => void;
  /** The open project changed (opened, closed, renamed). */
  onChanged: () => void;
  onNavigate: (page: StudioPage) => void;
  /** Another project was opened: go to the editor once the page shows that project. */
  onOpened: (projectId: string) => void;
}

type Sort = "recent" | "name";
const ORIGIN: Record<string, string> = {
  import: "Imported",
  recording: "Recorded",
  separation: "Stem",
};

function when(iso: string | null | undefined): string {
  if (!iso) return "never opened";
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? iso : date.toLocaleString();
}

/** Projects on this machine and, for the open one, its recordings, samples and exports. */
export function LibraryPage({
  client,
  project,
  busy,
  error,
  onError,
  onChanged,
  onNavigate,
  onOpened,
}: Props) {
  const list = usePolling<ProjectList>(
    useCallback(() => client.listProjects(), [client]),
    4000,
  );
  const [query, setQuery] = useState("");
  const [sort, setSort] = useState<Sort>("recent");
  const [working, setWorking] = useState(false);
  const [newName, setNewName] = useState<string>();

  const needle = query.trim().toLowerCase();
  const projects = useMemo(() => {
    const all = (list.data?.projects ?? []).filter((p) => p.name.toLowerCase().includes(needle));
    return [...all].sort((a, b) =>
      sort === "name"
        ? a.name.localeCompare(b.name)
        : (b.last_opened ?? "").localeCompare(a.last_opened ?? "") || a.name.localeCompare(b.name),
    );
  }, [list.data, needle, sort]);

  const act = async (action: () => Promise<unknown>, then?: () => void) => {
    setWorking(true);
    try {
      await action();
      onChanged();
      list.refresh();
      then?.();
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
    } finally {
      setWorking(false);
    }
  };

  const open = (path: string) =>
    act(async () => {
      // One project is open at a time. Every edit is already on disk, so closing loses nothing.
      if (project) await client.closeProject();
      onOpened((await client.openProject(path)).id);
    });

  const rename = (event: SyntheticEvent) => {
    event.preventDefault();
    const name = (newName ?? "").trim();
    if (!project || !name || name === project.name) return;
    void act(
      () => client.renameProject(name),
      () => {
        setNewName(undefined);
      },
    );
  };

  const match = (text: string) => text.toLowerCase().includes(needle);
  const rate = project?.sample_rate ?? 48000;
  const sources = project?.sources.filter((s) => match(s.original_name)) ?? [];
  const samples = project?.samples.filter((s) => match(s.name)) ?? [];
  const exportsList = project?.exports.filter((e) => match(e.filename)) ?? [];

  return (
    <div className="workspace page-library" data-testid="library-page">
      <section className="panel full page-head">
        <div>
          <h2>Library</h2>
          <p className="muted small">
            {list.data
              ? `Projects are stored in ${list.data.projects_dir}`
              : "Reading the projects folder…"}
          </p>
        </div>
        <div className="row">
          <input
            type="search"
            aria-label="Search the library"
            placeholder="Search"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
            }}
            data-testid="library-search"
          />
          <select
            aria-label="Sort projects"
            value={sort}
            onChange={(e) => {
              setSort(e.target.value as Sort);
            }}
            data-testid="library-sort"
          >
            <option value="recent">Recently opened</option>
            <option value="name">Name</option>
          </select>
        </div>
      </section>

      {error && (
        <div className="notice bad full" role="alert" data-testid="workspace-error">
          {error}
        </div>
      )}

      <section className="panel" aria-labelledby="lib-projects">
        <h2 id="lib-projects">Projects</h2>
        {projects.length === 0 ? (
          <p className="muted" data-testid="library-no-projects">
            {needle ? "No project matches the search." : "No projects yet."}
          </p>
        ) : (
          <ul className="sample-list" data-testid="library-projects">
            {projects.map((p) => {
              const current = project?.path === p.path;
              return (
                <li key={p.path} data-current={current}>
                  <span>
                    <strong>{p.name}</strong>
                    {current && <span className="badge ok">open</span>}
                  </span>
                  <span className="muted small">{when(p.last_opened)}</span>
                  <button
                    type="button"
                    className={current ? "secondary" : ""}
                    disabled={working || (busy && !current)}
                    onClick={() => {
                      if (current) onNavigate("editor");
                      else void open(p.path);
                    }}
                    data-testid="library-open"
                  >
                    {current ? "Go to Editor" : "Open"}
                  </button>
                </li>
              );
            })}
          </ul>
        )}
        <div className="row spaced">
          {project && (
            <button
              type="button"
              className="secondary"
              disabled={working || busy}
              onClick={() => void act(() => client.closeProject())}
              data-testid="library-close"
            >
              Close “{project.name}”
            </button>
          )}
        </div>
        <p className="muted small">
          Projects are removed by deleting their folder; X-Sample does not delete projects.
        </p>
      </section>

      {project ? (
        <section className="panel" aria-labelledby="lib-current" data-testid="library-current">
          <h2 id="lib-current">{project.name}</h2>
          <form className="row" onSubmit={rename}>
            <input
              aria-label="Project name"
              maxLength={120}
              value={newName ?? project.name}
              onChange={(e) => {
                setNewName(e.target.value);
              }}
              data-testid="library-rename-input"
            />
            <button
              type="submit"
              className="secondary"
              disabled={
                working || !(newName ?? "").trim() || (newName ?? "").trim() === project.name
              }
              data-testid="library-rename"
            >
              Rename
            </button>
          </form>
          <p className="muted small">
            {project.sample_rate} Hz · {formatDuration(project.length_samples, rate)} ·{" "}
            {project.tracks.length} track(s) · changed {when(project.modified_at)}
          </p>

          <h3 className="spaced">Recordings and imports</h3>
          {sources.length === 0 ? (
            <p className="muted">Nothing here{needle ? " matches the search" : " yet"}.</p>
          ) : (
            <ul className="sample-list" data-testid="library-sources">
              {sources.map((s) => (
                <li key={s.id}>
                  <span>{s.original_name}</span>
                  <span className="badge info">{ORIGIN[s.origin] ?? s.origin}</span>
                  <span className="muted small">
                    {s.codec} · {s.sample_rate} Hz · {s.channels} ch
                    {s.media
                      ? ` · ${formatDuration(s.media.frames, s.media.sample_rate)}`
                      : ""} · {(s.size_bytes / 1024).toFixed(0)} KiB
                  </span>
                </li>
              ))}
            </ul>
          )}

          <h3 className="spaced">Samples</h3>
          {samples.length === 0 ? (
            <p className="muted">Nothing here{needle ? " matches the search" : " yet"}.</p>
          ) : (
            <ul className="sample-list" data-testid="library-samples">
              {samples.map((s) => (
                <li key={s.id}>
                  <span>{s.name}</span>
                  <span className="muted small">{formatDuration(s.duration, rate)}</span>
                </li>
              ))}
            </ul>
          )}

          <h3 className="spaced">Exports</h3>
          {exportsList.length === 0 ? (
            <p className="muted">Nothing here{needle ? " matches the search" : " yet"}.</p>
          ) : (
            <ul className="sample-list" data-testid="library-exports">
              {exportsList.map((e) => (
                <li key={e.id}>
                  <span>{e.filename}</span>
                  <span className="muted small">
                    {formatDuration(e.frames, e.sample_rate)} · {e.subtype} ·{" "}
                    {(e.size_bytes / 1024).toFixed(0)} KiB · {when(e.created_at)}
                  </span>
                  <button
                    type="button"
                    className="secondary"
                    onClick={() => {
                      client.downloadExport(e.filename).catch((err: unknown) => {
                        onError(err instanceof Error ? err.message : String(err));
                      });
                    }}
                    data-testid="library-download"
                  >
                    Download
                  </button>
                </li>
              ))}
            </ul>
          )}
          <div className="row spaced">
            <button
              type="button"
              onClick={() => {
                onNavigate("sample");
              }}
            >
              Add audio
            </button>
            <button
              type="button"
              className="secondary"
              onClick={() => {
                onNavigate("editor");
              }}
            >
              Go to Editor
            </button>
          </div>
        </section>
      ) : (
        <section className="panel" data-testid="library-empty">
          <h2>No project is open</h2>
          <p className="muted">
            Open a project from the list, or create one on the Editor page. Its recordings, samples
            and exports are listed here.
          </p>
          <button
            type="button"
            onClick={() => {
              onNavigate("editor");
            }}
          >
            Create a project
          </button>
        </section>
      )}
    </div>
  );
}
