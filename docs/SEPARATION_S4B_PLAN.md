# S4b: separation panel (implemented)

Baseline: `d9dc109` (S4a). S4b is the first control that starts a separation. It is UI-only: no
engine change, no model, dependency or Windows change. The honesty rule of
`docs/SEPARATION_S4_PLAN.md` section 3 applies unchanged: the only separator in this build is a test
double (mid/side into `center` and `sides`); the panel never calls its output vocals, drums, bass or
instruments, and offers "Start separation" only when the engine lists a model.

## 1. Decisions (approved)

1. A collapsible panel on the right of the Editor.
2. Both purposes are shown: `local_edit` and `publishing`.
3. Publishing is disabled, with an explanation, unless some installed model has an allowing engine
   verdict **and** confirmed commercial use. For the selected model the same two conditions must
   hold or Start stays disabled with the reason.
4. After a successful start request the panel calls `track(jobId)` at once, so a run shorter than one
   job-list poll is still followed (closes the S4a limitation).

## 2. As built

- **Layout.** `Workspace` renders `<div class="workspace-shell">` with the existing editor
  (`.workspace`, unchanged inside) and the dock (`<aside>`). Wide windows: dock on the right, open by
  default (22 rem), folding to a 3 rem rail. Windows of 960 px or less: dock above the editor,
  folded by default. The editor is `width: 100%` in the shell; with auto margins it sized itself to
  its content and ran under the dock.
- **Folded.** The form is hidden (`hidden`, so it leaves the tab order). A tone dot and a visually
  hidden live region keep announcing the job. Focus stays on the toggle (a button with
  `aria-expanded`/`aria-controls`).
- **Source.** Original, usable audio only (`origin != separation`, no `derived`, `status ok`); a stem is
  never offered. The choice is stored with its project id and never carries over to another project.
- **Model.** From `GET /api/separation/models`, fetched once and on "Try again", never polled. The
  kind line comes from the engine's flags: test double ("Development test double. Not real
  separation."), separation model, or "Separation not verified". The panel also shows the stem names,
  a one-line licence status and the engine's note.
- **Backend.** CPU when supported; DirectML only when supported and verified for the model. The
  engine's detail is shown.
- **Start.** One request per click (`startSent` ref plus a disabled button). Blockers are listed.
  Refusals and errors from the engine are shown as sent, paths replaced by `[path]`.
- **Status.** The S4a `SeparationStatus` is rendered once, inside the panel.
- **Stems list.** `GET /project/stems?source_id=` for the selected source. Re-read when the source,
  the project, a promotion or the project `revision` changes (any edit, including a removal, raises
  it; the number of sources is not used as a proxy). A result is shown only for the key it was asked
  for, and an older answer cannot replace a newer one (each request belongs to its effect).
- **Project switching.** Models, fold state, model, purpose and backend live above the project view
  and are re-checked against the engine's list on every render. `SeparationPanel` has
  `key={project.id}`, so a request in flight, an error and the Start guard never outlive their
  project, and a start answered after the switch is not tracked.
  **Correction (made in S4c):** the commit that introduced S4b did not contain
  `key={project.id}` on `SeparationPanel`; it was added in S4c (`Workspace.tsx`). The statement
  above was therefore not true of the S4b commit itself. The other guards described here (derived
  selections re-checked on every render, Start guard, stale answers dropped per effect) were in
  S4b. The earlier commit is unchanged.

## 3. Tests

- Unit (`options.spec.ts`): eligible sources, model kinds, purpose verdicts, publishing availability,
  the commercial-use rule for the selected model, backends, start blockers.
- End to end on the isolated engine (`separation-panel.spec.ts`): model description and kind,
  sources and backends, publishing disabled with reason, publishing offered and the engine deciding,
  short job followed with an empty job list, a real run from Start to cancel, refusals without paths,
  models failing to load and an unreachable engine, choices across a project switch, a start answered
  after the switch, source choice not carried over, stem list after removal with an unchanged source
  count, an older stem answer never replacing a newer one, per-model commercial rights, nothing
  claiming real separation, no editor control covered at five widths, focus and announcements.
- Default engine (`workspace.spec.ts`): "No separation model is installed.", no picker, no Start.
- Synthetic models used to exercise genuine/commercial presentation exist only in the test files
  (`page.route` on the models response); no source file names them.

## 4. Known limitations

- On narrow windows the dock is above the editor visually but after it in the DOM, so keyboard order
  differs from visual order there. It is one folded button by default.
- No genuine separation model exists, so genuine-model and publishing paths are only exercised with
  the synthetic entries above.
- Out of scope: placement and groups (S4c), waveforms, mute/solo/gain (S4f), provenance indicators
  (S4g), stem management (S4h), export verdict (S4i), linked editing (S4k).
- Nothing here changes the v0.2.0 musical accuracy thresholds, the support for the current
  development PC, or the 2027-01-31 v1.0.0 target.
