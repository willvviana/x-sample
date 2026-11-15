# Studio UI (hybrid studio milestone)

State on 2026-11-15 (generation added; details and measurements in `docs/GENERATION.md`).
Phase 1 state of 2026-11-14 otherwise. The interface has five pages in one top bar. The look (near-black surfaces,
hairline borders, one violet accent, stroke icons in a horizontal navigation) follows the
owner's ECOA project. No ECOA code, stylesheet, icon or other asset was copied: the styles and
icons are X-Sample's own (`ui/src/styles.css`, `ui/src/components/Dashboard.tsx`), and ECOA was
not modified.

Launch: `powershell -ExecutionPolicy Bypass -File scripts\start.ps1` (engine and built UI on
`http://127.0.0.1:8765`, opened with the per-launch token).

## Pages

| Page | What it does today |
|---|---|
| **Create** | A brief for new music (description, genre, mood, tempo, key, length, instruments, vocals, lyrics) and a reference chosen on the Sample page. **Generate** makes the music on this computer with ACE-Step 1.5 when it is installed (a project is created if none is open); lyrics can be written by the model; with a reference, fidelity sets how closely it is followed. Takes are listened to and added to the Editor from here. Without the model the page says "Generation unavailable" and why. |
| **Sample** | Import a file or record into the open project, see each source's format, length, peak and waveform, listen to a source by itself (first 120 s), add it to the end of the timeline on a new track, or mark it as the Create reference. |
| **Editor** | The **AI studio** (ask box, fidelity, Instrument / Vocals and lyrics / Transform, takes with listen, compare with the original, add to the Editor, regenerate, discard) and the multitrack timeline (the former Project tab): play, pause, stop, loop, listening volume, undo/redo, split, trim, slice, move, per-track gain/mute/solo, analysis, typed commands, export. |
| **Library** | Projects on this machine (search, sort, open), and for the open project its name (rename), recordings and imports, samples and exports (download). |
| **System** | Engine, backends, probes and jobs, unchanged. |

One project is open at a time. Sample and Editor show the project chooser when none is open.

## Editor: what changed in this phase

- **Pause is a pause.** The playhead stays where the sound stopped and Play continues from
  there, also inside a selection. Stop ends playback and leaves the playhead where it was.
  Resuming asks the engine for a new preview from that position; the audio is not kept in the
  browser.
- **Loop** repeats the selection, or the previewed range when nothing is selected (at most
  120 s, the preview limit).
- **Volume** is a listening level of this browser tab. It is not stored in the project and
  does not change previews' data or exports.
- **Export mix** exports the whole timeline (24-bit WAV) without a selection.
- **Move tool**: drag a clip along its track; with Snap on, its start lands on a multiple of
  0.1 s. The clip moves when the pointer is released, as one undoable edit, together with its
  linked clips when "together" is on. In the Move tool a click on empty lane sets the playhead
  and keeps the clip selected, so "Move clip to playhead" works anywhere.
- **Shortcuts** (ignored while typing; Space, S, Delete and Home are also left to a focused
  button or slider): Space play/pause, S split the selected clip at the playhead, Delete
  remove the selected clip, Home to start, Ctrl+Z undo, Ctrl+Y or Ctrl+Shift+Z redo, Ctrl+S
  save. On the focused timeline: arrows move the playhead, Shift+arrows extend the selection,
  plus and minus zoom, Escape clears the selection.
- A favicon is served, so page loads no longer log a 404.

Engine addition: `GET /api/project/sources/{id}/render?start&end` returns one source by itself
as a preview WAV (same 120 s limit and headers as the mix preview).

## Not implemented (shown as unavailable or absent, never simulated)

- Replacing a vocal inside a recording (needs stem separation), continuing or repainting
  part of a recording, a conversational language model (the ask box is a fixed parser and
  says so).
- Stem separation for normal editing: no model with cleared rights. HTDemucs stays
  research-only (`docs/SEPARATION_EVAL_PROTOCOL.md`) and does not appear in these pages.
- Dragging a clip to another track, duplicating a clip, reordering tracks.
- Fades and crossfades, pan, per-clip gain, effects, limiter or normalisation.
- Snapping to the beat grid (only the 0.1 s grid).
- Deleting a project from the UI; a Library across projects (assets are listed for the open
  project only).
- The typed-command box is a fixed grammar, not a language model.

## Known issues carried over

- Undo merges consecutive changes to one track (mute, solo, gain) into one step.
- A preview is rendered whole and downloaded before playback starts.
- The waveform blanks while it is refetched after a width change.
- The idle page polls the engine a few times a second.
