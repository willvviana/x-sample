// Display names for the engine's edit-log operations, used on the Undo and Redo buttons.

const NAMES: Record<string, string> = {
  "track.add": "add track",
  "track.update": "track change",
  "track.remove": "remove track",
  "clip.trim": "trim",
  "clip.reset_trim": "reset trim",
  "clip.move": "move clip",
  "clip.split": "split",
  "clip.duplicate": "duplicate or paste",
  "clip.crossfade": "crossfade",
  "track.move": "track order",
  "source.replace": "new version of a part",
  "clip.delete": "remove clip",
  "clip.mix": "clip level or fade",
  "master.update": "master gain",
  "clip.link": "link clips",
  "clip.unlink": "unlink clips",
  "sample.slice": "slice to sample",
  "sample.rename": "rename sample",
  "sample.delete": "delete sample",
  "sample.place": "place sample",
  "source.place": "add to timeline",
  "source.import": "import",
  "project.rename": "rename project",
  "assistant.run": "command",
};

/** "Undo move clip"; an operation without a name here is shown as the engine names it. */
export function stepLabel(verb: "Undo" | "Redo", operation: string | null | undefined): string {
  if (operation == null) return verb;
  return `${verb} ${NAMES[operation] ?? operation}`;
}
