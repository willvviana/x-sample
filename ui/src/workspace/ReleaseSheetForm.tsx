import { useState } from "react";

import type { EngineClient, ReleaseSheet } from "../api/client";

interface Props {
  client: EngineClient;
  filename: string;
}

const STATUS: Record<ReleaseSheet["publishing"]["status"], string> = {
  blocked: "Publishing is blocked by a model license",
  no_model_license_blocker: "No model-license blocker found",
  unknown: "Publishing status unknown",
};

/**
 * Metadata and provenance for one exported file, saved as a JSON sheet next to it. It records
 * facts for a later, manual upload: nothing is sent anywhere and nothing is declared cleared.
 */
export function ReleaseSheetForm({ client, filename }: Props) {
  const [open, setOpen] = useState(false);
  const [title, setTitle] = useState(filename.replace(/\.[^.]+$/, ""));
  const [artist, setArtist] = useState("");
  const [type, setType] = useState<"single" | "album">("single");
  const [album, setAlbum] = useState("");
  const [track, setTrack] = useState("");
  const [year, setYear] = useState("");
  const [rights, setRights] = useState(false);
  const [busy, setBusy] = useState(false);
  const [sheet, setSheet] = useState<ReleaseSheet>();
  const [error, setError] = useState<string>();

  const save = () => {
    setBusy(true);
    setError(undefined);
    client
      .writeReleaseSheet(filename, {
        title: title.trim(),
        artist: artist.trim(),
        release_type: type,
        album: album.trim() || null,
        track_number: track ? Number(track) : null,
        year: year ? Number(year) : null,
        rights_confirmed: rights,
      })
      .then(setSheet)
      .catch((e: unknown) => {
        setSheet(undefined);
        setError(e instanceof Error ? e.message : String(e));
      })
      .finally(() => {
        setBusy(false);
      });
  };

  if (!open) {
    return (
      <button
        type="button"
        className="secondary"
        onClick={() => {
          setOpen(true);
        }}
        data-testid="release-open"
      >
        Release sheet
      </button>
    );
  }
  const incomplete =
    title.trim() === "" ||
    artist.trim() === "" ||
    (type === "album" && (album.trim() === "" || track === ""));
  return (
    <form
      className="release-form full"
      aria-label={`Release sheet for ${filename}`}
      onSubmit={(e) => {
        e.preventDefault();
        if (!incomplete && !busy) save();
      }}
      data-testid="release-form"
    >
      <p className="small muted">
        Saved as a file next to the export, on this computer. Nothing is uploaded, and the sheet is
        not a legal clearance.
      </p>
      <div className="row">
        <label>
          Title{" "}
          <input
            value={title}
            maxLength={200}
            onChange={(e) => {
              setTitle(e.target.value);
            }}
            data-testid="release-title"
          />
        </label>
        <label>
          Artist{" "}
          <input
            value={artist}
            maxLength={200}
            onChange={(e) => {
              setArtist(e.target.value);
            }}
            data-testid="release-artist"
          />
        </label>
        <label>
          Release{" "}
          <select
            value={type}
            onChange={(e) => {
              setType(e.target.value === "album" ? "album" : "single");
            }}
            data-testid="release-type"
          >
            <option value="single">Single</option>
            <option value="album">Album track</option>
          </select>
        </label>
        {type === "album" && (
          <>
            <label>
              Album{" "}
              <input
                value={album}
                maxLength={200}
                onChange={(e) => {
                  setAlbum(e.target.value);
                }}
                data-testid="release-album"
              />
            </label>
            <label>
              Track number{" "}
              <input
                type="number"
                min={1}
                max={999}
                value={track}
                onChange={(e) => {
                  setTrack(e.target.value);
                }}
                data-testid="release-track"
              />
            </label>
          </>
        )}
        <label>
          Year{" "}
          <input
            type="number"
            min={1900}
            max={2100}
            value={year}
            onChange={(e) => {
              setYear(e.target.value);
            }}
            data-testid="release-year"
          />
        </label>
      </div>
      <label className="small">
        <input
          type="checkbox"
          checked={rights}
          onChange={(e) => {
            setRights(e.target.checked);
          }}
          data-testid="release-rights"
        />{" "}
        I hold the rights to all imported and recorded audio in this file (recorded in the sheet as
        my statement; X-Sample does not verify it)
      </label>
      <div className="row">
        <button type="submit" disabled={incomplete || busy} data-testid="release-save">
          Save release sheet
        </button>
        <button
          type="button"
          className="secondary"
          onClick={() => {
            setOpen(false);
          }}
        >
          Close
        </button>
      </div>
      {error && (
        <p className="notice bad" role="alert" data-testid="release-error">
          {error}
        </p>
      )}
      {sheet && (
        <div
          className={`notice ${sheet.publishing.status === "no_model_license_blocker" ? "" : "bad"}`}
          role="status"
          data-testid="release-result"
        >
          <p>
            Saved {filename}.release.json. <strong>{STATUS[sheet.publishing.status]}</strong>.
          </p>
          {sheet.publishing.reasons.length > 0 && (
            <ul data-testid="release-reasons">
              {sheet.publishing.reasons.map((r) => (
                <li key={r}>{r}</li>
              ))}
            </ul>
          )}
          {sheet.publishing.notes.map((n) => (
            <p key={n} className="small">
              {n}
            </p>
          ))}
          <p className="small">
            File SHA-256 {sheet.file.sha256.slice(0, 16)}…, {sheet.sources.length} source
            {sheet.sources.length === 1 ? "" : "s"}. {sheet.disclaimer}
          </p>
        </div>
      )}
    </form>
  );
}
