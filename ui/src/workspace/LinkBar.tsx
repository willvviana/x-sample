import { canSplit, linkCandidates, linkedWith, type LinkClip } from "./links";

interface Props {
  clips: readonly LinkClip[];
  clip: LinkClip | undefined;
  playhead: number;
  /** Whether edits apply to the whole link. Off: this clip alone (the link is kept). */
  together: boolean;
  onTogether: (on: boolean) => void;
  onMove: () => void;
  onSplit: () => void;
  onUnlink: () => void;
  onLink: (clipIds: string[]) => void;
}

/** Move and split at the playhead, and the link state of the selected clip. */
export function LinkBar(props: Props) {
  const { clip, clips, playhead } = props;
  const others = clip ? linkedWith(clips, clip) : [];
  const candidates = clip ? linkCandidates(clips, clip) : [];
  const linked = others.length > 0;
  return (
    <div className="edit-bar row" role="toolbar" aria-label="Move, split and link clips">
      <button
        type="button"
        className="secondary"
        disabled={!clip || clip.timeline_start === playhead}
        onClick={props.onMove}
        data-testid="move-to-playhead"
      >
        Move clip to playhead
      </button>
      <button
        type="button"
        className="secondary"
        disabled={!clip || !canSplit(clip, playhead)}
        onClick={props.onSplit}
        data-testid="split-at-playhead"
      >
        Split at playhead
      </button>
      {clip && linked && (
        <>
          <span className="badge info" data-testid="link-state">
            Linked with {others.length} other clip{others.length === 1 ? "" : "s"}
          </span>
          <label className="small">
            <input
              type="checkbox"
              checked={props.together}
              onChange={(e) => {
                props.onTogether(e.target.checked);
              }}
              data-testid="edit-together"
            />{" "}
            Edit linked clips together
          </label>
          <button type="button" className="secondary" onClick={props.onUnlink} data-testid="unlink">
            Unlink
          </button>
        </>
      )}
      {clip && !linked && (
        <span className="small muted" data-testid="link-state">
          Not linked
        </span>
      )}
      {clip && candidates.length > 0 && (
        <button
          type="button"
          className="secondary"
          onClick={() => {
            props.onLink([clip.id, ...candidates.map((c) => c.id)]);
          }}
          data-testid="link-aligned"
        >
          Link with {candidates.length} aligned clip{candidates.length === 1 ? "" : "s"}
        </button>
      )}
      {clip && linked && (
        <p className="small muted full" data-testid="link-help">
          {props.together
            ? "Move, trim, reset and split apply to every linked clip at the same sample, or to none."
            : "Edits apply to this clip only. The link is kept, and so is the offset this creates."}
        </p>
      )}
    </div>
  );
}
