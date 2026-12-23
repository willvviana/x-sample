import { useRef, useState } from "react";

import type { ChannelMode, EngineClient } from "../api/client";

interface Props {
  client: EngineClient;
  disabled: boolean;
  apply: (action: () => Promise<unknown>) => Promise<void>;
}

export function ImportPanel({ client, disabled, apply }: Props) {
  const [mode, setMode] = useState<ChannelMode>("keep");
  const [items, setItems] = useState<Awaited<ReturnType<EngineClient["ecoaLibrary"]>>>();
  const [selected, select] = useState("");
  const input = useRef<HTMLInputElement>(null);
  return (
    <section className="panel" aria-labelledby="import-title" data-testid="import-panel">
      <div className="panel-head">
        <h2 id="import-title">Import audio</h2>
      </div>
      <p className="small muted">
        WAV, MP3, FLAC, OGG and M4A. The original file is kept untouched inside the project; a
        working copy is made at the project sample rate.
      </p>
      <label>
        Channels
        <select
          value={mode}
          onChange={(e) => {
            setMode(e.target.value as ChannelMode);
          }}
        >
          <option value="keep">Keep (mono stays mono, multichannel → stereo)</option>
          <option value="mono">Convert to mono</option>
          <option value="stereo">Convert to stereo</option>
        </select>
      </label>
      <label>
        Audio file
        <input
          ref={input}
          type="file"
          accept=".wav,.mp3,.flac,.ogg,.oga,.opus,.m4a,.aac,.aif,.aiff,audio/*"
          disabled={disabled}
          data-testid="import-input"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (!file) return;
            void apply(() => client.importFile(file, mode)).finally(() => {
              if (input.current) input.current.value = "";
            });
          }}
        />
      </label>
      <div className="stack">
        <button
          type="button"
          className="secondary"
          disabled={disabled}
          onClick={() => {
            void apply(async () => {
              const library = await client.ecoaLibrary();
              setItems(library);
              select(library[0]?.id ?? "");
            });
          }}
        >
          {items ? "Refresh ECOA library" : "Browse ECOA library"}
        </button>
        {items?.length === 0 && (
          <p className="small muted">
            No recordings, samples or songs found. Check ECOA_HOME and refresh after restarting the
            engine.
          </p>
        )}
        {items && items.length > 0 && (
          <>
            <label>
              ECOA audio
              <select
                value={selected}
                onChange={(e) => {
                  select(e.target.value);
                }}
              >
                {items.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.kind} · {item.name}
                  </option>
                ))}
              </select>
            </label>
            <button
              type="button"
              disabled={disabled || !selected}
              onClick={() => {
                void apply(() => client.importEcoa(selected, mode));
              }}
            >
              Import a copy
            </button>
          </>
        )}
      </div>
    </section>
  );
}
