import type { GenerationCapabilities, GenerationCapability } from "../api/client";

/** One capability from the engine's list (music, instrument, vocals, lyrics, ...). */
export function capability(
  caps: GenerationCapabilities | undefined,
  id: string,
): GenerationCapability | undefined {
  return caps?.capabilities.find((c) => c.id === id);
}
