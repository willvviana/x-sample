/** The studio's pages. "editor" keeps the test id of the former Project tab. */
export type StudioPage = "create" | "sample" | "editor" | "library";
export type Page = StudioPage | "system";

export const PAGES: readonly { id: Page; label: string; testId: string; hint: string }[] = [
  { id: "create", label: "Create", testId: "tab-create", hint: "Describe new music" },
  { id: "sample", label: "Sample", testId: "tab-sample", hint: "Import, record and audition" },
  { id: "editor", label: "Editor", testId: "tab-project", hint: "Multitrack timeline" },
  { id: "library", label: "Library", testId: "tab-library", hint: "Projects and their audio" },
  { id: "system", label: "System", testId: "tab-system", hint: "Engine, backends and jobs" },
];

/** What Create hands over from the Sample page: a source to use as a reference. */
export interface Reference {
  projectId: string;
  projectName: string;
  sourceId: string;
  name: string;
}

const REFERENCE_KEY = "xsample.create.reference";

export function loadReference(): Reference | undefined {
  try {
    const raw = window.localStorage.getItem(REFERENCE_KEY);
    if (!raw) return undefined;
    const value = JSON.parse(raw) as Partial<Reference>;
    if (
      typeof value.projectId === "string" &&
      typeof value.projectName === "string" &&
      typeof value.sourceId === "string" &&
      typeof value.name === "string"
    ) {
      return value as Reference;
    }
  } catch {
    // An unreadable note is the same as none.
  }
  return undefined;
}

export function storeReference(reference: Reference | undefined): void {
  try {
    if (reference) window.localStorage.setItem(REFERENCE_KEY, JSON.stringify(reference));
    else window.localStorage.removeItem(REFERENCE_KEY);
  } catch {
    // Nothing to keep it in; Create then simply shows no reference.
  }
}
