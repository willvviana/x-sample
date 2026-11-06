import { expect, test } from "@playwright/test";

import type { SeparationModel } from "../../src/api/client";
import {
  backendState,
  eligibleSources,
  licenseSummary,
  modelKind,
  NO_MODEL_TEXT,
  pick,
  publishingAvailability,
  purposeVerdict,
  startBlockers,
  type Source,
  type StartInput,
} from "../../src/separation/options";

function model(over: Partial<SeparationModel> = {}): SeparationModel {
  return {
    id: "m1",
    version: "1",
    stems: ["a", "b"],
    sample_rate: 44100,
    channels: 2,
    backends: [
      { id: "cpu", supported_by_model: true, verified_for_model: true, detail: "reference" },
      { id: "directml", supported_by_model: true, verified_for_model: false, detail: "not probed" },
    ],
    test_double: false,
    genuine_separation: true,
    note: null,
    license: {
      clearance: "cleared",
      code_license: "MIT",
      weights_license: "confirmed",
      commercial_use: "confirmed",
      redistribution: "confirmed",
      training_data: "confirmed",
      outputs: "confirmed",
      checked_on: "2026-11-01",
      sources: [],
      notes: "",
      purposes: {
        local_edit: { allowed: true, reasons: [] },
        publishing: { allowed: true, reasons: [] },
      },
    },
    ...over,
  };
}

const double = (): SeparationModel =>
  model({
    id: "test-mid-side",
    test_double: true,
    genuine_separation: false,
    note: "A test double.",
    license: {
      ...model().license,
      clearance: "unresolved",
      commercial_use: "unresolved",
      purposes: {
        local_edit: { allowed: true, reasons: [] },
        publishing: { allowed: false, reasons: ["A test double can never be published."] },
      },
    },
  });

function source(over: Partial<Source> = {}): Source {
  return {
    id: "src_1",
    original_name: "a.wav",
    origin: "import",
    status: "ok",
    derived: null,
    ...over,
  } as Source;
}

function input(over: Partial<StartInput> = {}): StartInput {
  return {
    source: source(),
    model: model(),
    purpose: "local_edit",
    backend: "cpu",
    running: false,
    starting: false,
    ...over,
  };
}

test.describe("eligible sources", () => {
  test("only original, usable audio is offered; a stem never is", () => {
    const list = [
      source({ id: "a" }),
      source({ id: "rec", origin: "recording" }),
      source({ id: "stem", origin: "separation" }),
      source({ id: "derived", derived: { kind: "separation" } as Source["derived"] }),
      source({ id: "broken", status: "damaged" }),
      source({ id: "old", status: "needs_rebuild" }),
    ];
    expect(eligibleSources(list).map((s) => s.id)).toEqual(["a", "rec"]);
  });
  test("pick keeps a still-offered choice and otherwise falls back to the first", () => {
    const items = [{ id: "x" }, { id: "y" }];
    expect(pick(items, "y")?.id).toBe("y");
    expect(pick(items, "gone")?.id).toBe("x");
    expect(pick(items, undefined)?.id).toBe("x");
    const none: { id: string }[] = [];
    const nothing = pick(none, "x");
    expect(nothing).toBeUndefined();
  });
});

test.describe("model description", () => {
  test("real separation, test double and unverified are told apart by the engine's flags", () => {
    expect(modelKind(model())).toBe("separation");
    expect(modelKind(double())).toBe("test_double");
    expect(modelKind(model({ genuine_separation: false }))).toBe("unverified");
    // a double is a double even if it claimed to be genuine
    expect(modelKind(model({ test_double: true, genuine_separation: true }))).toBe("test_double");
  });
  test("the licence line repeats the engine's terms", () => {
    expect(licenseSummary(double())).toBe(
      "Clearance unresolved · commercial use unresolved · weights confirmed",
    );
  });
});

test.describe("purpose and publishing", () => {
  test("a missing verdict is not permission", () => {
    const m = model();
    m.license.purposes = {};
    expect(purposeVerdict(m, "local_edit").allowed).toBe(false);
    expect(purposeVerdict(undefined, "local_edit").reasons).toEqual([NO_MODEL_TEXT]);
  });
  test("publishing needs an allowing verdict and confirmed commercial use", () => {
    expect(publishingAvailability([]).available).toBe(false);
    expect(publishingAvailability([]).reason).toBe(NO_MODEL_TEXT);
    expect(publishingAvailability([double()]).available).toBe(false);
    expect(publishingAvailability([double()]).reason).toMatch(/commercial-use rights are verified/);
    expect(publishingAvailability([double()]).reason).toMatch(/not affected/);
    expect(publishingAvailability([double(), model()]).available).toBe(true);
    // allowed by the verdict but commercial use only unresolved: still not offered
    const loose = model();
    loose.license.commercial_use = "unresolved";
    expect(publishingAvailability([loose]).available).toBe(false);
    expect(publishingAvailability([model()]).reason).toBe("");
  });
});

test.describe("backends", () => {
  test("CPU needs support, DirectML needs support and verification", () => {
    const m = model();
    expect(backendState(m, "cpu").usable).toBe(true);
    expect(backendState(m, "directml").usable).toBe(false);
    expect(backendState(m, "directml").reason).toBe("not probed");
    const verified = model();
    verified.backends[1] = {
      id: "directml",
      supported_by_model: true,
      verified_for_model: true,
      detail: "ok",
    };
    expect(backendState(verified, "directml").usable).toBe(true);
    const unsupported = model({ backends: [] });
    expect(backendState(unsupported, "cpu").usable).toBe(false);
    expect(backendState(undefined, "cpu").usable).toBe(false);
  });
});

test.describe("start", () => {
  test("ready when source, model, purpose and backend are valid", () => {
    expect(startBlockers(input())).toEqual([]);
  });
  test("each problem is reported and stops Start", () => {
    expect(startBlockers(input({ source: undefined }))[0]).toMatch(/no audio/);
    expect(startBlockers(input({ model: undefined }))).toContain(NO_MODEL_TEXT);
    expect(startBlockers(input({ model: double(), purpose: "publishing" }))).toEqual([
      "A test double can never be published.",
    ]);
    expect(startBlockers(input({ backend: "directml" }))[0]).toMatch(/directml cannot be used/);
    expect(startBlockers(input({ running: true }))).toEqual(["A separation is already running."]);
    expect(startBlockers(input({ starting: true }))).toEqual(["Starting…"]);
  });
  test("publishing also needs this model's commercial use confirmed", () => {
    const loose = model();
    loose.license.commercial_use = "unresolved"; // verdict allows it, rights are not confirmed
    expect(startBlockers(input({ model: loose, purpose: "publishing" }))).toEqual([
      "The engine has not confirmed commercial-use rights for this model.",
    ]);
    expect(startBlockers(input({ model: loose, purpose: "local_edit" }))).toEqual([]);
    expect(startBlockers(input({ model: model(), purpose: "publishing" }))).toEqual([]);
  });
  test("a refusal without reasons still says which purpose was refused", () => {
    const m = model();
    m.license.purposes = { local_edit: { allowed: false, reasons: [] } };
    expect(startBlockers(input({ model: m }))).toEqual([
      "Edit locally is not allowed for this model.",
    ]);
  });
});
