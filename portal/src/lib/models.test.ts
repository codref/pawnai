import { describe, expect, it } from "vitest";
import type { ModelProvider } from "@/api";
import { isSallama, modelDetails, pickable, providerLabel } from "./models";

const providers: ModelProvider[] = [
  { id: "ollama", backend: "sallama", local: true, fetch_models: true, online: true },
  { id: "openrouter", backend: null, local: false, fetch_models: false, online: null },
];

describe("model catalog labels", () => {
  it("names the server that answers, not the config key", () => {
    expect(providerLabel("ollama", providers)).toBe("Sallama");
    expect(providerLabel("openrouter", providers)).toBe("openrouter");
    expect(providerLabel("ollama", undefined)).toBe("ollama");
    expect(isSallama("ollama", providers)).toBe(true);
    expect(isSallama("openrouter", providers)).toBe(false);
  });

  it("joins only the details the server gave", () => {
    const base = { id: "a@b", provider: "a", model: "b" };
    expect(modelDetails(base)).toBe("");
    expect(modelDetails({ ...base, details: { parameter_size: "9.0B", context_window: 32768 } })).toBe("9.0B · 32k context");
  });

  it("leaves hidden and missing models out of pickers", () => {
    const m = (id: string, extra = {}) => ({ id, provider: "a", model: id, ...extra });
    expect(pickable([m("x"), m("y", { hidden: true }), m("z", { missing: true })]).map((v) => v.id)).toEqual(["x"]);
  });
});
