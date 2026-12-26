// @vitest-environment node
import { describe, expect, it } from "vitest";
import { decryptText, deriveKey, encryptText, newCryptoParams, newParams, parseEnvelope } from "./noteCrypto";

const params = newParams(1000);

describe("noteCrypto", () => {
  it("round trips text, with a new IV each time", async () => {
    const key = await deriveKey("correct horse", params);
    const text = "# Segreto\n\nperché 🐈 " + "x".repeat(100_000);
    const a = await encryptText(key, params, text);
    const b = await encryptText(key, params, text);
    expect(a).not.toContain("Segreto");
    expect(parseEnvelope(a).iv).not.toBe(parseEnvelope(b).iv);
    expect(await decryptText(await deriveKey("correct horse", params), a)).toBe(text);
  });

  it("rejects a wrong passphrase", async () => {
    const env = await encryptText(await deriveKey("right", params), params, "x");
    await expect(decryptText(await deriveKey("wrong", params), env)).rejects.toThrow();
    const check = await newCryptoParams(await deriveKey("right", params), params);
    await expect(decryptText(await deriveKey("wrong", params), check.check)).rejects.toThrow();
  });

  it("rejects changed text and changed settings", async () => {
    const key = await deriveKey("p", params);
    const env = parseEnvelope(await encryptText(key, params, "hello"));
    const ct = (env.ct[0] === "A" ? "B" : "A") + env.ct.slice(1);
    await expect(decryptText(key, JSON.stringify({ ...env, ct }))).rejects.toThrow();
    await expect(decryptText(key, JSON.stringify({ ...env, iter: 1 }))).rejects.toThrow();
  });

  it("the key cannot be exported", async () => {
    const key = await deriveKey("p", params);
    expect(key.extractable).toBe(false);
  });

  it("explains files it cannot read", () => {
    expect(() => parseEnvelope("# plain")).toThrow(/not an encrypted/);
  });
});
