import { describe, expect, it } from "vitest";
import { hostName, isOnion, shortOnion } from "./onion";

const TOR = "2gzyxa5ihm7nsggfxnu52rck2vv4rvmdlkiu3zzui5du4xyclen53wid.onion";

describe("onion addresses", () => {
  it("knows an onion host, however it is written", () => {
    for (const v of [TOR, `http://${TOR}/a?b=1`, `www.${TOR}:8080/x`, `HTTP://${TOR.toUpperCase()}`, `${TOR}.`]) expect(isOnion(v)).toBe(true);
  });

  it("is not fooled by an onion in the path, the query or the login", () => {
    for (const v of ["https://a.example/x.onion", "https://a.example/?u=b.onion", "https://b.onion@a.example/", "onion.example", "", "two words.onion"])
      expect(isOnion(v)).toBe(false);
  });

  it("shortens the host only", () => {
    expect(hostName(`http://www.${TOR}/x`)).toBe(`www.${TOR}`);
    expect(shortOnion(`www.${TOR}`)).toBe("www.2gzyxa5i…n53wid.onion");
    expect(shortOnion("a.example")).toBe("a.example");
  });
});
