import { beforeEach, describe, expect, it } from "vitest";
import { DemoServer, tapeKey, toLocalMorning } from "./demo";
import { parseSseText } from "./sse";

const chat = (id: string, messages: unknown[] = []) => ({ id, title: id, tags: [], conversation_key: `chat:${id}`, messages });
let server: DemoServer;
const call = async (method: string, url: string, body?: unknown) => {
  const r = await server.handle(method, url, body);
  return { status: r.status, body: (await r.json()) as Record<string, any> };
};

beforeEach(() => {
  const item = { id: "i1", text: "Sign the mould order", status: "new" };
  const track = { id: "t1", title: "Track", tags: ["focus"], kind: "audio", audio_path: "x", author: "", site: "", summary: "" };
  server = new DemoServer(
    {
      at: "2026-12-24T09:00:00Z",
      responses: {
        "/v1/portal/chats": { body: { chats: [chat("a")] } },
        "/v1/portal/chats/a": {
          body: chat("a", [
            { id: "m1", role: "user", content: "What is late?" },
            { id: "m2", role: "assistant", content: "The enclosures." },
          ]),
        },
        "/v1/portal/inbox/board": { body: { sessions: [{ session_id: "s", items: [{ ...item }] }], checks: [] } },
        "/v1/portal/inbox/counts": { body: { items: 1 } },
        "/v1/items?limit=5&status=open": { body: { items: [{ ...item }] } },
        "/v1/portal/library?limit=200&status=all": { body: { items: [track] } },
      },
    },
    async () => new Response("file"),
    0,
  );
});

describe("the recorded demo", () => {
  it("is the same morning in every time zone", () => {
    const zone = process.env.TZ;
    try {
      for (const tz of ["Europe/Rome", "America/Los_Angeles", "Asia/Tokyo", "Pacific/Kiritimati"]) {
        process.env.TZ = tz;
        const event = { start: "2026-12-24T08:10:00Z", naive: "2026-12-24T08:10:00", day: "2026-12-24" };
        const told = toLocalMorning({
          at: "2026-12-24T08:50:00+01:00",
          responses: { "/v1/planner/day": { body: [event] }, "/v1/sessions": { body: event } },
        });
        const at = new Date(told.at);
        const [moved] = told.responses["/v1/planner/day"].body as (typeof event)[];
        expect([at.getDate(), at.getHours(), at.getMinutes()], tz).toEqual([24, 8, 50]);
        expect(Date.parse(moved.start) - at.getTime(), tz).toBe(20 * 60_000);
        expect(Date.parse(`${moved.naive}Z`), tz).toBe(Date.parse(moved.start));
        expect(moved.day).toBe("2026-12-24");
        expect((told.responses["/v1/sessions"].body as typeof event).naive).toBe(event.naive);
      }
    } finally {
      if (zone === undefined) delete process.env.TZ;
      else process.env.TZ = zone;
    }
  });

  it("finds an answer whatever order the parameters come in", async () => {
    expect(tapeKey("/v1/items?status=open&limit=5")).toBe("/v1/items?limit=5&status=open");
    expect((await call("GET", "/v1/items?status=open&limit=5")).body.items).toHaveLength(1);
  });

  it("takes a triaged item off every list and puts a check on the day", async () => {
    await call("POST", "/v1/items/i1/action", { action: "check" });
    const board = (await call("GET", "/v1/portal/inbox/board")).body;
    expect(board.sessions[0].items).toEqual([]);
    expect(board.checks[0].status).toBe("planned");
    expect((await call("GET", "/v1/portal/inbox/counts")).body.items).toBe(0);
  });

  it("plays back a recorded answer, and says so when there is none", async () => {
    const id = (await call("POST", "/v1/portal/chats", {})).body.id;
    const ask = async (message: string) =>
      parseSseText(await (await server.handle("POST", `/v1/portal/chats/${id}/messages`, { message })).text());
    const known = await ask("what is late");
    expect(JSON.parse(known.find((e) => e.event === "answer")!.data).content).toBe("The enclosures.");
    const unknown = await ask("write me a poem");
    expect(JSON.parse(unknown.find((e) => e.event === "answer")!.data).content).toContain("What is late?");
    expect((await call("GET", `/v1/portal/chats/${id}`)).body.messages).toHaveLength(4);
  });

  it("keeps a queue", async () => {
    const q = await call("POST", "/v1/portal/player/queue", { op: "replace", item_ids: ["t1"], play: true, client_id: "me" });
    expect(q.body.entries[0].title).toBe("Track");
    expect((await call("POST", "/v1/portal/player/queue", { op: "clear", rev: 0, client_id: "me" })).status).toBe(409);
  });

  it("renames in place and refuses what needs a server", async () => {
    await call("PATCH", "/v1/portal/chats/a", { title: "Suppliers" });
    expect((await call("GET", "/v1/portal/chats")).body.chats[0].title).toBe("Suppliers");
    const no = await call("POST", "/v1/portal/library/t1/narrate", {});
    expect(no.status).toBe(409);
    expect(no.body.detail).toContain("needs a running Pawn server");
  });
});
