// The shared play queue of a server that is not there: used by the mock and by
// the recorded browser demo. Same rules as pawn_server/core/player.py.

import { HttpError, type LibraryItem, type PlayerControl, type PlayerEdit, type PlayerEntry, type PlayerReport, type PlayerState } from "./types";

export class MockPlayer {
  private queue: PlayerState = {
    rev: 0, command_seq: 0, changed_by: "", entries: [], index: -1, current_key: "", position_s: 0,
    state: "paused", shuffle: false, repeat: "off", holder: null, updated_at: "",
  };
  private order: string[] = [];
  private listeners = new Set<(s: PlayerState) => void>();
  private seq = 0;

  constructor(private item: (id: string) => LibraryItem) {}

  private entry(itemId: string): PlayerEntry {
    const i = this.item(itemId);
    return {
      key: `k${++this.seq}`, item_id: i.id, title: i.title, artist: i.artist || i.author, album: i.album ?? "",
      collection: i.collection, kind: i.kind === "audio" ? "audio" : "article", podcast: !!i.podcast, chapters: i.podcast?.chapters ?? [],
      seconds: i.audio_seconds, audio: !!i.audio_path, narration_status: i.narration_status,
      resume_s: i.play_position_s ?? 0, cover_url: i.cover_url ?? "",
    };
  }
  private emitQueue(by: string, transport: boolean): PlayerState {
    const q = this.queue;
    q.index = q.entries.findIndex((e) => e.key === q.current_key);
    q.changed_by = by;
    if (transport) q.command_seq++;
    q.updated_at = new Date().toISOString();
    const copy = JSON.parse(JSON.stringify(q)) as PlayerState;
    for (const l of this.listeners) l(copy);
    return copy;
  }
  async state(): Promise<PlayerState> {
    return JSON.parse(JSON.stringify(this.queue)) as PlayerState;
  }
  async edit(body: PlayerEdit): Promise<PlayerState> {
    const q = this.queue;
    if (body.rev !== undefined && body.rev !== q.rev) throw new HttpError(409, "the queue changed on another device");
    const at = q.entries.findIndex((e) => e.key === q.current_key);
    let transport = false;
    const fresh = (body.item_ids ?? []).map((id) => this.entry(id));
    if (body.op === "replace") {
      q.entries = fresh;
      q.current_key = fresh[body.index ?? 0]?.key ?? "";
      q.position_s = 0;
      q.state = body.play && fresh.length ? "playing" : "paused";
      transport = true;
    } else if (body.op === "add" || body.op === "next") {
      q.entries.splice(body.op === "next" && at >= 0 ? at + 1 : q.entries.length, 0, ...fresh);
      if (at < 0) q.current_key = fresh[0]?.key ?? "";
    } else if (body.op === "remove") {
      if (body.keys?.includes(q.current_key)) {
        q.current_key = (q.entries.slice(at).find((e) => !body.keys!.includes(e.key)) ?? q.entries.find((e) => !body.keys!.includes(e.key)))?.key ?? "";
        q.position_s = 0;
        transport = true;
      }
      q.entries = q.entries.filter((e) => !body.keys?.includes(e.key));
    } else if (body.op === "move") {
      const moving = q.entries.find((e) => e.key === body.key)!;
      q.entries = q.entries.filter((e) => e !== moving);
      const to = q.entries.findIndex((e) => e.key === body.before);
      q.entries.splice(to < 0 ? q.entries.length : to, 0, moving);
    } else if (body.op === "clear") {
      Object.assign(q, { entries: [], current_key: "", position_s: 0, state: "paused", holder: null });
      transport = true;
    } else if (body.op === "clear_played") {
      if (at > 0) q.entries = q.entries.slice(at);
    } else if (body.op === "shuffle") {
      q.shuffle = body.value === "on";
      if (q.shuffle) {
        this.order = q.entries.map((e) => e.key);
        const tail = q.entries.slice(at + 1).sort(() => Math.random() - 0.5);
        q.entries = [...q.entries.slice(0, at + 1), ...tail];
      } else q.entries.sort((a, b) => this.order.indexOf(a.key) - this.order.indexOf(b.key));
    } else if (body.op === "repeat") q.repeat = (body.value ?? "off") as PlayerState["repeat"];
    q.rev++;
    return this.emitQueue(body.client_id, transport);
  }
  async control(body: PlayerControl): Promise<PlayerState> {
    const q = this.queue;
    const at = q.entries.findIndex((e) => e.key === q.current_key);
    if (body.op === "play") q.state = "playing";
    else if (body.op === "pause" || body.op === "stop") q.state = "paused";
    else if (body.op === "jump") Object.assign(q, { current_key: body.key, position_s: 0, state: "playing" });
    else if (body.op === "next" || body.op === "prev") {
      let to = at + (body.op === "next" ? 1 : -1);
      if (q.repeat === "all") to = (to + q.entries.length) % q.entries.length;
      to = Math.min(Math.max(0, to), q.entries.length - 1);
      Object.assign(q, { current_key: q.entries[to]?.key ?? "", position_s: 0 });
    } else if (body.op === "seek") {
      const s = body.seconds ?? "0";
      q.position_s = Math.max(0, /^[+-]/.test(s) ? q.position_s + Number(s) : Number(s));
    }
    return this.emitQueue(body.client_id, true);
  }
  async claim(clientId: string, name: string, play = true): Promise<PlayerState> {
    this.queue.holder = { id: clientId, name };
    if (play && this.queue.entries.length) this.queue.state = "playing";
    return this.emitQueue(clientId, true);
  }
  async report(body: PlayerReport): Promise<{ accepted: boolean }> {
    const q = this.queue;
    if (q.holder?.id !== body.client_id || !q.entries.some((e) => e.key === body.key)) return { accepted: false };
    Object.assign(q, { current_key: body.key, position_s: body.finished ? 0 : body.position_s, state: body.playing ? "playing" : "paused" });
    this.emitQueue(q.changed_by, false);
    return { accepted: true };
  }
  async stream(onState: (s: PlayerState) => void, signal: AbortSignal): Promise<void> {
    this.listeners.add(onState);
    onState(await this.state());
    await new Promise<void>((resolve) => signal.addEventListener("abort", () => resolve()));
    this.listeners.delete(onState);
  }
}
