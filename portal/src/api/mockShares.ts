// In-browser share links for VITE_PAWN_MOCK=1. Links lead nowhere.
import { HttpError, type Share, type ShareAccess, type ShareCreate, type ShareDoc, type ShareLink, type ShareList, type SharePatch, type ShareSource } from "./types";

const HOUR = 3_600_000;

export class MockShares {
  private shares: Share[] = [];
  private seq = 0;

  private find(id: string): Share {
    const share = this.shares.find((s) => s.id === id);
    if (!share) throw new HttpError(404, "No such share");
    return share;
  }

  private link(share: Share, password: string | null): ShareLink {
    return { share: { ...share }, password, path: `/s#mock-${share.id}-token`, link: "" };
  }

  async list(): Promise<ShareList> {
    return {
      enabled: true,
      settings: { default_ttl: "7d", max_ttl: "90d", allow_no_expiry: false, default_password: true, public_url: "" },
      shares: this.shares.map((s) => ({ ...s })),
    };
  }

  async preview(body: ShareSource): Promise<{ doc: ShareDoc; warnings: string[] }> {
    const doc: ShareDoc = {
      kind: body.kind,
      title: body.ref.split("/").pop() ?? body.ref,
      meta: {},
      sections: [{ heading: "", markdown: "# Preview\n\nWhat the recipient would read." }],
      messages: [],
      turns: [],
      assets: [],
    };
    return { doc, warnings: [] };
  }

  async create(body: ShareCreate): Promise<ShareLink> {
    const ttl = /^(\d+)([hd])$/.exec(body.ttl);
    const ms = ttl ? Number(ttl[1]) * (ttl[2] === "d" ? 24 * HOUR : HOUR) : 0;
    const share: Share = {
      id: `share${++this.seq}`,
      kind: body.kind,
      ref: body.ref,
      title: body.ref.split("/").pop() ?? body.ref,
      mode: body.mode,
      options: { anonymize: body.anonymize },
      has_password: body.password_mode !== "none",
      state: "active",
      created_at: new Date().toISOString(),
      expires_at: ms ? new Date(Date.now() + ms).toISOString() : null,
      max_opens: body.max_opens ?? null,
      opens: 0,
      failed_total: 0,
      revoked_reason: null,
      last_opened_at: null,
    };
    this.shares.unshift(share);
    const password = body.password_mode === "none" ? null : (body.password ?? "k7qf-m2xd-9tpa");
    return this.link(share, password);
  }

  async patch(id: string, body: SharePatch): Promise<{ share: Share; password: string | null }> {
    const share = this.find(id);
    if (body.mode) share.mode = body.mode;
    if (body.unlock) share.failed_total = 0;
    if (body.ttl) share.expires_at = new Date(Date.now() + 7 * 24 * HOUR).toISOString();
    if (body.password_mode) share.has_password = body.password_mode !== "none";
    return { share: { ...share }, password: body.password_mode === "generate" ? "w3hr-8ncp-e5ua" : null };
  }

  async reissue(id: string): Promise<ShareLink> {
    return this.link(this.find(id), null);
  }

  async revoke(id: string): Promise<{ share: Share }> {
    const share = this.find(id);
    share.state = "revoked";
    share.revoked_reason = "revoked";
    return { share: { ...share } };
  }

  async revokeAll(): Promise<{ revoked: number }> {
    const live = this.shares.filter((s) => s.state === "active");
    for (const s of live) await this.revoke(s.id);
    return { revoked: live.length };
  }

  async access(id: string): Promise<ShareAccess[]> {
    this.find(id);
    return [];
  }
}
