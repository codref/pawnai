// Mock browsing history (VITE_PAWN_MOCK=1): a week of visits on a few pages.

import { HttpError, type TrailConfig, type TrailPage, type TrailPageDetail, type TrailRange, type TrailVisit } from "./types";

interface Page {
  page: TrailPage;
  text: string;
}

const SEED: [string, string, string][] = [
  ["https://example.com/blog/local-first", "Local-first software, five years on", "Sync is a feature, not a product. CRDTs trade memory for merge-freedom."],
  ["https://news.example.org/acme-q4", "Acme delays Q4 launch", "Acme moves its launch to November after supplier delays."],
  ["https://db.example.io/pricing", "Vector DB pricing compared", "pgvector, Qdrant and Weaviate compared on price per million vectors."],
  ["https://docs.example.dev/hnsw", "HNSW indexes explained", "Hierarchical navigable small world graphs for approximate nearest neighbour search."],
  ["https://shop.example.net/tv-55", "55 inch TV deals", ""],
];

function domainOf(url: string): string {
  return new URL(url).hostname.replace(/^www\./, "");
}

export class MockTrail {
  private pages = new Map<string, Page>();
  private visits: { id: string; pageId: string; at: number; dwell: number }[] = [];

  constructor() {
    const now = Date.now();
    SEED.forEach(([url, title, text], i) => {
      const id = `page-${i + 1}`;
      this.pages.set(id, {
        text,
        page: {
          id,
          url,
          open_url: url,
          title,
          domain: domainOf(url),
          first_seen: null,
          last_seen: null,
          visit_count: 0,
          dwell_total_s: 0,
          has_text: Boolean(text),
          indexed: Boolean(text),
          library_id: null,
        },
      });
    });
    let n = 0;
    for (let day = 0; day < 7; day++) {
      for (const [i, id] of [...this.pages.keys()].entries()) {
        if ((day + i) % 3 === 0) continue;
        const at = now - day * 86_400_000 - (i + 1) * 47 * 60_000;
        this.visits.push({ id: `visit-${++n}`, pageId: id, at, dwell: 20 + ((i * 37 + day * 11) % 400) });
      }
    }
    this.recount();
  }

  private recount(): void {
    for (const p of this.pages.values()) {
      const vs = this.visits.filter((v) => v.pageId === p.page.id);
      p.page.visit_count = vs.length;
      p.page.dwell_total_s = vs.reduce((a, v) => a + v.dwell, 0);
      p.page.first_seen = vs.length ? new Date(Math.min(...vs.map((v) => v.at))).toISOString() : null;
      p.page.last_seen = vs.length ? new Date(Math.max(...vs.map((v) => v.at))).toISOString() : null;
    }
  }

  private inRange(at: number, r: TrailRange): boolean {
    return (!r.from || at >= Date.parse(r.from)) && (!r.to || at < Date.parse(r.to));
  }

  private onDomain(p: TrailPage, d?: string): boolean {
    const want = (d ?? "").replace(/^www\./, "").toLowerCase();
    return !want || p.domain === want || p.domain.endsWith(`.${want}`);
  }

  list(p: TrailRange & { q?: string; limit?: number } = {}): TrailVisit[] {
    const terms = (p.q ?? "").toLowerCase().split(/\s+/).filter(Boolean);
    return this.visits
      .filter((v) => this.inRange(v.at, p))
      .map((v) => ({ v, page: this.pages.get(v.pageId)!.page }))
      .filter(({ page }) => this.onDomain(page, p.domain))
      .filter(({ page }) => terms.every((t) => `${page.title} ${page.url}`.toLowerCase().includes(t)))
      .sort((a, b) => b.v.at - a.v.at)
      .slice(0, p.limit ?? 300)
      .map(({ v, page }) => ({
        id: v.id,
        visited_at: new Date(v.at).toISOString(),
        left_at: new Date(v.at + v.dwell * 1000).toISOString(),
        dwell_s: v.dwell,
        referrer: null,
        transition: null,
        device: "chrome",
        page: { ...page },
      }));
  }

  search(q: string, p: TrailRange & { limit?: number } = {}): TrailPage[] {
    const terms = q.toLowerCase().split(/\s+/).filter(Boolean);
    const out: TrailPage[] = [];
    for (const { page, text } of this.pages.values()) {
      if (!page.visit_count || !this.onDomain(page, p.domain)) continue;
      if ((p.from || p.to) && !this.visits.some((v) => v.pageId === page.id && this.inRange(v.at, p))) continue;
      const hay = `${page.title} ${page.url} ${text}`.toLowerCase();
      const hits = terms.filter((t) => hay.includes(t)).length;
      if (terms.length && !hits) continue;
      out.push({ ...page, snippet: text.slice(0, 200), score: terms.length ? hits / terms.length : 1 });
    }
    return out.sort((a, b) => (b.score ?? 0) - (a.score ?? 0)).slice(0, p.limit ?? 20);
  }

  get(id: string): TrailPageDetail {
    const p = this.pages.get(id);
    if (!p) throw new HttpError(404, "page not found in the browsing history");
    return {
      ...p.page,
      text: p.text,
      visits: this.visits
        .filter((v) => v.pageId === id)
        .sort((a, b) => b.at - a.at)
        .map((v) => ({ visited_at: new Date(v.at).toISOString(), dwell_s: v.dwell, referrer: null, device: "chrome" })),
    };
  }

  remove(id: string): void {
    if (!this.pages.delete(id)) throw new HttpError(404, "page not found");
    this.visits = this.visits.filter((v) => v.pageId !== id);
  }

  forget(body: { domain?: string; from?: string; to?: string }): { visits: number; pages: number } {
    if (!body.domain && !body.from && !body.to) throw new HttpError(422, "say what to forget");
    const before = this.visits.length;
    this.visits = this.visits.filter(
      (v) => !(this.onDomain(this.pages.get(v.pageId)!.page, body.domain) && this.inRange(v.at, body)),
    );
    let pages = 0;
    for (const id of [...this.pages.keys()]) {
      if (!this.visits.some((v) => v.pageId === id)) {
        this.pages.delete(id);
        pages++;
      }
    }
    this.recount();
    return { visits: before - this.visits.length, pages };
  }

  config(): TrailConfig {
    return { enabled: true, dwell_text_s: 20, denylist: ["*bank*", "mail.google.com"], retention_days: 0 };
  }
}
