// Pulses: the Pulses tab list and the live state the chat cards read. One
// detail per pulse is cached so every card about the same pulse agrees; any
// action reloads it (and the list, when the tab has loaded it).
import { defineStore } from "pinia";
import { ref } from "vue";
import { Notify } from "quasar";
import {
  api,
  type PulseDetail,
  type PulseDisplay,
  type PulseEntries,
  type PulseEntryStatus,
  type PulseMark,
  type PulseRow,
  type PulseRun,
  type PulseSubscribe,
} from "@/api";
import { notifyError } from "@/lib/errors";
import { openChat } from "@/router";
import { useComposerStore } from "@/stores/composer";

export type PulseAction = "pause" | "resume" | "run" | "approve" | "reject";

export const usePulsesStore = defineStore("pulses", () => {
  const rows = ref<PulseRow[]>([]);
  const listLoaded = ref(false);
  const listLoading = ref(false);
  const details = ref<Record<string, PulseDetail>>({});
  const missing = ref<Record<string, boolean>>({});
  const busy = ref<Record<string, boolean>>({});
  const inflight = new Map<string, Promise<PulseDetail | null>>();
  /** Feeds by pulse id, as last loaded (status / q of that load in `feedQuery`). */
  const feeds = ref<Record<string, PulseEntries>>({});
  const feedQuery = ref<Record<string, { status: PulseEntryStatus; q: string }>>({});
  const feedLoading = ref<Record<string, boolean>>({});
  const series = ref<Record<string, PulseRun[]>>({});
  /** Unread counts by pulse id (list rows, the chat dock). */
  const unread = ref<Record<string, number>>({});

  async function loadFeed(id: string, opts: { status?: PulseEntryStatus; q?: string } = {}): Promise<PulseEntries | null> {
    const prev = feedQuery.value[id] ?? { status: "current" as PulseEntryStatus, q: "" };
    const query = { status: opts.status ?? prev.status, q: opts.q ?? prev.q };
    feedQuery.value = { ...feedQuery.value, [id]: query };
    feedLoading.value = { ...feedLoading.value, [id]: true };
    try {
      const found = await api().pulseEntries(id, { status: query.status, q: query.q || undefined, limit: 1000 });
      feeds.value = { ...feeds.value, [id]: found };
      unread.value = { ...unread.value, [id]: found.totals.unread };
      return found;
    } catch (e) {
      notifyError(e, "Could not load the feed");
      return null;
    } finally {
      feedLoading.value = { ...feedLoading.value, [id]: false };
    }
  }

  async function loadSeries(id: string): Promise<void> {
    try {
      series.value = { ...series.value, [id]: await api().pulseSeries(id) };
    } catch {
      /* the chart is optional */
    }
  }

  /** Mark entries (null keys: every current entry); updates the cached feed in place. */
  async function mark(id: string, action: PulseMark, keys: string[] | null = null): Promise<void> {
    const feed = feeds.value[id];
    if (feed) {
      const set = keys ? new Set(keys) : null;
      for (const e of feed.entries) {
        if (set ? !set.has(e.key) : e.gone_at) continue;
        if (action === "read") e.read = true;
        if (action === "unread") e.read = false;
        if (action === "save") e.saved = true;
        if (action === "unsave") e.saved = false;
      }
    }
    try {
      const res = await api().markPulseEntries(id, action, keys);
      unread.value = { ...unread.value, [id]: res.unread };
      if (feed) feed.totals = { ...feed.totals, unread: res.unread };
      rows.value = rows.value.map((r) => (r.id === id ? { ...r, unread: res.unread } : r));
      if (action === "save" || action === "unsave") void loadFeed(id);
    } catch (e) {
      notifyError(e);
      void loadFeed(id);
    }
  }

  async function subscribe(id: string, body: PulseSubscribe): Promise<boolean> {
    try {
      await api().subscribePulse(id, body);
      Notify.create({ message: "Subscribed", timeout: 1500 });
      await refresh(id);
      if (!listLoaded.value) await loadList();
      return true;
    } catch (e) {
      notifyError(e, "Could not subscribe");
      return false;
    }
  }

  async function unsubscribe(id: string, subId: string): Promise<void> {
    try {
      await api().unsubscribePulse(subId);
      await refresh(id);
      if (!listLoaded.value) await loadList();
    } catch (e) {
      notifyError(e, "Could not unsubscribe");
    }
  }

  async function setDisplay(id: string, display: PulseDisplay): Promise<boolean> {
    try {
      await api().setPulseDisplay(id, display);
      Notify.create({ message: "Display saved (undo it in History)", timeout: 1500 });
      await Promise.all([refresh(id), loadFeed(id)]);
      return true;
    } catch (e) {
      notifyError(e, "Could not save the display");
      return false;
    }
  }

  async function loadList(status?: string): Promise<void> {
    listLoading.value = true;
    try {
      rows.value = await api().listPulses(status);
      listLoaded.value = true;
      const counts = { ...unread.value };
      for (const r of rows.value) counts[r.id] = r.unread ?? 0;
      unread.value = counts;
    } catch (e) {
      notifyError(e, "Could not load pulses");
    } finally {
      listLoading.value = false;
    }
  }

  function load(id: string, force = false): Promise<PulseDetail | null> {
    if (!force && details.value[id]) return Promise.resolve(details.value[id]);
    const pending = inflight.get(id);
    if (pending && !force) return pending;
    const p = api()
      .getPulse(id)
      .then((d) => {
        details.value = { ...details.value, [id]: d };
        if (typeof d.unread === "number") unread.value = { ...unread.value, [id]: d.unread };
        return d;
      })
      .catch(() => {
        missing.value = { ...missing.value, [id]: true };
        return null;
      })
      .finally(() => inflight.delete(id));
    inflight.set(id, p);
    return p;
  }

  async function refresh(id: string): Promise<void> {
    await load(id, true);
    if (listLoaded.value) await loadList();
  }

  async function act(id: string, action: PulseAction): Promise<boolean> {
    busy.value = { ...busy.value, [id]: true };
    try {
      await api().pulseAction(id, action);
      const words: Record<PulseAction, string> = {
        pause: "Paused",
        resume: "Resumed",
        run: "Runs at the next tick",
        approve: "Approved",
        reject: "Rejected",
      };
      Notify.create({ message: words[action], timeout: 1500 });
      await refresh(id);
      return true;
    } catch (e) {
      notifyError(e);
      return false;
    } finally {
      busy.value = { ...busy.value, [id]: false };
    }
  }

  async function undo(eventId: string, pulseId: string): Promise<boolean> {
    try {
      await api().undoPulseEvent(eventId);
      Notify.create({ message: "Change undone", timeout: 1500 });
      await refresh(pulseId);
      return true;
    } catch (e) {
      notifyError(e);
      return false;
    }
  }

  async function remove(id: string): Promise<boolean> {
    try {
      await api().deletePulse(id);
      const { [id]: _drop, ...rest } = details.value;
      details.value = rest;
      missing.value = { ...missing.value, [id]: true };
      rows.value = rows.value.filter((r) => r.id !== id);
      return true;
    } catch (e) {
      notifyError(e);
      return false;
    }
  }

  /** The pulse's chat (created if it has none), optionally with a draft. */
  async function openPulseChat(id: string, draft = ""): Promise<void> {
    try {
      const { chat_id } = await api().pulseChat(id);
      if (draft) useComposerStore().setDraft(chat_id, draft);
      openChat(chat_id, { pin: true });
      await refresh(id);
    } catch (e) {
      notifyError(e, "Could not open the pulse's chat");
    }
  }

  return {
    rows,
    listLoaded,
    listLoading,
    details,
    missing,
    busy,
    feeds,
    feedQuery,
    feedLoading,
    series,
    unread,
    loadFeed,
    loadSeries,
    mark,
    setDisplay,
    subscribe,
    unsubscribe,
    loadList,
    load,
    refresh,
    act,
    undo,
    remove,
    openPulseChat,
  };
});
