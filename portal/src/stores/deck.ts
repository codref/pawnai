// The Deck (docs/LIBRARY.md#player): the one library <audio> element and this
// tab's view of the shared queue. The server row says what is queued and who
// holds it; the holder makes the sound and reports where it is, everyone else
// mirrors it and can take over ("Play here").
import { defineStore } from "pinia";
import { computed, ref, watch } from "vue";
import { Notify } from "quasar";
import { api, HttpError, type PlayerEdit, type PlayerEntry, type PlayerState, type RepeatMode } from "@/api";
import { errorText } from "@/lib/errors";
import { browserName, nextKey, startAt } from "@/lib/queue";
import { loadJson, saveJson } from "@/lib/storage";
import { usePlayerStore } from "@/stores/player";

export type DeckMode = "chip" | "bar" | "console";

const OWNER = "deck";
const REPORT_EVERY_MS = 10_000;
/** After a transport action here, older stream states must not undo it. */
const SETTLE_MS = 1500;

interface Prefs {
  mode: DeckMode;
  volume: number;
  rate: number;
}

function newClientId(): string {
  const make = (): string => `p-${Math.random().toString(36).slice(2, 10)}`;
  try {
    // Per tab: two tabs of one browser are two places to play.
    const have = window.sessionStorage.getItem("pawn.portal.deck.client");
    if (have) return have;
    const id = make();
    window.sessionStorage.setItem("pawn.portal.deck.client", id);
    return id;
  } catch {
    return make();
  }
}

export const useDeckStore = defineStore("deck", () => {
  const player = usePlayerStore();
  const clientId = newClientId();
  const clientName = browserName(typeof navigator === "undefined" ? "" : navigator.userAgent);
  const prefs = ref<Prefs>({ mode: "bar", volume: 1, rate: 1, ...loadJson<Partial<Prefs>>("deck.prefs", {}) });
  watch(prefs, (p) => saveJson("deck.prefs", p), { deep: true });

  const state = ref<PlayerState | null>(null);
  const time = ref(0);
  const duration = ref(0);
  const playing = ref(false);
  const needsTap = ref(false);
  const problem = ref("");

  const audio = new Audio();
  audio.preload = "metadata";

  const entries = computed(() => state.value?.entries ?? []);
  const current = computed<PlayerEntry | null>(() => entries.value[state.value?.index ?? -1] ?? null);
  const mine = computed(() => state.value?.holder?.id === clientId);
  /** Sound is coming out somewhere: here, or on the holder. */
  const sounding = computed(() => (mine.value ? playing.value : state.value?.state === "playing" && !!state.value.holder));
  const holderName = computed(() => (mine.value ? "" : (state.value?.holder?.name ?? "")));
  const length = computed(() => duration.value || current.value?.seconds || 0);
  const visible = computed(() => entries.value.length > 0);

  let loadedKey = "";
  let loading = 0;
  let seq = -1;
  let holdUntil = 0;
  let resigned = false;
  let stream: AbortController | null = null;
  let timer: ReturnType<typeof setInterval> | undefined;

  // ── the element ──

  function unload(): void {
    loading++;
    loadedKey = "";
    audio.pause();
    audio.removeAttribute("src");
    audio.load();
    time.value = 0;
    duration.value = 0;
    playing.value = false;
  }

  async function load(entry: PlayerEntry, at: number, play: boolean): Promise<void> {
    const ticket = ++loading;
    loadedKey = entry.key;
    problem.value = "";
    needsTap.value = false;
    duration.value = 0;
    time.value = at;
    if (!entry.audio) return;
    try {
      const url = await api().libraryAudioUrl(entry.item_id);
      if (ticket !== loading) return;
      audio.src = url;
      audio.playbackRate = prefs.value.rate;
      audio.volume = prefs.value.volume;
      if (at > 0) {
        audio.addEventListener(
          "loadedmetadata",
          () => {
            if (ticket === loading) audio.currentTime = at;
          },
          { once: true },
        );
      }
      announce(entry);
      if (play) await start();
    } catch (e) {
      if (ticket === loading) problem.value = errorText(e);
    }
  }

  async function start(): Promise<void> {
    player.claim(OWNER);
    try {
      await audio.play();
      needsTap.value = false;
    } catch (e) {
      // Browsers refuse sound nobody tapped for: ask for one tap.
      if ((e as Error)?.name === "NotAllowedError") needsTap.value = true;
    }
  }

  async function report(finished = false, key = loadedKey): Promise<void> {
    if (!mine.value || !key) return;
    try {
      await api().playerReport({
        client_id: clientId,
        key,
        position_s: finished ? 0 : audio.currentTime || time.value,
        playing: !finished && !audio.paused,
        finished,
      });
    } catch {
      /* the next report carries the position */
    }
  }

  async function ended(): Promise<void> {
    const entry = current.value;
    if (!entry || !state.value) return;
    const next = nextKey(entries.value, loadedKey, state.value.repeat);
    holdUntil = Date.now() + SETTLE_MS;
    await report(true);
    if (!next) {
      state.value.state = "paused";
      return;
    }
    const to = entries.value.find((e) => e.key === next)!;
    state.value.current_key = next;
    state.value.index = entries.value.indexOf(to);
    state.value.position_s = 0;
    await load(to, startAt(to, 0), true);
    holdUntil = Date.now() + SETTLE_MS;
    await report();
  }

  audio.addEventListener("timeupdate", () => (time.value = audio.currentTime));
  audio.addEventListener("loadedmetadata", () => (duration.value = Number.isFinite(audio.duration) ? audio.duration : 0));
  audio.addEventListener("play", () => {
    playing.value = true;
    needsTap.value = false;
    resigned = false;
    player.claim(OWNER);
    void report();
  });
  audio.addEventListener("pause", () => {
    playing.value = false;
    if (player.owner === OWNER) player.release(OWNER);
    if (!audio.ended) void report();
  });
  audio.addEventListener("ended", () => void ended());
  audio.addEventListener("error", () => {
    const entry = current.value;
    if (!entry || !loadedKey || !audio.getAttribute("src")) return;
    if (resigned) {
      problem.value = "This track could not be loaded";
      return;
    }
    // Most likely an expired link: sign it again and carry on where we were.
    resigned = true;
    void load(entry, time.value, mine.value && state.value?.state === "playing");
  });

  // Another player on the page (a session recording) took over.
  watch(
    () => player.owner,
    (owner) => {
      if (owner && owner !== OWNER) audio.pause();
    },
  );

  // ── mirroring the server ──

  function apply(next: PlayerState, first = false): void {
    const before = state.value;
    const commanded = next.command_seq > seq && next.changed_by !== clientId;
    const settling = Date.now() < holdUntil && !commanded;
    // While a move made here is on its way, keep our place in the new list.
    if (settling && before && next.entries.some((e) => e.key === before.current_key)) {
      next = {
        ...next,
        current_key: before.current_key,
        index: next.entries.findIndex((e) => e.key === before.current_key),
      };
    }
    state.value = next;
    const entry = next.entries[next.index] ?? null;
    const isMine = next.holder?.id === clientId;
    const newCommand = next.command_seq !== seq;
    seq = Math.max(seq, next.command_seq);

    if (!entry) {
      unload();
      return;
    }
    if (!isMine) {
      if (!audio.paused) audio.pause();
      if (loadedKey && loadedKey !== entry.key) unload();
      time.value = next.position_s;
      duration.value = 0;
      return;
    }
    // A reload brings the queue back paused.
    const wantPlay = next.state === "playing" && !first;
    if (first && next.state === "playing") void api().playerControl({ op: "pause", client_id: clientId });
    if (entry.key !== loadedKey) {
      if (!settling) void load(entry, startAt(entry, next.position_s), wantPlay);
      return;
    }
    if (!newCommand || settling) return;
    if (next.changed_by !== clientId && Math.abs(audio.currentTime - next.position_s) > 2) {
      audio.currentTime = next.position_s;
    }
    if (wantPlay && audio.paused) void start();
    else if (!wantPlay && !audio.paused) audio.pause();
  }

  async function follow(signal: AbortSignal): Promise<void> {
    let first = true;
    while (!signal.aborted) {
      try {
        await api().playerStream(
          clientId,
          clientName,
          (s) => {
            apply(s, first);
            first = false;
          },
          signal,
        );
      } catch {
        /* server restarting or offline: try again */
      }
      await new Promise((r) => setTimeout(r, 3000));
    }
  }

  function connect(): void {
    if (stream) return;
    stream = new AbortController();
    void follow(stream.signal);
    timer = setInterval(() => {
      if (!audio.paused) void report();
    }, REPORT_EVERY_MS);
    mediaKeys();
  }

  function disconnect(): void {
    stream?.abort();
    stream = null;
    clearInterval(timer);
    unload();
    state.value = null;
    seq = -1;
  }

  // ── actions ──

  async function guard<T>(work: () => Promise<T>): Promise<T | null> {
    try {
      return await work();
    } catch (e) {
      if (e instanceof HttpError && e.status === 409) {
        apply(await api().playerState());
        Notify.create({ message: "The queue changed on another device — try again", position: "bottom-right" });
      } else {
        Notify.create({ type: "negative", message: errorText(e), position: "bottom-right" });
      }
      return null;
    }
  }

  async function edit(body: Omit<PlayerEdit, "client_id" | "rev">): Promise<PlayerState | null> {
    const rev = state.value?.rev;
    return guard(async () => {
      const next = await api().playerQueue({ ...body, client_id: clientId, rev });
      apply(next);
      return next;
    });
  }

  /** Take the queue over here, at the current second. */
  async function playHere(): Promise<void> {
    holdUntil = 0;
    await guard(async () => {
      const next = await api().playerClaim(clientId, clientName);
      loadedKey = ""; // load again, at the claimed second
      apply(next);
    });
  }

  /** Replace the queue and play from `index` (`at` = seconds, for chapters). */
  async function play(itemIds: string[], index = 0, at?: number): Promise<void> {
    if (!itemIds.length) return;
    holdUntil = 0;
    const done = await edit({ op: "replace", item_ids: itemIds, index, play: true });
    if (!done) return;
    if (!mine.value) await playHere();
    if (at !== undefined) seek(at);
    if (prefs.value.mode === "chip") prefs.value.mode = "bar";
  }

  async function enqueue(itemIds: string[], where: "next" | "add" = "add"): Promise<void> {
    if (!itemIds.length) return;
    if (await edit({ op: where, item_ids: itemIds })) {
      Notify.create({
        message: where === "next" ? `Playing next · ${itemIds.length}` : `Queued · ${itemIds.length}`,
        timeout: 1500,
        position: "bottom-right",
      });
    }
  }

  async function control(op: "play" | "pause" | "next" | "prev" | "jump" | "seek", extra: { key?: string; seconds?: string } = {}): Promise<void> {
    await guard(async () => apply(await api().playerControl({ op, client_id: clientId, ...extra })));
  }

  function toggle(): void {
    if (!current.value) return;
    if (!state.value?.holder) void playHere();
    else if (!mine.value) void control(state.value.state === "playing" ? "pause" : "play");
    else if (audio.paused) {
      if (loadedKey !== current.value.key) void load(current.value, startAt(current.value, state.value.position_s), true);
      else void start();
    } else audio.pause();
  }

  async function skip(direction: 1 | -1): Promise<void> {
    if (!state.value) return;
    // Previous first rewinds the track, as every player does.
    if (direction < 0 && mine.value && audio.currentTime > 3) return seek(0);
    holdUntil = 0;
    await control(direction > 0 ? "next" : "prev");
  }

  async function jump(key: string): Promise<void> {
    holdUntil = 0;
    if (!state.value?.holder) await playHere();
    await control("jump", { key });
  }

  function seek(seconds: number): void {
    const to = Math.max(0, Math.min(seconds, length.value ? length.value - 0.1 : seconds));
    if (!mine.value) {
      void control("seek", { seconds: String(Math.round(to)) });
      return;
    }
    time.value = to;
    if (audio.readyState >= 1) audio.currentTime = to;
    else audio.addEventListener("loadedmetadata", () => (audio.currentTime = to), { once: true });
    void report();
  }

  function nudge(delta: number): void {
    seek((mine.value ? audio.currentTime : time.value) + delta);
  }

  function setVolume(v: number): void {
    prefs.value.volume = Math.min(1, Math.max(0, v));
    audio.volume = prefs.value.volume;
  }

  function setRate(r: number): void {
    prefs.value.rate = r;
    audio.playbackRate = r;
  }

  const remove = (keys: string[]): Promise<PlayerState | null> => edit({ op: "remove", keys });
  const move = (key: string, before: string): Promise<PlayerState | null> => edit({ op: "move", key, before });
  const clearPlayed = (): Promise<PlayerState | null> => edit({ op: "clear_played" });
  const setShuffle = (on: boolean): Promise<PlayerState | null> => edit({ op: "shuffle", value: on ? "on" : "off" });
  const setRepeat = (mode: RepeatMode): Promise<PlayerState | null> => edit({ op: "repeat", value: mode });

  async function clear(): Promise<void> {
    await edit({ op: "clear" });
  }

  // ── OS media keys and the lock screen ──

  function announce(entry: PlayerEntry): void {
    if (!("mediaSession" in navigator) || typeof MediaMetadata === "undefined") return;
    navigator.mediaSession.metadata = new MediaMetadata({
      title: entry.title,
      artist: entry.artist,
      album: entry.album,
      artwork: entry.cover_url ? [{ src: api().mediaHref(entry.cover_url), type: "image/jpeg" }] : [],
    });
  }

  function mediaKeys(): void {
    if (!("mediaSession" in navigator)) return;
    const on = (action: MediaSessionAction, fn: MediaSessionActionHandler): void => {
      try {
        navigator.mediaSession.setActionHandler(action, fn);
      } catch {
        /* not supported here */
      }
    };
    on("play", () => toggle());
    on("pause", () => audio.pause());
    on("nexttrack", () => void skip(1));
    on("previoustrack", () => void skip(-1));
    on("seekbackward", (d) => nudge(-(d.seekOffset ?? 10)));
    on("seekforward", (d) => nudge(d.seekOffset ?? 10));
    on("seekto", (d) => d.seekTime !== undefined && seek(d.seekTime));
  }

  return {
    audio,
    clientId,
    clientName,
    prefs,
    state,
    entries,
    current,
    mine,
    sounding,
    holderName,
    time,
    length,
    playing,
    needsTap,
    problem,
    visible,
    apply,
    connect,
    disconnect,
    play,
    enqueue,
    playHere,
    toggle,
    skip,
    jump,
    seek,
    nudge,
    setVolume,
    setRate,
    remove,
    move,
    clear,
    clearPlayed,
    setShuffle,
    setRepeat,
  };
});
