// HTTP client for pawn-server. streamFetch is ported from
// obsidian-plugin/pawn/src/api.ts (desktop fetch path, no requestUrl fallback).

import { SseParser, parseSseText, type SseEvent } from "./sse";
import {
  type AnswerFlag,
  type FlagReason,
  type QualityIssue,
  type QualityIssueDetail,
  type QualityStatus,
  HttpError,
  type Share,
  type ShareAccess,
  type ShareCreate,
  type ShareDoc,
  type ShareLink,
  type ShareList,
  type SharePatch,
  type ShareSource,
  type Annotation,
  type Board,
  type BoardCreate,
  type BoardPatch,
  type BoardShift,
  type BoardRead,
  type BoardSources,
  type BoardWall,
  type BoardLogEntry,
  type BoardProposal,
  type BrainEdge,
  type BrainGraph,
  type BrainGraphParams,
  type BrainLassoBody,
  type BrainLassoResult,
  type BrainLayout,
  type BrainNode,
  type BrainTieResult,
  type TrayCard,
  type EmergenceStatus,
  type EmergenceSubject,
  type EmergenceSubjectDetail,
  type AssistantCommand,
  type AssistantCommandResult,
  type PlacesView,
  type AssistantKind,
  type AssistantRegistration,
  type ReaderPairCode,
  type AssistantSummary,
  type AssistantsOverview,
  type BrowserDownload,
  type BrowserProfile,
  type BrowserStatus,
  type WakeModel,
  type AnnotationCreate,
  type CaptureAtom,
  type CaptureCollection,
  type CaptureFileBody,
  type Idea,
  type IdeaActionKind,
  type IdeaActionResult,
  type InboxBoard,
  type InboxCounts,
  type InboxItem,
  type ItemAction,
  type ItemActionResult,
  type ItemBulkAction,
  type ItemLane,
  type ItemsBulkResult,
  type MutedSource,
  type SourceMuteResult,
  type ItemListParams,
  type ItemsDeleteBody,
  type ItemsPage,
  type SettingsPayload,
  type SettingsStatus,
  type SchedulerDiagnostics,
  type ConfigDiagnostics,
  type StorageHealth,
  type AnalyticsCall,
  type AnalyticsCallsQuery,
  type AnalyticsPayload,
  type AnalyticsRange,
  type BackupsPayload,
  type ExtensionOverview,
  type AnnotationListParams,
  type AnnotationPatch,
  type Chat,
  type ChatCreate,
  type ChatArchiveState,
  type ChatDetail,
  type ChatResource,
  type ChatListParams,
  type ChatPatch,
  type ChatStreamHandlers,
  type Clip,
  type ClipCreate,
  type ClipPatch,
  type Fork,
  type FileContent,
  type FileListing,
  type FileStat,
  type FolderMoved,
  type UnzipResult,
  type UploadOptions,
  type NoteCryptoParams,
  type RecentEdit,
  type FileTags,
  type ReindexResult,
  type Folder,
  type FolderCreate,
  type FolderPatch,
  type FolderTree,
  type MessageCreate,
  type CatalogPatch,
  type ModelCatalog,
  type PortalApi,
  type LinkPreview,
  type LibraryBulkOp,
  type LibraryBulkResult,
  type LibraryCounts,
  type LibraryItem,
  type SourceBundle,
  type SourceSaveResult,
  type LibraryListParams,
  type LibraryLanguages,
  type BookOutline,
  type BookPartText,
  type LibraryNote,
  type LibraryPatch,
  type LibraryTagMerge,
  type LinkRead,
  type SearchResults,
  type TagTrees,
  type EntryStyle,
  type EntryStyleSet,
  type Styles,
  type VaultEvents,
  type Workspace,
  type BulkReidentifyBody,
  type GallerySpeaker,
  type Job,
  type ListSessionsParams,
  type Drop,
  type DropCreate,
  type DropPatch,
  type DropReceipt,
  type DropsTimeline,
  type WebNote,
  type WebNotePatch,
  type TrailConfig,
  type TrailPage,
  type TrailPageDetail,
  type TrailRange,
  type TrailVisit,
  type PlannerDay,
  type PlannerEvent,
  type PlannerEventCreate,
  type PlannerEventPatch,
  type PlannerRange,
  type PlayerControl,
  type PlayerEdit,
  type PlayerReport,
  type PlayerState,
  type Playlist,
  type PlaylistDetail,
  type SessionAudioUrls,
  type SessionDetail,
  type SessionEnrollBody,
  type SessionPurgeResult,
  type SessionTrashPage,
  type SessionTrashState,
  type SessionExtractResult,
  type SessionReprocessBody,
  type SessionTranscript,
  type SessionsPage,
  type SpeakerDetail,
  type SpeakerMergeResult,
  type SpeakerPatch,
  type SpeakerPeopleResult,
  type SpeakerSummary,
  type Message,
  type Pulse,
  type PulseDetail,
  type PulseDisplay,
  type PulseEntries,
  type PulseEntryStatus,
  type PulseEvent,
  type PulseEventRef,
  type PulseMark,
  type PulseRow,
  type PulseRun,
  type PulseSubscribe,
  type PulseSubscription,
  type SkillAutonomy,
  type SkillBody,
  type SkillProposal,
  type SkillProposalRef,
  type LearnedFact,
  type OwnSpace,
  type SkillRow,
  type SkillsPayload,
  type DemoCommand,
  type DemoCommandView,
  type RecordedUse,
  type WorkflowAction,
  type WorkflowActionRef,
  type WorkflowBody,
  type WorkflowDraft,
  type WorkflowMark,
  type WorkflowRow,
  type WorkflowSlot,
  type SlashPayload,
} from "./types";

export type TokenProvider = () => string;
export type UnauthorizedHandler = () => void;

function qs(params: Record<string, string | number | boolean | undefined | null>): string {
  const out = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v === undefined || v === null || v === "") continue;
    out.set(k, String(v));
  }
  const s = out.toString();
  return s ? `?${s}` : "";
}

async function errorDetail(resp: Response): Promise<string> {
  const text = await resp.text().catch(() => "");
  try {
    const detail = (JSON.parse(text) as { detail?: unknown }).detail;
    if (typeof detail === "string") return detail;
    if (detail !== undefined) return JSON.stringify(detail).slice(0, 500);
  } catch {
    /* not json */
  }
  // Pawn answers in JSON: an HTML 413 comes from a reverse proxy in front of it.
  if (resp.status === 413)
    return "too large for the web server in front of Pawn (nginx: raise client_max_body_size)";
  return text.slice(0, 500) || resp.statusText;
}

/** Route one SSE event of a portal chat turn to its handler. */
export function dispatchChatEvent(ev: SseEvent, h: ChatStreamHandlers): void {
  let data: Record<string, unknown> = {};
  try {
    data = JSON.parse(ev.data) as Record<string, unknown>;
  } catch {
    return;
  }
  switch (ev.event) {
    case "progress":
      h.onProgress?.(String(data.text ?? ""), data.kind ? String(data.kind) : undefined);
      break;
    case "answer":
      h.onAnswer?.(String(data.content ?? ""));
      break;
    case "message":
      h.onMessage?.({
        id: String(data.id ?? ""),
        seq: Number(data.seq ?? 0),
        role: String(data.role ?? ""),
        model: data.model ? String(data.model) : null,
      });
      break;
    case "files":
      h.onFiles?.(
        Array.isArray(data.paths) ? data.paths.map(String) : [],
        data.run_id ? String(data.run_id) : null,
      );
      break;
    case "job":
      h.onJob?.(data);
      break;
    case "chat":
      h.onChat?.({
        id: String(data.id ?? ""),
        title: String(data.title ?? ""),
        tags: Array.isArray(data.tags) ? data.tags.map(String) : [],
      });
      break;
    case "pulses":
      h.onPulses?.(Array.isArray(data.events) ? (data.events as PulseEventRef[]) : []);
      break;
    case "skills":
      h.onSkills?.(Array.isArray(data.proposals) ? (data.proposals as SkillProposalRef[]) : []);
      break;
    case "learned":
      h.onLearned?.(Array.isArray(data.facts) ? (data.facts as LearnedFact[]) : []);
      break;
    case "workflows":
      h.onWorkflows?.(Array.isArray(data.actions) ? (data.actions as WorkflowActionRef[]) : []);
      break;
    case "board":
      h.onBoard?.({
        board: String(data.board ?? ""),
        proposals: Array.isArray(data.proposals) ? (data.proposals as BoardProposal[]) : [],
      });
      break;
    case "error":
      h.onError?.(String(data.message ?? "Unknown error"));
      break;
    case "done":
      h.onDone?.(data);
      break;
  }
}

export class HttpApi implements PortalApi {
  readonly mock = false;

  constructor(
    private token: TokenProvider,
    private onUnauthorized: UnauthorizedHandler = () => {},
    private base = "",
  ) {}

  private headers(json: boolean): Record<string, string> {
    const h: Record<string, string> = {};
    const tok = this.token();
    if (tok) h.Authorization = `Bearer ${tok}`;
    if (json) h["Content-Type"] = "application/json";
    return h;
  }

  private async raw(method: string, path: string, body?: unknown, signal?: AbortSignal, keepalive = false) {
    const isForm = body instanceof FormData;
    const resp = await fetch(`${this.base}${path}`, {
      method,
      headers: this.headers(body !== undefined && !isForm),
      body: body === undefined ? undefined : isForm ? body : JSON.stringify(body),
      signal,
      keepalive,
    });
    if (resp.status === 401) this.onUnauthorized();
    if (!resp.ok) throw new HttpError(resp.status, await errorDetail(resp));
    return resp;
  }

  private async json<T>(method: string, path: string, body?: unknown, signal?: AbortSignal) {
    const resp = await this.raw(method, path, body, signal);
    return (await resp.json()) as T;
  }

  /** POST *body* and feed each SSE event to *onEvent* as it arrives. */
  async streamFetch(
    path: string,
    body: unknown,
    onEvent: (ev: SseEvent) => void,
    signal?: AbortSignal,
  ): Promise<void> {
    const resp = await fetch(`${this.base}${path}`, {
      method: body === undefined ? "GET" : "POST",
      headers: { ...this.headers(body !== undefined), Accept: "text/event-stream" },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
    });
    if (resp.status === 401) this.onUnauthorized();
    if (!resp.ok) {
      throw new HttpError(resp.status, await errorDetail(resp));
    }
    if (!resp.body) {
      for (const ev of parseSseText(await resp.text())) onEvent(ev);
      return;
    }
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    const parser = new SseParser();
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      for (const ev of parser.push(decoder.decode(value, { stream: true }))) onEvent(ev);
    }
    for (const ev of parser.flush()) onEvent(ev);
  }

  async health(): Promise<boolean> {
    try {
      const resp = await fetch(`${this.base}/health`);
      return resp.ok;
    } catch {
      return false;
    }
  }

  async checkToken(): Promise<void> {
    await this.raw("GET", "/v1/pawn/models");
  }

  // ── chats ──────────────────────────────────────────────────────────────

  async listChats(params: ChatListParams = {}): Promise<Chat[]> {
    const body = await this.json<{ chats: Chat[] }>("GET", `/v1/portal/chats${qs({ ...params })}`);
    return body.chats ?? [];
  }

  createChat(body: ChatCreate = {}): Promise<Chat> {
    return this.json<Chat>("POST", "/v1/portal/chats", body);
  }

  getChat(id: string, opts: { includeArchived?: boolean } = {}): Promise<ChatDetail> {
    return this.json<ChatDetail>(
      "GET",
      `/v1/portal/chats/${encodeURIComponent(id)}${opts.includeArchived ? "?include_archived=true" : ""}`,
    );
  }

  archiveChatMessages(id: string, before: string): Promise<ChatArchiveState & { archived: number }> {
    return this.json("POST", `/v1/portal/chats/${encodeURIComponent(id)}/archive`, { before });
  }

  unarchiveChatMessages(id: string): Promise<ChatArchiveState & { restored: number }> {
    return this.json("POST", `/v1/portal/chats/${encodeURIComponent(id)}/unarchive`, {});
  }

  patchChat(id: string, body: ChatPatch): Promise<Chat> {
    return this.json<Chat>("PATCH", `/v1/portal/chats/${encodeURIComponent(id)}`, body);
  }

  async deleteChat(id: string): Promise<void> {
    await this.raw("DELETE", `/v1/portal/chats/${encodeURIComponent(id)}`);
  }

  async moveChats(ids: string[], folderId: string | null): Promise<void> {
    await this.raw("POST", "/v1/portal/chats/move", { ids, folder_id: folderId });
  }

  async sendMessage(
    chatId: string,
    body: MessageCreate,
    handlers: ChatStreamHandlers,
    signal?: AbortSignal,
  ): Promise<void> {
    await this.streamFetch(
      `/v1/portal/chats/${encodeURIComponent(chatId)}/messages`,
      body,
      (ev) => dispatchChatEvent(ev, handlers),
      signal,
    );
  }

  // ── folders / tags / search ─────────────────────────────────────────────

  listFolders(): Promise<FolderTree> {
    return this.json<FolderTree>("GET", "/v1/portal/folders");
  }

  createFolder(body: FolderCreate): Promise<Folder> {
    return this.json<Folder>("POST", "/v1/portal/folders", body);
  }

  patchFolder(id: string, body: FolderPatch): Promise<Folder> {
    return this.json<Folder>("PATCH", `/v1/portal/folders/${encodeURIComponent(id)}`, body);
  }

  async deleteFolder(id: string): Promise<void> {
    await this.raw("DELETE", `/v1/portal/folders/${encodeURIComponent(id)}`);
  }

  listTags(): Promise<TagTrees> {
    return this.json<TagTrees>("GET", "/v1/portal/tags");
  }

  async renameTag(from: string, to: string): Promise<number> {
    const body = await this.json<{ changed: number }>("POST", "/v1/portal/tags/rename", {
      from,
      to,
    });
    return body.changed ?? 0;
  }

  getStyles(): Promise<Styles> {
    return this.json<Styles>("GET", "/v1/portal/styles");
  }

  async setEntryStyle(body: EntryStyleSet): Promise<EntryStyle | null> {
    const out = await this.json<{ style: EntryStyle | null }>("PUT", "/v1/portal/styles/entry", body);
    return out.style;
  }

  async setTagStyle(tag: string, color: string | null): Promise<string | null> {
    const out = await this.json<{ color: string | null }>("PUT", "/v1/portal/styles/tag", { tag, color });
    return out.color;
  }

  search(q: string, limit = 30): Promise<SearchResults> {
    return this.json<SearchResults>("GET", `/v1/portal/search${qs({ q, limit })}`);
  }

  linkPreview(url: string, origin: string): Promise<LinkPreview> {
    return this.json<LinkPreview>("GET", `/v1/portal/link-preview${qs({ url, origin })}`);
  }

  linkRead(url: string): Promise<LinkRead> {
    return this.json<LinkRead>("POST", "/v1/portal/link-preview/read", { url });
  }

  // ── library ──
  libraryList(params: LibraryListParams = {}): Promise<{ items: LibraryItem[]; total: number }> {
    return this.json("GET", `/v1/portal/library${qs({ ...params })}`);
  }

  libraryCounts(): Promise<LibraryCounts> {
    return this.json<LibraryCounts>("GET", "/v1/portal/library/counts");
  }

  async libraryLookup(url: string): Promise<LibraryItem | null> {
    const got = await this.json<{ item: LibraryItem | null }>("GET", `/v1/portal/library/lookup${qs({ url })}`);
    return got.item;
  }

  librarySave(body: {
    url: string;
    origin?: Record<string, unknown>;
    selection?: string;
    narrate?: boolean;
    lang?: string;
    voice?: string;
  }): Promise<{ item: LibraryItem; created: boolean }> {
    return this.json("POST", "/v1/portal/library", body);
  }

  libraryGet(id: string): Promise<LibraryNote> {
    return this.json<LibraryNote>("GET", `/v1/portal/library/${encodeURIComponent(id)}`);
  }

  bookOutline(id: string): Promise<BookOutline> {
    return this.json<BookOutline>("GET", `/v1/portal/library/${encodeURIComponent(id)}/parts`);
  }

  bookPart(id: string, part: number): Promise<BookPartText> {
    return this.json<BookPartText>("GET", `/v1/portal/library/${encodeURIComponent(id)}/parts/${part}`);
  }

  libraryPatch(id: string, body: LibraryPatch): Promise<LibraryItem> {
    return this.json<LibraryItem>("PATCH", `/v1/portal/library/${encodeURIComponent(id)}`, body);
  }

  async libraryDelete(id: string): Promise<void> {
    await this.raw("DELETE", `/v1/portal/library/${encodeURIComponent(id)}${qs({ confirm: true })}`);
  }

  libraryBulk(ids: string[], op: LibraryBulkOp, args: Record<string, unknown> = {}): Promise<LibraryBulkResult> {
    return this.json<LibraryBulkResult>("POST", "/v1/portal/library/bulk", { ids, op, args });
  }

  async libraryUndo(token: string): Promise<void> {
    await this.raw("POST", "/v1/portal/library/undo", { token });
  }

  async libraryDuplicates(): Promise<LibraryItem[][]> {
    return (await this.json<{ groups: LibraryItem[][] }>("GET", "/v1/portal/library/duplicates")).groups;
  }

  async libraryMerge(keep: string, ids: string[]): Promise<LibraryItem> {
    return (await this.json<{ item: LibraryItem }>("POST", "/v1/portal/library/merge", { keep, ids })).item;
  }

  libraryTags(suggest = false): Promise<{
    tags: { tag: string; count: number }[];
    rejected: string[];
    merges?: LibraryTagMerge[];
  }> {
    return this.json("GET", `/v1/portal/library/tags${qs({ suggest: suggest || undefined })}`);
  }

  libraryRenameTag(from: string, to: string): Promise<LibraryBulkResult> {
    return this.json<LibraryBulkResult>("POST", "/v1/portal/library/tags/rename", { from, to });
  }

  async libraryUpsertCollection(body: {
    name: string;
    new_name?: string;
    position?: number;
    color?: string;
  }): Promise<void> {
    await this.raw("POST", "/v1/portal/library/collections", body);
  }

  async libraryDeleteCollection(name: string): Promise<void> {
    await this.raw("DELETE", `/v1/portal/library/collections/${encodeURIComponent(name)}`);
  }

  async libraryCheck(ids?: string[]): Promise<void> {
    await this.raw("POST", "/v1/portal/library/check", { ids: ids ?? null });
  }

  async libraryEnrich(id: string): Promise<void> {
    await this.raw("POST", `/v1/portal/library/${encodeURIComponent(id)}/enrich`);
  }

  async libraryReread(id: string): Promise<LibraryItem> {
    return (await this.json<{ item: LibraryItem }>("POST", `/v1/portal/library/${encodeURIComponent(id)}/reread`)).item;
  }

  async libraryNarrate(id: string, lang = "", voice = ""): Promise<void> {
    const body = lang || voice ? { lang, voice } : undefined;
    await this.raw("POST", `/v1/portal/library/${encodeURIComponent(id)}/narrate`, body);
  }

  libraryUpload(file: File, opts: { collection?: string; tags?: string[] } = {}): Promise<{ item: LibraryItem; created: boolean }> {
    const form = new FormData();
    form.append("file", file, file.name);
    if (opts.collection) form.append("collection", opts.collection);
    if (opts.tags?.length) form.append("tags", opts.tags.join(","));
    return this.json("POST", "/v1/portal/library/upload", form);
  }

  libraryLanguages(): Promise<LibraryLanguages> {
    return this.json<LibraryLanguages>("GET", "/v1/portal/library/voices");
  }

  async libraryAudioUrl(id: string): Promise<string> {
    // A signed /v1/media link the <audio> element streams with Range, so a
    // three-hour episode starts at once instead of downloading whole.
    const got = await this.json<{ url: string }>("GET", `/v1/portal/library/${encodeURIComponent(id)}/media`);
    return `${this.base}${got.url}`;
  }

  mediaHref(path: string): string {
    return path ? `${this.base}${path}` : "";
  }

  async libraryPlaylists(): Promise<Playlist[]> {
    return (await this.json<{ playlists: Playlist[] }>("GET", "/v1/portal/library/playlists")).playlists;
  }

  libraryPlaylist(id: string): Promise<PlaylistDetail> {
    return this.json("GET", `/v1/portal/library/playlists/${encodeURIComponent(id)}`);
  }

  libraryPlaylistCreate(name: string, itemIds: string[] = []): Promise<PlaylistDetail> {
    return this.json("POST", "/v1/portal/library/playlists", { name, item_ids: itemIds });
  }

  async libraryPlaylistPatch(id: string, body: { name?: string; color?: string; position?: number }): Promise<void> {
    await this.raw("PATCH", `/v1/portal/library/playlists/${encodeURIComponent(id)}`, body);
  }

  async libraryPlaylistDelete(id: string): Promise<void> {
    await this.raw("DELETE", `/v1/portal/library/playlists/${encodeURIComponent(id)}`);
  }

  libraryPlaylistAdd(id: string, itemIds: string[], after?: string): Promise<PlaylistDetail & { added?: string[] }> {
    return this.json("POST", `/v1/portal/library/playlists/${encodeURIComponent(id)}/entries`, {
      item_ids: itemIds,
      after: after ?? null,
    });
  }

  libraryPlaylistRemove(id: string, entryIds: string[]): Promise<PlaylistDetail> {
    return this.json("POST", `/v1/portal/library/playlists/${encodeURIComponent(id)}/entries/remove`, {
      entry_ids: entryIds,
    });
  }

  libraryPlaylistMove(id: string, entryId: string, after: string): Promise<PlaylistDetail> {
    return this.json(
      "PATCH",
      `/v1/portal/library/playlists/${encodeURIComponent(id)}/entries/${encodeURIComponent(entryId)}`,
      { after },
    );
  }

  playerState(): Promise<PlayerState> {
    return this.json("GET", "/v1/portal/player");
  }

  playerQueue(body: PlayerEdit): Promise<PlayerState> {
    return this.json("POST", "/v1/portal/player/queue", body);
  }

  playerControl(body: PlayerControl): Promise<PlayerState> {
    return this.json("POST", "/v1/portal/player/control", body);
  }

  playerClaim(clientId: string, name: string, play = true): Promise<PlayerState> {
    return this.json("POST", "/v1/portal/player/claim", { client_id: clientId, name, play });
  }

  playerReport(body: PlayerReport): Promise<{ accepted: boolean }> {
    return this.json("POST", "/v1/portal/player/report", body);
  }

  async playerStream(
    clientId: string,
    name: string,
    onState: (s: PlayerState) => void,
    signal: AbortSignal,
  ): Promise<void> {
    await this.streamFetch(
      `/v1/portal/player/stream${qs({ client_id: clientId, name })}`,
      undefined,
      (ev) => {
        if (ev.event === "state") onState(JSON.parse(ev.data) as PlayerState);
      },
      signal,
    );
  }

  async sourceClaims(url: string): Promise<string | null> {
    const got = await this.json<{ resolver: string | null }>("GET", `/v1/portal/sources/claims${qs({ url })}`);
    return got.resolver;
  }

  async resolveSource(url: string, pick?: { guid: string; feed_url: string }): Promise<SourceBundle> {
    const got = await this.json<{ bundle: SourceBundle }>("POST", "/v1/portal/sources/resolve", { url, ...(pick ?? {}) });
    return got.bundle;
  }

  async saveSource(
    url: string,
    opts: { guid?: string; feed_url?: string; collection?: string; tags?: string[] } = {},
  ): Promise<SourceSaveResult> {
    const resp = await fetch(`${this.base}/v1/portal/sources/save`, {
      method: "POST",
      headers: this.headers(true),
      body: JSON.stringify({ url, ...opts }),
    });
    if (resp.status === 401) this.onUnauthorized();
    if (resp.status === 409) {
      const body = (await resp.json()) as { bundle: SourceBundle };
      return { job: null, bundle: body.bundle };
    }
    if (!resp.ok) throw new HttpError(resp.status, await errorDetail(resp));
    return (await resp.json()) as SourceSaveResult;
  }

  forkChat(chatId: string, messageId: string, title?: string): Promise<Fork> {
    return this.json<Fork>("POST", `/v1/portal/chats/${encodeURIComponent(chatId)}/fork`, {
      message_id: messageId,
      title: title ?? null,
    });
  }

  async listClips(params: { tag?: string; chat_id?: string } = {}): Promise<Clip[]> {
    const body = await this.json<{ clips: Clip[] }>("GET", `/v1/portal/clips${qs(params)}`);
    return body.clips ?? [];
  }

  getClip(id: string): Promise<Clip> {
    return this.json<Clip>("GET", `/v1/portal/clips/${encodeURIComponent(id)}`);
  }

  createClip(body: ClipCreate): Promise<Clip> {
    return this.json<Clip>("POST", "/v1/portal/clips", body);
  }

  patchClip(id: string, body: ClipPatch): Promise<Clip> {
    return this.json<Clip>("PATCH", `/v1/portal/clips/${encodeURIComponent(id)}`, body);
  }

  async deleteClip(id: string): Promise<void> {
    await this.raw("DELETE", `/v1/portal/clips/${encodeURIComponent(id)}`);
  }

  saveClip(id: string, path?: string): Promise<FileStat> {
    return this.json<FileStat>("POST", `/v1/portal/clips/${encodeURIComponent(id)}/save`, {
      path: path ?? null,
    });
  }

  // ── files ──────────────────────────────────────────────────────────────

  async listAnnotations(params: AnnotationListParams = {}): Promise<Annotation[]> {
    const out = new URLSearchParams();
    if (params.target_kind) out.set("target_kind", params.target_kind);
    const refs = Array.isArray(params.target_ref) ? params.target_ref : params.target_ref ? [params.target_ref] : [];
    for (const r of refs) out.append("target_ref", r);
    if (params.tag) out.set("tag", params.tag);
    const q = out.toString();
    const body = await this.json<{ annotations: Annotation[] }>("GET", `/v1/portal/annotations${q ? `?${q}` : ""}`);
    return body.annotations ?? [];
  }

  createAnnotation(body: AnnotationCreate): Promise<Annotation> {
    return this.json<Annotation>("POST", "/v1/portal/annotations", body);
  }

  patchAnnotation(id: string, body: AnnotationPatch): Promise<Annotation> {
    return this.json<Annotation>("PATCH", `/v1/portal/annotations/${encodeURIComponent(id)}`, body);
  }

  async deleteAnnotation(id: string): Promise<void> {
    await this.raw("DELETE", `/v1/portal/annotations/${encodeURIComponent(id)}`);
  }

  listFiles(prefix = ""): Promise<FileListing> {
    return this.json<FileListing>("GET", `/v1/portal/files${qs({ prefix })}`);
  }

  async listAllFiles(prefix = ""): Promise<string[]> {
    const body = await this.json<{ files: string[] }>(
      "GET",
      `/v1/portal/files${qs({ prefix, recursive: true })}`,
    );
    return body.files ?? [];
  }

  readFile(key: string): Promise<FileContent> {
    return this.json<FileContent>("GET", `/v1/portal/files/content${qs({ key })}`);
  }

  async readFileBlob(key: string): Promise<Blob> {
    const resp = await this.raw("GET", `/v1/portal/files/content${qs({ key, raw: true })}`);
    return resp.blob();
  }

  async writeFile(key: string, content: string, etag: string, opts: { keepalive?: boolean } = {}): Promise<FileStat> {
    const body = { key, content, etag };
    const resp = await this.raw("PUT", "/v1/portal/files/content", body, undefined, opts.keepalive);
    return (await resp.json()) as FileStat;
  }

  async recentEdits(limit = 8): Promise<RecentEdit[]> {
    return (await this.json<{ files: RecentEdit[] }>("GET", `/v1/portal/files/recent-edits${qs({ limit })}`)).files;
  }

  async noteCrypto(): Promise<NoteCryptoParams | null> {
    const { configured, ...params } = await this.json<{ configured: boolean } & NoteCryptoParams>(
      "GET",
      "/v1/portal/files/crypto",
    );
    return configured ? params : null;
  }

  async setNoteCrypto(params: NoteCryptoParams): Promise<void> {
    await this.raw("PUT", "/v1/portal/files/crypto", params);
  }

  moveFile(src: string, dst: string, overwrite = false): Promise<FileStat> {
    return this.json<FileStat>("POST", "/v1/portal/files/move", { src, dst, overwrite });
  }

  async deleteFile(key: string, purge = false): Promise<void> {
    await this.raw("DELETE", `/v1/portal/files${qs({ key, purge: purge || undefined })}`);
  }

  async listVaultFolders(): Promise<string[]> {
    return (await this.json<{ folders: string[] }>("GET", "/v1/portal/files/folders")).folders;
  }

  async createVaultFolder(path: string): Promise<string> {
    return (await this.json<{ path: string }>("POST", "/v1/portal/files/folders", { path })).path;
  }

  moveVaultFolder(src: string, dst: string): Promise<FolderMoved> {
    return this.json<FolderMoved>("POST", "/v1/portal/files/folders/move", { src, dst });
  }

  async deleteVaultFolder(path: string, recursive = false): Promise<string[]> {
    const url = `/v1/portal/files/folders${qs({ path, recursive: recursive || undefined })}`;
    return (await this.json<{ files: string[] }>("DELETE", url)).files;
  }

  uploadFile(file: File, folder = "", opts: UploadOptions = {}): Promise<FileStat> {
    const form = new FormData();
    form.append("file", file, file.name);
    if (folder) form.append("folder", folder);
    if (opts.path) form.append("path", opts.path);
    if (opts.overwrite === false) form.append("overwrite", "false");
    return this.json<FileStat>("POST", "/v1/portal/files/upload", form);
  }

  uploadUnzip(file: File, folder = ""): Promise<UnzipResult> {
    const form = new FormData();
    form.append("file", file, file.name);
    if (folder) form.append("folder", folder);
    return this.json<UnzipResult>("POST", "/v1/portal/files/upload-unzip", form);
  }

  unzipFile(key: string, folder: string, overwrite = false): Promise<UnzipResult> {
    return this.json<UnzipResult>("POST", "/v1/portal/files/unzip", { key, folder, overwrite });
  }

  getFileTags(key: string): Promise<FileTags> {
    return this.json<FileTags>("GET", `/v1/portal/files/tags${qs({ key })}`);
  }

  setFileTags(key: string, tags: string[]): Promise<FileTags> {
    return this.json<FileTags>("PUT", "/v1/portal/files/tags", { key, tags });
  }

  reindexFiles(): Promise<ReindexResult> {
    return this.json<ReindexResult>("POST", "/v1/portal/files/reindex");
  }

  // ── workspace / models / events ─────────────────────────────────────────

  getWorkspace(name = "default"): Promise<Workspace> {
    return this.json<Workspace>("GET", `/v1/portal/workspace${qs({ name })}`);
  }

  putWorkspace(layout: Record<string, unknown>, name = "default"): Promise<Workspace> {
    return this.json<Workspace>("PUT", "/v1/portal/workspace", { layout, name });
  }

  listModels(): Promise<ModelCatalog> {
    return this.json<ModelCatalog>("GET", "/v1/pawn/models");
  }

  vaultEvents(since: number, timeout: number, signal?: AbortSignal): Promise<VaultEvents> {
    return this.json<VaultEvents>(
      "GET",
      `/v1/vault/events${qs({ since, timeout })}`,
      undefined,
      signal,
    );
  }

  // ── inbox ───────────────────────────────────────────────────────────────

  /** `vault: false` counts items only (ideas/captures come back as -1). */
  inboxCounts(opts: { vault?: boolean } = {}): Promise<InboxCounts> {
    const qs = opts.vault === false ? "?vault=false" : "";
    return this.json<InboxCounts>("GET", `/v1/portal/inbox/counts${qs}`);
  }

  listItems(params: ItemListParams = {}): Promise<ItemsPage> {
    return this.json<ItemsPage>("GET", `/v1/items${qs({ ...params })}`);
  }

  getItem(id: string): Promise<InboxItem> {
    return this.json<InboxItem>("GET", `/v1/items/${encodeURIComponent(id)}`);
  }

  itemAction(id: string, action: ItemAction, arg?: string): Promise<ItemActionResult> {
    return this.json<ItemActionResult>("POST", `/v1/items/${encodeURIComponent(id)}/action`, { action, arg });
  }

  deleteItems(body: ItemsDeleteBody): Promise<{ deleted: number; receipts: string[] }> {
    return this.json("POST", "/v1/items/delete", body);
  }

  bulkItems(ids: string[], action: ItemBulkAction, arg?: string): Promise<ItemsBulkResult> {
    return this.json<ItemsBulkResult>("POST", "/v1/items/bulk", { ids, action, arg });
  }

  expireItems(before: string, lanes?: ItemLane[]): Promise<{ count: number; ids: string[] }> {
    return this.json("POST", "/v1/items/expire", { before, lanes });
  }

  inboxBoard(): Promise<InboxBoard> {
    return this.json<InboxBoard>("GET", "/v1/portal/inbox/board");
  }

  async listMutedSources(): Promise<MutedSource[]> {
    return (await this.json<{ sources: MutedSource[] }>("GET", "/v1/sources/muted")).sources;
  }

  muteSource(sourceKind: string, sourceRef: string, reason?: string): Promise<SourceMuteResult> {
    return this.json<SourceMuteResult>("POST", "/v1/sources/mute", {
      source_kind: sourceKind,
      source_ref: sourceRef,
      reason,
    });
  }

  unmuteSource(sourceKind: string, sourceRef: string): Promise<SourceMuteResult> {
    return this.json<SourceMuteResult>("POST", "/v1/sources/unmute", { source_kind: sourceKind, source_ref: sourceRef });
  }

  async listIdeas(status = "inbox"): Promise<Idea[]> {
    return (await this.json<{ ideas: Idea[] }>("GET", `/v1/portal/inbox/ideas${qs({ status })}`)).ideas;
  }

  async captureIdea(line: string): Promise<string> {
    return (await this.json<{ receipt: string }>("POST", "/v1/portal/inbox/ideas", { line })).receipt;
  }

  ideaAction(path: string, action: IdeaActionKind, title?: string): Promise<IdeaActionResult> {
    return this.json<IdeaActionResult>("POST", "/v1/portal/inbox/ideas/action", { path, action, title });
  }

  async listCaptureAtoms(scope: "inbox" | "all" = "inbox"): Promise<CaptureAtom[]> {
    return (await this.json<{ captures: CaptureAtom[] }>("GET", `/v1/portal/inbox/captures${qs({ scope })}`))
      .captures;
  }

  async listCaptureCollections(): Promise<CaptureCollection[]> {
    return (await this.json<{ data: CaptureCollection[] }>("GET", "/v1/captures/collections")).data;
  }

  fileCapture(body: CaptureFileBody): Promise<Record<string, unknown>> {
    return this.json("POST", "/v1/captures/file", body);
  }

  // ── settings ────────────────────────────────────────────────────────────

  getSettings(): Promise<SettingsPayload> {
    return this.json<SettingsPayload>("GET", "/v1/portal/settings");
  }

  patchSettings(values: Record<string, unknown>): Promise<SettingsPayload> {
    return this.json<SettingsPayload>("PATCH", "/v1/portal/settings", values);
  }

  resetSetting(path: string): Promise<SettingsPayload> {
    return this.json<SettingsPayload>("DELETE", `/v1/portal/settings/${encodeURIComponent(path)}`);
  }

  patchCatalog(body: CatalogPatch): Promise<SettingsPayload> {
    return this.json<SettingsPayload>("PATCH", "/v1/portal/settings/catalog", body);
  }

  refreshCatalog(): Promise<SettingsPayload> {
    return this.json<SettingsPayload>("POST", "/v1/portal/settings/catalog/refresh");
  }

  settingsStatus(): Promise<SettingsStatus> {
    return this.json<SettingsStatus>("GET", "/v1/portal/settings/status");
  }

  settingsScheduler(): Promise<SchedulerDiagnostics> {
    return this.json<SchedulerDiagnostics>("GET", "/v1/portal/settings/scheduler");
  }

  settingsConfig(): Promise<ConfigDiagnostics> {
    return this.json<ConfigDiagnostics>("GET", "/v1/portal/settings/config");
  }

  settingsStorage(refresh = false): Promise<StorageHealth> {
    return this.json<StorageHealth>("GET", `/v1/portal/settings/storage${refresh ? "?refresh=true" : ""}`);
  }

  settingsAnalytics(range: AnalyticsRange, refresh = false): Promise<AnalyticsPayload> {
    const q = new URLSearchParams({ range });
    if (refresh) q.set("refresh", "true");
    return this.json<AnalyticsPayload>("GET", `/v1/portal/settings/analytics?${q}`);
  }

  settingsAnalyticsCalls(q: AnalyticsCallsQuery): Promise<{ kind: "llm" | "tool"; items: AnalyticsCall[] }> {
    const params = new URLSearchParams();
    for (const [k, v] of Object.entries(q)) if (v !== undefined && v !== null && v !== "") params.set(k, String(v));
    return this.json("GET", `/v1/portal/settings/analytics/calls?${params}`);
  }

  settingsBackups(): Promise<BackupsPayload> {
    return this.json<BackupsPayload>("GET", "/v1/portal/settings/backups");
  }

  startBackup(): Promise<{ started: boolean }> {
    return this.json<{ started: boolean }>("POST", "/v1/portal/settings/backups");
  }

  // ── browser extension ───────────────────────────────────────────────────

  extensionOverview(): Promise<ExtensionOverview> {
    return this.json<ExtensionOverview>("GET", "/v1/portal/extension");
  }

  async extensionDownload(browser: "chrome" | "firefox"): Promise<{ blob: Blob; filename: string }> {
    const resp = await this.raw("GET", `/v1/portal/extension/download${qs({ browser })}`);
    const cd = resp.headers.get("content-disposition") ?? "";
    const filename = /filename="?([^";]+)"?/.exec(cd)?.[1] ?? "pawn-capture.zip";
    return { blob: await resp.blob(), filename };
  }

  extensionReload(installId: string): Promise<{ ok: boolean }> {
    return this.json<{ ok: boolean }>("POST", `/v1/portal/extension/installs/${encodeURIComponent(installId)}/reload`);
  }

  extensionForget(installId: string): Promise<{ ok: boolean }> {
    return this.json<{ ok: boolean }>("DELETE", `/v1/portal/extension/installs/${encodeURIComponent(installId)}`);
  }

  // ── skills ──────────────────────────────────────────────────────────────

  listSkills(): Promise<SkillsPayload> {
    return this.json<SkillsPayload>("GET", "/v1/portal/skills");
  }

  createSkill(body: SkillBody): Promise<SkillRow> {
    return this.json<SkillRow>("POST", "/v1/portal/skills", body);
  }

  updateSkill(slug: string, body: SkillBody): Promise<SkillRow> {
    return this.json<SkillRow>("PUT", `/v1/portal/skills/${encodeURIComponent(slug)}`, body);
  }

  patchSkill(slug: string, body: { enabled?: boolean; auto_select?: boolean | null; autonomy?: SkillAutonomy }): Promise<SkillRow> {
    return this.json<SkillRow>("PATCH", `/v1/portal/skills/${encodeURIComponent(slug)}`, body);
  }

  approveSkill(slug: string, sha256: string): Promise<SkillRow> {
    return this.json<SkillRow>("POST", `/v1/portal/skills/${encodeURIComponent(slug)}/approve`, { sha256 });
  }

  deleteSkill(slug: string): Promise<{ deleted: string }> {
    return this.json<{ deleted: string }>("DELETE", `/v1/portal/skills/${encodeURIComponent(slug)}`);
  }

  installSkillTemplate(id: string): Promise<SkillRow> {
    return this.json<SkillRow>("POST", `/v1/portal/skills/templates/${encodeURIComponent(id)}`);
  }

  slashCommands(): Promise<SlashPayload> {
    return this.json<SlashPayload>("GET", "/v1/portal/slash");
  }

  getSkillProposal(slug: string): Promise<SkillProposal> {
    return this.json<SkillProposal>("GET", `/v1/portal/skills/proposals/${encodeURIComponent(slug)}`);
  }

  approveSkillProposal(slug: string, sha256: string): Promise<SkillRow> {
    return this.json<SkillRow>("POST", `/v1/portal/skills/proposals/${encodeURIComponent(slug)}/approve`, { sha256 });
  }

  rejectSkillProposal(slug: string): Promise<{ slug: string; rejected: boolean }> {
    return this.json<{ slug: string; rejected: boolean }>("POST", `/v1/portal/skills/proposals/${encodeURIComponent(slug)}/reject`);
  }

  undoLearned(id: string): Promise<LearnedFact> {
    return this.json<LearnedFact>("POST", `/v1/portal/me/changes/${encodeURIComponent(id)}/undo`);
  }

  ownSpace(): Promise<OwnSpace> {
    return this.json<OwnSpace>("GET", "/v1/portal/self");
  }

  resetOwnSpace(): Promise<{ archived: string | null }> {
    return this.json<{ archived: string | null }>("POST", "/v1/portal/self/reset");
  }

  approveWorkflow(slug: string, sha256: string): Promise<WorkflowRow> {
    return this.json<WorkflowRow>("POST", `/v1/portal/workflows/${encodeURIComponent(slug)}/approve`, { sha256 });
  }

  patchWorkflow(slug: string, body: { autonomy?: SkillAutonomy; runs_on?: string; approved?: false }): Promise<WorkflowRow> {
    return this.json<WorkflowRow>("PATCH", `/v1/portal/workflows/${encodeURIComponent(slug)}`, body);
  }

  getWorkflowAction(id: string): Promise<WorkflowAction> {
    return this.json<WorkflowAction>("GET", `/v1/portal/workflows/actions/${encodeURIComponent(id)}`);
  }

  resolveWorkflowAction(id: string, verb: "approve" | "reject"): Promise<WorkflowAction> {
    return this.json<WorkflowAction>("POST", `/v1/portal/workflows/actions/${encodeURIComponent(id)}/${verb}`);
  }

  recordWorkflow(body: { url: string; message?: string; device?: string; allow?: string }): Promise<DemoCommand> {
    return this.json<DemoCommand>("POST", "/v1/portal/workflows/record", body);
  }

  pickWorkflowArea(body: { tab?: string; url?: string; origins?: string[]; role: WorkflowSlot["role"]; prompt: string; device?: string }): Promise<DemoCommand> {
    return this.json<DemoCommand>("POST", "/v1/portal/workflows/pick", body);
  }

  closeWorkflowTab(body: { tab: string; device?: string }): Promise<DemoCommand> {
    return this.json<DemoCommand>("POST", "/v1/portal/workflows/close-tab", body);
  }

  workflowCommand(id: string): Promise<DemoCommandView> {
    return this.json<DemoCommandView>("GET", `/v1/portal/workflows/commands/${encodeURIComponent(id)}`);
  }

  draftWorkflow(body: { recording?: unknown; url?: string; name?: string; uses?: RecordedUse[]; param_names?: Record<number, string>; marks?: WorkflowMark[] }): Promise<WorkflowDraft> {
    return this.json<WorkflowDraft>("POST", "/v1/portal/workflows/draft", body);
  }

  createWorkflow(body: WorkflowBody): Promise<WorkflowRow> {
    return this.json<WorkflowRow>("POST", "/v1/portal/workflows", body);
  }

  saveWorkflow(slug: string, body: WorkflowBody): Promise<WorkflowRow> {
    return this.json<WorkflowRow>("PUT", `/v1/portal/workflows/${encodeURIComponent(slug)}`, body);
  }

  deleteWorkflow(slug: string): Promise<{ deleted: string }> {
    return this.json<{ deleted: string }>("DELETE", `/v1/portal/workflows/${encodeURIComponent(slug)}`);
  }

  dryRunWorkflow(slug: string, params: Record<string, string>, device?: string): Promise<WorkflowAction & { text: string }> {
    return this.json<WorkflowAction & { text: string }>("POST", `/v1/portal/workflows/${encodeURIComponent(slug)}/dry-run`, { params, device });
  }

  workflowSkill(slug: string, body: { slash?: string; title?: string; description?: string }): Promise<SkillRow> {
    return this.json<SkillRow>("POST", `/v1/portal/workflows/${encodeURIComponent(slug)}/skill`, body);
  }

  // ── sessions / day / speakers ───────────────────────────────────────────

  listSessions(params: ListSessionsParams = {}): Promise<SessionsPage> {
    return this.json<SessionsPage>("GET", `/v1/sessions${qs({ ...params })}`);
  }

  getSession(id: string): Promise<SessionDetail> {
    return this.json<SessionDetail>("GET", `/v1/sessions/${encodeURIComponent(id)}`);
  }

  sessionTranscript(id: string, words = false): Promise<SessionTranscript> {
    return this.json<SessionTranscript>(
      "GET",
      `/v1/sessions/${encodeURIComponent(id)}/transcript${qs({ words: words ? 1 : undefined })}`,
    );
  }

  sessionAudioUrl(id: string): Promise<SessionAudioUrls> {
    return this.json<SessionAudioUrls>("POST", `/v1/sessions/${encodeURIComponent(id)}/audio-url`);
  }

  async sessionAudio(id: string, index: number, range?: string): Promise<Response> {
    const headers = this.headers(false);
    if (range) headers.Range = range;
    const resp = await fetch(
      `${this.base}/v1/sessions/${encodeURIComponent(id)}/audio/${index}`,
      { headers },
    );
    if (resp.status === 401) this.onUnauthorized();
    if (resp.status !== 200 && resp.status !== 206) {
      throw new HttpError(resp.status, await errorDetail(resp.clone()));
    }
    return resp;
  }

  createSpeaker(displayName: string): Promise<GallerySpeaker> {
    return this.json<GallerySpeaker>("POST", "/v1/speakers", { display_name: displayName });
  }

  enrollSession(id: string, body: SessionEnrollBody): Promise<Record<string, unknown>> {
    return this.json("POST", `/v1/sessions/${encodeURIComponent(id)}/enroll`, body);
  }

  reidentifySession(id: string): Promise<Record<string, unknown>> {
    return this.json("POST", `/v1/sessions/${encodeURIComponent(id)}/reidentify`);
  }

  relabelSession(id: string, body: { from: string; to: string }): Promise<Record<string, unknown>> {
    return this.json("POST", `/v1/sessions/${encodeURIComponent(id)}/relabel`, body);
  }

  reprocessSession(id: string, body: SessionReprocessBody): Promise<Record<string, unknown>> {
    return this.json("POST", `/v1/sessions/${encodeURIComponent(id)}/reprocess`, body);
  }

  ignoreSessionSpeaker(id: string, body: { from: string; ignore?: boolean }): Promise<Record<string, unknown>> {
    return this.json("POST", `/v1/sessions/${encodeURIComponent(id)}/ignore`, body);
  }

  setSessionTrained(id: string, trained = true): Promise<Record<string, unknown>> {
    return this.json("POST", `/v1/sessions/${encodeURIComponent(id)}/speakers-trained`, { trained });
  }

  extractSession(id: string, body: { items?: boolean; people?: boolean } = {}): Promise<SessionExtractResult> {
    return this.json("POST", `/v1/sessions/${encodeURIComponent(id)}/extract`, body);
  }

  reidentifySessions(body: BulkReidentifyBody = {}): Promise<{ job_id: string }> {
    return this.json("POST", "/v1/sessions/reidentify", body);
  }

  renameSession(id: string, title: string | null): Promise<SessionTrashState> {
    return this.json("PATCH", `/v1/sessions/${encodeURIComponent(id)}`, { title });
  }

  trashSession(id: string): Promise<SessionTrashState> {
    return this.json("DELETE", `/v1/sessions/${encodeURIComponent(id)}`);
  }

  trashSessions(ids: string[]): Promise<{ trashed: string[]; errors: Record<string, string> }> {
    return this.json("POST", "/v1/sessions/trash", { session_ids: ids });
  }

  restoreSession(id: string): Promise<SessionTrashState> {
    return this.json("POST", `/v1/sessions/${encodeURIComponent(id)}/restore`);
  }

  listSessionTrash(): Promise<SessionTrashPage> {
    return this.json("GET", "/v1/sessions/trash");
  }

  purgeSession(id: string, confirm: string): Promise<SessionPurgeResult> {
    return this.json(
      "DELETE",
      `/v1/sessions/${encodeURIComponent(id)}/purge${qs({ confirm })}`,
    );
  }

  emptySessionTrash(): Promise<{ purged: string[]; failed: Record<string, string> }> {
    return this.json("POST", "/v1/sessions/trash/empty", { confirm: "empty" });
  }

  plannerDay(date = ""): Promise<PlannerDay> {
    return this.json<PlannerDay>("GET", `/v1/planner/day${qs({ date })}`);
  }

  plannerRange(from: string, to: string): Promise<PlannerRange> {
    return this.json<PlannerRange>("GET", `/v1/planner/range${qs({ from, to })}`);
  }

  async createCheck(text: string, date?: string): Promise<InboxItem> {
    return (await this.json<{ item: InboxItem }>("POST", "/v1/planner/checks", { text, date })).item;
  }

  async listPlannerEvents(from = "", to = ""): Promise<PlannerEvent[]> {
    const body = await this.json<{ data: PlannerEvent[] }>("GET", `/v1/planner/events${qs({ from, to })}`);
    return body.data ?? [];
  }

  upsertPlannerEvent(body: PlannerEventCreate): Promise<PlannerEvent> {
    return this.json<PlannerEvent>("POST", "/v1/planner/events", body);
  }

  patchPlannerEvent(id: string, body: PlannerEventPatch): Promise<PlannerEvent> {
    return this.json<PlannerEvent>("PATCH", `/v1/planner/events/${encodeURIComponent(id)}`, body);
  }

  linkPlannerEvent(id: string, sessionId: string | null): Promise<PlannerEvent> {
    return this.json<PlannerEvent>("POST", `/v1/planner/events/${encodeURIComponent(id)}/link`, {
      session_id: sessionId,
    });
  }

  deletePlannerEvent(id: string): Promise<{ deleted: boolean }> {
    return this.json("DELETE", `/v1/planner/events/${encodeURIComponent(id)}`);
  }

  prepPlannerEvent(id: string): Promise<Job> {
    return this.json<Job>("POST", `/v1/planner/events/${encodeURIComponent(id)}/prep`);
  }

  listDrops(date = "", days = 1, reminders = false): Promise<DropsTimeline> {
    return this.json<DropsTimeline>(
      "GET",
      `/v1/portal/drops${qs({ date, days, reminders: reminders ? "true" : "" })}`,
    );
  }

  doneDrop(id: string): Promise<Drop> {
    return this.json<Drop>("POST", `/v1/portal/drops/${encodeURIComponent(id)}/done`);
  }

  snoozeDrop(id: string, body: { minutes?: number; remind_at?: string }): Promise<Drop> {
    return this.json<Drop>("POST", `/v1/portal/drops/${encodeURIComponent(id)}/snooze`, body);
  }

  async createDrop(body: DropCreate): Promise<DropReceipt> {
    const res = await this.json<{ receipt: DropReceipt }>("POST", "/v1/portal/drops", body);
    return res.receipt;
  }

  patchDrop(id: string, body: DropPatch): Promise<Drop> {
    return this.json<Drop>("PATCH", `/v1/portal/drops/${encodeURIComponent(id)}`, body);
  }

  deleteDrop(id: string): Promise<{ deleted: string }> {
    return this.json("DELETE", `/v1/portal/drops/${encodeURIComponent(id)}`);
  }

  acceptDrop(id: string): Promise<Drop> {
    return this.json<Drop>("POST", `/v1/portal/drops/${encodeURIComponent(id)}/accept`);
  }

  rejectDrop(id: string): Promise<Drop> {
    return this.json<Drop>("POST", `/v1/portal/drops/${encodeURIComponent(id)}/reject`);
  }

  promoteDrop(id: string): Promise<{ promoted: string }> {
    return this.json("POST", `/v1/portal/drops/${encodeURIComponent(id)}/promote`);
  }

  async listWebNotes(params: { q?: string; limit?: number } = {}): Promise<WebNote[]> {
    const res = await this.json<{ notes: WebNote[] }>("GET", `/v1/web/notes${qs({ ...params })}`);
    return res.notes;
  }

  listShares(): Promise<ShareList> {
    return this.json("GET", "/v1/portal/shares");
  }

  createShare(body: ShareCreate): Promise<ShareLink> {
    return this.json("POST", "/v1/portal/shares", body);
  }

  previewShare(body: ShareSource): Promise<{ doc: ShareDoc; warnings: string[] }> {
    return this.json("POST", "/v1/portal/shares/preview", body);
  }

  patchShare(id: string, body: SharePatch): Promise<{ share: Share; password: string | null }> {
    return this.json("PATCH", `/v1/portal/shares/${encodeURIComponent(id)}`, body);
  }

  reissueShare(id: string): Promise<ShareLink> {
    return this.json("POST", `/v1/portal/shares/${encodeURIComponent(id)}/reissue`);
  }

  revokeShare(id: string): Promise<{ share: Share }> {
    return this.json("DELETE", `/v1/portal/shares/${encodeURIComponent(id)}`);
  }

  revokeAllShares(): Promise<{ revoked: number }> {
    return this.json("POST", "/v1/portal/shares/revoke-all");
  }

  async shareAccess(id: string): Promise<ShareAccess[]> {
    const res = await this.json<{ access: ShareAccess[] }>("GET", `/v1/portal/shares/${encodeURIComponent(id)}/access`);
    return res.access;
  }

  async listTrailVisits(params: TrailRange & { q?: string; limit?: number } = {}): Promise<TrailVisit[]> {
    const res = await this.json<{ visits: TrailVisit[] }>("GET", `/v1/web/visits${qs({ ...params })}`);
    return res.visits;
  }

  async searchTrail(q: string, params: TrailRange & { limit?: number } = {}): Promise<TrailPage[]> {
    const res = await this.json<{ pages: TrailPage[] }>("GET", `/v1/web/search${qs({ q, ...params })}`);
    return res.pages;
  }

  getTrailPage(id: string): Promise<TrailPageDetail> {
    return this.json<TrailPageDetail>("GET", `/v1/web/pages/${encodeURIComponent(id)}`);
  }

  async deleteTrailPage(id: string): Promise<void> {
    await this.raw("DELETE", `/v1/web/pages/${encodeURIComponent(id)}`);
  }

  forgetTrail(body: { domain?: string; from?: string; to?: string }): Promise<{ visits: number; pages: number }> {
    return this.json("POST", "/v1/web/forget", body);
  }

  trailConfig(): Promise<TrailConfig> {
    return this.json<TrailConfig>("GET", "/v1/web/trail/config");
  }

  patchWebNote(id: string, body: WebNotePatch): Promise<WebNote> {
    return this.json<WebNote>("PATCH", `/v1/web/notes/${encodeURIComponent(id)}`, body);
  }

  async deleteWebNote(id: string): Promise<void> {
    await this.raw("DELETE", `/v1/web/notes/${encodeURIComponent(id)}`);
  }

  async listSpeakers(params: { q?: string; include_inactive?: boolean } = {}): Promise<SpeakerSummary[]> {
    const body = await this.json<{ data: SpeakerSummary[] }>("GET", `/v1/speakers${qs({ ...params })}`);
    return body.data ?? [];
  }

  getSpeaker(id: string): Promise<SpeakerDetail> {
    return this.json<SpeakerDetail>("GET", `/v1/speakers/${encodeURIComponent(id)}`);
  }

  patchSpeaker(
    id: string,
    body: SpeakerPatch,
  ): Promise<SpeakerDetail & { referenced_sessions?: number; job_id?: string | null }> {
    return this.json("PATCH", `/v1/speakers/${encodeURIComponent(id)}`, body);
  }

  deactivateSpeaker(id: string): Promise<SpeakerSummary> {
    return this.json<SpeakerSummary>("DELETE", `/v1/speakers/${encodeURIComponent(id)}`);
  }

  async deleteEnrollment(speakerId: string, enrollmentId: string): Promise<void> {
    await this.raw(
      "DELETE",
      `/v1/speakers/${encodeURIComponent(speakerId)}/enrollments/${encodeURIComponent(enrollmentId)}`,
    );
  }

  mergeSpeakers(id: string, into: string, reidentify = false): Promise<SpeakerMergeResult> {
    return this.json("POST", `/v1/speakers/${encodeURIComponent(id)}/merge`, { into, reidentify });
  }

  ensureSpeakerNote(id: string): Promise<SpeakerPeopleResult> {
    return this.json("POST", `/v1/speakers/${encodeURIComponent(id)}/people`);
  }

  assistantsOverview(): Promise<AssistantsOverview> {
    return this.json<AssistantsOverview>("GET", "/v1/portal/assistants");
  }

  browserStatus(profile: BrowserProfile = "server"): Promise<BrowserStatus> {
    return this.json<BrowserStatus>("GET", `/v1/portal/browser/status?profile=${profile}`);
  }

  async browserDownloads(): Promise<BrowserDownload[]> {
    return (await this.json<{ items: BrowserDownload[] }>("GET", "/v1/portal/browser/downloads")).items;
  }

  downloadToLibrary(id: string, title = ""): Promise<{ item: LibraryItem; created: boolean }> {
    return this.json("POST", `/v1/portal/browser/downloads/${encodeURIComponent(id)}/library`, { title });
  }

  downloadToVault(id: string, folder: string, name = ""): Promise<{ key: string; size: number }> {
    return this.json("POST", `/v1/portal/browser/downloads/${encodeURIComponent(id)}/vault`, { folder, name });
  }

  async discardDownload(id: string): Promise<void> {
    await this.raw("DELETE", `/v1/portal/browser/downloads/${encodeURIComponent(id)}`);
  }

  registerAssistant(name: string, kind: AssistantKind): Promise<AssistantRegistration> {
    return this.json("POST", "/v1/devices/register", { name, kind });
  }

  readerPairCode(): Promise<ReaderPairCode> {
    return this.json<ReaderPairCode>("POST", "/v1/portal/reader/pair-code");
  }

  /** The handwriting of an annotation (PNG), or null when it has none. */
  async annotationInk(id: string): Promise<Blob | null> {
    try {
      return await (await this.raw("GET", `/v1/portal/annotations/${encodeURIComponent(id)}/ink`)).blob();
    } catch (e) {
      if ((e as { status?: number }).status === 410) return null;
      throw e;
    }
  }

  renameAssistant(id: string, name: string): Promise<AssistantSummary> {
    return this.json("PUT", `/v1/devices/${encodeURIComponent(id)}`, { name });
  }

  revokeAssistant(id: string): Promise<{ deleted: string; events_removed: number }> {
    return this.json("DELETE", `/v1/devices/${encodeURIComponent(id)}`);
  }

  runAssistantCommand(id: string, tool: string, args: Record<string, string>): Promise<AssistantCommandResult> {
    return this.json("POST", `/v1/devices/${encodeURIComponent(id)}/commands`, { tool, args, timeout_s: 30 });
  }

  async assistantCommands(id: string, limit = 50): Promise<AssistantCommand[]> {
    const body = await this.json<{ commands: AssistantCommand[] }>(
      "GET",
      `/v1/portal/assistants/${encodeURIComponent(id)}/commands${qs({ limit })}`,
    );
    return body.commands ?? [];
  }

  devicePlaces(id: string, opts: { from?: string | null; to?: string | null; trace?: boolean } = {}): Promise<PlacesView> {
    return this.json<PlacesView>(
      "GET",
      `/v1/devices/${encodeURIComponent(id)}/places${qs({ from: opts.from, to: opts.to, trace: opts.trace })}`,
    );
  }

  publishWakeModel(file: File, opts: { version?: string; notes?: string } = {}): Promise<WakeModel> {
    const form = new FormData();
    form.append("file", file, file.name);
    if (opts.version) form.append("version", opts.version);
    if (opts.notes) form.append("notes", opts.notes);
    return this.json("POST", "/v1/assistants/wake/models", form);
  }

  activateWakeModel(version: string): Promise<WakeModel> {
    return this.json("POST", `/v1/assistants/wake/models/${encodeURIComponent(version)}/activate`);
  }

  brainmap(board: string, params: BrainGraphParams = {}): Promise<BrainGraph> {
    return this.json<BrainGraph>("GET", `/v1/portal/brainmaps/${encodeURIComponent(board)}${qs({ ...params })}`);
  }

  brainmapSpill(board: string, subjectId: string): Promise<{ nodes: BrainNode[]; edges: BrainEdge[] }> {
    return this.json(
      "GET",
      `/v1/portal/brainmaps/${encodeURIComponent(board)}/spill/${encodeURIComponent(subjectId)}`,
    );
  }

  brainmapTie(board: string, from: string, to: string, role: string): Promise<BrainTieResult> {
    return this.json<BrainTieResult>("POST", `/v1/portal/brainmaps/${encodeURIComponent(board)}/strings`, {
      from,
      to,
      role,
    });
  }

  brainmapCut(board: string, edgeId: string): Promise<{ receipt: string }> {
    return this.json(
      "DELETE",
      `/v1/portal/brainmaps/${encodeURIComponent(board)}/strings/${encodeURIComponent(edgeId)}`,
    );
  }

  brainmapSuggestion(
    board: string,
    id: string,
    verdict: "confirm" | "snip",
  ): Promise<{ edge?: BrainEdge | null; receipt: string }> {
    return this.json(
      "POST",
      `/v1/portal/brainmaps/${encodeURIComponent(board)}/suggestions/${encodeURIComponent(id)}`,
      { verdict },
    );
  }

  brainmapLasso(board: string, body: BrainLassoBody): Promise<BrainLassoResult> {
    return this.json<BrainLassoResult>("POST", `/v1/portal/brainmaps/${encodeURIComponent(board)}/lasso`, body);
  }

  getBrainmapLayout(board: string): Promise<BrainLayout> {
    return this.json<BrainLayout>("GET", `/v1/portal/brainmaps/${encodeURIComponent(board)}/layout`);
  }

  putBrainmapLayout(board: string, layout: BrainLayout): Promise<BrainLayout> {
    return this.json<BrainLayout>("PUT", `/v1/portal/brainmaps/${encodeURIComponent(board)}/layout`, layout);
  }

  async listBoards(archived = false): Promise<Board[]> {
    const res = await this.json<{ boards: Board[] }>("GET", `/v1/portal/boards${qs({ archived: archived || undefined })}`);
    return res.boards;
  }

  createBoard(body: BoardCreate): Promise<Board> {
    return this.json<Board>("POST", "/v1/portal/boards", body);
  }

  getBoard(name: string): Promise<Board> {
    return this.json<Board>("GET", `/v1/portal/boards/${encodeURIComponent(name)}`);
  }

  patchBoard(name: string, patch: BoardPatch): Promise<Board> {
    return this.json<Board>("PATCH", `/v1/portal/boards/${encodeURIComponent(name)}`, patch);
  }

  deleteBoard(name: string): Promise<{ deleted: string }> {
    return this.json("DELETE", `/v1/portal/boards/${encodeURIComponent(name)}`);
  }

  pinToBoard(name: string, nodeIds: string[], place = false): Promise<Board> {
    return this.json<Board>("POST", `/v1/portal/boards/${encodeURIComponent(name)}/pins`, {
      node_ids: nodeIds,
      ...(place ? { place: true } : {}),
    });
  }

  sortBoardTray(name: string, nodeIds: string[], to: "place" | "discard" | "tray", why?: string): Promise<Board> {
    return this.json<Board>("POST", `/v1/portal/boards/${encodeURIComponent(name)}/tray`, {
      node_ids: nodeIds,
      to,
      ...(why ? { why } : {}),
    });
  }

  boardTray(name: string, state: "tray" | "discarded" = "tray"): Promise<{ cards: TrayCard[] }> {
    return this.json("GET", `/v1/portal/boards/${encodeURIComponent(name)}/tray?state=${state}`);
  }

  boardLog(
    name: string,
    params: { limit?: number; before?: string; actor?: string; target?: string } = {},
  ): Promise<{ entries: BoardLogEntry[] }> {
    const q = new URLSearchParams();
    for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== "") q.set(k, String(v));
    const qs = q.toString();
    return this.json("GET", `/v1/portal/boards/${encodeURIComponent(name)}/log${qs ? `?${qs}` : ""}`);
  }

  undoBoardLog(name: string, id: string): Promise<{ receipt: string; entry: BoardLogEntry }> {
    return this.json("POST", `/v1/portal/boards/${encodeURIComponent(name)}/log/${encodeURIComponent(id)}/undo`);
  }

  removeFromBoard(name: string, nodeIds: string[]): Promise<Board> {
    return this.json<Board>("POST", `/v1/portal/boards/${encodeURIComponent(name)}/remove`, { node_ids: nodeIds });
  }

  boardSeen(name: string): Promise<Board> {
    return this.json<Board>("POST", `/v1/portal/boards/${encodeURIComponent(name)}/seen`);
  }

  setBoardQuestion(name: string, question: string): Promise<Board> {
    return this.json<Board>("POST", `/v1/portal/boards/${encodeURIComponent(name)}/question`, { question });
  }

  addBoardClaim(name: string, title: string): Promise<{ claim: BrainNode; board: Board }> {
    return this.json("POST", `/v1/portal/boards/${encodeURIComponent(name)}/claims`, { title });
  }

  startBoardShift(name: string): Promise<BoardShift> {
    return this.json("POST", `/v1/portal/boards/${encodeURIComponent(name)}/shifts`);
  }

  boardShifts(name: string, limit = 20): Promise<{ shifts: BoardShift[]; running: boolean }> {
    return this.json("GET", `/v1/portal/boards/${encodeURIComponent(name)}/shifts?limit=${limit}`);
  }

  stopBoardShift(name: string): Promise<BoardShift> {
    return this.json("POST", `/v1/portal/boards/${encodeURIComponent(name)}/shifts/stop`);
  }

  undoBoardShift(name: string, id: string): Promise<{ undone: number; kept: string[]; shift: BoardShift }> {
    return this.json(
      "POST",
      `/v1/portal/boards/${encodeURIComponent(name)}/shifts/${encodeURIComponent(id)}/undo`,
    );
  }

  reopenBoard(name: string): Promise<Board> {
    return this.json<Board>("POST", `/v1/portal/boards/${encodeURIComponent(name)}/reopen`);
  }

  boardReads(name: string, shiftId?: string): Promise<{ reads: BoardRead[]; hosts: string[] }> {
    const q = shiftId ? `?shift_id=${encodeURIComponent(shiftId)}` : "";
    return this.json("GET", `/v1/portal/boards/${encodeURIComponent(name)}/reads${q}`);
  }

  setBoardSources(name: string, sources: BoardSources): Promise<Board> {
    return this.json<Board>("PUT", `/v1/portal/boards/${encodeURIComponent(name)}/sources`, sources);
  }

  denyBoardSource(name: string, site: string): Promise<Board> {
    return this.json<Board>("POST", `/v1/portal/boards/${encodeURIComponent(name)}/sources/deny`, { site });
  }

  allowOnlyBoardSources(name: string): Promise<Board> {
    return this.json<Board>("POST", `/v1/portal/boards/${encodeURIComponent(name)}/sources/allow-only`);
  }

  boardWall(): Promise<BoardWall> {
    return this.json<BoardWall>("GET", "/v1/portal/boards/wall");
  }

  boardChat(name: string): Promise<Chat> {
    return this.json<Chat>("POST", `/v1/portal/boards/${encodeURIComponent(name)}/chat`);
  }

  decideBoardProposal(
    name: string,
    id: string,
    verdict: "accept" | "reject",
  ): Promise<{ receipt: string; proposal: BoardProposal }> {
    return this.json(
      "POST",
      `/v1/portal/boards/${encodeURIComponent(name)}/proposals/${encodeURIComponent(id)}`,
      { verdict },
    );
  }

  emergenceSubject(id: string): Promise<EmergenceSubjectDetail> {
    return this.json<EmergenceSubjectDetail>("GET", `/v1/emergence/subjects/${encodeURIComponent(id)}`);
  }

  emergenceStatus(id: string, status: EmergenceStatus): Promise<{ subject: EmergenceSubject }> {
    return this.json("POST", `/v1/emergence/subjects/${encodeURIComponent(id)}/status`, {
      status,
      surface: "brainmap",
    });
  }

  emergenceCouncil(id: string): Promise<{ started: string }> {
    return this.json("POST", `/v1/emergence/subjects/${encodeURIComponent(id)}/council`);
  }

  qualityIssues(): Promise<{ data: QualityIssue[]; unseen: number }> {
    return this.json("GET", "/v1/portal/quality/issues");
  }

  qualityIssue(id: string): Promise<QualityIssueDetail> {
    return this.json("GET", `/v1/portal/quality/issues/${encodeURIComponent(id)}`);
  }

  openQualityIssue(id: string): Promise<{ chat_id: string }> {
    return this.json("POST", `/v1/portal/quality/issues/${encodeURIComponent(id)}/open`);
  }

  setQualityStatus(id: string, status: QualityStatus): Promise<QualityIssue> {
    return this.json("POST", `/v1/portal/quality/issues/${encodeURIComponent(id)}/status`, { status });
  }

  mergeQualityIssue(id: string, into: string): Promise<QualityIssue> {
    return this.json("POST", `/v1/portal/quality/issues/${encodeURIComponent(id)}/merge`, { into });
  }

  async qualityBrief(id: string): Promise<string> {
    const body = await this.json<{ markdown: string }>(
      "GET",
      `/v1/portal/quality/issues/${encodeURIComponent(id)}/brief`,
    );
    return body.markdown;
  }

  flagAnswer(
    messageId: string,
    body: { reason?: FlagReason | null; note?: string | null; surface?: "portal" | "slash" } = {},
  ): Promise<AnswerFlag> {
    return this.json("POST", "/v1/portal/quality/flags", { message_id: messageId, ...body });
  }

  async unflagAnswer(messageId: string): Promise<AnswerFlag | null> {
    const body = await this.json<{ mark: AnswerFlag | null }>(
      "DELETE",
      `/v1/portal/quality/flags/${encodeURIComponent(messageId)}`,
    );
    return body.mark;
  }

  async chatResources(id: string): Promise<ChatResource[]> {
    const body = await this.json<{ data: ChatResource[] }>(
      "GET",
      `/v1/portal/chats/${encodeURIComponent(id)}/resources`,
    );
    return body.data;
  }

  async chatMessagesSince(id: string, afterSeq: number): Promise<Message[]> {
    const body = await this.json<{ data: Message[] }>(
      "GET",
      `/v1/portal/chats/${encodeURIComponent(id)}/messages${qs({ after_seq: afterSeq })}`,
    );
    return body.data;
  }

  async listPulses(status?: string): Promise<PulseRow[]> {
    const body = await this.json<{ data: PulseRow[] }>("GET", `/v1/portal/pulses${qs({ status })}`);
    return body.data;
  }

  getPulse(id: string): Promise<PulseDetail> {
    return this.json<PulseDetail>("GET", `/v1/portal/pulses/${encodeURIComponent(id)}`);
  }

  pulseAction(id: string, action: "pause" | "resume" | "run" | "approve" | "reject"): Promise<unknown> {
    return this.json("POST", `/v1/portal/pulses/${encodeURIComponent(id)}/${action}`);
  }

  async deletePulse(id: string): Promise<void> {
    await this.json("DELETE", `/v1/portal/pulses/${encodeURIComponent(id)}`);
  }

  undoPulseEvent(eventId: string): Promise<Pulse> {
    return this.json<Pulse>("POST", `/v1/portal/pulses/events/${encodeURIComponent(eventId)}/undo`);
  }

  pulseChat(id: string): Promise<{ chat_id: string; created: boolean; pulse: Pulse }> {
    return this.json("POST", `/v1/portal/pulses/${encodeURIComponent(id)}/chat`);
  }

  pulseEntries(
    id: string,
    opts: { status?: PulseEntryStatus; q?: string; since?: string; limit?: number } = {},
  ): Promise<PulseEntries> {
    return this.json<PulseEntries>(
      "GET",
      `/v1/portal/pulses/${encodeURIComponent(id)}/entries${qs({ ...opts })}`,
    );
  }

  markPulseEntries(id: string, action: PulseMark, keys: string[] | null = null): Promise<{ changed: number; unread: number }> {
    return this.json("POST", `/v1/portal/pulses/${encodeURIComponent(id)}/entries/mark`, { action, keys });
  }

  subscribePulse(id: string, body: PulseSubscribe): Promise<{ subscription: PulseSubscription }> {
    return this.json("POST", `/v1/portal/pulses/${encodeURIComponent(id)}/subscriptions`, body);
  }

  unsubscribePulse(subId: string): Promise<{ subscription: PulseSubscription }> {
    return this.json("DELETE", `/v1/portal/pulses/subscriptions/${encodeURIComponent(subId)}`);
  }

  pulseEvent(eventId: string): Promise<PulseEvent> {
    return this.json<PulseEvent>("GET", `/v1/portal/pulses/events/${encodeURIComponent(eventId)}`);
  }

  async pulseSeries(id: string): Promise<PulseRun[]> {
    const body = await this.json<{ data: PulseRun[] }>("GET", `/v1/portal/pulses/${encodeURIComponent(id)}/series`);
    return body.data;
  }

  setPulseDisplay(id: string, display: PulseDisplay): Promise<{ pulse: Pulse; event: PulseEvent | null }> {
    return this.json("PATCH", `/v1/portal/pulses/${encodeURIComponent(id)}/display`, { display });
  }

  getJob(id: string): Promise<Job> {
    return this.json<Job>("GET", `/v1/jobs/${encodeURIComponent(id)}`);
  }

  jobEvents(onJob: (job: Job) => void, signal?: AbortSignal): Promise<void> {
    return this.streamFetch(
      "/v1/jobs/events",
      undefined,
      (ev) => {
        if (ev.event !== "job") return;
        try {
          onJob(JSON.parse(ev.data) as Job);
        } catch {
          /* keep-alive or a non-json frame */
        }
      },
      signal,
    );
  }
}
