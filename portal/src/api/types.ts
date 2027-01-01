// Response shapes of /v1/portal/* (pawn_server/core/portal_api.py) and the
// existing /v1/pawn/models and /v1/vault/events routes.

import type { TextAnchor } from "@/lib/anchoring";
export type { TextAnchor } from "@/lib/anchoring";

export type ChatSort = "updated" | "created" | "name" | "tag";
export type SortOrder = "asc" | "desc";

export interface ChatOrigin {
  kind: string;
  ref: string;
  quote?: string;
  anchor?: unknown;
  /** Promoted side chats keep the origin as a link but lose badge + nesting. */
  promoted?: boolean;
  /** Source chat when the origin is a message. */
  chat_id?: string;
  /** The annotation this side chat was asked from. */
  annotation_id?: string;
  /** Transcript offset in seconds, when the ask started from a turn. */
  t?: number;
  /** A board made from this chat: the chat is that board's chat. */
  board?: string;
  /** Web page side chats (kind `web`): the saved library item, when there is one. */
  library_id?: string;
  /** Web page side chats: the page title (browser companion Ask). */
  title?: string;
  /** Side chats about a book: the chapter. */
  part?: number;
}

export interface Chat {
  id: string;
  conversation_key: string;
  title: string;
  folder_id: string | null;
  position: number;
  tags: string[];
  pinned: boolean;
  archived: boolean;
  parent_chat_id: string | null;
  fork_from_message_id: string | null;
  origin: ChatOrigin | null;
  /** The background model may still rename / retag it (until the user edits). */
  title_auto?: boolean;
  tags_auto?: boolean;
  last_message_at: string | null;
  created_at: string | null;
  updated_at: string | null;
  message_count?: number;
}

export interface MessageContext {
  written_files?: string[];
  notes?: string[];
  selection?: string;
  active_note?: string;
  images?: { filename: string; media_type: string; role: string; path?: string }[];
  origin?: ChatOrigin;
  [key: string]: unknown;
}

export interface Message {
  id: string;
  chat_id: string;
  seq: number;
  role: "user" | "assistant" | string;
  content: string;
  context: MessageContext;
  run_id: string | null;
  model: string | null;
  created_at: string | null;
  /** Hidden by "/archive <date>"; only sent with include_archived. */
  archived?: boolean;
  /** Flagged by the user, or caught by a quality check. */
  flag?: AnswerFlag | null;
}

export type FlagReason = "broken" | "wrong" | "undone" | "tool" | "other";

/** The mark on a bad answer (docs/QUALITY.md). */
export interface AnswerFlag {
  issue_id: string;
  chat_id: string;
  /** False: only an automatic check found it. */
  by_user: boolean;
  reason: FlagReason | null;
  note: string | null;
}

export type QualityStatus = "open" | "fixed" | "dismissed";

/** One kind of failure, however often it happened; its chat is a System chat. */
export interface QualityIssue {
  id: string;
  /** Short name, for example F-3A9C. */
  code: string;
  chat_id: string;
  /** The check that found it, or "user". */
  check: string;
  title: string;
  status: QualityStatus;
  count: number;
  models: string[];
  regressed: boolean;
  unseen: boolean;
  first_seen: string | null;
  last_seen: string | null;
}

export interface QualityStep {
  kind: string;
  raw?: string;
  nudge?: string;
  calls?: { tool: string; input: string; output: string; returncode: number | null }[];
}

export interface QualityTurn {
  run_id: string;
  source: string;
  model: string;
  skill: string | null;
  prompt: string | null;
  answer: string | null;
  stopped: string | null;
  error: string | null;
  steps: QualityStep[];
  info: Record<string, unknown>;
  created_at: string | null;
}

export interface QualityHit {
  run_id: string | null;
  message_id: string | null;
  reason: FlagReason | null;
  note: string | null;
  flagged: boolean;
  at: string | null;
  turn: QualityTurn | null;
  source_chat: { id: string; title: string } | null;
}

export interface QualityIssueDetail extends QualityIssue {
  hits: QualityHit[];
}

export interface ChatArchiveState {
  /** Messages hidden by "/archive" (still searchable). */
  archived_messages?: number;
  /** Newest archived message's time. */
  archived_until?: string | null;
}

export interface ChatDetail extends Chat, ChatArchiveState {
  messages: Message[];
  side_chats: Chat[];
  /** Live pulses this chat started (the panel polls for their cards). */
  pulse_count?: number;
  /** A turn is still running on the server; its answer is not stored yet. */
  answering?: boolean;
  /** Vault files this chat's turns wrote and that still exist. */
  resource_count?: number;
}

/** A vault file a chat's turns wrote (the Resources dock). */
export interface ChatResource {
  key: string;
  title: string;
  kind: "note" | "pdf" | "image" | "audio" | "base" | "canvas" | "data" | "doc" | "file" | string;
  /** How many times the chat wrote it. */
  count: number;
  first_at: string | null;
  last_at: string | null;
  /** Deleted (or moved away and gone) since. */
  deleted: boolean;
  /** First answer that wrote it (jump-to). */
  message_id: string | null;
}

export interface ChatListParams {
  q?: string;
  tag?: string;
  folder_id?: string;
  unfiled?: boolean;
  pinned?: boolean;
  archived?: boolean;
  /** Side chats spawned from this ref (message id, file key, …). */
  origin_ref?: string;
  sort?: ChatSort;
  order?: SortOrder;
}

export interface ChatCreate {
  title?: string;
  folder_id?: string | null;
  tags?: string[];
  parent_chat_id?: string | null;
  origin?: ChatOrigin | null;
}

export interface ChatPatch {
  title?: string;
  folder_id?: string;
  position?: number;
  tags?: string[];
  pinned?: boolean;
  archived?: boolean;
  /** Move to Unfiled (a null folder_id means "unchanged"). */
  unfile?: boolean;
  /** Side chats only: promote to a normal chat (or undo). */
  promoted?: boolean;
}

export interface Fork extends Chat {
  sallm_seeded?: number;
}

export interface ClipCreate {
  chat_id?: string | null;
  message_ids?: string[];
  title?: string;
  tags?: string[];
  /** Explicit body (a selection); otherwise built from the messages. */
  content_md?: string;
}

export interface ClipPatch {
  title?: string;
  tags?: string[];
  content_md?: string;
}

export interface Folder {
  id: string;
  parent_id: string | null;
  name: string;
  position: number;
  created_at: string | null;
  updated_at: string | null;
}

export interface FolderNode extends Folder {
  chat_count: number;
  children: FolderNode[];
}

export interface FolderTree {
  folders: FolderNode[];
  unfiled_count: number;
}

export interface FolderCreate {
  name: string;
  parent_id?: string | null;
  position?: number;
}

export interface FolderPatch {
  name?: string;
  parent_id?: string;
  position?: number;
  to_root?: boolean;
}

export interface TagNode {
  name: string;
  path: string;
  count: number;
  children: TagNode[];
}

export interface TagTrees {
  /** Tags across chats, clips and annotations. */
  tree: TagNode[];
  /** Chat tags only. */
  chats: TagNode[];
  /** Vault file tags (frontmatter + stored). */
  files?: TagNode[];
}

/** Sidebar entries that can carry an icon and a header (docs/PORTAL.md#appearance). */
export type StyleKind = "chat" | "board" | "folder" | "file";

/** A header banner: one palette swatch, or a gradient preset. */
export type HeaderStyle =
  | { type: "solid"; swatch: string }
  | { type: "gradient"; gradient: string };

export interface EntryStyle {
  icon: string | null;
  icon_tint: string | null;
  header: HeaderStyle | null;
}

export interface EntryStyleSet {
  kind: StyleKind;
  ref: string;
  icon?: string | null;
  icon_tint?: string | null;
  header?: HeaderStyle | { type: "none" } | null;
}

export interface Styles {
  /** `"{kind}:{ref}"` → style. */
  entries: Record<string, EntryStyle>;
  /** Full tag path → swatch key (children inherit in the UI). */
  tags: Record<string, string>;
  palette?: { swatches: string[]; gradients: string[] };
}

export interface MessageHit {
  id: string;
  chat_id: string;
  chat_title: string;
  role: string;
  seq: number;
  snippet: string;
  created_at?: string | null;
  archived?: boolean;
}

export type FileKind = "markdown" | "text" | "pdf" | "docx" | "image" | "audio" | "other" | string;

export interface FileHit {
  key: string;
  title: string;
  kind: FileKind;
  snippet: string;
  tags: string[];
  modified: string | null;
}

export interface Clip {
  id: string;
  chat_id: string | null;
  message_ids: string[];
  title: string;
  tags: string[];
  content_md: string;
  vault_key: string | null;
  created_at: string | null;
  updated_at: string | null;
}

export type AnnotationKind = "message" | "file" | "item" | "session" | "clip" | "capture" | "event" | "web";

/** Where a search hit's annotation lives (search results only). */
export interface AnnotationContext {
  chat_id?: string;
  chat_title?: string;
  label?: string;
}

export interface Annotation {
  id: string;
  target_kind: AnnotationKind;
  target_ref: string;
  anchor: TextAnchor | null;
  body_md: string;
  tags: string[];
  color: string | null;
  side_chat_id: string | null;
  created_at: string | null;
  updated_at: string | null;
  context?: AnnotationContext;
}

export interface AnnotationCreate {
  target_kind: AnnotationKind;
  target_ref: string;
  anchor?: TextAnchor | null;
  body_md?: string;
  tags?: string[];
  color?: string | null;
  side_chat_id?: string | null;
}

/** Omitted fields stay; null clears color / side_chat_id. */
export interface AnnotationPatch {
  anchor?: TextAnchor;
  body_md?: string;
  tags?: string[];
  color?: string | null;
  side_chat_id?: string | null;
}

export interface AnnotationListParams {
  target_kind?: AnnotationKind;
  target_ref?: string | string[];
  tag?: string;
}

export interface SessionHit {
  session_id: string;
  title: string;
  snippet: string;
  created_at?: string | null;
}

/** GET /v1/portal/link-preview: can the portal frame this page, and what is it. */
export interface LinkPreview {
  url: string;
  /** What the iframe loads when it is not the page itself (a Reddit post's embed). */
  frame_url?: string;
  framable: boolean;
  /** An onion site: only the Tor browser opens it. */
  onion?: boolean;
  reason: string;
  error?: string;
  status?: number;
  content_type?: string;
  title: string;
  description: string;
  site_name: string;
  image: string;
  icon: string;
}

/** POST /v1/portal/link-preview/read: the page as a clean article, rendered
 * by Pawn's server browser (`via: browser`) or fetched plainly (`via: fetch`). */
export interface LinkRead {
  url: string;
  title: string;
  status?: number | null;
  text: string;
  truncated: boolean;
  links: [string, string][];
  challenge: boolean;
  via?: "browser" | "fetch";
  markdown?: string;
  byline?: string;
  published?: string;
  site?: string;
  description?: string;
  image?: string;
  lang?: string;
  word_count?: number;
  reading_minutes?: number;
  extractor?: string;
  canonical?: string;
  tags?: string[];
}

export interface SearchResults {
  query?: string;
  tags?: string[];
  chats: Chat[];
  files: FileHit[];
  messages: MessageHit[];
  clips: Clip[];
  annotations: Annotation[];
  sessions: SessionHit[];
}

export interface ContextNote {
  path: string;
  content?: string;
  inline?: boolean;
}

export interface ChatImage {
  filename: string;
  media_type: string;
  data_base64: string;
  role?: string;
}

export interface MessageCreate {
  message: string;
  active_note?: ContextNote | null;
  selection?: string | null;
  context?: ContextNote[];
  images?: ChatImage[];
  model?: string | null;
  reasoning?: string | null;
  route?: string | null;
  /** Board chats: the cards selected on the board. */
  board_selection?: string[];
}

export interface FileEntry {
  name: string;
  path: string;
  modified?: string | null;
  size?: number | null;
  tags?: string[];
}

export interface FolderEntry {
  name: string;
  path: string;
  count: number;
  modified?: string | null;
}

export interface FileListing {
  prefix: string;
  folders: FolderEntry[];
  files: FileEntry[];
  scratch_dir: string;
  agent_root: string;
}

export interface FileContent {
  key: string;
  content: string;
  etag: string;
  size: number;
  last_modified: string | null;
  writable: boolean;
  tags?: string[];
  /** `content` is an envelope from lib/noteCrypto.ts. */
  encrypted?: boolean;
}

export interface FileTags {
  key: string;
  tags: string[];
  frontmatter: string[];
  stored: string[];
  /** Where an edit goes: the note's frontmatter, or the portal DB. */
  source: "frontmatter" | "db";
}

export interface ReindexResult {
  files: number;
  indexed: number;
  removed: number;
}

export interface UploadOptions {
  /** Path inside *folder*, for files of an uploaded folder (names are kept). */
  path?: string;
  overwrite?: boolean;
}

export interface FolderMoved {
  path: string;
  files: { src: string; key: string; etag: string }[];
}

/** Result of extracting a zip archive into the vault. */
export interface UnzipResult {
  folder: string;
  files: string[];
  skipped: { name: string; reason: string }[];
}

export interface FileStat {
  key: string;
  etag: string;
  size?: number;
  /** Saves: the stamped frontmatter, and the prefix of the sent text it replaced. */
  front?: string;
  head?: string;
}

export interface RecentEdit {
  key: string;
  title: string;
  encrypted: boolean;
  edited_at: string | null;
}

/** Public parameters of the encrypted-notes passphrase. */
export interface NoteCryptoParams {
  kdf: "PBKDF2-SHA256";
  iter: number;
  salt: string;
  /** An envelope only the right passphrase opens. */
  check: string;
}

export interface Workspace {
  name: string;
  layout: Record<string, unknown> | null;
  updated_at: string | null;
}

export interface ModelChoice {
  id: string;
  provider: string;
  model: string;
  vision?: boolean;
  reasoning?: string[];
  reasoning_default?: string;
  routes?: string[];
  route_default?: string;
  /** Left out of the pickers (only Settings receives these). */
  hidden?: boolean;
  /** In pawnai.yaml, but not installed on its server. */
  missing?: boolean;
  /** Listed by the server, not by pawnai.yaml. */
  fetched?: boolean;
  details?: { parameter_size?: string; quantization?: string; context_window?: number; size?: number };
}

export interface ModelProvider {
  id: string;
  /** What answers at the provider's address, when recognised. */
  backend: "sallama" | "ollama" | null;
  local: boolean;
  fetch_models: boolean;
  /** Null: never asked (remote providers). */
  online: boolean | null;
}

/** `{model id: hidden}` and `{provider: fetch_models}` changes. */
export interface CatalogPatch {
  hidden?: Record<string, boolean>;
  fetch?: Record<string, boolean>;
}

export interface ModelCatalog {
  /** The Settings / `/model` choice (same as `background`). */
  default: string;
  /** `agent.default` from pawnai.yaml. */
  configured_default?: string;
  background: string;
  models: ModelChoice[];
  /** Absent on old servers. */
  providers?: ModelProvider[];
}

export interface VaultEvent {
  seq: number;
  paths: string[];
  source: string;
  run_id: string | null;
  /** Portal saves: the etag written. */
  etag?: string;
}

export interface VaultEvents {
  seq: number;
  resync: boolean;
  events: VaultEvent[];
}

/** Callbacks for one streamed turn of POST /v1/portal/chats/{id}/messages. */
export interface ChatStreamHandlers {
  onProgress?: (text: string, kind?: string) => void;
  onAnswer?: (content: string) => void;
  onMessage?: (msg: { id: string; seq: number; role: string; model?: string | null }) => void;
  onFiles?: (paths: string[], runId: string | null) => void;
  onJob?: (job: Record<string, unknown>) => void;
  /** Auto-naming changed the chat's title / tags after the answer. */
  onChat?: (chat: { id: string; title: string; tags: string[] }) => void;
  /** Board chats: ghosts the turn proposed on the board. */
  onBoard?: (data: { board: string; proposals: BoardProposal[] }) => void;
  /** Pulses the agent created or changed during the turn (shown as cards). */
  onPulses?: (events: PulseEventRef[]) => void;
  /** Skills the agent proposed during the turn (approve cards). */
  onSkills?: (proposals: SkillProposalRef[]) => void;
  /** Workflow actions the agent ran or queued for your OK during the turn. */
  onWorkflows?: (actions: WorkflowActionRef[]) => void;
  /** What Pawn learned about the user from this turn; comes last, after the answer. */
  onLearned?: (facts: LearnedFact[]) => void;
  onError?: (message: string) => void;
  onDone?: (data: Record<string, unknown>) => void;
}

/** One change to "About me" (`context.learned`, POST /v1/portal/me/changes/{id}/undo). */
export interface LearnedFact {
  id: string;
  op: "add" | "replace" | "remove";
  section: string;
  text: string;
  old_text: string | null;
  undone: boolean;
}

/** Pawn's own space (GET /v1/portal/self): readable, never editable. */
export interface OwnSpace {
  path: string;
  enabled: boolean;
  exists: boolean;
  carry_chars: number;
  entries: number;
}

// ── pulses ────────────────────────────────────────────────────────────────

export type PulseStatus = "proposed" | "active" | "paused" | "rejected";

export interface Pulse {
  id: string;
  name: string;
  recipe: string;
  sha256: string;
  pending_sha256: string | null;
  device: string;
  schedule: string;
  condition_kind: "new" | "changed" | "code" | "llm" | string;
  condition: string | null;
  interrupt: boolean;
  status: PulseStatus | string;
  paused_reason: string | null;
  failures: number;
  repairs: number;
  entries: number | null;
  last_error: string | null;
  next_run_at: string | null;
  last_run_at: string | null;
  last_alert_at: string | null;
  origin_conversation: string | null;
  display?: PulseDisplay | null;
  run_requested?: boolean;
  created_at: string | null;
}

export type PulseColumnType = "text" | "number" | "link" | "date" | "image" | "tag";

export interface PulseColumn {
  field: string;
  type: PulseColumnType;
  label?: string;
  hidden?: boolean;
  /** `spark`: a sparkline of the entry's history next to the value. */
  chart?: "spark";
}

export interface PulseChart {
  kind: "line" | "bar" | "spark";
  /** A run counter (`count`, `new`, `changed`, `gone`, `alerted`) or `field.max|min|avg|sum`. */
  y: string;
}

/** How a pulse's feed renders (`browse_pulses.display`). */
export interface PulseDisplay {
  title: string | null;
  link: string | null;
  image?: string | null;
  columns: PulseColumn[];
  sort?: { field: string | null; desc: boolean };
  view: "table" | "cards";
  charts: PulseChart[];
  inferred?: boolean;
}

export type PulseEntryStatus = "current" | "all" | "unread" | "alerted" | "saved" | "gone" | "new";

export interface PulseEntry {
  key: string;
  data: Record<string, unknown>;
  first_seen_at: string | null;
  last_seen_at: string | null;
  changed_at: string | null;
  gone_at: string | null;
  alerted_at: string | null;
  read: boolean;
  saved: boolean;
  /** Appeared / changed in the latest run. */
  fresh: boolean;
  updated: boolean;
  history: ({ t: string } & Record<string, number | string>)[];
}

export interface PulseEntries {
  entries: PulseEntry[];
  total: number;
  totals: Record<PulseEntryStatus, number>;
  display: PulseDisplay | null;
  previous_run_at: string | null;
}

export interface PulseRun {
  t: string;
  count: number;
  new: number;
  changed: number;
  gone: number;
  alerted: number;
  metrics: Record<string, { min: number; max: number; avg: number; sum: number }>;
}

export type PulseMark = "read" | "unread" | "save" | "unsave";

/** Who else gets a pulse's news (`browse_pulse_subscriptions`). */
export interface PulseSubscription {
  id: string;
  pulse_id: string;
  target_kind: "chat" | "board";
  target_ref: string;
  mode: "alert" | "digest";
  cron_expression: string | null;
  react: boolean;
  last_delivered_at: string | null;
  label?: string | null;
  chat_id?: string | null;
  /** The chat's conversation key (a board's: its board chat). */
  conversation?: string | null;
}

export interface PulseSubscribe {
  target_kind: "chat" | "board";
  /** A portal chat id or conversation key, or a board name. */
  target_ref: string;
  mode?: "alert" | "digest";
  cron?: string | null;
  react?: boolean;
}

export interface PulseRow extends Pulse {
  open_alerts?: number;
  unread?: number;
  subscribers?: PulseSubscription[];
  proposal_item_id?: string | null;
  chat?: { id: string; title: string } | null;
}

export interface PulseEvent {
  id: string;
  pulse_id: string;
  kind: string;
  actor: "agent" | "user" | "system" | string;
  text: string;
  item_id: string | null;
  data: Record<string, unknown>;
  conversation: string | null;
  delivered: boolean;
  created_at: string | null;
}

export interface PulseRecipeInfo {
  slug: string;
  name?: string;
  path?: string;
  start_url?: string;
  origins?: string[];
  read_only?: boolean;
  id_field?: string;
  steps?: string;
  sha256?: string;
  approved?: boolean;
  fields?: string[];
  error?: string;
}

export interface PulseDetail extends PulseRow {
  recipe_info: PulseRecipeInfo;
  sample: Record<string, unknown>[];
  events: PulseEvent[];
}

/** What a chat message carries about a pulse (`context.pulse` / `pulse_events`). */
export interface PulseEventRef {
  id: string;
  pulse_id: string;
  kind: string;
  text?: string;
  name?: string;
  item_id?: string | null;
}

// ── inbox ─────────────────────────────────────────────────────────────────

/** One coworker item (`/v1/items`). */
export interface InboxItem {
  id: string;
  short_id: string;
  source_kind: string;
  source_ref: string;
  kind: string;
  text: string;
  lane?: ItemLane;
  /** When an untouched open item expires (null: never). */
  expires_at?: string | null;
  owner?: string | null;
  due?: string | null;
  quote?: string | null;
  context?: string | null;
  thread?: string | null;
  interrupt: boolean;
  movement: boolean;
  reason?: string | null;
  recurrence: number;
  status: string;
  snooze_until?: string | null;
  note_key?: string | null;
  payload: Record<string, unknown>;
  created_at: string | null;
  updated_at: string | null;
  /** Session title (latest analysis), when the source is a titled session. */
  source_title?: string | null;
}

export interface ItemListParams {
  /** Comma list of statuses, or "all". */
  statuses?: string;
  kind?: string;
  q?: string;
  source_kind?: string;
  source_ref?: string;
  /** Comma list of lanes; omitted means every lane. */
  lane?: string;
  limit?: number;
  offset?: number;
}

export interface ItemsPage {
  items: InboxItem[];
  total: number;
}

export type ItemAction =
  | "file"
  | "task"
  | "todo"
  | "later"
  | "ignore"
  | "mute"
  | "unmute"
  | "check"
  | "done"
  | "approve"
  | "reject"
  | "delete"
  | "promote"
  | "reopen"
  | "remind"
  | "track"
  | "not_mine";

/** Reversible actions `/v1/items/bulk` accepts. */
export type ItemBulkAction =
  | "file"
  | "later"
  | "ignore"
  | "mute"
  | "unmute"
  | "check"
  | "done"
  | "promote"
  | "reopen"
  | "remind"
  | "not_mine";

export interface ItemsBulkResult {
  count: number;
  receipts: string[];
}

/** A muted source (`/v1/sources/muted`); counts are what the mute changed. */
export interface MutedSource {
  source_kind: string;
  source_ref: string;
  reason: string;
  items: number;
  observations: number;
  subjects: number;
  created_at: string | null;
}

export interface SourceMuteResult {
  receipt: string;
  source: MutedSource;
}

export interface ItemActionResult {
  receipt: string;
  item: InboxItem;
}

export interface ItemsDeleteBody {
  ids?: string[];
  all_open?: boolean;
  statuses?: string;
  kind?: string;
  q?: string;
}

export interface Idea {
  path: string;
  title: string;
  line: string;
  status: string;
  created: string;
}

export type IdeaActionKind = "keep" | "goal" | "task" | "drop";

export interface IdeaActionResult {
  receipt: string;
  path: string;
  written: string | null;
  status: string;
}

export interface CaptureAtom {
  path: string;
  title: string;
  status: string;
  collection: string;
  entity: string;
  hint: string;
  type: string;
  snippet_kind: string;
  source_url: string;
  caption: string;
  created: string;
}

export interface CaptureCollection {
  id: string;
  title: string;
}

export interface CaptureFileBody {
  path: string;
  collection?: string;
  entity?: string;
  tags?: string[];
  ignore?: boolean;
}

/** Admission lanes (docs/COWORKER.md#lanes). */
export type ItemLane = "inbox" | "approvals" | "watch" | "ledger" | "feed" | "fold";

/** A Watch item with the routing rule that put it there. */
export interface WatchItem extends InboxItem {
  reason: string;
}

/** Someone else's items that affect you, by person (Watch column). */
export interface WatchGroup {
  person: string | null;
  items: WatchItem[];
  threads: string[];
  kinds: Record<string, number>;
}

/** Incoming: one card per session, or a lone item. */
export interface BoardSessionCard {
  key: string;
  source_kind: "session";
  source_ref: string;
  title: string;
  summary: string | null;
  created_at: string | null;
  items: InboxItem[];
  counts: { for_you: number; ledger: number; impacts: number; fold: number; unknown_speakers: number };
}

export interface BoardLoneCard {
  key: string;
  item: InboxItem;
  created_at: string | null;
}

export type BoardCard = BoardSessionCard | BoardLoneCard;

/** `GET /v1/portal/inbox/board`: the kanban view in one call. */
export interface InboxBoard {
  today: string;
  limits: { today: number };
  watch_days: number;
  approvals: InboxItem[];
  incoming: BoardCard[];
  today_items: (InboxItem & { carried?: boolean })[];
  week: { day: string; items: InboxItem[] }[];
  watch: WatchGroup[];
  snoozed: InboxItem[];
  done: InboxItem[];
  lanes: Partial<Record<ItemLane, number>>;
}

export interface InboxCounts {
  /** Open items asking for a decision: inbox + approvals lanes. */
  items: number;
  /** Open items per lane (absent on old servers). */
  lanes?: Partial<Record<ItemLane, number>>;
  ideas: number;
  captures: number;
}

// ── settings ──────────────────────────────────────────────────────────────

export type SettingType =
  | "bool"
  | "int"
  | "float"
  | "str"
  | "text"
  | "enum"
  | "list"
  | "map"
  | "voice"
  | "cron"
  | "tz"
  | "model";

/** A third-party licence a setting turns on (shown and accepted in Settings). */
export interface SettingLicence {
  id: string;
  title: string;
  url: string;
  applies_to: string;
  statement: string;
  text: string;
}
export type SettingSource = "default" | "env" | "yaml" | "override";
export type SettingApply = "live" | "new_chats" | "restart";

export interface SettingField {
  path: string;
  label: string;
  group: string;
  type: SettingType;
  help: string;
  apply: SettingApply;
  secret: boolean;
  choices: string[] | null;
  nullable: boolean;
  tz_path: string | null;
  min: number | null;
  value: unknown;
  running: unknown;
  source: SettingSource;
  yaml_value: unknown;
  pending_restart: boolean;
  /** Secrets: whether a value is configured. */
  set?: boolean;
  /** Cron fields: the next fire times (ISO, in the field's timezone). */
  next?: string[];
  /** Map fields: the allowed keys. */
  keys?: string[];
  /** Map fields without `keys`: what the values are (free names as keys). */
  values?: "onion";
  /** Bool fields that accept a licence: shown before turning on. */
  licence?: SettingLicence | null;
}

export interface SettingsPayload {
  groups: { id: string; label: string }[];
  fields: SettingField[];
  catalog: ModelCatalog;
  override_file: string;
  config_file: string | null;
  restart_required: string[];
}

export interface QueueStat {
  name: string;
  source: string;
  topic: string;
  bucket: string;
  messages: number;
  leases: number;
  dead_letters: number;
  paused: boolean;
  paused_at?: string | null;
}

export interface SettingsStatus {
  version: string | null;
  config_file: string | null;
  override_file: string;
  state_dir: string;
  db: { reachable: boolean; revision: string | null; head: string | null; error?: string };
  queues: QueueStat[];
  queues_error?: string;
}

export interface WorkerBeat {
  running: boolean;
  started_at: string | null;
  stopped_at?: string;
  last_tick_at?: string;
  ticks: number;
  error?: string | null;
  [key: string]: unknown;
}

export interface CronLast {
  at: string;
  ok: boolean;
  result: unknown;
}

export interface SchedulerCron {
  id: string;
  label: string;
  cron: string;
  timezone: string;
  enabled: boolean;
  /** Settings path of the cron expression. */
  path: string;
  /** Settings path of the flag that turns it on. */
  gate: string;
  next: string[];
  /** Next fire the running coworker loop holds (it only rereads crons on restart). */
  running_next: string | null;
  last: CronLast | null;
}

export interface ScheduleRow {
  id: string;
  name: string;
  prompt: string;
  session_id: string;
  model: string | null;
  status: string;
  schedule_kind: string;
  timezone: string;
  run_at: string | null;
  interval_seconds: number | null;
  cron_expression: string | null;
  next_run_at: string | null;
  last_run_at: string | null;
  created_by: string;
  output_note: string | null;
}

export interface ScheduleFireRow {
  id: string;
  schedule_id: string;
  schedule_name: string | null;
  scheduled_for: string | null;
  status: string;
  attempt: number;
  claimed_at: string | null;
  started_at: string | null;
  completed_at: string | null;
  duration_s: number | null;
  error: string | null;
  agent_run_id: string | null;
  run_status: string | null;
}

export interface BackgroundRun {
  id: string;
  source: string;
  command: string;
  session_id: string | null;
  schedule_id: string | null;
  model: string;
  status: string;
  error: string | null;
  prompt: string | null;
  created_at: string | null;
  started_at: string | null;
  completed_at: string | null;
  duration_s: number | null;
}

export interface ScheduleProposalRow {
  id: string;
  action: string;
  schedule_id: string | null;
  proposed_payload: Record<string, unknown>;
  rationale: string | null;
  status: string;
  created_at: string | null;
}

export interface SchedulerDiagnostics {
  now: string;
  config: Record<string, unknown>;
  workers: Record<string, WorkerBeat>;
  crons: SchedulerCron[];
  schedules: ScheduleRow[];
  fires: ScheduleFireRow[];
  fire_counts_24h: Record<string, number>;
  proposals: ScheduleProposalRow[];
  runs: BackgroundRun[];
  last_night_run: { id: string; status: string; created_at: string | null; completed_at: string | null; error: string | null } | null;
  db_error?: string;
}

export interface ConfigDiagnostics {
  /** The running config, credentials masked. */
  config: Record<string, unknown>;
  overrides: Record<string, unknown>;
  /** Settings path → group id, for paths the Settings tab can edit. */
  editable: Record<string, string>;
  config_file: string | null;
  override_file: string;
}

// ── Skills (docs/SKILLS.md) ───────────────────────────────────────────────

export type SkillStatus = "active" | "disabled" | "needs_approval" | "changed" | "invalid";
export type SkillAutonomy = "confirm" | "auto";

/** A user skill (vault note under Pawn/Skills) or a built-in skill mode. */
export interface SkillRow {
  slug: string;
  kind: "user" | "builtin";
  origin: "user" | "agent" | "template" | "builtin";
  title: string;
  description: string;
  /** null = every tool (built-in converse). */
  tools: string[] | null;
  instructions: string;
  status: SkillStatus;
  enabled: boolean;
  auto_select: boolean;
  commands: string[];
  path?: string;
  slash?: string;
  workflows?: string[];
  autonomy?: SkillAutonomy;
  requested_autonomy?: SkillAutonomy;
  voice?: boolean;
  sha256?: string;
  sha256_approved?: string;
  approved_at?: string | null;
  errors?: string[];
  locked?: boolean;
}

export interface SkillTemplate {
  id: string;
  title: string;
  description: string;
  slash: string;
  tools: string[];
  workflows: string[];
}

/** A skill Pawn proposed (draft under Skills/Proposals), with its diff. */
export interface SkillProposal {
  slug: string;
  title: string;
  description: string;
  instructions: string;
  tools: string[];
  workflows: string[];
  slash: string;
  auto_select: boolean;
  autonomy: SkillAutonomy;
  voice: boolean;
  sha256: string;
  errors: string[];
  commands: string[];
  draft: string;
  /** true = a change to an existing skill. */
  change: boolean;
  /** Unified diff against the live note ("" side for a new skill). */
  diff: string;
  item_id: string | null;
}

/** What a chat answer carries about a proposal made in that turn (`context.skill_proposals`). */
export interface SkillProposalRef {
  slug: string;
  title: string;
  commands: string[];
  sha256: string;
  change: boolean;
  item_id: string | null;
  text?: string;
}

// ── Browser workflows (kind: workflow recipes) ───────────────────────────

export type WorkflowStatus = "approved" | "needs_approval" | "changed" | "invalid";

/** `page_agent`: the page is another assistant, asked with page_agent_ask. */
export type WorkflowKind = "workflow" | "page_agent";

export interface WorkflowParam {
  name: string;
  description: string;
  required: boolean;
  example?: string;
}

export interface WorkflowSlot {
  selector: string;
  role: "write" | "read" | "click" | "ready";
  mode?: "text" | "last" | "all" | "stable";
  method?: "fill" | "type";
  description?: string;
}

export type WorkflowStep = Record<string, string | boolean | number>;

/** A workflow note under Pawn/Recipes with its approval state. */
export interface WorkflowRow {
  slug: string;
  path: string;
  name?: string;
  kind?: WorkflowKind;
  status: WorkflowStatus;
  error?: string;
  sha256?: string;
  start_url?: string;
  origins?: string[];
  read_only?: boolean;
  params?: WorkflowParam[];
  slots?: Record<string, WorkflowSlot>;
  run?: WorkflowStep[];
  steps?: string;
  script?: string;
  /** true = a run sends something (submit or click). */
  acts?: boolean;
  autonomy?: SkillAutonomy;
  runs_on?: string;
  approved_at?: string | null;
  last_run_at?: string | null;
}

export type WorkflowActionStatus = "awaiting_approval" | "running" | "ok" | "error" | "rejected" | "expired";

/** What a chat answer carries about a workflow action (`context.workflow_actions`). */
export interface WorkflowActionRef {
  id: string;
  workflow: string;
  op: string;
  status: WorkflowActionStatus;
  summary: string;
}

export interface WorkflowAction extends WorkflowActionRef {
  args: Record<string, unknown>;
  result: Record<string, unknown> | null;
  error: string | null;
  device: string | null;
  tab: string | null;
  conversation: string | null;
  item_id: string | null;
  created_at: string | null;
  finished_at: string | null;
}

/** What the editor saves (`POST/PUT /v1/portal/workflows`). */
export interface WorkflowBody {
  name: string;
  start_url: string;
  origins: string[];
  script: string;
  params: WorkflowParam[];
  slots: Record<string, WorkflowSlot>;
  run: WorkflowStep[];
  steps: string;
  kind?: WorkflowKind;
  runs_on?: string;
  /** Approve the saved hash (you just reviewed it). */
  approve?: boolean;
}

export type RecordedUse = "setup" | "write" | "click" | "skip";

/** A recorded Watch me step after cleanup, with what the draft did with it. */
export interface RecordedStep {
  kind: "click" | "fill" | "check" | "select" | "navigate";
  selector?: string;
  value?: string;
  role?: string;
  name?: string;
  url?: string;
  checked?: boolean;
  secret?: boolean;
  submitted?: boolean;
  use: RecordedUse;
  param?: string;
}

export interface WorkflowDraft {
  body: WorkflowBody;
  recorded: RecordedStep[];
}

/** A page area the user pointed at in mark mode. */
export interface WorkflowMark {
  name: string;
  role: WorkflowSlot["role"];
  selector: string;
  mode?: WorkflowSlot["mode"];
  description?: string;
}

export interface WorkflowPick {
  selector?: string;
  group?: string;
  group_count?: number;
  tag?: string;
  role?: string;
  name?: string;
  text?: string;
  editable?: boolean;
  use_selector?: string;
  cancelled?: boolean;
  timed_out?: boolean;
}

/** A recording / pick in flight (a `browse_demonstrate` device command). */
export interface DemoCommand {
  command_id: string;
  device: string;
  device_id: string;
}

export interface DemoCommandView {
  id: string;
  status: "pending" | "delivered" | "ok" | "error" | "denied" | "expired";
  args: Record<string, unknown>;
  result: {
    phase?: "recording" | "picking" | "done";
    tab?: string;
    url?: string;
    started_url?: string;
    steps?: unknown[];
    summary?: string;
    pick?: WorkflowPick;
    message?: string;
    code?: string;
  } | null;
}

export interface SkillsPayload {
  dir: string;
  user: SkillRow[];
  proposals: SkillProposal[];
  workflows?: WorkflowRow[];
  builtin: SkillRow[];
  tools: { name: string; summary: string }[];
  templates: SkillTemplate[];
}

export interface SkillBody {
  name: string;
  title?: string;
  description: string;
  instructions: string;
  tools: string[];
  workflows?: string[];
  slash?: string;
  auto_select?: boolean;
  autonomy?: SkillAutonomy;
  voice?: boolean;
  approve?: boolean;
  enabled?: boolean;
}

export interface SlashCommand {
  command: string;
  usage: string;
  help: string;
  aliases?: string[];
  skill?: string;
}

export interface SlashPayload {
  builtin: SlashCommand[];
  skills: SlashCommand[];
}

// ── Diagnostics: storage & health, backups (docs/BACKUP.md) ────────────────

export type HealthLevel = "ok" | "warn" | "fail";

export interface HealthCheck {
  id: string;
  level: HealthLevel;
  title: string;
  message: string;
  /** Diagnostics page that explains it ("backups", "activity"). */
  page?: string;
}

export interface DbTableStat {
  name: string;
  total_bytes: number;
  table_bytes: number;
  index_bytes: number;
  rows: number;
  dead_rows: number;
  live_rows: number;
}

export interface BucketStat {
  role: "vault" | "audio" | "backup" | string;
  bucket: string;
  prefix: string;
  endpoint: string | null;
  reachable: boolean;
  error?: string;
  latency_ms?: number;
  objects?: number;
  bytes?: number;
  truncated?: boolean;
  breakdown?: { group: string; objects: number; bytes: number }[];
  largest?: { key: string; bytes: number }[];
  newest_at?: string | null;
  oldest_at?: string | null;
  versioning?: string | null;
  asymmetric_keys?: number;
}

export interface DiskStat {
  paths: { label: string; path: string }[];
  total_bytes: number;
  used_bytes: number;
  free_bytes: number;
  free_ratio: number | null;
}

export interface LocalEntry {
  name: string;
  path: string;
  files: number;
  bytes: number;
}

export type AnalyticsRange = "24h" | "7d" | "30d" | "90d";

export interface AnalyticsTotals {
  llm_calls: number;
  prompt_tokens: number;
  completion_tokens: number;
  reasoning_tokens: number;
  tokens: number;
  llm_errors: number;
  avg_latency_ms: number | null;
  cost: number;
  tool_calls: number;
  tool_failures: number;
  tool_fail_rate: number;
  turns: number;
  turn_failures: number;
  step_limit_stops: number;
  jobs?: number;
  device_commands?: number;
  browser_commands?: number;
  browser_failures?: number;
  pulse_runs?: number;
  pulse_alerts?: number;
  workflow_actions?: number;
}

export interface AnalyticsModel {
  model: string;
  calls: number;
  prompt_tokens: number;
  completion_tokens: number;
  reasoning_tokens: number;
  tokens: number;
  errors: number;
  avg_ms: number | null;
  p95_ms: number | null;
  cost: number;
  priced: boolean;
  last_used: string | null;
}

export interface AnalyticsSource {
  source: string;
  purpose: string | null;
  calls: number;
  tokens: number;
  runs: number;
  cost: number;
}

export interface AnalyticsTool {
  tool: string;
  calls: number;
  failures: number;
  fail_rate: number;
  avg_ms: number | null;
  p95_ms: number | null;
  avg_output_chars: number;
  top_skill: string | null;
  last_used: string | null;
  last_error_run_id: string | null;
}

export interface AnalyticsRunSource {
  source: string;
  total: number;
  completed: number;
  failed: number;
  running: number;
  other: number;
  avg_s: number | null;
  p95_s: number | null;
  fail_rate: number;
}

export interface AnalyticsRunFailure {
  id: string;
  source: string;
  model: string;
  session_id: string | null;
  error: string | null;
  created_at: string | null;
}

export interface AnalyticsCommand {
  device_id: string;
  device: string;
  tool: string;
  browser: boolean;
  total: number;
  ok: number;
  failed: number;
  expired: number;
  pending: number;
  avg_ms: number | null;
  p95_ms: number | null;
}

export interface AnalyticsPayload {
  range: AnalyticsRange;
  bucket: "hour" | "day";
  since: string;
  until: string;
  timezone: string;
  generated_at: string;
  recording: boolean;
  ledger_since: string | null;
  priced: boolean;
  totals: AnalyticsTotals;
  previous: Partial<AnalyticsTotals>;
  series: { t: string; tokens: Record<string, number>; calls: number; turns: number; tool_calls: number }[];
  series_models: string[];
  models: AnalyticsModel[];
  sources: AnalyticsSource[];
  conversations: {
    conversation: string;
    title: string | null;
    chat_id: string | null;
    calls: number;
    tokens: number;
    cost: number;
    last: string | null;
  }[];
  tools: AnalyticsTool[];
  runs: { by_source: AnalyticsRunSource[]; failures: AnalyticsRunFailure[] };
  jobs: { kind: string; total: number; by_status: Record<string, number> }[];
  browser: {
    commands: AnalyticsCommand[];
    pulses: { pulse_id: string; name: string; runs: number; new: number; changed: number; alerted: number }[];
    workflows: { slug: string; total: number; by_status: Record<string, number>; ops: Record<string, number> }[];
    trail: { visits: number; pages: number; dwell_s: number; top_hosts: { domain: string; visits: number; dwell_s: number }[] };
  };
}

export interface AnalyticsCallsQuery {
  kind?: "llm" | "tool";
  range?: AnalyticsRange;
  model?: string;
  source?: string;
  purpose?: string;
  tool?: string;
  run_id?: string;
  conversation?: string;
  failed?: boolean;
  limit?: number;
}

export interface AnalyticsCall {
  id: string;
  ts: string;
  source: string;
  run_id: string | null;
  conversation: string | null;
  ok: boolean;
  elapsed_ms: number | null;
  chat_id: string | null;
  model?: string;
  purpose?: string | null;
  prompt_tokens?: number;
  completion_tokens?: number;
  reasoning_tokens?: number;
  error_kind?: string | null;
  cost?: number;
  tool?: string;
  skill?: string | null;
  returncode?: number;
  output_chars?: number;
}

export interface StorageHealth {
  computed_at: string;
  cached: boolean;
  elapsed_ms: number;
  overall: HealthLevel;
  health: HealthCheck[];
  database: {
    reachable: boolean;
    error?: string;
    server_version?: string | null;
    pgvector?: string | null;
    size_bytes?: number | null;
    connections?: number | null;
    max_connections?: number | null;
    longest_query_s?: number | null;
    cache_hit_ratio?: number | null;
    table_count?: number;
    rows_estimate?: number;
    tables?: DbTableStat[];
    migration?: { reachable: boolean; revision: string | null; head: string | null; error?: string };
  };
  buckets: BucketStat[];
  local: {
    state_dir: string;
    state_bytes: number;
    state: LocalEntry[];
    other: LocalEntry[];
    disks: DiskStat[];
  };
  queues: QueueStat[];
}

export interface BackupSection {
  bytes?: number;
  objects?: number;
  files?: number | string[];
  tables?: number;
  method?: string;
  tool?: string;
  bucket?: string;
  path?: string;
}

export interface BackupRunRow {
  id: string;
  trigger: "cli" | "cron" | "portal" | string;
  status: "running" | "ok" | "failed" | string;
  started_at: string | null;
  finished_at: string | null;
  path: string | null;
  remote_uri: string | null;
  size_bytes: number | null;
  sections: Record<string, BackupSection>;
  warnings: string[];
  error: string | null;
}

/** Settings → Browser extension (/v1/portal/extension). */
export interface ExtensionInstall {
  install_id: string;
  version: string;
  hash: string;
  browser: string;
  platform: string;
  lend: boolean;
  device_id: string;
  server_url: string;
  first_seen: string;
  last_seen: string;
  online: boolean;
  seconds_since_seen: number | null;
  state: "current" | "outdated" | "unknown";
  reload_pending: boolean;
  /** Last self-reload the install tried; took=false means Chrome ignored it. */
  last_reload?: { at: string; from: string; error: string; took: boolean } | null;
  /** Tail of the extension's activity log (oldest first), sent with each report. */
  log?: ExtensionLogEntry[];
}

export interface ExtensionLogEntry {
  at: string;
  level: "info" | "warn" | "error";
  msg: string;
  /** Device command id the line belongs to ("" for general lines). */
  cmd: string;
}

export interface ExtensionOverview {
  latest: { version: string; hash: string; updated_at: string; source: string };
  installs: ExtensionInstall[];
  online_s: number;
}

export interface BackupArchive {
  name: string;
  path?: string;
  uri?: string;
  size_bytes: number;
  modified_at: string | null;
  created_at?: string | null;
  trigger?: string | null;
  sections?: Record<string, BackupSection>;
  warnings?: number;
  error?: string;
}

export interface BackupsPayload {
  config: {
    enabled: boolean;
    cron: string;
    timezone: string;
    dir: string;
    keep_last: number;
    remote_keep_last: number;
    remote: string | null;
    pg_dump: string;
    include: Record<string, boolean>;
    max_age_hours: number;
  };
  running: boolean;
  progress: WorkerBeat | Record<string, unknown>;
  next_fire: string | null;
  runs: BackupRunRow[];
  local: BackupArchive[];
  remote: BackupArchive[];
  remote_error: string | null;
}

// ── Sessions, Day, Speakers ────────────────────────────────────────────────
// Shapes for the endpoints in docs/plans/PORTAL_SESSIONS_DAY.md. Later tracks
// append to this section rather than editing the portal chat types above.

export type JobKind = "ask" | "push_note" | "upload" | "capture_enrich" | "meeting_prep" | "session_reprocess" | string;
export type JobStatus = "todo" | "queued" | "claimed" | "running" | "review" | "done" | "blocked" | "deleted" | string;

export interface Job {
  id: string;
  kind: JobKind;
  status: JobStatus;
  title: string;
  instruction: string;
  conversation: string;
  note_path?: string | null;
  task_key?: string | null;
  result?: string | null;
  error_code?: string | null;
  approved: boolean;
  via?: string;
  payload?: Record<string, unknown>;
  created_at?: string | null;
  updated_at?: string | null;
}

export interface SessionEventLink {
  id: string;
  title: string;
}

export interface SessionSummary {
  session_id: string;
  title: string;
  /** The title was set by the user (rename); else it comes from the analysis. */
  title_user?: boolean;
  /** Muted: out of the Inbox, boards and night jobs until unmuted. */
  muted?: boolean;
  updated_at?: string | null;
  created_at?: string | null;
  /** Wall-clock recording span. created_at is the segment insert time. */
  start?: string | null;
  end?: string | null;
  segments?: number | null;
  duration_seconds?: number | null;
  summary?: string | null;
  transcript_path?: string | null;
  speakers?: string[];
  unmapped_count?: number;
  needs_speakers?: boolean;
  speakers_trained?: boolean;
  tags?: string[];
  topics?: string[];
  sentiment?: string | null;
  has_analysis?: boolean;
  items_open?: number;
  event?: SessionEventLink | null;
}

export interface SessionFacet {
  name: string;
  count: number;
}

export interface SessionFacets {
  speakers: SessionFacet[];
  needs_speakers: number;
  tags?: SessionFacet[];
  total?: number;
}

export interface SessionsPage {
  data: SessionSummary[];
  facets: SessionFacets;
}

export interface ListSessionsParams {
  q?: string;
  limit?: number;
  offset?: number;
  needs_speakers?: boolean;
  speaker?: string;
  from?: string;
  to?: string;
  sort?: "recent" | "oldest" | "duration";
  has_analysis?: boolean;
}

export interface SessionSample {
  start: number;
  end: number;
  text: string;
}

export interface SessionLabel {
  local_label: string;
  duration_s: number;
  sample_text: string;
  mapped_speaker_id?: string | null;
  mapped_name?: string | null;
  ignored?: boolean;
  has_centroid: boolean;
  samples?: SessionSample[];
  talk_seconds?: number;
  share?: number;
  suggested_speaker_id?: string | null;
  suggested_score?: number | null;
}

export interface GallerySpeaker {
  id: string;
  display_name: string;
  enrollments: number;
  created?: boolean;
}

export interface SessionAnalysisView {
  summary: string | null;
  topics: string[];
  tags: string[];
  sentiment: string | null;
  key_points: string[];
}

export interface SessionSideChat {
  id: string;
  title: string;
}

export interface SessionDetail extends SessionSummary {
  labels: SessionLabel[];
  gallery: GallerySpeaker[];
  analysis?: SessionAnalysisView | null;
  analysis_path?: string | null;
  side_chats?: SessionSideChat[];
  processing?: boolean;
  /** Title without the user's rename (analysis title or the id). */
  auto_title?: string | null;
  /** Set while the session is in the trash. */
  deleted_at?: string | null;
  purge_after?: string | null;
}

/** One session in the trash (``GET /v1/sessions/trash``). */
export interface TrashedSession {
  session_id: string;
  title: string;
  title_user?: boolean;
  deleted_at: string | null;
  purge_after: string | null;
  days_left: number | null;
  segments: number;
  duration_seconds: number;
  created_at?: string | null;
}

export interface SessionTrashPage {
  data: TrashedSession[];
  trash_days: number;
}

export interface SessionTrashState {
  session_id: string;
  title: string | null;
  deleted_at: string | null;
  purge_after: string | null;
}

export interface SessionPurgeResult {
  session_id: string;
  deleted: Record<string, number>;
  errors: string[];
}

export interface TranscriptWord {
  text: string;
  start: number;
  end: number;
}

export interface TranscriptSegment {
  id: string;
  start: number;
  end: number;
  text: string;
  words?: TranscriptWord[];
}

export interface TranscriptTurn {
  id: string;
  label: string;
  start: number;
  end: number;
  segments: TranscriptSegment[];
}

export interface TranscriptFile {
  index: number;
  audio_file: string;
  offset: number;
  duration: number;
  mime: string;
  estimated?: boolean;
}

export interface TranscriptSpeaker {
  label: string;
  name: string | null;
  speaker_id: string | null;
  ignored: boolean;
}

export interface TranscriptCapture {
  kind: "screenshot" | "annotation" | string;
  t: number;
  text: string;
  image_key?: string | null;
}

export interface SessionTranscript {
  session_id: string;
  duration: number;
  files: TranscriptFile[];
  speakers: TranscriptSpeaker[];
  turns: TranscriptTurn[];
  captures: TranscriptCapture[];
}

export interface SessionAudioFile {
  index: number;
  url: string;
  exp: number;
  mime: string;
  /** Global start of the file in session seconds. */
  offset: number;
  duration: number;
  /** Offset estimated from segment times (header unreadable). */
  estimated?: boolean;
}

export interface SessionAudioUrls {
  session_id: string;
  files: SessionAudioFile[];
}

export interface SessionEnrollBody {
  speaker: string;
  from_label: string;
  force?: boolean;
}

export interface SessionReprocessBody {
  confirm: boolean;
  mode?: "rediarize" | "retranscribe" | string;
  backend?: string;
  language?: string;
  threshold?: number;
  cross_file_threshold?: number;
  margin?: number;
  id?: string;
}

export interface SessionExtractResult {
  session_id: string;
  items: { source_ref?: string; items?: number; interrupts?: number } | null;
  people: Record<string, unknown> | null;
}

export interface BulkReidentifyBody {
  session_ids?: string[];
  needs_speakers?: boolean;
  limit?: number;
}

export interface PlannerEvent {
  id: string;
  title: string;
  start?: string;
  end?: string;
  source?: string;
  source_url?: string;
  attendees?: string[];
  topics?: string[];
  organizer?: string;
  location?: string;
  meeting_url?: string;
  session_id?: string;
  fingerprint?: string;
  prep_job_id?: string;
  prep_at?: string;
  prep_job_status?: string | null;
  focus?: boolean;
  focus_before?: number;
  path?: string;
  body?: string;
  prep?: string;
  day?: string;
  clip_count?: number;
  image_count?: number;
  has_prep?: boolean;
}

export interface PlannerSuggestion {
  event_id: string;
  event_path?: string;
  session_id: string;
  session_title?: string;
  score?: number;
}

export interface PlannerBlock {
  kind: "event" | "session";
  sort_key?: string;
  event?: PlannerEvent | null;
  session?: SessionSummary | null;
  items?: InboxItem[];
}

/**
 * A Day checklist entry: an item with status `planned` (or `done`) and
 * `payload.check_day`. `carried` marks an unresolved check from an earlier day
 * shown on today.
 */
export interface PlannerCheck extends InboxItem {
  carried: boolean;
}

export interface PlannerDay {
  date: string;
  events: PlannerEvent[];
  sessions: SessionSummary[];
  blocks: PlannerBlock[];
  other_items: InboxItem[];
  /** Missing on servers before the checklist. */
  checks?: PlannerCheck[];
  suggestions: PlannerSuggestion[];
  plan?: string;
  plan_path?: string | null;
}

export interface PlannerRange {
  days: PlannerDay[];
}

export interface PlannerEventCreate {
  title: string;
  start?: string;
  end?: string;
  source?: string;
  source_url?: string;
  attendees?: string[];
  topics?: string[];
  organizer?: string;
  location?: string;
  meeting_url?: string;
  session_id?: string;
  body?: string;
  id?: string;
}

export interface PlannerEventPatch {
  title?: string;
  start?: string;
  end?: string;
  attendees?: string[];
  organizer?: string;
  location?: string;
  meeting_url?: string;
  topics?: string[];
  focus?: boolean;
  focus_before?: number;
  session_id?: string | null;
  body?: string;
}

export interface SpeakerEnrollmentRow {
  id: string;
  source_session_id: string | null;
  start_time: number | null;
  end_time: number | null;
  duration: number;
  quality_score: number | null;
  approved_at: string | null;
}

export interface SpeakerSessionRef {
  session_id: string;
  title: string;
  created_at?: string | null;
}

export interface SpeakerSummary {
  id: string;
  display_name: string;
  aliases: string[];
  active: boolean;
  enrollments: number;
  seconds: number;
  sessions: number;
  last_seen_session?: string | null;
  last_seen_at?: string | null;
  people_path?: string | null;
  notes?: string | null;
}

export interface SpeakerDetail extends SpeakerSummary {
  enrollment_rows: SpeakerEnrollmentRow[];
  recent_sessions: SpeakerSessionRef[];
}

export interface SpeakerPatch {
  display_name?: string;
  aliases?: string[];
  notes?: string;
  reidentify?: boolean;
}

export interface SpeakerMergeResult {
  into: string;
  speaker: SpeakerDetail;
  affected_sessions: string[];
  job_id?: string | null;
}

export interface SpeakerPeopleResult {
  path: string;
  created: boolean;
}

export class HttpError extends Error {
  constructor(
    public status: number,
    public detail: string,
  ) {
    super(`HTTP ${status}: ${detail}`);
    this.name = "HttpError";
  }
}

// ── Share links ("dead drops", docs/SHARING.md) ─────────────────────────────

export type { ShareDoc, ShareKind } from "@/share/types";
import type { ShareDoc, ShareKind } from "@/share/types";

export type ShareState = "active" | "locked" | "revoked" | "expired" | "burnt";
export type ShareMode = "frozen" | "live";
export type PasswordMode = "generate" | "custom" | "none";

export interface Share {
  id: string;
  kind: ShareKind;
  ref: string;
  title: string;
  mode: ShareMode;
  /** `origin: "notify"`: Pawn made it for a Matrix notification. */
  options: { anonymize?: boolean; origin?: string };
  has_password: boolean;
  state: ShareState;
  created_at: string | null;
  expires_at: string | null;
  max_opens: number | null;
  opens: number;
  failed_total: number;
  revoked_reason: string | null;
  last_opened_at: string | null;
}

export interface ShareSettings {
  default_ttl: string;
  max_ttl: string;
  allow_no_expiry: boolean;
  default_password: boolean;
  public_url: string;
}

export interface ShareList {
  enabled: boolean;
  settings: ShareSettings;
  shares: Share[];
}

export interface ShareSource {
  kind: ShareKind;
  ref: string;
  anonymize?: boolean;
}

export interface ShareCreate extends ShareSource {
  ttl: string;
  mode: ShareMode;
  password_mode: PasswordMode;
  password?: string;
  max_opens?: number | null;
}

export interface SharePatch {
  ttl?: string;
  mode?: ShareMode;
  password_mode?: PasswordMode;
  password?: string;
  unlock?: boolean;
}

/** `link` is empty unless `sharing.public_url` is set; `path` always works. */
export interface ShareLink {
  share: Share;
  password: string | null;
  path: string;
  link: string;
}

export interface ShareAccess {
  at: string;
  ip: string;
  user_agent: string;
  outcome: string;
}

/** Everything the portal UI needs from the server (HTTP client or the mock). */
// ── Assistants (voice assistants: phone + laptop) ─────────────────────────────

/** `reader` is Pawn Reader, the e-reader app: it only syncs the library. */
export type AssistantKind = "phone" | "desktop" | "reader";

/** A code to type on the e-reader; good once, for `expires_in` seconds. */
export interface ReaderPairCode {
  code: string;
  expires_in: number;
  /** SHA-256 of the server's own certificate, "" when a proxy does TLS. */
  fingerprint: string;
}
export type PresenceState = "active" | "idle" | "away";

export interface AssistantPresence {
  state?: PresenceState;
  headset?: boolean;
  on_call?: boolean;
  in_session?: boolean;
  last_wake_at?: string;
}

export interface AssistantCommand {
  id: string;
  tool: string;
  args: Record<string, string>;
  action: boolean;
  status: "pending" | "delivered" | "ok" | "denied" | "error" | "expired";
  result: Record<string, unknown> | null;
  created_at: string | null;
  expires_at: string | null;
  completed_at?: string | null;
}

export interface VoiceThread {
  conversation: string;
  device_id: string | null;
  device_name: string | null;
  access: "chat" | "full";
  lang: string;
  state: "active" | "handed_off" | "ended";
  turns: number;
  last_user: string | null;
  last_answer: string | null;
  portal_chat_id: string | null;
  started_at: string | null;
  last_turn_at: string | null;
}

export interface AccessRequest {
  id: string;
  requester_device_id: string;
  approver_device_id: string | null;
  approver_name: string | null;
  conversation: string | null;
  minutes: number;
  status: "pending" | "approved" | "denied" | "expired" | "error";
  message: string | null;
  created_at: string | null;
  expires_at: string | null;
  access_until: string | null;
}

export interface AssistantSummary {
  device_id: string;
  name: string;
  kind: AssistantKind;
  platform: string | null;
  enabled_categories: string[];
  capabilities: string[];
  unifiedpush: boolean;
  created_at: string | null;
  last_seen: string | null;
  presence: AssistantPresence;
  presence_at: string | null;
  thread: VoiceThread | null;
  recent_threads: VoiceThread[];
  commands: AssistantCommand[];
  access_requests: AccessRequest[];
  wake_clips: Record<string, number>;
}

export interface WakeModel {
  version: string;
  name: string;
  sha256: string;
  size: number;
  notes: string | null;
  thresholds: Record<string, number>;
  active: boolean;
  created_at: string | null;
  url: string;
}

export interface AssistantToolSpec {
  action: boolean;
  summary: string;
  args: string[];
}

/** Server browser live view (portal Browser tab, docs/BROWSE.md "Logging in"). */
/** The two server browsers: the web, and the one behind Tor. */
export type BrowserProfile = "server" | "tor";

/** A file you downloaded in the Browser tab, waiting on the server to be saved. */
export interface BrowserDownload {
  id: string;
  profile: BrowserProfile;
  name: string;
  site: string;
  state: "running" | "ready" | "failed";
  /** Read from the content: `book` (EPUB, PDF) and `audio` fit the Library. */
  kind: "book" | "audio" | "file";
  received: number;
  size: number;
  warning: string;
  error: string;
  created: number;
}

export interface BrowserStatus {
  profile?: BrowserProfile;
  /** The browsers that are switched on. */
  profiles?: BrowserProfile[];
  /** Tor only: your named onion sites, and whether Tor is connected. */
  sites?: { name: string; url: string }[];
  tor?: { ready: boolean; progress: number; summary: string; managed: boolean } | null;
  enabled: boolean;
  live_view: "on_demand" | "always" | "off";
  available: boolean;
  reason: string;
  idle_s: number;
  viewer: boolean;
  port_open: boolean;
}

export interface AssistantsOverview {
  assistants: AssistantSummary[];
  wake: { model: WakeModel | null; models: WakeModel[]; clips: Record<string, number> };
  handoff_window_s: number;
  presence_fresh_s: number;
  tools: Record<string, AssistantToolSpec>;
}

export interface AssistantRegistration {
  device_id: string;
  device_token: string;
  name: string;
  kind: AssistantKind;
}

export interface AssistantCommandResult extends AssistantCommand {
  text: string;
}

/** A parking spot or named place the phone marked (a `place` event). */
export interface PlaceMark {
  lat: number;
  lon: number;
  kind: "parking" | "place";
  label: string;
  address: string | null;
  auto: boolean;
  accuracy_m: number | null;
  ts: string;
}

/** GET /v1/devices/{id}/places: map data from the phone's trace and place events. */
export interface PlacesView {
  device: string;
  from: string | null;
  to: string | null;
  tiles: { url: string; attribution: string };
  marks: PlaceMark[];
  /** Continuous stretches of [lat, lon, ts_ms]. */
  path: [number, number, number][][];
  heat: { lat: number; lon: number; minutes: number }[];
  heat_cell_m: number;
  totals: { windows: number; distance_m: number; steps: number; still_s: number; walking_s: number; vehicle_s: number };
}

// ── brainmaps ─────────────────────────────────────────────────────────────

/** Card kinds a brainmap board can pin up. */
export type BrainKind =
  | "item"
  | "thread"
  | "question"
  | "decision"
  | "commitment"
  | "prediction"
  | "hypothesis"
  | "person"
  | "session"
  | "scrap"
  | "note"
  /** A pulse entry the board watches (external news). */
  | "wire"
  /** A web page a board shift read (`read:{id}`). */
  | "web"
  /** A saved Library article on a board (`lib:{id}`). */
  | "article";

export type BrainRole =
  | "mentions"
  | "evidence_for"
  | "evidence_against"
  | "updates"
  | "resolves"
  | "contradicts"
  | "origin"
  | "parent"
  | "owner"
  | "speaker"
  | "source";

/** Who put the string there. */
export type BrainBy = "user" | "pawn" | "goal" | "derived";

export interface BrainAssumption {
  text: string;
  health: "ok" | "weak" | "broken" | string;
}

export interface BrainNodeMeta {
  item_id?: string;
  item_kind?: string;
  observation_id?: string;
  subject_id?: string;
  source_ref?: string;
  start_sec?: number | null;
  momentum?: number | null;
  due?: string | null;
  direction?: string | null;
  owner?: string | null;
  speaker?: string | null;
  assumptions?: BrainAssumption[];
  evidence_count?: number;
  note_key?: string | null;
  by_when?: string | null;
  /** Items board: the user boards this item was sent to (it is filed there). */
  boards?: { name: string; title: string }[];
  /** Why this card is on the board: the reason on its strongest string. */
  why?: string | null;
  /** The role of the string the reason comes from (evidence_for, evidence_against…). */
  why_role?: string | null;
  /** Restatements folded under this card (same point, other meetings). */
  stack?: BrainStackEntry[];
  /** Distinct sessions / speakers across the card and its stack. */
  stack_sources?: number;
  stack_speakers?: number;
  [key: string]: unknown;
}

/** One restatement folded under an evidence card. */
export interface BrainStackEntry {
  id: string;
  title: string;
  quote?: string | null;
  speaker?: string | null;
  source_ref?: string | null;
  start_sec?: number | null;
  why?: string | null;
}

export interface BrainNode {
  id: string;
  kind: BrainKind;
  title: string;
  body?: string | null;
  quote?: string | null;
  tone?: string | null;
  status: string;
  origin?: string | null;
  proposed: boolean;
  meta: BrainNodeMeta;
  /** Verbs the server allows on this card (item verbs, accept, dismiss, spill, council). */
  actions: string[];
}

export interface BrainEdge {
  id: string;
  from: string;
  to: string;
  role: BrainRole | string;
  by: BrainBy | string;
  cuttable: boolean;
  score?: number | null;
  /** Tied since the user last looked at the board ("while you slept"). */
  new?: boolean;
  /** One line on why the card bears on the other end (board night job, dreaming). */
  why?: string | null;
}

export interface BrainSuggestion {
  id: string;
  from: string;
  to: string;
  role: BrainRole | string;
  reason: string;
  score: number | null;
  /** Board proposals (`prop:` ids): who proposed it, chat or night. */
  by?: string;
}

export interface BrainGraphMeta {
  name: string;
  title: string;
  kind: BoardKind;
  chat_id?: string | null;
  subject_id?: string | null;
  seen_at?: string | null;
  spec?: BoardSpec;
  state?: BoardState;
  /** Cards dropped on the board and not sorted yet (not drawn on the wall). */
  tray_count?: number;
  /** The view the board was last shown in (null: Case for a question board, else Web). */
  view?: BoardView | null;
  verdict?: BoardVerdict | null;
  autonomy?: BoardAutonomy | null;
  /** What Pawn (or a lens) did since the user last looked, by log action. */
  since?: Record<string, number>;
  /** Items board: open items pinned to a user board (hidden unless show_filed). */
  filed_count?: number;
  show_filed?: boolean;
  /** Items board: the card whose web is shown (set when loaded with `web`). */
  web?: string;
}

export interface BrainGraph {
  board: string;
  meta?: BrainGraphMeta;
  nodes: BrainNode[];
  edges: BrainEdge[];
  suggestions: BrainSuggestion[];
  proposals?: BoardProposal[];
  /** Cards folded into a stack: folded id → the stack's card id. */
  aliases?: Record<string, string>;
  emergence_enabled: boolean;
  truncated: boolean;
}

// ── user boards ───────────────────────────────────────────────────────────

/** items = the built-in board; lens = a saved query; manual = pins only; question = worked overnight. */
export type BoardKind = "items" | "lens" | "manual" | "question";

export interface BoardSpec {
  q?: string;
  subject_ids?: string[];
  subject_kinds?: string[];
  subject_statuses?: string[];
  item_kinds?: string[];
  item_statuses?: string[];
  people?: string[];
  sources?: string[];
  threads?: string[];
  days?: number;
  expand?: boolean;
  /** Also show muted sessions, items and subjects (off by default). */
  include_muted?: boolean;
}

export interface BoardNote {
  id: string;
  title: string;
  body: string;
  sources: string[];
  created_at?: string | null;
}

/** A board's lifecycle (docs/plans/BOARDS_V2.md): a draft has no question yet. */
export type BoardState = "draft" | "open" | "stalled" | "concluded" | "dropped";

export type BoardView = "case" | "matrix" | "web";

/** The board's current answer, kept by Pawn's shifts (phase 3). */
export interface BoardVerdict {
  claim_id?: string | null;
  leading_title?: string | null;
  confidence?: "low" | "medium" | "high" | null;
  summary?: string | null;
  /** What moved since the last verdict. */
  changed?: string | null;
  gaps?: string[];
  /** A stalled board: the one thing Pawn asks the user. */
  ask?: string | null;
  /** Shifts in a row with nothing that tells the claims apart / with no change. */
  quiet?: number;
  stale?: number;
  /** Drafts: themes and candidate questions with how much of the board they cover. */
  themes?: { name: string; cards: string[] }[];
  candidates?: { question: string; cards: string[]; coverage: number }[];
  updated_shift?: string | null;
}

export type BoardAutonomy = "full" | "propose" | "off";
export type BoardShiftTrigger = "drop" | "manual" | "night";
export type BoardShiftStatus = "queued" | "running" | "done" | "stopped" | "failed" | "undone" | "skipped";

/** One working session by Pawn on a board. */
export interface BoardShift {
  id: string;
  board: string;
  trigger: BoardShiftTrigger;
  status: BoardShiftStatus;
  /** What it is doing now ("sorting 3 card(s) from the tray"). */
  progress: string | null;
  job_id: string | null;
  started_at: string | null;
  ended_at: string | null;
  budget_used: { llm_calls?: number };
  stats: {
    placed?: number;
    merged?: number;
    discarded?: number;
    proposed?: number;
    found?: number;
    rated?: number;
    claims_added?: string[];
    claims_retired?: string[];
    /** Phase 4: web pages read, cited ones, pages Sources refused, the brief's note. */
    pages?: number;
    web_found?: number;
    refused?: number;
    brief?: string;
    library_found?: number;
    /** Phase 5: candidates left out because they look like ones you undid. */
    learned_skips?: number;
    dreamed?: number;
    narrowed?: string;
    split?: string[];
  };
  report_md: string | null;
  verdict_before: BoardVerdict | null;
  verdict_after: BoardVerdict | null;
  state_before: BoardState | null;
  state_after: BoardState | null;
  error: string | null;
}

export interface Board {
  name: string;
  title: string;
  kind: BoardKind;
  spec: BoardSpec;
  /** On the wall (ledger state `placed`). */
  pins: string[];
  /** Dropped on the board, not sorted onto the wall yet. */
  tray?: string[];
  tray_count?: number;
  /** Discarded (off the board, with a reason in the ledger). */
  hidden: string[];
  state?: BoardState;
  autonomy?: BoardAutonomy | null;
  /** Which sites shifts may read for this board (on top of the global rules). */
  sources?: BoardSources | null;
  /** Per-board shift limits overriding Settings → Boards. */
  budget?: BoardBudget | null;
  view?: BoardView | null;
  verdict?: BoardVerdict | null;
  refreshed_at?: string | null;
  notes: BoardNote[];
  folder_id: string | null;
  tags: string[];
  pinned: boolean;
  archived: boolean;
  chat_id: string | null;
  subject_id: string | null;
  seen_at: string | null;
  created_at: string | null;
  updated_at: string | null;
}

/** One card's ledger row, plus the card as the board draws it (null when its source is gone). */
export interface TrayCard {
  ref: string;
  state: "tray" | "placed" | "discarded";
  why: string | null;
  added_by: string;
  created_at: string | null;
  decided_at: string | null;
  node: BrainNode | null;
}

/** One row of a board's activity log: what was done, by whom, and whether it can be undone. */
export interface BoardLogEntry {
  id: string;
  board: string;
  shift_id: string | null;
  at: string;
  actor: "user" | "pawn" | string;
  action: string;
  target_ref: string | null;
  before: Record<string, unknown> | null;
  after: Record<string, unknown> | null;
  why: string | null;
  evidence_refs: string[];
  url: string | null;
  undone_at: string | null;
  undone_by: string | null;
  undoable: boolean;
}

export interface BoardCreate {
  title?: string;
  kind?: Exclude<BoardKind, "items">;
  spec?: BoardSpec;
  nodes?: string[];
  folder_id?: string | null;
  tags?: string[];
  chat_id?: string | null;
  question?: string;
  subject_id?: string | null;
}

export interface BoardPatch {
  title?: string;
  folder_id?: string;
  unfile?: boolean;
  tags?: string[];
  pinned?: boolean;
  archived?: boolean;
  spec?: BoardSpec;
  /** Remember the view the board is shown in. */
  view?: BoardView;
  /** Pawn's autonomy on this board; "" goes back to the global default. */
  autonomy?: BoardAutonomy | "";
  /** Per-board shift limits; {} clears them. */
  budget?: BoardBudget;
}

export interface BoardSources {
  /** open: any site but `deny`; allow_only: only `allow`. A host covers its subdomains. */
  mode: "open" | "allow_only";
  allow: string[];
  deny: string[];
}

export interface BoardBudget {
  max_llm_calls?: number;
  max_minutes?: number;
  max_pages?: number;
  max_steps?: number;
}

/** A web page a shift read for a board. */
export interface BoardRead {
  id: string;
  board: string;
  shift_id: string | null;
  url: string;
  host: string;
  title: string;
  quote: string | null;
  why: string | null;
  /** cited (a web card) | read (opened, not used) | refused (Sources) */
  status: "cited" | "read" | "refused";
  note_key: string | null;
  created_at: string | null;
}

/** One board on the case wall. */
export interface WallTile {
  name: string;
  title: string;
  kind: BoardKind;
  state: BoardState;
  autonomy: BoardAutonomy;
  question: string | null;
  leading: string | null;
  confidence: "low" | "medium" | "high" | null;
  summary: string | null;
  ask: string | null;
  cards: number;
  tray_count: number;
  last_shift: { status: BoardShiftStatus; trigger: BoardShiftTrigger; at: string | null } | null;
  updated_at: string | null;
  pinned: boolean;
}

export interface BoardWall {
  boards: WallTile[];
  /** Boards that have the same cards on their walls. */
  links: { a: string; b: string; count: number; refs: string[] }[];
  learning: {
    accept: number;
    reject: number;
    ranker: { status?: string | null; labels?: number | null; auc?: number | null; needed?: number | null };
  } | null;
}

export interface BoardProposal {
  id: string;
  board: string;
  chat_id: string | null;
  run_id: string | null;
  origin: "chat" | "night" | string;
  kind: "string" | "card" | "group" | "pin";
  payload: Record<string, unknown>;
  status: "proposed" | "accepted" | "rejected";
  created_at: string | null;
  decided_at: string | null;
}

export interface BrainGraphParams {
  statuses?: string;
  kinds?: string;
  focus?: string;
  limit?: number;
  /** Items board: also show items already sent to a user board. */
  show_filed?: boolean;
  /** Items board: only the web around this card (2 hops, at most 25 cards). */
  web?: string;
}

export interface BrainPos {
  x: number;
  y: number;
  pinned?: boolean;
}

export interface BrainViewport {
  x: number;
  y: number;
  zoom: number;
}

export interface BrainLayout {
  positions: Record<string, BrainPos>;
  viewport: BrainViewport | null;
}

export interface BrainTieResult {
  edge: BrainEdge;
  receipt: string;
}

export interface BrainLassoBody {
  title?: string;
  into?: string;
  node_ids: string[];
}

export interface BrainLassoResult {
  subject: BrainNode;
  edges: BrainEdge[];
}

/** Emergence subject as `/v1/emergence/subjects/{id}` returns it. */
export interface EmergenceSubject {
  id: string;
  kind: string;
  title: string;
  slug: string;
  origin: string;
  status: string;
  state_md?: string | null;
  fields: Record<string, unknown>;
  momentum?: number | null;
  source_ref?: string | null;
  parent_id?: string | null;
  note_key?: string | null;
  last_evidence_at?: string | null;
  created_at?: string | null;
  updated_at?: string | null;
}

export interface EmergenceObservation {
  id: string;
  type: string;
  text: string;
  context: string;
  quote: string;
  speaker_name: string;
  start_sec: number | null;
  fields: Record<string, unknown>;
  status: string;
  created_at: string | null;
  source_ref: string;
  source_kind: string;
  role: string;
  linked_at: string | null;
}

export interface EmergenceSubjectEvent {
  id?: string;
  subject_id: string;
  kind: string;
  at: string;
  diff: Record<string, unknown>;
}

export interface EmergenceSubjectDetail {
  subject: EmergenceSubject;
  observations: EmergenceObservation[];
  events: EmergenceSubjectEvent[];
}

export type EmergenceStatus = "active" | "dismissed" | "done" | "parked" | "resolved" | "open";

// ── Web notes (browser companion; docs/BROWSER_COMPANION.md) ──

/** A note made with the browser companion: a portal annotation with `target_kind: web`. */
export interface WebNote {
  id: string;
  /** Canonical page URL (the annotation's target_ref). */
  url: string;
  /** The URL the note was made on. */
  page_url: string;
  page_title: string;
  anchor: TextAnchor | null;
  /** The highlighted text, "" for a page-level note. */
  quote: string;
  body_md: string;
  tags: string[];
  color: string | null;
  side_chat_id: string | null;
  created_at: string | null;
  updated_at: string | null;
}

// ── Trail (browsing history from the browser companion) ──

export interface TrailRange {
  /** ISO timestamps; visits in [from, to). */
  from?: string;
  to?: string;
  domain?: string;
}

export interface TrailPage {
  id: string;
  /** Canonical URL. */
  url: string;
  /** The URL last visited (open this one). */
  open_url: string;
  title: string;
  domain: string;
  first_seen: string | null;
  last_seen: string | null;
  visit_count: number;
  dwell_total_s: number;
  /** Readable text was kept (searchable by meaning). */
  has_text: boolean;
  indexed: boolean;
  library_id: string | null;
  snippet?: string;
  score?: number;
}

export interface TrailVisit {
  id: string;
  visited_at: string;
  left_at: string | null;
  dwell_s: number;
  referrer: string | null;
  transition: string | null;
  device: string | null;
  page: TrailPage;
}

export interface TrailPageDetail extends TrailPage {
  text: string;
  visits: { visited_at: string; dwell_s: number; referrer: string | null; device: string | null }[];
}

export interface TrailConfig {
  enabled: boolean;
  dwell_text_s: number;
  denylist: string[];
  retention_days: number;
}

/** Omitted fields stay. */
export interface WebNotePatch {
  body_md?: string;
  tags?: string[];
  color?: string | null;
}

// ── Drops (quick text drops on a nested timeline; docs/PORTAL.md "Drops") ──

export type DropStatus = "raw" | "proposed" | "nested";
export type DropSource = "portal" | "voice" | "chat" | "matrix" | "obsidian";

export interface DropProposal {
  action: "attach" | "new_thread" | "standalone";
  thread_id?: string | null;
  parent_id?: string | null;
  title?: string;
  confidence?: number;
}

export interface Drop {
  id: string;
  /** A thread groups drops and has no text of its own. */
  kind: "drop" | "thread";
  note_key: string | null;
  source: DropSource;
  device: string | null;
  title: string;
  text: string | null;
  thread_id: string | null;
  parent_id: string | null;
  status: DropStatus;
  proposal: DropProposal | null;
  extract: boolean;
  pinned: boolean;
  captured_at: string | null;
  /** Reminder drops ("ricordami …"): when it fires (UTC ISO). */
  remind_at?: string | null;
  remind_state?: DropRemindState | null;
  fired_at?: string | null;
  /** The spoken time phrase ("tra qualche ora"). */
  when_text?: string | null;
  /** The time is a fallback guess: the model could not read the phrase. */
  remind_guess?: boolean;
}

/** `firing` is transient while the server delivers it. */
export type DropRemindState = "pending" | "firing" | "fired" | "done" | "failed";

export interface DropsTimeline {
  date: string;
  days: number;
  drops: Drop[];
  threads: Drop[];
  /** With `reminders=true`: open reminders (any day) and those fired in the last day. */
  reminders?: Drop[];
}

export interface DropReceipt {
  id: string;
  note_key: string;
  status: DropStatus;
  duplicate: boolean;
  remind_at?: string | null;
}

export interface DropCreate {
  text: string;
  extract?: boolean;
  /** Make it a reminder: ISO time (no offset = server local) … */
  remind_at?: string;
  /** … or a phrase for the server to resolve ("tra due ore"). */
  when?: string;
  lang?: string;
}

/** `thread_id: "new"` starts a thread; `null` takes the drop out of its thread. */
export interface DropPatch {
  title?: string;
  thread_id?: string | null;
  parent_id?: string | null;
  pinned?: boolean;
  extract?: boolean;
  /** ISO time (no offset = server local); `null` turns the reminder off. */
  remind_at?: string | null;
}

// ── Library (docs/LIBRARY.md) ──────────────────────────────────────────────

export type LibraryStatus = "unread" | "read" | "archived";
export type LibraryShelf =
  | "all"
  | "intake"
  | "untagged"
  | "duplicates"
  | "dead"
  | "stale"
  | "listen"
  | "music"
  | "podcasts"
  | "books"
  | "archived";

/** A narration voice: `engine:name` (`kokoro:if_sara`, `xtts:davide`, `xtts:@Ana Florence`). */
export interface LibraryVoice {
  id: string;
  engine: string;
  name: string;
  languages: string[];
  cloned?: boolean;
  note?: string;
}

/** Narration languages, engines and voices (GET /v1/portal/library/voices). */
export interface LibraryLanguages {
  languages: { code: string; name: string; engines?: string[] }[];
  /** library.narration_language ("" = the article's own language). */
  default: string;
  summary: string;
  engines?: string[];
  voices?: LibraryVoice[];
  /** library.voices: language → voice id. */
  per_language?: Record<string, string>;
  default_voice?: string;
}

export interface LibraryItem {
  id: string;
  url: string;
  source_url: string;
  title: string;
  site: string;
  author: string;
  published: string;
  lang: string;
  image: string;
  note_path: string;
  status: LibraryStatus;
  collection: string;
  position: number;
  tags: string[];
  auto_tags: string[];
  summary: string;
  key_points: string[];
  entities: string[];
  why: string;
  relevance: number | null;
  word_count: number;
  reading_minutes: number;
  enrich_status: "pending" | "running" | "done" | "failed";
  enrich_log: string[];
  narration_status: string;
  audio_path: string;
  audio_seconds: number | null;
  /** `article` (saved page; audio = its narration), `audio` (uploaded track)
   * or `book` (file on the e-reader; its text is served by chapter). */
  kind?: "article" | "audio" | "book";
  /** `file`: vault key of the book file, when Pawn has it (saved from the Browser tab). */
  book?: { format?: string; pages?: number; parts?: number; held?: number; file?: string; bytes?: number } | null;
  artist?: string;
  album?: string;
  track?: number | null;
  /** Set on episodes saved from a podcast feed (docs/plans/SOURCES.md). */
  podcast?: LibraryPodcast | null;
  /** Resume position (seconds) from the last assistant/portal playback. */
  play_position_s?: number | null;
  played_at?: string | null;
  /** Artwork: whether it has one, and its signed link (lists only). */
  cover?: boolean;
  cover_url?: string;
  check_status: "" | "ok" | "dead" | "moved" | "changed";
  checked_at: string | null;
  origin: Record<string, unknown>;
  saved_at: string | null;
  updated_at: string | null;
  read_at: string | null;
  triaged_at: string | null;
  duplicate_of?: string;
}

export interface BookPart {
  part: number;
  title: string;
  level: number;
  /** "p. 12-31" on a PDF, "" otherwise. */
  pages: string;
  chars: number;
  /** Whether the reader has sent its text. */
  here: boolean;
  summary: string;
  marks: number;
}

/** A mark made on the e-reader (an annotation of kind `web` on the book's address). */
export interface BookMark {
  id: string;
  part: number;
  start: number;
  end: number;
  label: string;
  quote: string;
  body_md: string;
  color: string;
  /** Pawn's answer to a `?` note. */
  answer: string;
  /** Handwriting that has not been read yet. */
  unread_ink: boolean;
  side_chat_id: string;
  /** Set for ink on a printed PDF page. */
  pdf_page: number | null;
}

/** GET /v1/portal/library/{id}/parts: contents and marks, no text. */
export interface BookOutline {
  id: string;
  toc: { part: number; level: number; title: string }[];
  parts: BookPart[];
  marks: BookMark[];
}

export interface BookPartText {
  part: number;
  title: string;
  pages: string;
  markdown: string;
  here: boolean;
  url: string;
}

export interface LibraryChapter {
  start_s: number;
  title: string;
}

/** `media_meta.podcast` of an episode saved from a feed. */
export interface LibraryPodcast {
  show: string;
  publisher?: string;
  feed_url: string;
  guid: string;
  page?: string;
  episode_no?: number | null;
  chapters?: LibraryChapter[];
  alternatives?: string[];
  transcript?: { status: "found" | "none"; source?: string; format?: string };
  enclosure?: string;
}

// ── Sources (docs/plans/SOURCES.md) ────────────────────────────────────────

export interface SourceAsset {
  role: string;
  url: string;
  text: string;
  mime: string;
  size: number | null;
  format: string;
}

export interface SourceCandidate {
  guid: string;
  title: string;
  published: string;
  duration_s: number | null;
  feed_url: string;
  show: string;
  match?: { score: number; title: number; date_ok: boolean | null; duration_ok: boolean | null };
}

/** What a link points to (POST /v1/portal/sources/resolve). */
export interface SourceBundle {
  resolver: string;
  identity: string;
  title: string;
  source_url: string;
  canonical_url: string;
  primary: SourceAsset | null;
  companions: SourceAsset[];
  meta: {
    show?: string;
    publisher?: string;
    feed_url?: string;
    published?: string;
    duration_s?: number | null;
    episode_no?: number | null;
    chapters?: LibraryChapter[];
    platform?: string;
    is_show?: boolean;
    saved_item_id?: string;
    [key: string]: unknown;
  };
  alternatives: string[];
  destinations: string[];
  unavailable: string;
  candidates: SourceCandidate[];
  ready: boolean;
}

export interface SourceSaveResult {
  job: Job | null;
  item?: LibraryItem;
  created?: boolean;
  bundle?: SourceBundle;
}

export interface LibraryNote extends LibraryItem {
  markdown: string;
  notes: string;
  narration: string;
}

export interface Playlist {
  id: string;
  name: string;
  /** Palette swatch key, "" = default. */
  color: string;
  position: number;
  count: number;
  seconds: number;
  cover_url?: string;
  /** Items in playlist order (repeats kept). */
  item_ids: string[];
}

export interface PlaylistDetail extends Playlist {
  entries: { entry_id: string; item: LibraryItem }[];
}

export interface PlayerEntry {
  key: string;
  item_id: string;
  title: string;
  artist: string;
  album: string;
  collection: string;
  kind: "article" | "audio";
  podcast: boolean;
  chapters: LibraryChapter[];
  seconds: number | null;
  audio: boolean;
  narration_status: string;
  resume_s: number;
  cover_url: string;
}

export type RepeatMode = "off" | "all" | "one";

/** The shared queue (docs/LIBRARY.md#player). */
export interface PlayerState {
  rev: number;
  command_seq: number;
  changed_by: string;
  entries: PlayerEntry[];
  index: number;
  current_key: string;
  position_s: number;
  state: "playing" | "paused";
  shuffle: boolean;
  repeat: RepeatMode;
  holder: { id: string; name: string } | null;
  updated_at: string;
}

export type PlayerEditOp =
  | "replace"
  | "next"
  | "add"
  | "remove"
  | "move"
  | "clear"
  | "clear_played"
  | "shuffle"
  | "repeat";

export interface PlayerEdit {
  op: PlayerEditOp;
  client_id: string;
  rev?: number;
  item_ids?: string[];
  keys?: string[];
  key?: string;
  before?: string;
  index?: number;
  play?: boolean;
  value?: string;
}

export interface PlayerControl {
  op: "play" | "pause" | "stop" | "next" | "prev" | "seek" | "jump";
  client_id: string;
  key?: string;
  seconds?: string;
}

export interface PlayerReport {
  client_id: string;
  key: string;
  position_s: number;
  playing: boolean;
  finished?: boolean;
}

export interface LibraryListParams {
  q?: string;
  shelf?: LibraryShelf;
  tag?: string;
  collection?: string;
  sort?: string;
  desc?: boolean;
  limit?: number;
}

export interface LibraryCollectionInfo {
  name: string;
  position: number;
  color: string;
  count: number;
}

export interface LibraryCounts {
  shelves: Record<LibraryShelf, number>;
  unread: number;
  tags: { tag: string; count: number }[];
  collections: LibraryCollectionInfo[];
  listen_minutes: number;
}

export interface LibraryPatch {
  title?: string;
  status?: LibraryStatus;
  tags?: string[];
  collection?: string;
  position?: number;
  accept_tags?: boolean;
  /** Audio items: track artist / album. */
  artist?: string;
  album?: string;
  /** Audio items: new media file name (extension kept). */
  filename?: string;
  /** A new title also renames the note (and a track's file); false keeps them. */
  rename_files?: boolean;
}

export type LibraryBulkOp =
  | "status"
  | "tag_add"
  | "tag_remove"
  | "collection"
  | "enrich"
  | "narrate"
  | "delete";

export interface LibraryBulkResult {
  updated?: number;
  deleted?: number;
  queued?: number;
  undo?: string;
}

export interface LibraryTagMerge {
  from: string;
  to: string;
  reason: string;
}

export interface PortalApi {
  listShares(): Promise<ShareList>;
  createShare(body: ShareCreate): Promise<ShareLink>;
  previewShare(body: ShareSource): Promise<{ doc: ShareDoc; warnings: string[] }>;
  patchShare(id: string, body: SharePatch): Promise<{ share: Share; password: string | null }>;
  reissueShare(id: string): Promise<ShareLink>;
  revokeShare(id: string): Promise<{ share: Share }>;
  revokeAllShares(): Promise<{ revoked: number }>;
  shareAccess(id: string): Promise<ShareAccess[]>;
  readonly mock: boolean;
  health(): Promise<boolean>;
  /** Cheap authenticated probe used to validate a token. */
  checkToken(): Promise<void>;

  listChats(params?: ChatListParams): Promise<Chat[]>;
  createChat(body?: ChatCreate): Promise<Chat>;
  getChat(id: string, opts?: { includeArchived?: boolean }): Promise<ChatDetail>;
  archiveChatMessages(id: string, before: string): Promise<ChatArchiveState & { archived: number }>;
  unarchiveChatMessages(id: string): Promise<ChatArchiveState & { restored: number }>;
  patchChat(id: string, body: ChatPatch): Promise<Chat>;
  deleteChat(id: string): Promise<void>;
  moveChats(ids: string[], folderId: string | null): Promise<void>;
  sendMessage(
    chatId: string,
    body: MessageCreate,
    handlers: ChatStreamHandlers,
    signal?: AbortSignal,
  ): Promise<void>;

  listFolders(): Promise<FolderTree>;
  createFolder(body: FolderCreate): Promise<Folder>;
  patchFolder(id: string, body: FolderPatch): Promise<Folder>;
  deleteFolder(id: string): Promise<void>;

  listTags(): Promise<TagTrees>;
  renameTag(from: string, to: string): Promise<number>;
  getStyles(): Promise<Styles>;
  setEntryStyle(body: EntryStyleSet): Promise<EntryStyle | null>;
  setTagStyle(tag: string, color: string | null): Promise<string | null>;
  search(q: string, limit?: number): Promise<SearchResults>;
  linkPreview(url: string, origin: string): Promise<LinkPreview>;
  linkRead(url: string): Promise<LinkRead>;

  libraryList(params?: LibraryListParams): Promise<{ items: LibraryItem[]; total: number }>;
  libraryCounts(): Promise<LibraryCounts>;
  libraryLookup(url: string): Promise<LibraryItem | null>;
  librarySave(body: {
    url: string;
    origin?: Record<string, unknown>;
    selection?: string;
    narrate?: boolean;
    lang?: string;
    voice?: string;
  }): Promise<{ item: LibraryItem; created: boolean }>;
  libraryGet(id: string): Promise<LibraryNote>;
  bookOutline(id: string): Promise<BookOutline>;
  bookPart(id: string, part: number): Promise<BookPartText>;
  libraryPatch(id: string, body: LibraryPatch): Promise<LibraryItem>;
  libraryDelete(id: string): Promise<void>;
  libraryBulk(ids: string[], op: LibraryBulkOp, args?: Record<string, unknown>): Promise<LibraryBulkResult>;
  libraryUndo(token: string): Promise<void>;
  libraryDuplicates(): Promise<LibraryItem[][]>;
  libraryMerge(keep: string, ids: string[]): Promise<LibraryItem>;
  libraryTags(suggest?: boolean): Promise<{
    tags: { tag: string; count: number }[];
    rejected: string[];
    merges?: LibraryTagMerge[];
  }>;
  libraryRenameTag(from: string, to: string): Promise<LibraryBulkResult>;
  libraryUpsertCollection(body: {
    name: string;
    new_name?: string;
    position?: number;
    color?: string;
  }): Promise<void>;
  libraryDeleteCollection(name: string): Promise<void>;
  libraryCheck(ids?: string[]): Promise<void>;
  libraryEnrich(id: string): Promise<void>;
  libraryReread(id: string): Promise<LibraryItem>;
  /** Narrate one item; `lang` / `voice` pick them for this run ("" = default). */
  libraryNarrate(id: string, lang?: string, voice?: string): Promise<void>;
  /** Add an audio file (music, podcast) as a library `audio` item. */
  libraryUpload(file: File, opts?: { collection?: string; tags?: string[] }): Promise<{ item: LibraryItem; created: boolean }>;
  libraryLanguages(): Promise<LibraryLanguages>;
  /** Playable URL of the item's audio (a signed, Range-served link). */
  libraryAudioUrl(id: string): Promise<string>;
  /** A server-relative signed link (cover art) as the app can load it. */
  mediaHref(path: string): string;

  libraryPlaylists(): Promise<Playlist[]>;
  libraryPlaylist(id: string): Promise<PlaylistDetail>;
  libraryPlaylistCreate(name: string, itemIds?: string[]): Promise<PlaylistDetail>;
  libraryPlaylistPatch(id: string, body: { name?: string; color?: string; position?: number }): Promise<void>;
  libraryPlaylistDelete(id: string): Promise<void>;
  libraryPlaylistAdd(id: string, itemIds: string[], after?: string): Promise<PlaylistDetail & { added?: string[] }>;
  libraryPlaylistRemove(id: string, entryIds: string[]): Promise<PlaylistDetail>;
  libraryPlaylistMove(id: string, entryId: string, after: string): Promise<PlaylistDetail>;

  playerState(): Promise<PlayerState>;
  playerQueue(body: PlayerEdit): Promise<PlayerState>;
  playerControl(body: PlayerControl): Promise<PlayerState>;
  playerClaim(clientId: string, name: string, play?: boolean): Promise<PlayerState>;
  playerReport(body: PlayerReport): Promise<{ accepted: boolean }>;
  /** Follow the queue until the stream ends or `signal` aborts. */
  playerStream(clientId: string, name: string, onState: (s: PlayerState) => void, signal: AbortSignal): Promise<void>;

  /** Which source resolver handles a link (null: the reader). */
  sourceClaims(url: string): Promise<string | null>;
  resolveSource(url: string, pick?: { guid: string; feed_url: string }): Promise<SourceBundle>;
  /** Save in the background; 409 → `bundle` with candidates to pick from. */
  saveSource(
    url: string,
    opts?: { guid?: string; feed_url?: string; collection?: string; tags?: string[] },
  ): Promise<SourceSaveResult>;

  forkChat(chatId: string, messageId: string, title?: string): Promise<Fork>;

  listClips(params?: { tag?: string; chat_id?: string }): Promise<Clip[]>;
  getClip(id: string): Promise<Clip>;
  createClip(body: ClipCreate): Promise<Clip>;
  patchClip(id: string, body: ClipPatch): Promise<Clip>;
  deleteClip(id: string): Promise<void>;
  /** Write the clip to the scratchpad (or *path*); returns the vault key. */
  saveClip(id: string, path?: string): Promise<FileStat>;

  listAnnotations(params?: AnnotationListParams): Promise<Annotation[]>;
  createAnnotation(body: AnnotationCreate): Promise<Annotation>;
  patchAnnotation(id: string, body: AnnotationPatch): Promise<Annotation>;
  deleteAnnotation(id: string): Promise<void>;

  listFiles(prefix?: string): Promise<FileListing>;
  listAllFiles(prefix?: string): Promise<string[]>;
  readFile(key: string): Promise<FileContent>;
  readFileBlob(key: string): Promise<Blob>;
  writeFile(key: string, content: string, etag: string, opts?: { keepalive?: boolean }): Promise<FileStat>;
  moveFile(src: string, dst: string, overwrite?: boolean): Promise<FileStat>;
  /** *purge* also forgets indexed text and annotations of the file. */
  deleteFile(key: string, purge?: boolean): Promise<void>;
  recentEdits(limit?: number): Promise<RecentEdit[]>;
  noteCrypto(): Promise<NoteCryptoParams | null>;
  setNoteCrypto(params: NoteCryptoParams): Promise<void>;
  /** *folder*: "" = scratchpad, "/" = vault root. 409 when it exists and not *overwrite*. */
  uploadFile(file: File, folder?: string, opts?: UploadOptions): Promise<FileStat>;
  listVaultFolders(): Promise<string[]>;
  createVaultFolder(path: string): Promise<string>;
  /** Rename or move a folder with its files; 409 when *dst* exists. */
  moveVaultFolder(src: string, dst: string): Promise<FolderMoved>;
  /** 409 with the number of files unless empty or *recursive*. Returns the deleted keys. */
  deleteVaultFolder(path: string, recursive?: boolean): Promise<string[]>;
  /** Extract an uploaded zip into a new folder under *folder*; the zip is not kept. */
  uploadUnzip(file: File, folder?: string): Promise<UnzipResult>;
  /** Extract a zip already in the vault; 409 when files exist and not *overwrite*. */
  unzipFile(key: string, folder: string, overwrite?: boolean): Promise<UnzipResult>;
  getFileTags(key: string): Promise<FileTags>;
  setFileTags(key: string, tags: string[]): Promise<FileTags>;
  reindexFiles(): Promise<ReindexResult>;

  getWorkspace(name?: string): Promise<Workspace>;
  putWorkspace(layout: Record<string, unknown>, name?: string): Promise<Workspace>;

  listModels(): Promise<ModelCatalog>;
  vaultEvents(since: number, timeout: number, signal?: AbortSignal): Promise<VaultEvents>;

  inboxCounts(opts?: { vault?: boolean }): Promise<InboxCounts>;
  listItems(params?: ItemListParams): Promise<ItemsPage>;
  /** One item by id or short id, whatever its status. */
  getItem(id: string): Promise<InboxItem>;
  itemAction(id: string, action: ItemAction, arg?: string): Promise<ItemActionResult>;
  deleteItems(body: ItemsDeleteBody): Promise<{ deleted: number; receipts: string[] }>;
  bulkItems(ids: string[], action: ItemBulkAction, arg?: string): Promise<ItemsBulkResult>;
  /** Expire open items created before a day (bankruptcy); undo with bulk `reopen`. */
  expireItems(before: string, lanes?: ItemLane[]): Promise<{ count: number; ids: string[] }>;
  inboxBoard(): Promise<InboxBoard>;
  listMutedSources(): Promise<MutedSource[]>;
  muteSource(sourceKind: string, sourceRef: string, reason?: string): Promise<SourceMuteResult>;
  unmuteSource(sourceKind: string, sourceRef: string): Promise<SourceMuteResult>;
  listIdeas(status?: string): Promise<Idea[]>;
  captureIdea(line: string): Promise<string>;
  ideaAction(path: string, action: IdeaActionKind, title?: string): Promise<IdeaActionResult>;
  listCaptureAtoms(scope?: "inbox" | "all"): Promise<CaptureAtom[]>;
  listCaptureCollections(): Promise<CaptureCollection[]>;
  fileCapture(body: CaptureFileBody): Promise<Record<string, unknown>>;

  getSettings(): Promise<SettingsPayload>;
  patchSettings(values: Record<string, unknown>): Promise<SettingsPayload>;
  resetSetting(path: string): Promise<SettingsPayload>;
  patchCatalog(body: CatalogPatch): Promise<SettingsPayload>;
  refreshCatalog(): Promise<SettingsPayload>;
  settingsStatus(): Promise<SettingsStatus>;
  settingsScheduler(): Promise<SchedulerDiagnostics>;
  settingsConfig(): Promise<ConfigDiagnostics>;
  settingsStorage(refresh?: boolean): Promise<StorageHealth>;
  settingsAnalytics(range: AnalyticsRange, refresh?: boolean): Promise<AnalyticsPayload>;
  settingsAnalyticsCalls(q: AnalyticsCallsQuery): Promise<{ kind: "llm" | "tool"; items: AnalyticsCall[] }>;
  settingsBackups(): Promise<BackupsPayload>;
  startBackup(): Promise<{ started: boolean }>;

  // Settings → Browser extension.
  extensionOverview(): Promise<ExtensionOverview>;
  extensionDownload(browser: "chrome" | "firefox"): Promise<{ blob: Blob; filename: string }>;
  extensionReload(installId: string): Promise<{ ok: boolean }>;
  extensionForget(installId: string): Promise<{ ok: boolean }>;

  // Skills (Settings → Skills) and the composer's slash menu.
  listSkills(): Promise<SkillsPayload>;
  createSkill(body: SkillBody): Promise<SkillRow>;
  updateSkill(slug: string, body: SkillBody): Promise<SkillRow>;
  patchSkill(slug: string, body: { enabled?: boolean; auto_select?: boolean | null; autonomy?: SkillAutonomy }): Promise<SkillRow>;
  approveSkill(slug: string, sha256: string): Promise<SkillRow>;
  deleteSkill(slug: string): Promise<{ deleted: string }>;
  installSkillTemplate(id: string): Promise<SkillRow>;
  slashCommands(): Promise<SlashPayload>;
  getSkillProposal(slug: string): Promise<SkillProposal>;
  approveSkillProposal(slug: string, sha256: string): Promise<SkillRow>;
  rejectSkillProposal(slug: string): Promise<{ slug: string; rejected: boolean }>;
  // What Pawn learned about the user, and its own space (docs/PERSONA.md).
  undoLearned(id: string): Promise<LearnedFact>;
  ownSpace(): Promise<OwnSpace>;
  resetOwnSpace(): Promise<{ archived: string | null }>;
  // Browser workflows (Settings → Skills → Workflows, chat confirm cards).
  approveWorkflow(slug: string, sha256: string): Promise<WorkflowRow>;
  patchWorkflow(slug: string, body: { autonomy?: SkillAutonomy; runs_on?: string; approved?: false }): Promise<WorkflowRow>;
  getWorkflowAction(id: string): Promise<WorkflowAction>;
  resolveWorkflowAction(id: string, verb: "approve" | "reject"): Promise<WorkflowAction>;
  // Watch me and the workflow editor.
  recordWorkflow(body: { url: string; message?: string; device?: string; allow?: string }): Promise<DemoCommand>;
  pickWorkflowArea(body: { tab?: string; url?: string; origins?: string[]; role: WorkflowSlot["role"]; prompt: string; device?: string }): Promise<DemoCommand>;
  closeWorkflowTab(body: { tab: string; device?: string }): Promise<DemoCommand>;
  workflowCommand(id: string): Promise<DemoCommandView>;
  draftWorkflow(body: { recording?: unknown; url?: string; name?: string; uses?: RecordedUse[]; param_names?: Record<number, string>; marks?: WorkflowMark[] }): Promise<WorkflowDraft>;
  createWorkflow(body: WorkflowBody): Promise<WorkflowRow>;
  saveWorkflow(slug: string, body: WorkflowBody): Promise<WorkflowRow>;
  deleteWorkflow(slug: string): Promise<{ deleted: string }>;
  dryRunWorkflow(slug: string, params: Record<string, string>, device?: string): Promise<WorkflowAction & { text: string }>;
  workflowSkill(slug: string, body: { slash?: string; title?: string; description?: string }): Promise<SkillRow>;

  // Sessions, Day, Speakers. Append further methods below this block.
  listSessions(params?: ListSessionsParams): Promise<SessionsPage>;
  getSession(id: string): Promise<SessionDetail>;
  sessionTranscript(id: string, words?: boolean): Promise<SessionTranscript>;
  sessionAudioUrl(id: string): Promise<SessionAudioUrls>;
  /** Byte range uses the ``Range`` header (``bytes=start-end``). 206, 200, or 416. */
  sessionAudio(id: string, index: number, range?: string): Promise<Response>;
  createSpeaker(displayName: string): Promise<GallerySpeaker>;
  enrollSession(id: string, body: SessionEnrollBody): Promise<Record<string, unknown>>;
  reidentifySession(id: string): Promise<Record<string, unknown>>;
  relabelSession(id: string, body: { from: string; to: string }): Promise<Record<string, unknown>>;
  reprocessSession(id: string, body: SessionReprocessBody): Promise<Record<string, unknown>>;
  ignoreSessionSpeaker(id: string, body: { from: string; ignore?: boolean }): Promise<Record<string, unknown>>;
  setSessionTrained(id: string, trained?: boolean): Promise<Record<string, unknown>>;
  extractSession(id: string, body?: { items?: boolean; people?: boolean }): Promise<SessionExtractResult>;
  reidentifySessions(body?: BulkReidentifyBody): Promise<{ job_id: string }>;
  /** Display title only; ``null`` / blank goes back to the automatic title. */
  renameSession(id: string, title: string | null): Promise<SessionTrashState>;
  trashSession(id: string): Promise<SessionTrashState>;
  trashSessions(ids: string[]): Promise<{ trashed: string[]; errors: Record<string, string> }>;
  restoreSession(id: string): Promise<SessionTrashState>;
  listSessionTrash(): Promise<SessionTrashPage>;
  /** Delete for good now; ``confirm`` must equal the id. */
  purgeSession(id: string, confirm: string): Promise<SessionPurgeResult>;
  emptySessionTrash(): Promise<{ purged: string[]; failed: Record<string, string> }>;

  plannerDay(date?: string): Promise<PlannerDay>;
  plannerRange(from: string, to: string): Promise<PlannerRange>;
  /** A free-form check on *date* (default today). */
  createCheck(text: string, date?: string): Promise<InboxItem>;
  listPlannerEvents(from?: string, to?: string): Promise<PlannerEvent[]>;
  upsertPlannerEvent(body: PlannerEventCreate): Promise<PlannerEvent>;
  patchPlannerEvent(id: string, body: PlannerEventPatch): Promise<PlannerEvent>;
  linkPlannerEvent(id: string, sessionId: string | null): Promise<PlannerEvent>;
  deletePlannerEvent(id: string): Promise<{ deleted: boolean }>;
  prepPlannerEvent(id: string): Promise<Job>;

  listDrops(date?: string, days?: number, reminders?: boolean): Promise<DropsTimeline>;
  doneDrop(id: string): Promise<Drop>;
  snoozeDrop(id: string, body: { minutes?: number; remind_at?: string }): Promise<Drop>;
  createDrop(body: DropCreate): Promise<DropReceipt>;
  patchDrop(id: string, body: DropPatch): Promise<Drop>;
  deleteDrop(id: string): Promise<{ deleted: string }>;
  acceptDrop(id: string): Promise<Drop>;
  rejectDrop(id: string): Promise<Drop>;
  promoteDrop(id: string): Promise<{ promoted: string }>;

  listWebNotes(params?: { q?: string; limit?: number }): Promise<WebNote[]>;
  listTrailVisits(params?: TrailRange & { q?: string; limit?: number }): Promise<TrailVisit[]>;
  searchTrail(q: string, params?: TrailRange & { limit?: number }): Promise<TrailPage[]>;
  getTrailPage(id: string): Promise<TrailPageDetail>;
  deleteTrailPage(id: string): Promise<void>;
  forgetTrail(body: { domain?: string; from?: string; to?: string }): Promise<{ visits: number; pages: number }>;
  trailConfig(): Promise<TrailConfig>;
  patchWebNote(id: string, body: WebNotePatch): Promise<WebNote>;
  deleteWebNote(id: string): Promise<void>;

  listSpeakers(params?: { q?: string; include_inactive?: boolean }): Promise<SpeakerSummary[]>;
  getSpeaker(id: string): Promise<SpeakerDetail>;
  patchSpeaker(id: string, body: SpeakerPatch): Promise<SpeakerDetail & { referenced_sessions?: number; job_id?: string | null }>;
  deactivateSpeaker(id: string): Promise<SpeakerSummary>;
  deleteEnrollment(speakerId: string, enrollmentId: string): Promise<void>;
  mergeSpeakers(id: string, into: string, reidentify?: boolean): Promise<SpeakerMergeResult>;
  ensureSpeakerNote(id: string): Promise<SpeakerPeopleResult>;

  assistantsOverview(): Promise<AssistantsOverview>;
  browserStatus(profile?: BrowserProfile): Promise<BrowserStatus>;
  browserDownloads(): Promise<BrowserDownload[]>;
  downloadToLibrary(id: string, title?: string): Promise<{ item: LibraryItem; created: boolean }>;
  downloadToVault(id: string, folder: string, name?: string): Promise<{ key: string; size: number }>;
  discardDownload(id: string): Promise<void>;
  registerAssistant(name: string, kind: AssistantKind): Promise<AssistantRegistration>;
  /** A single-use code that pairs Pawn Reader (the e-reader app). */
  readerPairCode(): Promise<ReaderPairCode>;
  /** The handwriting of an annotation (PNG), or null when it has none. */
  annotationInk(id: string): Promise<Blob | null>;
  renameAssistant(id: string, name: string): Promise<AssistantSummary>;
  revokeAssistant(id: string): Promise<{ deleted: string; events_removed: number }>;
  runAssistantCommand(id: string, tool: string, args: Record<string, string>): Promise<AssistantCommandResult>;
  assistantCommands(id: string, limit?: number): Promise<AssistantCommand[]>;
  devicePlaces(id: string, opts?: { from?: string | null; to?: string | null; trace?: boolean }): Promise<PlacesView>;
  publishWakeModel(file: File, opts?: { version?: string; notes?: string }): Promise<WakeModel>;
  activateWakeModel(version: string): Promise<WakeModel>;

  brainmap(board: string, params?: BrainGraphParams): Promise<BrainGraph>;
  brainmapSpill(board: string, subjectId: string): Promise<{ nodes: BrainNode[]; edges: BrainEdge[] }>;
  brainmapTie(board: string, from: string, to: string, role: string): Promise<BrainTieResult>;
  brainmapCut(board: string, edgeId: string): Promise<{ receipt: string }>;
  brainmapSuggestion(
    board: string,
    id: string,
    verdict: "confirm" | "snip",
  ): Promise<{ edge?: BrainEdge | null; receipt: string; reload?: boolean }>;
  brainmapLasso(board: string, body: BrainLassoBody): Promise<BrainLassoResult>;
  getBrainmapLayout(board: string): Promise<BrainLayout>;
  putBrainmapLayout(board: string, layout: BrainLayout): Promise<BrainLayout>;
  listBoards(archived?: boolean): Promise<Board[]>;
  createBoard(body: BoardCreate): Promise<Board>;
  getBoard(name: string): Promise<Board>;
  patchBoard(name: string, patch: BoardPatch): Promise<Board>;
  deleteBoard(name: string): Promise<{ deleted: string }>;
  /** Drop cards on a board: they wait in its tray, unless `place` puts them on the wall. */
  pinToBoard(name: string, nodeIds: string[], place?: boolean): Promise<Board>;
  /** Sort cards: `place` on the wall, `discard` (with a reason), or back to the `tray`. */
  sortBoardTray(name: string, nodeIds: string[], to: "place" | "discard" | "tray", why?: string): Promise<Board>;
  boardTray(name: string, state?: "tray" | "discarded"): Promise<{ cards: TrayCard[] }>;
  boardLog(name: string, params?: { limit?: number; before?: string; actor?: string; target?: string }): Promise<{ entries: BoardLogEntry[] }>;
  undoBoardLog(name: string, id: string): Promise<{ receipt: string; entry: BoardLogEntry }>;
  removeFromBoard(name: string, nodeIds: string[]): Promise<Board>;
  boardSeen(name: string): Promise<Board>;
  /** Give a draft its question (it becomes an open question board), or rephrase it. */
  setBoardQuestion(name: string, question: string): Promise<Board>;
  /** Add a claim (candidate answer) under the board's question. */
  addBoardClaim(name: string, title: string): Promise<{ claim: BrainNode; board: Board }>;
  /** Work this board: start a full shift now. */
  startBoardShift(name: string): Promise<BoardShift>;
  boardShifts(name: string, limit?: number): Promise<{ shifts: BoardShift[]; running: boolean }>;
  /** Pause: stop the running shift, keeping what it did. */
  stopBoardShift(name: string): Promise<BoardShift>;
  undoBoardShift(name: string, id: string): Promise<{ undone: number; kept: string[]; shift: BoardShift }>;
  reopenBoard(name: string): Promise<Board>;
  boardReads(name: string, shiftId?: string): Promise<{ reads: BoardRead[]; hosts: string[] }>;
  setBoardSources(name: string, sources: BoardSources): Promise<Board>;
  /** Never read this site for this board. */
  denyBoardSource(name: string, site: string): Promise<Board>;
  /** Only these sources from now on: the hosts of the web cards on the board. */
  allowOnlyBoardSources(name: string): Promise<Board>;
  boardWall(): Promise<BoardWall>;
  boardChat(name: string): Promise<Chat>;
  decideBoardProposal(
    name: string,
    id: string,
    verdict: "accept" | "reject",
  ): Promise<{ receipt: string; proposal: BoardProposal }>;
  emergenceSubject(id: string): Promise<EmergenceSubjectDetail>;
  emergenceStatus(id: string, status: EmergenceStatus): Promise<{ subject: EmergenceSubject }>;
  emergenceCouncil(id: string): Promise<{ started: string }>;

  /** Messages after *afterSeq* (cards pulses posted since the last look). */
  chatMessagesSince(id: string, afterSeq: number): Promise<Message[]>;
  chatResources(id: string): Promise<ChatResource[]>;

  // Quality loop (docs/QUALITY.md)
  qualityIssues(): Promise<{ data: QualityIssue[]; unseen: number }>;
  qualityIssue(id: string): Promise<QualityIssueDetail>;
  /** Makes the issue's System chat if needed and marks the issue as seen. */
  openQualityIssue(id: string): Promise<{ chat_id: string }>;
  setQualityStatus(id: string, status: QualityStatus): Promise<QualityIssue>;
  mergeQualityIssue(id: string, into: string): Promise<QualityIssue>;
  qualityBrief(id: string): Promise<string>;
  flagAnswer(
    messageId: string,
    body?: { reason?: FlagReason | null; note?: string | null; surface?: "portal" | "slash" },
  ): Promise<AnswerFlag>;
  /** Takes the user's flag back; returns the check's mark when there is one. */
  unflagAnswer(messageId: string): Promise<AnswerFlag | null>;

  listPulses(status?: string): Promise<PulseRow[]>;
  getPulse(id: string): Promise<PulseDetail>;
  pulseAction(id: string, action: "pause" | "resume" | "run" | "approve" | "reject"): Promise<unknown>;
  deletePulse(id: string): Promise<void>;
  undoPulseEvent(eventId: string): Promise<Pulse>;
  pulseChat(id: string): Promise<{ chat_id: string; created: boolean; pulse: Pulse }>;
  pulseEntries(
    id: string,
    opts?: { status?: PulseEntryStatus; q?: string; since?: string; limit?: number },
  ): Promise<PulseEntries>;
  markPulseEntries(id: string, action: PulseMark, keys?: string[] | null): Promise<{ changed: number; unread: number }>;
  pulseSeries(id: string): Promise<PulseRun[]>;
  pulseEvent(eventId: string): Promise<PulseEvent>;
  subscribePulse(id: string, body: PulseSubscribe): Promise<{ subscription: PulseSubscription }>;
  unsubscribePulse(subId: string): Promise<{ subscription: PulseSubscription }>;
  setPulseDisplay(id: string, display: PulseDisplay): Promise<{ pulse: Pulse; event: PulseEvent | null }>;

  getJob(id: string): Promise<Job>;
  jobEvents(onJob: (job: Job) => void, signal?: AbortSignal): Promise<void>;
}
