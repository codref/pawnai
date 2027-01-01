// In-browser mock of the portal API, enabled with VITE_PAWN_MOCK=1.
// State lives in memory only; a reload starts from the seed data again.

import { MockQuality } from "./mockQuality";
import { MOCK_BOOK, mockOutline, mockPart } from "./mockBooks";
import { applyByteRange, silentWav, wavBlob } from "@/lib/wav";
import { frontFromYaml, frontYaml, noteName, splitHead } from "@/lib/noteText";
import { MockBrainmap, mockObservationId } from "./mockBrainmap";
import { egoGraph } from "@/lib/brainmap/graph";
import { MockBoards } from "./mockBoards";
import { MockDrops } from "./mockDrops";
import { MockPlayer } from "./mockPlayer";
import { MockPulses } from "./mockPulses";
import { MockSkills } from "./mockSkills";
import { MockShares } from "./mockShares";
import { MockTrail } from "./mockTrail";
import { GRADIENT_KEYS as MOCK_GRADIENTS, SWATCH_KEYS as MOCK_SWATCHES } from "@/lib/palette";
import {
  type AnswerFlag,
  type FlagReason,
  type QualityIssue,
  type QualityIssueDetail,
  type QualityStatus,
  HttpError,
  type LearnedFact,
  type OwnSpace,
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
  type TrayCard,
  type BrainEdge,
  type BrainGraph,
  type BrainGraphParams,
  type BrainLassoBody,
  type BrainLassoResult,
  type BrainLayout,
  type BrainNode,
  type BrainTieResult,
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
  type BrowserStatus,
  type VoiceThread,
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
  type ItemLane,
  type InboxItem,
  type ItemAction,
  type ItemActionResult,
  type ItemListParams,
  type ItemsDeleteBody,
  type ItemsPage,
  type PlannerCheck,
  type ItemBulkAction,
  type ItemsBulkResult,
  type MutedSource,
  type SourceMuteResult,
  type SettingField,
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
  type FileHit,
  type FileStat,
  type FolderMoved,
  type UnzipResult,
  type UploadOptions,
  type NoteCryptoParams,
  type RecentEdit,
  type FileTags,
  type Folder,
  type FolderCreate,
  type FolderNode,
  type FolderPatch,
  type FolderTree,
  type Message,
  type Pulse,
  type PulseDetail,
  type PulseDisplay,
  type PulseEntries,
  type PulseEntryStatus,
  type PulseEvent,
  type PulseMark,
  type PulseRow,
  type PulseRun,
  type PulseSubscribe,
  type PulseSubscription,
  type MessageCreate,
  type CatalogPatch,
  type ModelCatalog,
  type PortalApi,
  type ReindexResult,
  type LinkPreview,
  type LibraryBulkOp,
  type LibraryBulkResult,
  type PlayerControl,
  type PlayerEdit,
  type PlayerReport,
  type PlayerState,
  type Playlist,
  type PlaylistDetail,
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
  type TagNode,
  type TagTrees,
  type EntryStyle,
  type EntryStyleSet,
  type HeaderStyle,
  type Styles,
  type VaultEvent,
  type VaultEvents,
  type Workspace,
  type BulkReidentifyBody,
  type GallerySpeaker,
  type Job,
  type ListSessionsParams,
  type PlannerBlock,
  type Drop,
  type DropCreate,
  type DropPatch,
  type DropReceipt,
  type DropsTimeline,
  type WebNote,
  type WebNotePatch,
  type Share,
  type ShareAccess,
  type ShareCreate,
  type ShareDoc,
  type ShareLink,
  type ShareList,
  type SharePatch,
  type ShareSource,
  type TrailConfig,
  type TrailPage,
  type TrailPageDetail,
  type TrailRange,
  type TrailVisit,
  type TextAnchor,
  type PlannerDay,
  type PlannerEvent,
  type PlannerEventCreate,
  type PlannerEventPatch,
  type PlannerRange,
  type SessionAudioUrls,
  type SessionDetail,
  type SessionPurgeResult,
  type SessionTrashPage,
  type SessionTrashState,
  type SessionEnrollBody,
  type SessionExtractResult,
  type SessionLabel,
  type SessionReprocessBody,
  type SessionSummary,
  type SessionTranscript,
  type SessionsPage,
  type SpeakerDetail,
  type SpeakerEnrollmentRow,
  type SpeakerMergeResult,
  type SpeakerPatch,
  type SpeakerPeopleResult,
  type SpeakerSummary,
  type SkillAutonomy,
  type SkillBody,
  type SkillProposal,
  type SkillRow,
  type SkillsPayload,
  type DemoCommand,
  type DemoCommandView,
  type RecordedUse,
  type WorkflowAction,
  type WorkflowBody,
  type WorkflowDraft,
  type WorkflowMark,
  type WorkflowRow,
  type WorkflowSlot,
  type SlashPayload,
} from "./types";

const SCRATCH = "Pawn/Scratch";

let counter = 0;
const uid = () => `m${Date.now().toString(36)}${(counter++).toString(36)}`;
const nowIso = () => new Date().toISOString();
const minutesAgo = (m: number) => new Date(Date.now() - m * 60_000).toISOString();

function pad2(n: number): string {
  return String(n).padStart(2, "0");
}

function localDay(iso: string | null | undefined): string {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso.slice(0, 10);
  return `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())}`;
}

function atLocal(dayOffset: number, hour: number, minute: number): string {
  const d = new Date();
  d.setDate(d.getDate() + dayOffset);
  d.setHours(hour, minute, 0, 0);
  return d.toISOString();
}

function dayStamp(offset = 0): string {
  return localDay(atLocal(offset, 12, 0));
}

function eachDay(from: string, to: string): string[] {
  const out: string[] = [];
  const cur = new Date(`${from}T12:00:00`);
  const end = new Date(`${to}T12:00:00`);
  if (Number.isNaN(cur.getTime()) || Number.isNaN(end.getTime()) || cur > end) return out;
  while (cur <= end && out.length < 15) {
    out.push(localDay(cur.toISOString()));
    cur.setDate(cur.getDate() + 1);
  }
  return out;
}

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const t = setTimeout(resolve, ms);
    signal?.addEventListener("abort", () => {
      clearTimeout(t);
      reject(new DOMException("Aborted", "AbortError"));
    });
  });
}

function cleanTags(tags: string[] | undefined): string[] {
  const out: string[] = [];
  for (const raw of tags ?? []) {
    const t = raw
      .split("/")
      .map((p) => p.trim().replace(/^#/, ""))
      .filter(Boolean)
      .join("/");
    if (t && !out.includes(t)) out.push(t);
  }
  return out;
}

function tagMatches(tags: string[], prefix: string): boolean {
  return tags.some((t) => t === prefix || t.startsWith(prefix + "/"));
}

function buildTagTree(lists: string[][]): TagNode[] {
  interface N {
    name: string;
    path: string;
    count: number;
    children: Map<string, N>;
  }
  const root: N = { name: "", path: "", count: 0, children: new Map() };
  lists.forEach((tags, idx) => {
    const seen = new Set<string>();
    for (const tag of tags) {
      let node = root;
      let path = "";
      for (const part of tag.split("/")) {
        path = path ? `${path}/${part}` : part;
        let child = node.children.get(part);
        if (!child) {
          child = { name: part, path, count: 0, children: new Map() };
          node.children.set(part, child);
        }
        const key = `${idx}:${path}`;
        if (!seen.has(key)) {
          child.count += 1;
          seen.add(key);
        }
        node = child;
      }
    }
  });
  const out = (n: N): TagNode[] =>
    [...n.children.values()]
      .sort((a, b) => a.name.toLowerCase().localeCompare(b.name.toLowerCase()))
      .map((c) => ({ name: c.name, path: c.path, count: c.count, children: out(c) }));
  return out(root);
}

function sortChats(chats: Chat[], sort: string, order: string): Chat[] {
  const dir = order === "asc" ? 1 : -1;
  const name = (c: Chat) => (c.title || "").toLowerCase();
  const cmp = (a: string, b: string) => (a < b ? -1 : a > b ? 1 : 0);
  const list = [...chats];
  if (sort === "name") return list.sort((a, b) => dir * cmp(name(a), name(b)));
  if (sort === "created")
    return list.sort((a, b) => dir * cmp(a.created_at ?? "", b.created_at ?? ""));
  if (sort === "tag") {
    const first = (c: Chat) => [...c.tags].sort()[0]?.toLowerCase() ?? "";
    const tagged = list.filter((c) => c.tags.length);
    const untagged = list.filter((c) => !c.tags.length).sort((a, b) => cmp(name(a), name(b)));
    tagged.sort((a, b) => dir * (cmp(first(a), first(b)) || cmp(name(a), name(b))));
    return [...tagged, ...untagged];
  }
  const when = (c: Chat) => c.last_message_at ?? c.updated_at ?? c.created_at ?? "";
  return list.sort((a, b) => dir * cmp(when(a), when(b)));
}

const SEED_FILES: Record<string, string> = {
  "Pawn/Scratch/Welcome.md": `---
title: Welcome
pawn: editable
---
# Welcome to the scratchpad

This is a **mock** file. Edit it with the pencil button.

- Links: [[Ideas/Portal]] and [[Acme kickoff|the kickoff analysis]]
- A missing link: [[Nowhere]]
`,
  "Pawn/Scratch/Todo.md": "# Todo\n\n- [ ] Try the portal\n- [x] Read the plan\n",
  "Pawn/Analyses/Acme kickoff.md": `# Acme kickoff — analysis

## Summary
The team agreed on a **Q4** launch. See [[People/Davide]].

| Owner | Task |
|---|---|
| Davide | Draft plan |
| Ana | Budget |
`,
  "Pawn/Items/2026-11-26 Follow up with Ana.md": "---\nstatus: open\n---\nFollow up with Ana about the budget.\n",
  "Pawn/Today.md": "# Today\n\n- 09:30 Standup\n- 14:00 Acme sync\n",
  "People/Davide.md": "# Davide\n\nOwner of the portal project.\n",
  "Ideas/Portal.md": "---\nstatus: inbox\n---\n# Portal\n\nA chat-first workspace that replaces Obsidian.\n",
  "Goals.md": "# Goals\n\n1. Ship the portal\n",
};


// ── inbox / settings seed ─────────────────────────────────────────────────

const OPEN_ITEM = ["new", "notified", "snoozed"];
const IDEAS = "Ideas";
const CAPTURE_INBOX = "Pawn/Captures/Inbox";

/** Item payload pointing at its mock observation (see mockBrainmap.ts). */
function ob(i: number, startSec: number): Record<string, unknown> {
  return { observation_id: mockObservationId(i), start_sec: startSec };
}

function seedItem(i: number, kind: string, text: string, extra: Partial<InboxItem> = {}): InboxItem {
  const created = minutesAgo(30 + i * 60 * 9);
  return {
    id: `it${i}`,
    short_id: `i${i}`,
    source_kind: "session",
    source_ref: i % 2 ? "acme-kickoff" : "weekly-sync",
    kind,
    text,
    owner: null,
    due: null,
    quote: null,
    context: null,
    thread: null,
    interrupt: false,
    movement: false,
    reason: null,
    recurrence: 0,
    status: "new",
    snooze_until: null,
    note_key: `Pawn/Items/${created.slice(0, 10)} i${i}.md`,
    payload: {},
    created_at: created,
    updated_at: created,
    ...extra,
  };
}

function frontmatter(text: string): Record<string, string> {
  const m = /^---\n([\s\S]*?)\n---/.exec(text);
  const out: Record<string, string> = {};
  if (!m) return out;
  for (const line of m[1].split("\n")) {
    const kv = /^([A-Za-z_]+):\s*(.*)$/.exec(line);
    if (kv) out[kv[1]] = kv[2].trim().replace(/^["']|["']$/g, "");
  }
  return out;
}

function headingOf(text: string, fallback: string): string {
  const line = text.split("\n").find((l) => l.startsWith("# "));
  return line ? line.slice(2).trim() : fallback;
}

function stemOf(key: string): string {
  return key.split("/").pop()!.replace(/\.md$/, "");
}

function setStatus(text: string, status: string): string {
  if (!text.startsWith("---\n")) return `---\nstatus: ${status}\n---\n\n${text}`;
  return /^status:.*$/m.test(text)
    ? text.replace(/^status:.*$/m, `status: ${status}`)
    : text.replace(/^---\n/, `---\nstatus: ${status}\n`);
}

const MOCK_FIELDS: Omit<SettingField, "value" | "running" | "source" | "yaml_value" | "pending_restart">[] = [
  { path: "agent.default", label: "Default model", group: "models", type: "model", help: "Default for new chats, autonomous work and turns that name no model.", apply: "live", secret: false, choices: null, nullable: false, tz_path: null, min: null },
  { path: "capture.model", label: "Research capture model", group: "models", type: "model", help: "Empty uses the background model.", apply: "live", secret: false, choices: null, nullable: true, tz_path: null, min: null },
  { path: "agent.name", label: "Agent name", group: "agent", type: "str", help: "How Pawn calls itself.", apply: "new_chats", secret: false, choices: null, nullable: false, tz_path: null, min: null },
  { path: "agent.strip_thinking", label: "Strip thinking", group: "agent", type: "bool", help: "Remove <think> blocks from answers.", apply: "new_chats", secret: false, choices: null, nullable: false, tz_path: null, min: null },
  { path: "agent.sallm.max_steps", label: "Max tool steps", group: "agent", type: "int", help: "ReAct steps per turn.", apply: "new_chats", secret: false, choices: null, nullable: false, tz_path: null, min: 1 },
  { path: "coworker.enabled", label: "Coworker enabled", group: "coworker", type: "bool", help: "Extract items and run the crons.", apply: "restart", secret: false, choices: null, nullable: false, tz_path: null, min: null },
  { path: "coworker.timezone", label: "Timezone", group: "coworker", type: "tz", help: "Day boundaries and cron times.", apply: "restart", secret: false, choices: null, nullable: false, tz_path: null, min: null },
  { path: "coworker.briefing_cron", label: "Morning briefing", group: "coworker", type: "cron", help: "Cron for the Today.md briefing.", apply: "restart", secret: false, choices: null, nullable: false, tz_path: "coworker.timezone", min: null },
  { path: "coworker.me", label: "Me", group: "coworker", type: "list", help: "Names that mean you.", apply: "live", secret: false, choices: null, nullable: false, tz_path: null, min: null },
  { path: "coworker.autonomy.mode", label: "Autonomy", group: "coworker", type: "enum", help: "How far the coworker may act on its own.", apply: "live", secret: false, choices: ["off", "suggest_only", "approve_writes", "limited_act"], nullable: false, tz_path: null, min: null },
  { path: "agent.side_tasks_use_chat_model", label: "Side tasks use the chat's model", group: "models", type: "bool", help: "Chat naming and tool summaries run on the model of the chat that started them.", apply: "live", secret: false, choices: null, nullable: false, tz_path: null, min: null },
  { path: "coworker.notify.token", label: "ntfy token", group: "coworker", type: "str", help: "Write-only.", apply: "live", secret: true, choices: null, nullable: false, tz_path: null, min: null },
  { path: "emergence.enabled", label: "Emergence enabled", group: "emergence", type: "bool", help: "Run the observation layer and the night shift.", apply: "restart", secret: false, choices: null, nullable: false, tz_path: null, min: null },
  { path: "emergence.fast_model", label: "Per-window model", group: "emergence", type: "model", help: "Empty uses the background model.", apply: "live", secret: false, choices: null, nullable: true, tz_path: null, min: null },
  { path: "emergence.triage_threshold", label: "Triage threshold", group: "emergence", type: "float", help: "A type is extracted when triage scores it at least this (0-1).", apply: "live", secret: false, choices: null, nullable: false, tz_path: null, min: 0 },
  { path: "emergence.night_cron", label: "Night shift", group: "emergence", type: "cron", help: "Cron for the night jobs.", apply: "restart", secret: false, choices: null, nullable: false, tz_path: "coworker.timezone", min: null },
  { path: "emergence.night_jobs", label: "Night jobs", group: "emergence", type: "list", help: "Jobs the night shift runs, in priority order.", apply: "live", secret: false, choices: null, nullable: false, tz_path: null, min: null },
  { path: "capture.instructions", label: "Research instructions", group: "capture", type: "text", help: "Extra guidance for research_capture.", apply: "live", secret: false, choices: null, nullable: false, tz_path: null, min: null },
  { path: "matrix_bot.enabled", label: "Matrix bot enabled", group: "matrix", type: "bool", help: "Start the Matrix bot with serve.", apply: "restart", secret: false, choices: null, nullable: false, tz_path: null, min: null },
  { path: "portal.auto_name_every", label: "Re-name every N messages", group: "portal", type: "int", help: "0 names a chat after its first answer only.", apply: "live", secret: false, choices: null, nullable: false, tz_path: null, min: 0 },
  { path: "library.default_voice", label: "Narration voice", group: "speech", type: "voice", help: "engine:voice for languages with no entry below.", apply: "live", secret: false, choices: null, nullable: false, tz_path: null, min: null },
  { path: "library.voices", label: "Voice per language", group: "speech", type: "map", help: "Narration voice for each language.", apply: "live", secret: false, choices: null, nullable: false, tz_path: null, min: null, keys: ["en", "it", "fr", "es", "de"] },
  { path: "tts.xtts.enabled", label: "XTTS-v2 engine", group: "speech", type: "bool", help: "Offer XTTS-v2.", apply: "live", secret: false, choices: null, nullable: false, tz_path: null, min: null },
  {
    path: "tts.xtts.accept_license",
    label: "XTTS-v2 licence",
    group: "speech",
    type: "bool",
    help: "XTTS does not run until the licence is accepted.",
    apply: "live",
    secret: false,
    choices: null,
    nullable: false,
    tz_path: null,
    min: null,
    licence: {
      id: "cpml",
      title: "Coqui Public Model License 1.0.0",
      url: "https://tts-hub.github.io/cpml/LICENSE.txt",
      applies_to: "XTTS-v2 model weights (coqui-tts)",
      statement: "I have purchased a commercial license from Coqui, or I agree to the terms of the non-commercial CPML.",
      text: "# Coqui Public Model License 1.0.0\n\n(mock: the server sends the full text)",
    },
  },
];

const mockHidden = new Set<string>(["ollama@medgemma2:26b"]);
let mockFetch = true;

function mockCatalog(): ModelCatalog {
  const fetched: ModelCatalog["models"] = [
    { id: "ollama@bonsai-2:9b", provider: "ollama", model: "bonsai-2:9b", vision: true, fetched: true, details: { parameter_size: "9.0B", quantization: "Q2_0", context_window: 32768, size: 3_180_879_995 } },
    { id: "ollama@medgemma2:26b", provider: "ollama", model: "medgemma2:26b", vision: true, fetched: true, details: { parameter_size: "25.2B", quantization: "Q4_K_M", context_window: 32768, size: 18_740_726_008 } },
  ];
  const models: ModelCatalog["models"] = [
    { id: "ollama@gemma4:4b", provider: "ollama", model: "gemma4:4b", vision: true },
    ...(mockFetch ? fetched : []),
    {
      id: "openrouter@qwen3-235b",
      provider: "openrouter",
      model: "qwen3-235b",
      reasoning: ["none", "low", "medium", "high"],
      reasoning_default: "low",
      routes: ["balanced", "nitro", "floor"],
      route_default: "balanced",
    },
    { id: "openrouter@claude-sonnet", provider: "openrouter", model: "claude-sonnet", vision: true, reasoning: ["low", "medium", "high"], reasoning_default: "medium" },
  ];
  return {
    default: "ollama@gemma4:4b",
    background: "ollama@gemma4:4b",
    models: models.map((m) => (mockHidden.has(m.id) ? { ...m, hidden: true } : m)),
    providers: [
      { id: "ollama", backend: "sallama", local: true, fetch_models: mockFetch, online: true },
      { id: "openrouter", backend: null, local: false, fetch_models: false, online: null },
    ],
  };
}

const MOCK_YAML: Record<string, unknown> = {
  "agent.default": "ollama@gemma4:4b",
  "agent.side_tasks_use_chat_model": false,
  "capture.model": "",
  "agent.name": "Bob",
  "agent.strip_thinking": true,
  "agent.sallm.max_steps": 8,
  "coworker.enabled": true,
  "coworker.timezone": "Europe/Rome",
  "coworker.briefing_cron": "0 8 * * *",
  "coworker.me": ["Davide"],
  "coworker.autonomy.mode": "suggest_only",
  "coworker.notify.token": "secret",
  "emergence.enabled": true,
  "emergence.fast_model": "",
  "emergence.triage_threshold": 0.35,
  "emergence.night_cron": "30 1 * * *",
  "emergence.night_jobs": ["sync", "clustering", "synthesis", "dreaming", "provocations"],
  "capture.instructions": "",
  "matrix_bot.enabled": false,
  "portal.auto_name_every": 6,
  "library.default_voice": "",
  "library.voices": { it: "xtts:davide" },
  "tts.xtts.enabled": true,
  "tts.xtts.accept_license": false,
};

function mockTracks(): LibraryNote[] {
  const rows: [string, string, string, number, string][] = [
    ["Night City Run", "Neon Harbor", "Chrome Rain", 243, "Focus"],
    ["Chrome Rain", "Neon Harbor", "Chrome Rain", 221, "Focus"],
    ["Ghost Signal", "Neon Harbor", "Chrome Rain", 310, ""],
    ["Blue Grid", "Vektor", "Grid Lines", 187, ""],
    ["Static Bloom", "Vektor", "Grid Lines", 264, ""],
    ["An extraordinarily long track title that has to truncate somewhere sensible", "Aoi Mori", "Undertow", 402, ""],
  ];
  return rows.map(([title, artist, album, seconds, collection], n) => ({
    ...mockLibraryItem(`trk${n + 1}`, title, album, `pawn-media:trk${n + 1}`, ["music"], "unread", { collection, audio: true }),
    kind: "audio" as const,
    artist,
    album,
    track: n + 1,
    audio_path: `Pawn/Library/media/${artist} - ${title}.mp3`,
    audio_seconds: seconds,
  }));
}

function mockLibraryItem(
  id: string,
  title: string,
  site: string,
  url: string,
  tags: string[],
  status: LibraryItem["status"],
  o: { relevance?: number; collection?: string; enrich?: LibraryItem["enrich_status"]; dead?: boolean; audio?: boolean; days?: number },
): LibraryNote {
  const saved = new Date(Date.now() - (o.days ?? 2) * 86400_000).toISOString();
  return {
    id,
    url,
    source_url: url,
    title,
    site,
    author: "Mock Author",
    published: "2026-12-03",
    lang: "en",
    image: "",
    note_path: `Pawn/Library/2026/2026-12-0${id.slice(-1)} ${title}.md`,
    status,
    collection: o.collection ?? "",
    position: Number(id.slice(3)),
    tags,
    auto_tags: tags.slice(0, 1),
    summary: tags.length ? "A short summary written by the background model, two or three sentences long." : "",
    key_points: tags.length ? ["First point", "Second point"] : [],
    entities: ["NSA"],
    why: o.relevance ? "Bears on the PQC migration goal." : "",
    relevance: o.relevance ?? null,
    word_count: 680,
    reading_minutes: 3,
    enrich_status: o.enrich ?? "done",
    enrich_log: ["11:20 [save] 680 words", `11:21 [enrich] tags ← ${tags.join(", ") || "none"}`],
    narration_status: o.audio ? "done" : "none",
    audio_path: o.audio ? `Pawn/Library/audio/${id}.mp3` : "",
    audio_seconds: o.audio ? 214 : null,
    check_status: o.dead ? "dead" : "ok",
    checked_at: saved,
    origin: {},
    saved_at: saved,
    updated_at: saved,
    read_at: status === "read" ? saved : null,
    triaged_at: tags.length ? saved : null,
    markdown:
      "The NSA just published a [press release](https://www.nsa.gov/) urging an immediate move to post-quantum cryptography.\n\n" +
      "> Adversaries are already collecting encrypted information to decrypt once the capabilities become available.\n\n" +
      "This surprised me. The post-quantum algorithms we have are all relatively new.",
    notes: "",
    narration: o.audio ? "From Schneier on Security, by Bruce Schneier. The NSA wants everyone to move fast…" : "",
  };
}

export class MockApi implements PortalApi {
  readonly mock = true;
  private quality = new MockQuality();
  private chats = new Map<string, Chat>();
  private messages = new Map<string, Message[]>();
  private folders = new Map<string, Folder>();
  private clips: Clip[] = [];
  private annotations: Annotation[] = [];
  private files = new Map<string, { content: string; etag: string; modified: string }>();
  private blobs = new Map<string, Blob>();
  private blobModified = new Map<string, string>();
  /** Stored tags for files (the mock keeps every file's tags here). */
  private fileTags = new Map<string, string[]>();
  /** Appearance: "{kind}:{ref}" → style, and tag → swatch. */
  private entryStyles = new Map<string, EntryStyle>();
  private tagStyles = new Map<string, string>();
  private events: VaultEvent[] = [];
  private eventSeq = 0;
  private waiters: (() => void)[] = [];
  private workspace: Workspace = { name: "default", layout: null, updated_at: null };
  private etagCounter = 1;
  private items: InboxItem[] = [
    seedItem(1, "commitment", "Davide drafts the Q4 launch plan", { owner: "Davide", due: "2026-12-05", quote: "I'll have a draft by next Friday.", payload: ob(1, 612) }),
    seedItem(2, "decision", "Q4 launch is confirmed for 1 December", { reason: "Matches goal: Acme launch", interrupt: true, thread: "Acme launch", payload: ob(2, 1340) }),
    seedItem(3, "open_question", "Who signs off the Acme budget?", { owner: "Ana", payload: ob(3, 1802) }),
    seedItem(4, "proposal", "Research competitor pricing for the launch", { payload: ob(4, 2400) }),
    seedItem(5, "block", "Design review is waiting on legal", { status: "snoozed", snooze_until: minutesAgo(-60 * 24), payload: ob(5, 980) }),
    seedItem(6, "commitment", "Send the retro notes", { status: "filed" }),
    seedItem(7, "commitment", "Ana sends the revised budget to finance", { owner: "Ana", due: "2026-12-03", quote: "Finance gets the new numbers Wednesday.", payload: ob(7, 1520) }),
    seedItem(8, "block", "Load testing is blocked until staging is upgraded", { owner: "Luca", quote: "We can't load test on that staging box.", source_ref: "platform-1on1", payload: ob(8, 455) }),
    seedItem(9, "open_question", "Is 1 December realistic given the legal review?", { payload: ob(9, 2105) }),
    seedItem(10, "contradiction", "Marco says Q2 at the earliest; the plan says December", { owner: "Marco", quote: "Honestly, Q2 at the earliest.", source_ref: "platform-1on1", payload: ob(10, 1022) }),
    seedItem(11, "decision", "Freeze the public API on Monday", { owner: "Mira", quote: "We freeze Monday, assuming team B is ready.", source_ref: "platform-1on1", payload: ob(11, 1460) }),
    seedItem(12, "commitment", "Mira shares the migration runbook", { owner: "Mira", due: "2026-12-02", source_ref: "platform-1on1", payload: ob(12, 1610) }),
    seedItem(13, "open_question", "Who owns on-call during launch week?", { payload: ob(13, 2650) }),
    seedItem(14, "commitment", "Davide books the vendor contract review", { owner: "Davide", quote: "I'll get legal and the vendor in a room.", payload: ob(14, 3020) }),
    seedItem(15, "block", "Vendor contract is still unsigned", { quote: "Still no signature from their side.", payload: ob(15, 3105) }),
    seedItem(16, "decision", "Drop the beta waitlist for launch", { owner: "Ana", payload: ob(16, 2290) }),
    seedItem(17, "proposal", "Compare vendor SLA terms before signing", { payload: ob(17, 3200) }),
    seedItem(18, "commitment", "Luca writes the load-test plan", { owner: "Luca", due: "2026-12-08", source_ref: "platform-1on1", payload: ob(18, 720) }),
    seedItem(19, "open_question", "Does finance need the forecast before the 1st?", { owner: "Ana", payload: ob(19, 1940) }),
    seedItem(20, "contradiction", "Two budget figures were quoted: 40k and 55k", { quote: "It was forty — no, fifty-five.", payload: ob(20, 1710) }),
  ];
  private brain = new MockBrainmap(() => this.items);
  private boards = new MockBoards(() => this.brain.graph());
  private drops = new MockDrops();
  private trail = new MockTrail();
  private pulses = new MockPulses();
  private skills = new MockSkills();
  private overrides: Record<string, unknown> = {};
  private running: Record<string, unknown> = { ...MOCK_YAML };
  private sessionRows: SessionDetail[] = [];
  private transcripts = new Map<string, SessionTranscript>();
  private plannerEvents: PlannerEvent[] = [];
  private gallery: SpeakerDetail[] = [];
  private jobRows = new Map<string, Job>();
  private jobListeners = new Set<(job: Job) => void>();
  private wav: Uint8Array | null = null;
  private assistants: AssistantSummary[] = [];
  private wakeModels: WakeModel[] = [];

  constructor() {
    this.seed();
    this.seedAssistants();
    this.seedPulses();
  }

  /** A chat that started the mock pulses, with an alert card in it. */
  private seedPulses(): void {
    const c = this.addChat("Watch TV prices", null, ["home/shopping"], 15);
    const pulses = this.pulses.linkAll(c.conversation_key);
    this.pulses.post = (p, ev) => this.postPulseCard(c.id, p.id, p.name, ev.id, ev.kind, ev.text, ev.item_id);
    this.pushMessages(c.id, [
      ["user", "Tell me when a 55 inch TV drops under 500 euro"],
      ["assistant", "I wrote the recipe **TV 55** and proposed a pulse that checks every hour. Approve it on the card."],
    ]);
    const tv = pulses[0];
    const msgs = this.messages.get(c.id) ?? [];
    const propose = this.pulses.eventsFor(tv.id).find((e) => e.kind === "proposed");
    if (propose) msgs[msgs.length - 1].context = { pulse_events: [{ id: propose.id, pulse_id: tv.id, kind: "proposed", text: propose.text }] };
    const alert = this.pulses.eventsFor(tv.id).find((e) => e.kind === "alert");
    if (alert) this.postPulseCard(c.id, tv.id, tv.name, alert.id, "alert", alert.text, alert.item_id);
  }

  private postPulseCard(
    chatId: string,
    pulseId: string,
    name: string,
    eventId: string,
    kind: string,
    text: string,
    itemId: string | null,
  ): void {
    const list = this.messages.get(chatId) ?? [];
    const label: Record<string, string> = { alert: "alert", run: "ran", paused: "paused", repaired: "repaired", recipe_changed: "recipe changed" };
    list.push({
      id: uid(),
      chat_id: chatId,
      seq: list.length,
      role: "assistant",
      content: `**Pulse ${name}** · ${label[kind] ?? kind}: ${text}`,
      context: { pulse: { id: pulseId, name, event_id: eventId, kind, item_id: itemId } },
      run_id: null,
      model: null,
      created_at: nowIso(),
    });
    this.messages.set(chatId, list);
    const chat = this.chats.get(chatId);
    if (chat) chat.last_message_at = nowIso();
  }

  private seedAssistants(): void {
    const ago = (min: number) => new Date(Date.now() - min * 60_000).toISOString();
    const thread = (device: string, name: string): VoiceThread => ({
      conversation: "voice:4f1c2a9b0d3e",
      device_id: device,
      device_name: name,
      access: "chat",
      lang: "it",
      state: "active",
      turns: 4,
      last_user: "che cosa ho domani mattina?",
      last_answer: "Alle nove hai la riunione con Sean, poi niente fino a pranzo.",
      portal_chat_id: null,
      started_at: ago(12),
      last_turn_at: ago(3),
    });
    this.assistants = [
      {
        device_id: "dev-laptop",
        name: "laptop",
        kind: "desktop",
        platform: "linux",
        enabled_categories: [],
        capabilities: ["speak", "notify", "timer_set"],
        unifiedpush: false,
        created_at: ago(60 * 24 * 3),
        last_seen: ago(1),
        presence: { state: "active", last_wake_at: ago(3) },
        presence_at: ago(1),
        thread: thread("dev-laptop", "laptop"),
        recent_threads: [thread("dev-laptop", "laptop")],
        commands: [
          {
            id: "c1",
            tool: "timer_set",
            args: { seconds: "600", label: "pasta" },
            action: false,
            status: "ok",
            result: {},
            created_at: ago(40),
            expires_at: ago(39),
            completed_at: ago(40),
          },
        ],
        access_requests: [
          {
            id: "ar1",
            requester_device_id: "dev-laptop",
            approver_device_id: "dev-pixel",
            approver_name: "Pixel 9",
            conversation: "voice:4f1c2a9b0d3e",
            minutes: 15,
            status: "approved",
            message: null,
            created_at: ago(10),
            expires_at: ago(9),
            access_until: ago(-5),
          },
        ],
        wake_clips: { confirmed: 42, false_wake: 7, barge: 3 },
      },
      {
        device_id: "dev-pixel",
        name: "Pixel 9",
        kind: "phone",
        platform: "android",
        enabled_categories: ["call", "sms", "status", "trace", "place"],
        capabilities: ["location_now", "status_now", "notify", "sms_send", "speak", "timer_set", "access_approve"],
        unifiedpush: true,
        created_at: ago(60 * 24 * 20),
        last_seen: ago(14),
        presence: { state: "idle", headset: false },
        presence_at: ago(14),
        thread: null,
        recent_threads: [],
        commands: [
          {
            id: "c2",
            tool: "access_approve",
            args: { requester: "laptop", minutes: "15" },
            action: true,
            status: "ok",
            result: {},
            created_at: ago(10),
            expires_at: ago(9),
            completed_at: ago(10),
          },
        ],
        access_requests: [],
        wake_clips: { confirmed: 18, false_wake: 11, near_miss: 2 },
      },
    ];
    this.wakeModels = [
      {
        version: "v20261120-2130",
        name: "hey_pawn",
        sha256: "9f2c".padEnd(64, "0"),
        size: 812_000,
        notes: "first model with phone clips",
        thresholds: { wake: 0.55, barge_in: 0.65 },
        active: true,
        created_at: ago(60 * 24 * 7),
        url: "/v1/assistants/wake/models/v20261120-2130",
      },
    ];
  }

  private requireAssistant(id: string): AssistantSummary {
    const row = this.assistants.find((a) => a.device_id === id);
    if (!row) throw new HttpError(404, "Unknown device");
    return row;
  }

  private seed(): void {
    for (const [key, content] of Object.entries(SEED_FILES)) {
      this.files.set(key, { content, etag: this.nextEtag(), modified: minutesAgo(90) });
    }
    const idea = (day: string, title: string, line: string, status = "inbox") =>
      this.files.set(`${IDEAS}/${day} ${title}.md`, {
        content: `---\ntags: [idea]\nstatus: ${status}\n---\n\n# ${title}\n\n${line}\n`,
        etag: this.nextEtag(),
        modified: minutesAgo(120),
      });
    idea("2026-11-25", "Solar fruit dryer", "Build a solar fruit dryer for the balcony.");
    idea("2026-11-24", "Pawn weekly digest", "Email myself a weekly digest of filed items.");
    idea("2026-11-10", "Old idea", "Something parked.", "later");
    const atom = (stem: string, title: string, hint: string, type = "") =>
      this.files.set(`${CAPTURE_INBOX}/${stem}.md`, {
        content:
          `---\npawn: capture\nstatus: ${type ? "proposed" : "inbox"}\nkind: text\ncreated: ${minutesAgo(200)}\n` +
          `collection: ${type ? "books" : ""}\nhint: ${hint}\nentity: ""\ntype: ${type}\nsource_url: https://example.com/${stem}\n---\n\n# ${title}\n\n## Snippets\n`,
        etag: this.nextEtag(),
        modified: minutesAgo(200),
      });
    atom("2026-11-26 Thinking in systems-s1", "Thinking in Systems", "books", "book");
    atom("2026-11-26 Rust async notes-s2", "Rust async notes", "programming");
    const work = this.addFolder("Work", null, 0);
    const acme = this.addFolder("Acme", work.id, 0);
    this.addFolder("Personal", null, 1);
    const c1 = this.addChat("Acme Q4 planning", acme.id, ["work/acme/q4"], 30, true);
    this.addChat("Recipe ideas", null, ["home/cooking"], 240);
    const c3 = this.addChat("Weekly review", work.id, ["work", "review"], 60 * 26);
    this.addChat("Old brainstorm", null, [], 60 * 24 * 9, false, true);
    this.pushMessages(c1.id, [
      ["user", "What did we agree in the Acme kickoff?"],
      [
        "assistant",
        "We agreed on a **Q4 launch**. Ana owns the budget, Davide drafts the plan.\n\nI saved the analysis.",
        ["Pawn/Analyses/Acme kickoff.md"],
      ],
    ]);
    this.pushMessages(c3.id, [
      ["user", "Summarize my week"],
      ["assistant", "- Shipped the portal backend\n- Two Acme meetings\n- One open item: follow up with Ana"],
    ]);
    const msgs = this.messages.get(c1.id) ?? [];
    this.clips.push({
      id: uid(),
      chat_id: c1.id,
      message_ids: msgs.map((m) => m.id),
      title: "Acme agreement",
      tags: ["work/acme"],
      content_md: msgs.map((m) => `**${m.role === "user" ? "You" : "Pawn"}:**\n\n${m.content}`).join("\n\n"),
      vault_key: null,
      created_at: minutesAgo(20),
      updated_at: minutesAgo(20),
    });
    const answer = msgs.find((m) => m.role === "assistant");
    const ann = (a: Omit<Annotation, "id" | "created_at" | "updated_at" | "side_chat_id">) =>
      this.annotations.push({ ...a, id: uid(), side_chat_id: null, created_at: minutesAgo(15), updated_at: minutesAgo(15) });
    if (answer) {
      ann({
        target_kind: "message",
        target_ref: answer.id,
        anchor: { exact: "Ana owns the budget", prefix: "We agreed on a Q4 launch. ", suffix: ", Davide drafts the plan.", start: 26, end: 45 },
        body_md: "Check the budget numbers with Ana before Friday.",
        tags: ["work/acme"],
        color: "yellow",
      });
    }
    ann({
      target_kind: "file",
      target_ref: "Pawn/Analyses/Acme kickoff.md",
      anchor: { exact: "agreed on a Q4 launch", prefix: "Summary\nThe team ", suffix: ". See Davide.\n", start: 40, end: 61 },
      body_md: "Launch date still to confirm.",
      tags: ["work/acme/q4"],
      color: "green",
    });
    ann({
      target_kind: "file",
      target_ref: "Pawn/Analyses/Acme kickoff.md",
      anchor: { exact: "the old marketing budget", prefix: "We cut ", suffix: " in half.", start: 300, end: 324 },
      body_md: "This sentence was removed from the analysis: shows as orphaned.",
      tags: [],
      color: "pink",
    });
    const page = (url: string, title: string) => ({ page: { url, title } });
    ann({
      target_kind: "web",
      target_ref: "https://example.com/blog/local-first",
      anchor: { exact: "sync is a feature, not a product", prefix: "Remember that ", suffix: ".", start: 812, end: 844, ...page("https://example.com/blog/local-first", "Local-first software, five years on") },
      body_md: "Good framing for the vault sync section. #reading/sync",
      tags: ["reading/sync"],
      color: "yellow",
    });
    ann({
      target_kind: "web",
      target_ref: "https://example.com/blog/local-first",
      anchor: { exact: "far less studied", prefix: "relatively new, and therefore ", suffix: ".", start: 2210, end: 2226, ...page("https://example.com/blog/local-first", "Local-first software, five years on") },
      body_md: "Worth a note in the security review.",
      tags: [],
      color: "blue",
    });
    ann({
      target_kind: "web",
      target_ref: "https://news.example.org/acme-q4",
      anchor: { exact: "Acme moves its launch to November", prefix: "", suffix: " after supplier delays", start: 0, end: 33, ...page("https://news.example.org/acme-q4?utm_source=feed", "Acme delays Q4 launch") },
      body_md: "Check with Ana whether this changes our plan.",
      tags: ["work/acme"],
      color: "pink",
    });
    const book = { page: { url: MOCK_BOOK, title: "The Tide Tables" } };
    ann({
      target_kind: "web",
      target_ref: MOCK_BOOK,
      anchor: { exact: "The keeper wrote down every tide", prefix: "Low water ", suffix: ", even those", start: 10, end: 42, part: 0, ...book },
      body_md: "Compare with the log.",
      tags: [],
      color: "yellow",
    });
    ann({
      target_kind: "web",
      target_ref: MOCK_BOOK,
      anchor: { exact: "A gauge that is never wrong is a gauge that nobody checks.", prefix: "another matter. ", suffix: "", start: 95, end: 153, part: 1, ...book },
      body_md: "Why is this a problem?",
      tags: [],
      color: "blue",
    });
    this.publish(["Pawn/Today.md"], "coworker");
    this.seedFoundations();
  }

  private nextEtag(): string {
    return `e${this.etagCounter++}`;
  }

  private addFolder(name: string, parent: string | null, position: number): Folder {
    const f: Folder = {
      id: uid(),
      parent_id: parent,
      name,
      position,
      created_at: nowIso(),
      updated_at: nowIso(),
    };
    this.folders.set(f.id, f);
    return f;
  }

  private addChat(
    title: string,
    folder: string | null,
    tags: string[],
    agoMinutes: number,
    pinned = false,
    archived = false,
  ): Chat {
    const id = uid();
    const c: Chat = {
      id,
      conversation_key: `chat:${id}`,
      title,
      folder_id: folder,
      position: 0,
      tags,
      pinned,
      archived,
      parent_chat_id: null,
      fork_from_message_id: null,
      origin: null,
      last_message_at: minutesAgo(agoMinutes),
      created_at: minutesAgo(agoMinutes + 60),
      updated_at: minutesAgo(agoMinutes),
    };
    this.chats.set(id, c);
    this.messages.set(id, []);
    return c;
  }

  private pushMessages(chatId: string, rows: [string, string, string[]?][]): void {
    const list = this.messages.get(chatId) ?? [];
    for (const [role, content, written] of rows) {
      list.push({
        id: uid(),
        chat_id: chatId,
        seq: list.length,
        role,
        content,
        context: written ? { written_files: written } : {},
        run_id: null,
        model: null,
        created_at: nowIso(),
      });
    }
    this.messages.set(chatId, list);
  }

  private chat(id: string): Chat {
    const c = this.chats.get(id);
    if (!c) throw new HttpError(404, "Chat not found");
    return c;
  }

  private publish(paths: string[], source: string, runId: string | null = null, etag?: string): void {
    this.eventSeq += 1;
    this.events.push({ seq: this.eventSeq, paths, source, run_id: runId, ...(etag ? { etag } : {}) });
    if (this.events.length > 200) this.events.shift();
    const w = this.waiters;
    this.waiters = [];
    w.forEach((fn) => fn());
  }

  private writeKey(key: string, content: string): FileStat {
    const etag = this.nextEtag();
    this.files.set(key, { content, etag, modified: nowIso() });
    return { key, etag, size: content.length };
  }

  /** The user may change the whole vault, except Obsidian's settings and Pawn's own space. */
  private assertWritable(key: string): void {
    if (key.startsWith(".obsidian/")) throw new HttpError(403, "Writes under .obsidian/ are not allowed");
    if (/^Pawn\/Self(\.md$|\/)/i.test(key)) throw new HttpError(403, `${key} is the agent's own space`);
  }

  // ── PortalApi ──────────────────────────────────────────────────────────

  async health(): Promise<boolean> {
    return true;
  }

  async checkToken(): Promise<void> {
    await sleep(50);
  }

  async listChats(p: ChatListParams = {}): Promise<Chat[]> {
    await sleep(60);
    let list = [...this.chats.values()].filter((c) => c.archived === Boolean(p.archived) && c.origin?.kind !== "quality");
    if (p.folder_id) list = list.filter((c) => c.folder_id === p.folder_id);
    else if (p.unfiled) list = list.filter((c) => !c.folder_id);
    if (p.pinned !== undefined) list = list.filter((c) => c.pinned === p.pinned);
    if (p.tag) list = list.filter((c) => tagMatches(c.tags, p.tag!));
    if (p.origin_ref) list = list.filter((c) => c.origin?.ref === p.origin_ref);
    if (p.q) {
      const q = p.q.toLowerCase();
      list = list.filter(
        (c) =>
          c.title.toLowerCase().includes(q) ||
          (this.messages.get(c.id) ?? []).some((m) => m.content.toLowerCase().includes(q)),
      );
    }
    return sortChats(list, p.sort ?? "updated", p.order ?? "desc").map((c) => ({
      ...c,
      message_count: this.messages.get(c.id)?.length ?? 0,
    }));
  }

  async createChat(body: ChatCreate = {}): Promise<Chat> {
    await sleep(40);
    const c = this.addChat(body.title ?? "", body.folder_id ?? null, cleanTags(body.tags), 0);
    c.parent_chat_id = body.parent_chat_id ?? null;
    c.origin = body.origin ?? null;
    c.last_message_at = null;
    return { ...c, message_count: 0 };
  }

  async getChat(id: string, opts: { includeArchived?: boolean } = {}): Promise<ChatDetail> {
    await sleep(60);
    const c = this.chat(id);
    const all = this.messages.get(id) ?? [];
    const msgs = opts.includeArchived ? all : all.filter((m) => !m.archived);
    return {
      ...c,
      ...this.archiveState(id),
      message_count: msgs.length,
      messages: msgs.map((m) => ({ ...m, archived: !!m.archived, context: { ...m.context }, flag: this.quality.mark(m.id) })),
      side_chats: [...this.chats.values()].filter((x) => x.parent_chat_id === id),
      pulse_count: this.pulses.count(c.conversation_key),
      resource_count: this.resourcesOf(id).filter((r) => !r.deleted).length,
    };
  }

  private archiveState(id: string): ChatArchiveState {
    const hidden = (this.messages.get(id) ?? []).filter((m) => m.archived);
    const until = hidden.reduce<string | null>((max, m) => (m.created_at && (!max || m.created_at > max) ? m.created_at : max), null);
    return { archived_messages: hidden.length, archived_until: until };
  }

  async archiveChatMessages(id: string, before: string): Promise<ChatArchiveState & { archived: number }> {
    await sleep(40);
    this.chat(id);
    const rel = /^(\d+)([dw])$/i.exec(before);
    const cutoff = rel
      ? Date.now() - Number(rel[1]) * (rel[2].toLowerCase() === "w" ? 7 : 1) * 86_400_000
      : new Date(before).getTime();
    if (Number.isNaN(cutoff)) throw new Error(`Not a date: ${before}`);
    let n = 0;
    for (const m of this.messages.get(id) ?? []) {
      if (!m.archived && m.created_at && new Date(m.created_at).getTime() < cutoff) {
        m.archived = true;
        n += 1;
      }
    }
    return { archived: n, ...this.archiveState(id) };
  }

  async unarchiveChatMessages(id: string): Promise<ChatArchiveState & { restored: number }> {
    await sleep(40);
    this.chat(id);
    let n = 0;
    for (const m of this.messages.get(id) ?? []) {
      if (m.archived) {
        m.archived = false;
        n += 1;
      }
    }
    return { restored: n, ...this.archiveState(id) };
  }

  /** Mock resources: the "Wrote" lists of this chat's answers. */
  private resourcesOf(id: string): ChatResource[] {
    const byKey = new Map<string, ChatResource>();
    for (const m of this.messages.get(id) ?? []) {
      for (const key of m.context.written_files ?? []) {
        const prev = byKey.get(key);
        if (prev) {
          prev.count += 1;
          prev.last_at = m.created_at;
          continue;
        }
        const base = key.split("/").pop() ?? key;
        const ext = (base.match(/\.([a-z0-9]+)$/i)?.[1] ?? "").toLowerCase();
        byKey.set(key, {
          key,
          title: base.replace(/\.md$/, ""),
          kind: ext === "md" ? "note" : ext === "pdf" ? "pdf" : ["png", "jpg", "jpeg", "webp", "gif"].includes(ext) ? "image" : "file",
          count: 1,
          first_at: m.created_at,
          last_at: m.created_at,
          deleted: false,
          message_id: m.id,
        });
      }
    }
    return [...byKey.values()].sort((a, b) => (b.last_at ?? "").localeCompare(a.last_at ?? ""));
  }

  async qualityIssues(): Promise<{ data: QualityIssue[]; unseen: number }> {
    await sleep(40);
    return this.quality.list();
  }

  async qualityIssue(id: string): Promise<QualityIssueDetail> {
    await sleep(40);
    return this.quality.detail(id);
  }

  async openQualityIssue(id: string): Promise<{ chat_id: string }> {
    const it = this.quality.open(id);
    if (!this.chats.has(it.chat_id)) {
      const now = new Date().toISOString();
      this.chats.set(it.chat_id, {
        id: it.chat_id,
        conversation_key: `chat:${it.chat_id}`,
        title: it.title,
        folder_id: null,
        position: 0,
        tags: [],
        pinned: false,
        archived: false,
        parent_chat_id: null,
        fork_from_message_id: null,
        origin: { kind: "quality", ref: it.id },
        last_message_at: null,
        created_at: now,
        updated_at: now,
      } as Chat);
      this.messages.set(it.chat_id, []);
    }
    return { chat_id: it.chat_id };
  }

  async setQualityStatus(id: string, status: QualityStatus): Promise<QualityIssue> {
    return this.quality.status(id, status);
  }

  async mergeQualityIssue(id: string, into: string): Promise<QualityIssue> {
    return this.quality.merge(id, into);
  }

  async qualityBrief(id: string): Promise<string> {
    return `# ${this.quality.detail(id).title}\n`;
  }

  async flagAnswer(
    messageId: string,
    body: { reason?: FlagReason | null; note?: string | null } = {},
  ): Promise<AnswerFlag> {
    await sleep(40);
    const chatId = [...this.messages].find(([, ms]) => ms.some((m) => m.id === messageId))?.[0] ?? "";
    const title = this.chats.get(chatId)?.title ?? "";
    return this.quality.flag(messageId, { id: chatId, title }, body.reason ?? null, body.note?.trim() || null);
  }

  async unflagAnswer(messageId: string): Promise<AnswerFlag | null> {
    return this.quality.unflag(messageId);
  }

  async chatResources(id: string): Promise<ChatResource[]> {
    await sleep(40);
    this.chat(id);
    return this.resourcesOf(id);
  }

  async chatMessagesSince(id: string, afterSeq: number): Promise<Message[]> {
    await sleep(40);
    this.chat(id);
    return (this.messages.get(id) ?? []).filter((m) => m.seq > afterSeq && !m.archived).map((m) => ({ ...m, context: { ...m.context } }));
  }

  async listPulses(status?: string): Promise<PulseRow[]> {
    await sleep(80);
    const rows = this.pulses.list(status);
    for (const r of rows) {
      const chat = [...this.chats.values()].find((c) => c.conversation_key === r.origin_conversation);
      r.chat = chat ? { id: chat.id, title: chat.title } : null;
    }
    return rows;
  }

  async getPulse(id: string): Promise<PulseDetail> {
    await sleep(80);
    const d = this.pulses.detail(id);
    const chat = [...this.chats.values()].find((c) => c.conversation_key === d.origin_conversation);
    d.chat = chat ? { id: chat.id, title: chat.title } : null;
    return d;
  }

  async pulseAction(id: string, action: "pause" | "resume" | "run" | "approve" | "reject"): Promise<unknown> {
    await sleep(120);
    return this.pulses.action(id, action);
  }

  async deletePulse(id: string): Promise<void> {
    await sleep(80);
    this.pulses.remove(id);
  }

  async pulseEntries(id: string, opts: { status?: PulseEntryStatus; q?: string } = {}): Promise<PulseEntries> {
    await sleep(60);
    return this.pulses.entries(id, opts);
  }

  async markPulseEntries(id: string, action: PulseMark, keys: string[] | null = null): Promise<{ changed: number; unread: number }> {
    await sleep(40);
    return this.pulses.mark(id, action, keys);
  }

  async subscribePulse(id: string, body: PulseSubscribe): Promise<{ subscription: PulseSubscription }> {
    await sleep(60);
    const chat = this.chats.get(body.target_ref);
    const board = body.target_kind === "board" ? (await this.listBoards()).find((b) => b.name === body.target_ref) : null;
    return {
      subscription: this.pulses.subscribe(id, body, {
        label: chat?.title ?? board?.title ?? body.target_ref,
        conversation: chat?.conversation_key ?? (body.target_kind === "chat" ? body.target_ref : null),
        chat_id: chat?.id ?? null,
      }),
    };
  }

  async unsubscribePulse(subId: string): Promise<{ subscription: PulseSubscription }> {
    await sleep(40);
    return { subscription: this.pulses.unsubscribe(subId) };
  }

  async pulseEvent(eventId: string): Promise<PulseEvent> {
    await sleep(30);
    return this.pulses.event(eventId);
  }

  async pulseSeries(id: string): Promise<PulseRun[]> {
    await sleep(40);
    return this.pulses.series(id);
  }

  async setPulseDisplay(id: string, display: PulseDisplay): Promise<{ pulse: Pulse; event: PulseEvent | null }> {
    await sleep(60);
    return this.pulses.setDisplay(id, display);
  }

  async undoPulseEvent(eventId: string): Promise<Pulse> {
    await sleep(80);
    return this.pulses.undo(eventId);
  }

  async pulseChat(id: string): Promise<{ chat_id: string; created: boolean; pulse: Pulse }> {
    await sleep(80);
    const p = this.pulses.pulse(id);
    const found = [...this.chats.values()].find((c) => c.conversation_key === p.origin_conversation);
    if (found) return { chat_id: found.id, created: false, pulse: p };
    const c = this.addChat(`Pulse: ${p.name}`, null, ["pulse"], 0);
    c.origin = { kind: "pulse", ref: p.id, quote: p.name };
    return { chat_id: c.id, created: true, pulse: this.pulses.setChat(id, c.conversation_key) };
  }

  async patchChat(id: string, body: ChatPatch): Promise<Chat> {
    await sleep(40);
    const c = this.chat(id);
    if (body.title !== undefined) {
      c.title = body.title;
      c.title_auto = false;
    }
    if (body.unfile) c.folder_id = null;
    else if (body.folder_id) {
      if (!this.folders.has(body.folder_id)) throw new HttpError(404, "Folder not found");
      c.folder_id = body.folder_id;
    }
    if (body.position !== undefined) c.position = body.position;
    if (body.tags !== undefined) {
      c.tags = cleanTags(body.tags);
      c.tags_auto = false;
    }
    if (body.pinned !== undefined) c.pinned = body.pinned;
    if (body.archived !== undefined) c.archived = body.archived;
    if (body.promoted !== undefined) {
      if (!c.origin) throw new HttpError(422, "Not a side chat");
      c.origin = { ...c.origin, promoted: body.promoted };
    }
    c.updated_at = nowIso();
    return { ...c };
  }

  async deleteChat(id: string): Promise<void> {
    this.chat(id);
    this.chats.delete(id);
    this.messages.delete(id);
    this.entryStyles.delete(`chat:${id}`);
    for (const a of this.annotations) if (a.side_chat_id === id) a.side_chat_id = null;
  }

  async moveChats(ids: string[], folderId: string | null): Promise<void> {
    for (const id of ids) {
      const c = this.chats.get(id);
      if (c) c.folder_id = folderId;
    }
  }

  async sendMessage(
    chatId: string,
    body: MessageCreate,
    h: ChatStreamHandlers,
    signal?: AbortSignal,
  ): Promise<void> {
    const chat = this.chat(chatId);
    const text = body.message.trim();
    if (!text && !body.images?.length) throw new HttpError(422, "conversation and message are required");
    const list = this.messages.get(chatId) ?? [];
    const ctx: Message["context"] = {};
    if (body.context?.length) ctx.notes = body.context.map((n) => n.path);
    if (body.selection) ctx.selection = body.selection;
    if (body.images?.length) {
      const picked = mockCatalog().models.find((m) => m.id === body.model);
      if (picked && !picked.vision) throw new HttpError(422, "This model can't see images");
      ctx.images = body.images.map(({ filename, media_type, role }) => ({
        filename,
        media_type,
        role: role ?? "question",
      }));
    }
    if (body.reasoning) ctx.reasoning = body.reasoning;
    if (body.route) ctx.route = body.route;
    const user: Message = {
      id: uid(),
      chat_id: chatId,
      seq: list.length,
      role: "user",
      content: text,
      context: ctx,
      run_id: null,
      model: body.model ?? null,
      created_at: nowIso(),
    };
    list.push(user);
    this.messages.set(chatId, list);
    if (!chat.title.trim()) chat.title = text.split("\n")[0].slice(0, 60) || "New chat";
    chat.last_message_at = nowIso();
    h.onMessage?.({ id: user.id, seq: user.seq, role: "user" });

    try {
      for (const step of ["Thinking…", "Using notes skill", "Calling note_search", "Writing answer"]) {
        await sleep(450, signal);
        h.onProgress?.(step, "step");
      }
      if (/fail|error/i.test(text)) {
        h.onError?.("Mock error: the agent run failed.");
        h.onDone?.({ conversation: chat.conversation_key });
        return;
      }
      const written: string[] = [];
      if (/save|write|note/i.test(text)) {
        const key = `${SCRATCH}/Mock note ${new Date().toLocaleTimeString().replace(/:/g, "-")}.md`;
        this.writeKey(key, `# Mock note\n\nWritten for: ${text}\n`);
        written.push(key);
      }
      const seen = body.images?.length ? `\n\nI can see ${body.images.length} image(s).` : "";
      const notes = seen + (body.context?.length ? `\n\nContext notes: ${body.context.map((n) => `\`${n.path}\``).join(", ")}.` : "");
      const answer =
        `You said: **${text}**${notes}\n\n` +
        "This answer comes from the mock API. Try a message containing *save* to see a written-file chip, " +
        "or *fail* to see an error.\n\n```python\nprint('hello from Pawn')\n```";
      await sleep(300, signal);
      h.onAnswer?.(answer);
      const runId = uid();
      if (written.length) {
        h.onFiles?.(written, runId);
        this.publish(written, "agent", runId);
      }
      const reply: Message = {
        id: uid(),
        chat_id: chatId,
        seq: list.length,
        role: "assistant",
        content: answer,
        context: written.length ? { written_files: written } : {},
        run_id: runId,
        model: body.model ?? null,
        created_at: nowIso(),
      };
      const origin = (chat.origin ?? {}) as Record<string, unknown>;
      const boardName = (origin.board as string) || (origin.kind === "board" ? (origin.ref as string) : "");
      if (boardName) {
        const sel = body.board_selection ?? [];
        const p = this.boards.propose(boardName, "card", {
          title: `What links ${sel.length || "these"} card(s)`,
          body: `Mock conclusion for: ${text}`,
          sources: sel,
          reason: "Mock board chat",
        });
        reply.context = { ...reply.context, board_proposals: [p.id] };
        h.onBoard?.({ board: boardName, proposals: [p] });
      }
      const tv = this.pulses.count(chat.conversation_key) ? this.pulses.first() : undefined;
      if (tv && /pulse|alert|every|under|pause/i.test(text)) {
        // Mock agent: a pulse change applied in chat, shown as a card with Undo.
        const ev = this.pulses.edit(tv.id, /every/i.test(text) ? { schedule: "every 2h" } : { condition: "num(price) < 400" });
        const ref = { id: ev.id, pulse_id: tv.id, kind: ev.kind, text: ev.text };
        reply.context = { ...reply.context, pulse_events: [ref] };
        h.onPulses?.([ref]);
      }
      if (/\b(i am|i'm|i like|my)\b/i.test(text)) {
        // Mock agent: a fact picked up from the message, with Undo.
        const fact: LearnedFact = { id: `fact-${Date.now()}`, op: "add", section: "Who I am", text: text.slice(0, 120), old_text: null, undone: false };
        reply.context = { ...reply.context, learned: [fact] };
        h.onLearned?.([fact]);
      }
      if (/^\/teams\b|teams/i.test(text)) {
        // Mock agent: a workflow run that waits for the user's OK.
        const a = this.skills.queueAction("teams-send-message", text.replace(/^\/teams\s*/i, "") || "hello");
        const ref = { id: a.id, workflow: a.workflow, op: a.op, status: a.status, summary: a.summary };
        reply.context = { ...reply.context, workflow_actions: [ref] };
        h.onWorkflows?.([ref]);
      }
      list.push(reply);
      chat.last_message_at = nowIso();
      h.onMessage?.({ id: reply.id, seq: reply.seq, role: "assistant", model: reply.model });
      if (list.length === 2 && chat.title_auto !== false) {
        // Mimic background auto-naming after the first answer.
        await sleep(500, signal);
        const words = text.replace(/[^\w\s]/g, "").split(/\s+/).filter(Boolean).slice(0, 5);
        chat.title = words.map((w) => w[0].toUpperCase() + w.slice(1)).join(" ") || chat.title;
        if (chat.tags_auto !== false) chat.tags = cleanTags(["mock/" + (words[0] ?? "chat").toLowerCase()]);
        h.onChat?.({ id: chat.id, title: chat.title, tags: chat.tags });
      }
      h.onDone?.({ conversation: chat.conversation_key, run_id: runId });
    } catch (e) {
      if ((e as DOMException).name === "AbortError") return;
      throw e;
    }
  }

  async listFolders(): Promise<FolderTree> {
    await sleep(40);
    const counts = new Map<string | null, number>();
    for (const c of this.chats.values()) {
      if (c.archived || c.origin?.kind === "quality") continue;
      counts.set(c.folder_id, (counts.get(c.folder_id) ?? 0) + 1);
    }
    const tree = (parent: string | null): FolderNode[] =>
      [...this.folders.values()]
        .filter((f) => f.parent_id === parent)
        .sort((a, b) => a.position - b.position || a.name.localeCompare(b.name))
        .map((f) => ({ ...f, chat_count: counts.get(f.id) ?? 0, children: tree(f.id) }));
    return { folders: tree(null), unfiled_count: counts.get(null) ?? 0 };
  }

  async createFolder(body: FolderCreate): Promise<Folder> {
    if (!body.name.trim()) throw new HttpError(422, "name is required");
    return { ...this.addFolder(body.name.trim(), body.parent_id ?? null, body.position ?? 0) };
  }

  private descendants(id: string): Set<string> {
    const out = new Set<string>();
    const stack = [id];
    while (stack.length) {
      const cur = stack.pop()!;
      for (const f of this.folders.values()) {
        if (f.parent_id === cur && !out.has(f.id)) {
          out.add(f.id);
          stack.push(f.id);
        }
      }
    }
    return out;
  }

  async patchFolder(id: string, body: FolderPatch): Promise<Folder> {
    const f = this.folders.get(id);
    if (!f) throw new HttpError(404, "Folder not found");
    if (body.name !== undefined) f.name = body.name.trim() || f.name;
    if (body.to_root) f.parent_id = null;
    else if (body.parent_id) {
      if (body.parent_id === id || this.descendants(id).has(body.parent_id))
        throw new HttpError(422, "Cannot move a folder into itself");
      f.parent_id = body.parent_id;
    }
    if (body.position !== undefined) f.position = body.position;
    f.updated_at = nowIso();
    return { ...f };
  }

  async deleteFolder(id: string): Promise<void> {
    const f = this.folders.get(id);
    if (!f) throw new HttpError(404, "Folder not found");
    for (const c of this.chats.values()) if (c.folder_id === id) c.folder_id = f.parent_id;
    for (const sub of this.folders.values()) if (sub.parent_id === id) sub.parent_id = f.parent_id;
    this.folders.delete(id);
    this.entryStyles.delete(`folder:${id}`);
  }

  async listTags(): Promise<TagTrees> {
    const chatTags = [...this.chats.values()].filter((c) => !c.archived).map((c) => c.tags);
    const fileTags = [...this.fileTags.values()];
    return {
      tree: buildTagTree([
        ...chatTags,
        ...this.clips.map((c) => c.tags),
        ...this.annotations.map((a) => a.tags),
        ...fileTags,
      ]),
      chats: buildTagTree(chatTags),
      files: buildTagTree(fileTags),
    };
  }

  async renameTag(from: string, to: string): Promise<number> {
    let changed = 0;
    const rewrite = (tags: string[]) => {
      let hit = false;
      const out = tags.map((t) => {
        if (t === from || t.startsWith(from + "/")) {
          hit = true;
          return to + t.slice(from.length);
        }
        return t;
      });
      if (hit) changed += 1;
      return cleanTags(out);
    };
    for (const c of this.chats.values()) c.tags = rewrite(c.tags);
    for (const c of this.clips) c.tags = rewrite(c.tags);
    for (const a of this.annotations) a.tags = rewrite(a.tags);
    for (const [k, t] of this.fileTags) this.fileTags.set(k, rewrite(t));
    for (const [tag, color] of [...this.tagStyles]) {
      if (tag !== from && !tag.startsWith(from + "/")) continue;
      this.tagStyles.delete(tag);
      const next = to + tag.slice(from.length);
      if (!this.tagStyles.has(next)) this.tagStyles.set(next, color);
    }
    return changed;
  }

  async getStyles(): Promise<Styles> {
    return {
      entries: Object.fromEntries(this.entryStyles),
      tags: Object.fromEntries(this.tagStyles),
      palette: { swatches: [...MOCK_SWATCHES], gradients: [...MOCK_GRADIENTS] },
    };
  }

  async setEntryStyle(body: EntryStyleSet): Promise<EntryStyle | null> {
    const key = `${body.kind}:${body.ref}`;
    const tint = body.icon_tint ?? null;
    if (tint && !MOCK_SWATCHES.includes(tint)) throw new HttpError(422, `Unknown swatch: ${tint}`);
    let header: HeaderStyle | null = null;
    const h = body.header;
    if (h && h.type === "solid") {
      if (!MOCK_SWATCHES.includes(h.swatch)) throw new HttpError(422, `Unknown swatch: ${h.swatch}`);
      header = { type: "solid", swatch: h.swatch };
    } else if (h && h.type === "gradient") {
      if (!MOCK_GRADIENTS.includes(h.gradient)) throw new HttpError(422, `Unknown gradient: ${h.gradient}`);
      header = { type: "gradient", gradient: h.gradient };
    }
    const style: EntryStyle = { icon: body.icon || null, icon_tint: tint, header };
    if (!style.icon && !style.icon_tint && !style.header) {
      this.entryStyles.delete(key);
      return null;
    }
    this.entryStyles.set(key, style);
    return style;
  }

  async setTagStyle(tag: string, color: string | null): Promise<string | null> {
    const t = tag.trim().replace(/^#/, "").replace(/^\/+|\/+$/g, "");
    if (!color) {
      this.tagStyles.delete(t);
      return null;
    }
    if (!MOCK_SWATCHES.includes(color)) throw new HttpError(422, `Unknown swatch: ${color}`);
    this.tagStyles.set(t, color);
    return color;
  }

  async linkPreview(url: string): Promise<LinkPreview> {
    await sleep(150);
    const host = new URL(url).hostname;
    // Wikipedia frames in the mock; everything else shows the card.
    const framable = host.endsWith("wikipedia.org");
    return {
      url,
      framable,
      reason: framable ? "" : "the site does not allow being shown inside other sites (CSP frame-ancestors)",
      status: 200,
      content_type: "text/html",
      title: `A page on ${host}`,
      description: "Mock preview: title and description come from the page's metadata.",
      site_name: host,
      image: "",
      icon: "",
    };
  }

  async linkRead(url: string): Promise<LinkRead> {
    await sleep(400);
    const host = new URL(url).hostname;
    return {
      url,
      title: `A page on ${host}`,
      status: 200,
      text: `Mock reader view of ${url}.\n\nPawn's server browser would read the page text here.`,
      truncated: false,
      links: [
        ["Wikipedia: Web browser", "https://en.wikipedia.org/wiki/Web_browser"],
        [`Home of ${host}`, `https://${host}/`],
      ],
      challenge: false,
      via: "browser",
      markdown:
        `The agency just published a [press release](https://${host}/press) urging an immediate move to post-quantum cryptography.\n\n` +
        "> Adversaries are already collecting encrypted information to decrypt once the capabilities become available.\n\n" +
        "This surprised me. The post-quantum algorithms we have are all relatively new, and therefore far less studied.\n\n" +
        "## What to prioritise\n\nRecord which algorithms each system uses for key establishment, signatures and certificates.",
      byline: "Mock Author",
      published: "2026-12-03",
      site: host,
      lang: "en",
      word_count: 680,
      reading_minutes: 3,
      extractor: "trafilatura",
      canonical: url,
      tags: ["cryptography", "nsa"],
    };
  }
  // ── library (in memory) ──
  private library = new Map<string, LibraryNote>(
    [
      mockLibraryItem("lib1", "NSA Urging Rapid Transition to Post-Quantum Cryptography", "Schneier on Security", "https://www.schneier.com/blog/archives/2026/12/nsa-pqc.html", ["cryptography", "nsa", "post-quantum"], "unread", { relevance: 0.82, audio: true }),
      mockLibraryItem("lib2", "Hybrid key exchange in TLS 1.3", "IETF", "https://datatracker.ietf.org/doc/rfc10024/", ["cryptography", "tls"], "read", { collection: "Crypto" }),
      mockLibraryItem("lib3", "Why elliptic curves are suddenly in trouble", "Filippo Valsorda", "https://words.filippo.io/nsa-advisory/", [], "unread", { enrich: "failed" }),
      mockLibraryItem("lib4", "Growing tomatoes on a balcony", "Garden Weekly", "https://garden.example/tomatoes", ["gardening"], "unread", { dead: true, days: 45 }),
      mockLibraryItem("lib5", "NSA Urging Rapid Transition to Post-Quantum Cryptography", "Mirror", "https://mirror.example/nsa-pqc", ["pqc"], "unread", {}),
      {
        ...mockLibraryItem("lib6", "The Tide Tables", "Harbour Press", MOCK_BOOK, ["fiction"], "unread", {}),
        kind: "book" as const,
        author: "Mara Quill",
        book: { format: "epub", pages: 0, parts: 3, held: 2 },
        markdown: "",
      },
      ...mockTracks(),
    ].map((i) => [i.id, i]),
  );
  private libCollections: { name: string; position: number; color: string }[] = [{ name: "Crypto", position: 1, color: "" }];
  private libUndo = new Map<string, LibraryItem[]>();

  // ── playlists and the shared queue (in memory) ──
  private playlists: { id: string; name: string; color: string; position: number; entries: { entry_id: string; item_id: string }[] }[] = [
    { id: "pl1", name: "Night drive", color: "hot", position: 1, entries: ["trk1", "trk3", "trk5"].map((item_id, n) => ({ entry_id: `e${n}`, item_id })) },
  ];
  private player = new MockPlayer((id) => this.library.get(id)!);
  private seq = 0;

  mediaHref(path: string): string {
    return path;
  }

  private playlistDetail(id: string): PlaylistDetail {
    const p = this.playlists.find((x) => x.id === id);
    if (!p) throw new HttpError(404, "no such playlist");
    const entries = p.entries.filter((e) => this.library.has(e.item_id)).map((e) => ({ entry_id: e.entry_id, item: { ...this.library.get(e.item_id)! } }));
    return {
      id: p.id, name: p.name, color: p.color, position: p.position, count: entries.length,
      seconds: entries.reduce((n, e) => n + (e.item.audio_seconds ?? 0), 0),
      item_ids: entries.map((e) => e.item.id), entries,
    };
  }

  async libraryPlaylists(): Promise<Playlist[]> {
    await sleep(20);
    return this.playlists.map((p) => this.playlistDetail(p.id));
  }
  async libraryPlaylist(id: string): Promise<PlaylistDetail> {
    await sleep(20);
    return this.playlistDetail(id);
  }
  async libraryPlaylistCreate(name: string, itemIds: string[] = []): Promise<PlaylistDetail> {
    const id = `pl${++this.seq + 1}`;
    this.playlists.push({ id, name, color: "", position: this.playlists.length + 1, entries: [] });
    return itemIds.length ? this.libraryPlaylistAdd(id, itemIds) : this.playlistDetail(id);
  }
  async libraryPlaylistPatch(id: string, body: { name?: string; color?: string; position?: number }): Promise<void> {
    Object.assign(this.playlists.find((p) => p.id === id) ?? {}, body);
    this.playlists.sort((a, b) => a.position - b.position);
  }
  async libraryPlaylistDelete(id: string): Promise<void> {
    this.playlists = this.playlists.filter((p) => p.id !== id);
  }
  async libraryPlaylistAdd(id: string, itemIds: string[], after?: string): Promise<PlaylistDetail & { added?: string[] }> {
    const p = this.playlists.find((x) => x.id === id)!;
    const fresh = itemIds.map((item_id) => ({ entry_id: `e${++this.seq}x`, item_id }));
    const at = after === undefined ? p.entries.length : after === "" ? 0 : p.entries.findIndex((e) => e.entry_id === after) + 1;
    p.entries.splice(at, 0, ...fresh);
    return { ...this.playlistDetail(id), added: fresh.map((e) => e.entry_id) };
  }
  async libraryPlaylistRemove(id: string, entryIds: string[]): Promise<PlaylistDetail> {
    const p = this.playlists.find((x) => x.id === id)!;
    p.entries = p.entries.filter((e) => !entryIds.includes(e.entry_id));
    return this.playlistDetail(id);
  }
  async libraryPlaylistMove(id: string, entryId: string, after: string): Promise<PlaylistDetail> {
    const p = this.playlists.find((x) => x.id === id)!;
    const moving = p.entries.find((e) => e.entry_id === entryId)!;
    p.entries = p.entries.filter((e) => e !== moving);
    p.entries.splice(after ? p.entries.findIndex((e) => e.entry_id === after) + 1 : 0, 0, moving);
    return this.playlistDetail(id);
  }

  playerState = () => this.player.state();
  playerQueue = (body: PlayerEdit) => this.player.edit(body);
  playerControl = (body: PlayerControl) => this.player.control(body);
  playerClaim = (clientId: string, name: string, play = true) => this.player.claim(clientId, name, play);
  playerReport = (body: PlayerReport) => this.player.report(body);
  playerStream = (_clientId: string, _name: string, onState: (s: PlayerState) => void, signal: AbortSignal) =>
    this.player.stream(onState, signal);

  private libShelf(i: LibraryItem, shelf: string): boolean {
    const dupes = new Set(
      [...this.library.values()].filter((o) => o.id !== i.id && o.title.toLowerCase() === i.title.toLowerCase()).map(() => i.id),
    );
    const stale = Date.now() - 30 * 86400_000;
    switch (shelf) {
      case "intake":
        return i.status === "unread" && !i.triaged_at;
      case "untagged":
        return i.status !== "archived" && (!i.tags.length || i.enrich_status === "failed");
      case "duplicates":
        return dupes.has(i.id);
      case "dead":
        return ["dead", "moved", "changed"].includes(i.check_status);
      case "stale":
        return i.status === "unread" && !!i.saved_at && Date.parse(i.saved_at) < stale;
      case "listen":
        return i.status !== "archived" && !!i.audio_path && i.kind !== "audio";
      case "music":
        return i.status !== "archived" && i.kind === "audio" && !i.podcast;
      case "podcasts":
        return i.status !== "archived" && !!i.podcast;
      case "books":
        return i.status !== "archived" && i.kind === "book";
      case "archived":
        return i.status === "archived";
      default:
        return i.status !== "archived";
    }
  }

  async libraryList(params: LibraryListParams = {}): Promise<{ items: LibraryItem[]; total: number }> {
    await sleep(80);
    const words = (params.q ?? "").toLowerCase().split(/\s+/).filter(Boolean);
    let items = [...this.library.values()].filter((i) =>
      params.collection ? i.collection === params.collection : this.libShelf(i, params.shelf ?? "all"),
    );
    if (params.tag) items = items.filter((i) => i.tags.includes(params.tag!));
    for (const w of words) {
      const [k, v] = w.includes(":") ? w.split(":", 2) : ["", w];
      items = items.filter((i) =>
        k === "tag" ? i.tags.includes(v) : k === "site" ? i.site.toLowerCase().includes(v) || i.url.includes(v) : k === "status" ? i.status === v : `${i.title} ${i.site} ${i.summary} ${i.tags.join(" ")}`.toLowerCase().includes(v),
      );
    }
    const sort = params.sort ?? "saved";
    const key = (i: LibraryItem): string | number =>
      sort === "title" ? i.title.toLowerCase() : sort === "site" ? i.site.toLowerCase() : sort === "words" ? i.word_count : sort === "relevance" ? (i.relevance ?? -1) : sort === "position" ? i.position : (i.saved_at ?? "");
    items.sort((a, b) => (key(a) < key(b) ? -1 : key(a) > key(b) ? 1 : 0));
    if (params.desc !== false && !(params.collection && sort === "position")) items.reverse();
    return { items: items.map((i) => ({ ...i })), total: items.length };
  }

  async libraryCounts(): Promise<LibraryCounts> {
    await sleep(40);
    const all = [...this.library.values()];
    const shelves = Object.fromEntries(
      ["all", "intake", "untagged", "duplicates", "dead", "stale", "listen", "music", "podcasts", "books", "archived"].map((s) => [s, all.filter((i) => this.libShelf(i, s)).length]),
    ) as LibraryCounts["shelves"];
    const tags = new Map<string, number>();
    for (const i of all) if (i.status !== "archived") for (const t of i.tags) tags.set(t, (tags.get(t) ?? 0) + 1);
    return {
      shelves,
      unread: all.filter((i) => i.status === "unread").length,
      tags: [...tags].sort((a, b) => b[1] - a[1]).map(([tag, count]) => ({ tag, count })),
      collections: this.libCollections.map((c) => ({ ...c, count: all.filter((i) => i.collection === c.name).length })),
      listen_minutes: Math.round(all.filter((i) => i.audio_path && i.status === "unread").reduce((n, i) => n + (i.audio_seconds ?? 0), 0) / 60),
    };
  }

  async libraryLookup(url: string): Promise<LibraryItem | null> {
    await sleep(30);
    return [...this.library.values()].find((i) => i.url === url || i.source_url === url) ?? null;
  }

  async librarySave(body: { url: string; selection?: string }): Promise<{ item: LibraryItem; created: boolean }> {
    await sleep(300);
    const found = await this.libraryLookup(body.url);
    if (found) return { item: found, created: false };
    const read = await this.linkRead(body.url);
    const id = `lib${this.library.size + 1}`;
    const item = mockLibraryItem(id, read.title, read.site ?? "", body.url, [], "unread", { enrich: "running" });
    item.markdown = read.markdown ?? "";
    item.notes = body.selection ? `> ${body.selection}` : "";
    this.library.set(id, item);
    setTimeout(() => {
      Object.assign(item, {
        tags: ["cryptography", "nsa"],
        auto_tags: ["cryptography", "nsa"],
        enrich_status: "done",
        summary: "The agency wants a fast move to post-quantum key exchange.",
        enrich_log: [...item.enrich_log, "11:24 [enrich] tags ← cryptography, nsa"],
      });
    }, 1500);
    return { item: { ...item }, created: true };
  }

  async libraryGet(id: string): Promise<LibraryNote> {
    await sleep(60);
    const item = this.library.get(id);
    if (!item) throw new HttpError(404, "no library item");
    return { ...item };
  }

  async bookOutline(id: string): Promise<BookOutline> {
    await sleep(60);
    return mockOutline(id, this.annotations);
  }

  async bookPart(_id: string, part: number): Promise<BookPartText> {
    await sleep(60);
    return mockPart(part);
  }

  async libraryPatch(id: string, body: LibraryPatch): Promise<LibraryItem> {
    await sleep(40);
    const item = this.library.get(id);
    if (!item) throw new HttpError(404, "no library item");
    if (body.title) item.title = body.title;
    if (item.kind === "audio") {
      if (body.artist !== undefined) item.artist = item.author = body.artist;
      if (body.album !== undefined) item.album = item.site = body.album;
      const ext = item.audio_path.split(".").pop() ?? "mp3";
      const stem = body.filename
        ? body.filename.replace(new RegExp(`\\.${ext}$`, "i"), "")
        : body.title || body.artist !== undefined
          ? (item.artist ? `${item.artist} - ${item.title}` : item.title)
          : "";
      if (stem) item.audio_path = `Pawn/Library/media/${stem}.${ext}`;
    }
    if (body.status) {
      item.status = body.status;
      item.read_at = body.status === "read" ? new Date().toISOString() : body.status === "unread" ? null : item.read_at;
    }
    if (body.tags) item.tags = body.tags;
    if (body.collection !== undefined) item.collection = body.collection;
    if (body.position !== undefined) item.position = body.position;
    if (body.accept_tags) item.auto_tags = [];
    item.triaged_at = item.triaged_at ?? new Date().toISOString();
    return { ...item };
  }

  async libraryDelete(id: string): Promise<void> {
    await sleep(40);
    this.library.delete(id);
  }

  async libraryBulk(ids: string[], op: LibraryBulkOp, args: Record<string, unknown> = {}): Promise<LibraryBulkResult> {
    await sleep(80);
    if (op === "delete") {
      ids.forEach((id) => this.library.delete(id));
      return { deleted: ids.length };
    }
    if (op === "enrich" || op === "narrate") return { queued: ids.length };
    const token = `undo${Date.now()}`;
    this.libUndo.set(token, ids.map((id) => ({ ...this.library.get(id)!, tags: [...(this.library.get(id)?.tags ?? [])] })));
    for (const id of ids) {
      const item = this.library.get(id);
      if (!item) continue;
      const tags = ((args.tags as string[]) ?? []).map((t) => t.toLowerCase());
      if (op === "status") await this.libraryPatch(id, { status: args.status as LibraryItem["status"] });
      if (op === "tag_add") item.tags = [...new Set([...item.tags, ...tags])];
      if (op === "tag_remove") item.tags = item.tags.filter((t) => !tags.includes(t));
      if (op === "collection") {
        item.collection = String(args.collection ?? "");
        if (item.collection && !this.libCollections.some((c) => c.name === item.collection))
          this.libCollections.push({ name: item.collection, position: this.libCollections.length + 1, color: "" });
      }
      item.triaged_at = item.triaged_at ?? new Date().toISOString();
    }
    return { updated: ids.length, undo: token };
  }

  async libraryUndo(token: string): Promise<void> {
    await sleep(40);
    const snaps = this.libUndo.get(token);
    if (!snaps) throw new HttpError(410, "nothing to undo");
    this.libUndo.delete(token);
    for (const s of snaps) {
      const item = this.library.get(s.id);
      if (item) Object.assign(item, { status: s.status, tags: s.tags, collection: s.collection, triaged_at: s.triaged_at, read_at: s.read_at });
    }
  }

  async libraryDuplicates(): Promise<LibraryItem[][]> {
    await sleep(60);
    const groups = new Map<string, LibraryItem[]>();
    for (const i of this.library.values()) {
      const k = i.title.toLowerCase();
      groups.set(k, [...(groups.get(k) ?? []), { ...i }]);
    }
    return [...groups.values()].filter((g) => g.length > 1);
  }

  async libraryMerge(keep: string, ids: string[]): Promise<LibraryItem> {
    await sleep(80);
    const target = this.library.get(keep);
    if (!target) throw new HttpError(404, "no library item");
    for (const id of ids) {
      if (id === keep) continue;
      const other = this.library.get(id);
      if (other) target.tags = [...new Set([...target.tags, ...other.tags])];
      this.library.delete(id);
    }
    return { ...target };
  }

  async libraryTags(suggest = false): Promise<{ tags: { tag: string; count: number }[]; rejected: string[]; merges?: LibraryTagMerge[] }> {
    const counts = await this.libraryCounts();
    return {
      tags: counts.tags,
      rejected: ["misc"],
      merges: suggest ? [{ from: "pqc", to: "post-quantum", reason: "abbreviation" }] : undefined,
    };
  }

  async libraryRenameTag(from: string, to: string): Promise<LibraryBulkResult> {
    await sleep(60);
    let n = 0;
    for (const i of this.library.values()) {
      if (!i.tags.includes(from)) continue;
      i.tags = [...new Set(i.tags.map((t) => (t === from ? to : t)).filter(Boolean))];
      n++;
    }
    return { updated: n, undo: "" };
  }

  async libraryUpsertCollection(body: { name: string; new_name?: string; position?: number; color?: string }): Promise<void> {
    await sleep(40);
    let col = this.libCollections.find((c) => c.name === body.name);
    if (!col) {
      col = { name: body.name, position: this.libCollections.length + 1, color: "" };
      this.libCollections.push(col);
    }
    if (body.position !== undefined) col.position = body.position;
    if (body.color !== undefined) col.color = body.color;
    if (body.new_name && body.new_name !== body.name) {
      for (const i of this.library.values()) if (i.collection === body.name) i.collection = body.new_name;
      col.name = body.new_name;
    }
    this.libCollections.sort((a, b) => a.position - b.position);
  }

  async libraryDeleteCollection(name: string): Promise<void> {
    await sleep(40);
    this.libCollections = this.libCollections.filter((c) => c.name !== name);
    for (const i of this.library.values()) if (i.collection === name) i.collection = "";
  }

  async libraryCheck(): Promise<void> {
    await sleep(40);
  }

  async libraryEnrich(id: string): Promise<void> {
    await sleep(40);
    const item = this.library.get(id);
    if (item) item.enrich_status = "running";
    setTimeout(() => item && Object.assign(item, { enrich_status: "done", tags: item.tags.length ? item.tags : ["cryptography"] }), 1200);
  }

  async libraryReread(id: string): Promise<LibraryItem> {
    return this.libraryGet(id);
  }

  async libraryLanguages(): Promise<LibraryLanguages> {
    await sleep(20);
    const names: Record<string, string> = {
      en: "English", it: "Italian", fr: "French", es: "Spanish",
      pt: "Portuguese", hi: "Hindi", ja: "Japanese", zh: "Chinese",
    };
    return {
      languages: [
        ...Object.entries(names).map(([code, name]) => ({ code, name, engines: ["kokoro", "xtts"] })),
        { code: "de", name: "German", engines: ["xtts"] },
      ],
      default: "",
      summary: "auto",
      engines: ["kokoro", "xtts"],
      voices: [
        { id: "kokoro:af_heart", engine: "kokoro", name: "af_heart", languages: ["en"] },
        { id: "kokoro:if_sara", engine: "kokoro", name: "if_sara", languages: ["it"] },
        { id: "kokoro:im_nicola", engine: "kokoro", name: "im_nicola", languages: ["it"] },
        { id: "xtts:@Ana Florence", engine: "xtts", name: "Ana Florence", languages: [...Object.keys(names), "de"] },
        { id: "xtts:davide", engine: "xtts", name: "davide", languages: [...Object.keys(names), "de"], cloned: true },
      ],
      per_language: { it: "xtts:davide" },
      default_voice: "",
    };
  }

  async libraryUpload(file: File, opts: { collection?: string; tags?: string[] } = {}): Promise<{ item: LibraryItem; created: boolean }> {
    await sleep(120);
    const id = `up${this.library.size + 1}`;
    const base = mockLibraryItem(id, file.name.replace(/\.[^.]+$/, ""), "", `pawn-media:${id}`, opts.tags ?? [], "unread", {
      collection: opts.collection,
      audio: true,
    });
    const item: LibraryNote = { ...base, kind: "audio", artist: "", album: "", audio_path: `Pawn/Library/media/${id}.mp3` };
    this.library.set(id, item);
    return { item, created: true };
  }

  async libraryNarrate(id: string, _lang = "", _voice = ""): Promise<void> {
    await sleep(40);
    const item = this.library.get(id);
    if (!item) return;
    const steps = ["writing", "speaking 1/3", "speaking 2/3", "speaking 3/3", "done"];
    steps.forEach((st, n) =>
      setTimeout(() => {
        item.narration_status = st;
        if (st === "done") Object.assign(item, { audio_path: `Pawn/Library/audio/${id}.mp3`, audio_seconds: 214 });
      }, 700 * (n + 1)),
    );
  }

  async sourceClaims(url: string): Promise<string | null> {
    await sleep(20);
    return /open\.spotify\.com\/(episode|show)\/|podcasts\.apple\.com\/|\/feed\/?$|\.rss$/.test(url) ? "podcast" : null;
  }

  private mockBundle(url: string): SourceBundle {
    const show = url.includes("/show/");
    const exclusive = url.includes("exclusive");
    const base: SourceBundle = {
      resolver: "podcast",
      identity: exclusive || show ? "" : "podcast:mock506",
      title: show ? "Mock Podcast" : "#506 – A long conversation about the future",
      source_url: url,
      canonical_url: show ? "" : "https://example.com/ep506",
      primary: null,
      companions: [],
      meta: { show: "Mock Podcast", publisher: "Mock Host", platform: "spotify" },
      alternatives: [url],
      destinations: ["library_audio"],
      unavailable: "",
      candidates: [],
      ready: false,
    };
    if (exclusive) {
      return { ...base, unavailable: "No public feed carries this episode, so it can't be saved. It may only exist on Spotify." };
    }
    if (show) {
      return {
        ...base,
        meta: { ...base.meta, is_show: true, feed_url: "https://example.com/feed" },
        candidates: [506, 505, 504].map((n) => ({
          guid: `g${n}`,
          title: `#${n} – Episode ${n}`,
          published: `2026-12-0${n - 500}T22:00:00Z`,
          duration_s: 9000 + n,
          feed_url: "https://example.com/feed",
          show: "Mock Podcast",
        })),
      };
    }
    const saved = [...this.library.values()].find((i) => i.url === "podcast:mock506");
    return {
      ...base,
      primary: { role: "audio", url: "https://example.com/ep506.mp3", text: "", mime: "audio/mpeg", size: 164441264, format: "" },
      companions: [
        { role: "notes", url: "", text: "Show notes with (00:00) - Introduction", mime: "", size: null, format: "markdown" },
        { role: "transcript", url: "https://example.com/ep506-transcript", text: "", mime: "", size: null, format: "page" },
      ],
      meta: {
        ...base.meta,
        feed_url: "https://example.com/feed",
        published: "2026-12-01T22:43:29Z",
        duration_s: 13681,
        episode_no: 506,
        chapters: [
          { start_s: 0, title: "Introduction" },
          { start_s: 146, title: "Sponsors" },
          { start_s: 635, title: "The main topic" },
        ],
        ...(saved ? { saved_item_id: saved.id } : {}),
      },
      ready: true,
    };
  }

  async resolveSource(url: string, pick?: { guid: string; feed_url: string }): Promise<SourceBundle> {
    await sleep(400);
    const bundle = this.mockBundle(url);
    if (pick && bundle.candidates.length) {
      const c = bundle.candidates.find((x) => x.guid === pick.guid);
      return { ...this.mockBundle("https://open.spotify.com/episode/mock"), title: c?.title ?? bundle.title };
    }
    return bundle;
  }

  async saveSource(url: string, opts: { guid?: string; feed_url?: string; collection?: string; tags?: string[] } = {}): Promise<SourceSaveResult> {
    const bundle = await this.resolveSource(url, opts.guid && opts.feed_url ? { guid: opts.guid, feed_url: opts.feed_url } : undefined);
    if (bundle.unavailable) throw new Error(bundle.unavailable);
    if (!bundle.ready) return { job: null, bundle };
    if (bundle.meta.saved_item_id) return { job: null, item: this.library.get(bundle.meta.saved_item_id), created: false };
    const id = `pod${this.library.size + 1}`;
    const base = mockLibraryItem(id, bundle.title, "Mock Podcast", "podcast:mock506", opts.tags ?? [], "unread", {
      collection: opts.collection,
      audio: true,
    });
    const item: LibraryNote = {
      ...base,
      kind: "audio",
      author: "Mock Host",
      audio_path: `Pawn/Library/podcasts/${id}.mp3`,
      audio_seconds: 13681,
      podcast: {
        show: "Mock Podcast",
        feed_url: "https://example.com/feed",
        guid: "g506",
        page: "https://example.com/ep506",
        chapters: bundle.meta.chapters ?? [],
        alternatives: [url],
        transcript: { status: "found", source: "https://example.com/ep506-transcript", format: "page" },
      },
    };
    const now = new Date().toISOString();
    const job: Job = {
      id: `src-${id}`,
      kind: "source_save",
      status: "running",
      title: `Save: ${bundle.title}`,
      instruction: `Save: ${bundle.title}`,
      conversation: `source:${id}`,
      approved: false,
      payload: { url, progress: { step: "resolving" } },
      created_at: now,
      updated_at: now,
    };
    this.emitJob(job);
    const total = bundle.primary?.size ?? 0;
    const steps: Record<string, unknown>[] = [
      { step: "downloading", done: 0, total },
      { step: "downloading", done: Math.round(total * 0.4), total },
      { step: "downloading", done: Math.round(total * 0.85), total },
      { step: "extras" },
      { step: "storing", bytes: total },
    ];
    steps.forEach((progress, n) =>
      setTimeout(() => this.emitJob({ ...job, payload: { url, progress } }), 500 * (n + 1)),
    );
    setTimeout(() => {
      this.library.set(id, item);
      this.emitJob({
        ...job,
        status: "done",
        result: `Saved [[${item.note_path.replace(/\.md$/, "")}|${item.title}]]`,
        payload: { url, item_id: id, note_path: item.note_path, created: true },
      });
    }, 500 * (steps.length + 1));
    return { bundle, job };
  }

  async libraryAudioUrl(id = ""): Promise<string> {
    await sleep(30);
    // Tracks need some length for the player to be worth looking at.
    const bytes = id.startsWith("trk") ? silentWav(40, 8000) : this.audioBytes();
    let binary = "";
    for (const b of bytes) binary += String.fromCharCode(b);
    return `data:audio/wav;base64,${btoa(binary)}`;
  }


  async search(q: string): Promise<SearchResults> {
    await sleep(80);
    const tags = q.split(/\s+/).filter((t) => t.startsWith("#") && t.length > 1).map((t) => t.slice(1));
    const needle = q
      .split(/\s+/)
      .filter((t) => !t.startsWith("#"))
      .join(" ")
      .trim()
      .toLowerCase();
    const tagged = (t: string[]) => tags.every((want) => tagMatches(t, want));
    const hit = (text: string) => !needle || text.toLowerCase().includes(needle);
    const snippet = (text: string) => {
      const idx = needle ? text.toLowerCase().indexOf(needle) : 0;
      const start = Math.max(0, idx - 60);
      return (start ? "…" : "") + text.slice(start, start + 180).replace(/\n/g, " ");
    };
    const msgs = needle
      ? [...this.messages.values()].flat().filter((m) => hit(m.content) && tagged(this.chats.get(m.chat_id)?.tags ?? []))
      : [];
    const files: FileHit[] = this.allKeys()
      .filter((k) => tagged(this.fileTags.get(k) ?? []))
      .filter((k) => hit(k) || hit(this.files.get(k)?.content ?? ""))
      .map((k) => ({
        key: k,
        title: k.split("/").pop() ?? k,
        kind: /\.md$/i.test(k) ? "markdown" : /\.(png|jpe?g|gif|webp)$/i.test(k) ? "image" : "other",
        snippet: snippet(this.files.get(k)?.content ?? ""),
        tags: this.fileTags.get(k) ?? [],
        modified: this.files.get(k)?.modified ?? this.blobModified.get(k) ?? null,
      }));
    const sessions = this.sessionRows
      .filter((row) => !row.deleted_at && !tags.length && (hit(row.title) || hit(row.summary ?? "") || hit(row.session_id)))
      .map((row) => ({
        session_id: row.session_id,
        title: row.title,
        snippet: snippet(row.summary || row.title),
        created_at: row.created_at,
      }));
    return {
      query: needle,
      tags,
      chats: [...this.chats.values()].filter((c) => hit(c.title) && tagged(c.tags)),
      sessions,
      messages: msgs.map((m) => ({
        id: m.id,
        chat_id: m.chat_id,
        chat_title: this.chats.get(m.chat_id)?.title ?? "",
        role: m.role,
        seq: m.seq,
        snippet: snippet(m.content),
        created_at: m.created_at,
        archived: !!m.archived,
      })),
      files,
      clips: this.clips.filter((c) => (hit(c.title) || hit(c.content_md)) && tagged(c.tags)),
      annotations: this.annotations
        .filter((a) => (hit(a.body_md) || hit(a.anchor?.exact ?? "")) && tagged(a.tags))
        .map((a) => ({ ...a, context: this.annotationContext(a) })),
    };
  }

  async forkChat(chatId: string, messageId: string, title?: string): Promise<Fork> {
    await sleep(60);
    const src = this.chat(chatId);
    const msgs = this.messages.get(chatId) ?? [];
    const cut = msgs.find((m) => m.id === messageId);
    if (!cut) throw new HttpError(404, "Message not in this chat");
    const c = this.addChat(title?.trim() || `${src.title || "Chat"} (fork)`, src.folder_id, [...src.tags], 0);
    c.parent_chat_id = src.id;
    c.fork_from_message_id = cut.id;
    const kept = msgs.filter((m) => m.seq <= cut.seq);
    this.messages.set(
      c.id,
      kept.map((m, i) => ({ ...m, id: uid(), chat_id: c.id, seq: i, context: { ...m.context } })),
    );
    return { ...c, message_count: kept.length, sallm_seeded: kept.length };
  }

  private clip(id: string): Clip {
    const c = this.clips.find((x) => x.id === id);
    if (!c) throw new HttpError(404, "Clip not found");
    return c;
  }

  async getClip(id: string): Promise<Clip> {
    await sleep(30);
    return { ...this.clip(id) };
  }

  async createClip(body: ClipCreate): Promise<Clip> {
    await sleep(40);
    const all = [...this.messages.values()].flat();
    const msgs = (body.message_ids ?? []).map((id) => {
      const m = all.find((x) => x.id === id);
      if (!m) throw new HttpError(404, `Unknown messages: ${id}`);
      return m;
    });
    if (body.content_md === undefined && !msgs.length) {
      throw new HttpError(422, "message_ids or content_md required");
    }
    const content =
      body.content_md ??
      msgs.map((m) => `**${m.role === "user" ? "You" : "Pawn"}:**\n\n${m.content}`).join("\n\n");
    const clip: Clip = {
      id: uid(),
      chat_id: body.chat_id ?? msgs[0]?.chat_id ?? null,
      message_ids: msgs.map((m) => m.id),
      title: body.title?.trim() || content.replace(/[#*>_`]/g, "").trim().split("\n")[0].slice(0, 60) || "Clip",
      tags: cleanTags(body.tags),
      content_md: content,
      vault_key: null,
      created_at: nowIso(),
      updated_at: nowIso(),
    };
    this.clips.unshift(clip);
    return { ...clip };
  }

  async patchClip(id: string, body: ClipPatch): Promise<Clip> {
    await sleep(30);
    const c = this.clip(id);
    if (body.title !== undefined) c.title = body.title.trim();
    if (body.tags !== undefined) c.tags = cleanTags(body.tags);
    if (body.content_md !== undefined) c.content_md = body.content_md;
    c.updated_at = nowIso();
    return { ...c };
  }

  async deleteClip(id: string): Promise<void> {
    this.clip(id);
    this.clips = this.clips.filter((c) => c.id !== id);
  }

  async saveClip(id: string, path?: string): Promise<FileStat> {
    await sleep(40);
    const c = this.clip(id);
    const safe = (c.title || "Clip").replace(/[\\/:*?"<>|#^[\]]+/g, " ").trim() || "Clip";
    const key = path || `Pawn/Scratch/Clips/${safe}.md`;
    const tags = c.tags.length ? `tags:\n${c.tags.map((t) => `  - ${t}`).join("\n")}\n` : "";
    const body = `---\npawn: editable\nsource: portal-clip\nclip_id: ${c.id}\n${tags}---\n# ${c.title}\n\n${c.content_md}`;
    const etag = this.nextEtag();
    this.files.set(key, { content: body, etag, modified: nowIso() });
    c.vault_key = key;
    this.publish([key], "portal");
    return { key, etag };
  }

  async listClips(p: { tag?: string; chat_id?: string } = {}): Promise<Clip[]> {
    return this.clips.filter(
      (c) => (!p.chat_id || c.chat_id === p.chat_id) && (!p.tag || tagMatches(c.tags, p.tag)),
    );
  }

  private annotationContext(a: Annotation): Annotation["context"] {
    if (a.target_kind === "message") {
      const m = [...this.messages.values()].flat().find((x) => x.id === a.target_ref);
      const title = m ? (this.chats.get(m.chat_id)?.title ?? "") : "";
      return m ? { chat_id: m.chat_id, chat_title: title, label: title || "Chat" } : {};
    }
    if (a.target_kind === "clip") {
      const c = this.clips.find((x) => x.id === a.target_ref);
      return c ? { label: c.title || "Clip" } : {};
    }
    if (a.target_kind === "file") return { label: a.target_ref.split("/").pop() ?? a.target_ref };
    return {};
  }

  private annotation(id: string): Annotation {
    const a = this.annotations.find((x) => x.id === id);
    if (!a) throw new HttpError(404, "Annotation not found");
    return a;
  }

  async listAnnotations(p: AnnotationListParams = {}): Promise<Annotation[]> {
    await sleep(30);
    const refs = Array.isArray(p.target_ref) ? p.target_ref : p.target_ref ? [p.target_ref] : [];
    return this.annotations
      .filter(
        (a) =>
          (!p.target_kind || a.target_kind === p.target_kind) &&
          (!refs.length || refs.includes(a.target_ref)) &&
          (!p.tag || tagMatches(a.tags, p.tag)),
      )
      .map((a) => ({ ...a, tags: [...a.tags] }));
  }

  async createAnnotation(body: AnnotationCreate): Promise<Annotation> {
    await sleep(30);
    const kinds = ["message", "file", "item", "session", "clip", "capture", "event"];
    if (!kinds.includes(body.target_kind)) throw new HttpError(422, `target_kind must be one of ${kinds.join(", ")}`);
    if (!body.target_ref?.trim()) throw new HttpError(422, "target_ref is required");
    const a: Annotation = {
      id: uid(),
      target_kind: body.target_kind,
      target_ref: body.target_ref.trim(),
      anchor: body.anchor ?? null,
      body_md: body.body_md ?? "",
      tags: cleanTags(body.tags),
      color: body.color ?? null,
      side_chat_id: body.side_chat_id ?? null,
      created_at: nowIso(),
      updated_at: nowIso(),
    };
    this.annotations.push(a);
    return { ...a };
  }

  async patchAnnotation(id: string, body: AnnotationPatch): Promise<Annotation> {
    await sleep(30);
    const a = this.annotation(id);
    if (body.anchor !== undefined) a.anchor = body.anchor;
    if (body.body_md !== undefined) a.body_md = body.body_md;
    if (body.tags !== undefined) a.tags = cleanTags(body.tags);
    if ("color" in body) a.color = body.color ?? null;
    if ("side_chat_id" in body) a.side_chat_id = body.side_chat_id ?? null;
    a.updated_at = nowIso();
    return { ...a, tags: [...a.tags] };
  }

  async deleteAnnotation(id: string): Promise<void> {
    this.annotation(id);
    this.annotations = this.annotations.filter((a) => a.id !== id);
  }

  private allKeys(): string[] {
    return [...new Set([...this.files.keys(), ...this.blobs.keys()])];
  }

  async listFiles(prefix = ""): Promise<FileListing> {
    await sleep(60);
    const base = prefix.replace(/^\/+|\/+$/g, "");
    const pre = base ? base + "/" : "";
    const folders = new Map<string, { count: number; modified: string }>();
    const files: string[] = [];
    for (const key of this.allKeys()) {
      if (!key.startsWith(pre)) continue;
      const rest = key.slice(pre.length);
      const modified = this.modifiedOf(key);
      if (rest.includes("/")) {
        const name = rest.split("/")[0];
        const cur = folders.get(name);
        folders.set(name, {
          count: (cur?.count ?? 0) + 1,
          modified: cur && cur.modified > modified ? cur.modified : modified,
        });
      } else files.push(key);
    }
    for (const path of this.emptyFolders) {
      const name = path.startsWith(pre) ? path.slice(pre.length).split("/")[0] : "";
      if (name && !folders.has(name)) folders.set(name, { count: 0, modified: nowIso() });
    }
    return {
      prefix: base,
      folders: [...folders.entries()]
        .sort((a, b) => a[0].toLowerCase().localeCompare(b[0].toLowerCase()))
        .map(([name, f]) => ({ name, path: pre + name, count: f.count, modified: f.modified })),
      files: files
        .sort((a, b) => a.toLowerCase().localeCompare(b.toLowerCase()))
        .map((key) => ({
          name: key.slice(pre.length),
          path: key,
          modified: this.modifiedOf(key),
          tags: this.fileTags.get(key) ?? [],
        })),
      scratch_dir: SCRATCH,
      agent_root: "Pawn",
    };
  }

  private modifiedOf(key: string): string {
    return this.files.get(key)?.modified ?? this.blobModified.get(key) ?? minutesAgo(600);
  }

  async listAllFiles(prefix = ""): Promise<string[]> {
    return this.allKeys().filter((k) => k.startsWith(prefix));
  }

  async readFile(key: string): Promise<FileContent> {
    await sleep(60);
    const f = this.files.get(key);
    if (!f) throw new HttpError(404, `Not found: ${key}`);
    let writable = true;
    try {
      this.assertWritable(key);
    } catch {
      writable = false;
    }
    return {
      key,
      content: f.content,
      etag: f.etag,
      size: f.content.length,
      last_modified: f.modified,
      writable,
      tags: this.fileTags.get(key) ?? [],
      encrypted: key.endsWith(".md.enc"),
    };
  }

  async readFileBlob(key: string): Promise<Blob> {
    const b = this.blobs.get(key);
    if (b) return b;
    const f = this.files.get(key);
    if (f) return new Blob([f.content], { type: "text/plain" });
    throw new HttpError(404, `Not found: ${key}`);
  }

  async writeFile(key: string, content: string, etag: string): Promise<FileStat> {
    await sleep(80);
    const cur = this.files.get(key);
    this.assertWritable(key);
    if (!etag && cur) throw new HttpError(409, `'${key}' already exists`);
    if (etag && (!cur || cur.etag !== etag)) throw new HttpError(409, `'${key}' changed since it was read`);
    let front = "";
    let head = "";
    let title = noteName(key);
    if (key.endsWith(".md")) {
      const split = splitHead(content);
      head = split.front;
      const lines = frontYaml(head).split("\n").filter((l) => l && !/^updated:/.test(l));
      title = /^\s*#+\s+(.+)/.exec(split.body)?.[1]?.trim() ?? title;
      if (!lines.some((l) => l.startsWith("id:"))) {
        lines.push(`id: ${Math.random().toString(16).slice(2, 14)}`, `title: ${JSON.stringify(title)}`, `created: ${nowIso()}`, "source: portal");
      }
      front = frontFromYaml([...lines, `updated: ${nowIso()}`].join("\n"));
      content = front + split.body;
    }
    const stat = this.writeKey(key, content);
    this.docEdits.set(key, { key, title, encrypted: key.endsWith(".md.enc"), edited_at: nowIso() });
    this.publish([key], "portal", null, stat.etag);
    return { ...stat, front, head };
  }

  private docEdits = new Map<string, RecentEdit>();
  private crypto: NoteCryptoParams | null = null;

  async recentEdits(limit = 8): Promise<RecentEdit[]> {
    return [...this.docEdits.values()]
      .filter((r) => this.files.has(r.key))
      .sort((a, b) => (b.edited_at ?? "").localeCompare(a.edited_at ?? ""))
      .slice(0, limit);
  }

  async noteCrypto(): Promise<NoteCryptoParams | null> {
    return this.crypto;
  }

  async setNoteCrypto(params: NoteCryptoParams): Promise<void> {
    if (this.crypto) throw new HttpError(409, "A passphrase is already set up");
    this.crypto = params;
  }

  async moveFile(src: string, dst: string, overwrite = false): Promise<FileStat> {
    const f = this.files.get(src);
    const b = this.blobs.get(src);
    if (!f && !b) throw new HttpError(404, `Not found: ${src}`);
    this.assertWritable(src);
    this.assertWritable(dst);
    if (!overwrite && (this.files.has(dst) || this.blobs.has(dst))) throw new HttpError(409, `'${dst}' already exists`);
    let stat: FileStat;
    if (f) {
      this.files.delete(src);
      stat = this.writeKey(dst, f.content);
    } else {
      this.blobs.delete(src);
      this.blobs.set(dst, b!);
      this.blobModified.set(dst, nowIso());
      stat = { key: dst, etag: this.nextEtag() };
    }
    const tags = this.fileTags.get(src);
    this.fileTags.delete(src);
    if (tags) this.fileTags.set(dst, tags);
    const style = this.entryStyles.get(`file:${src}`);
    this.entryStyles.delete(`file:${src}`);
    if (style) this.entryStyles.set(`file:${dst}`, style);
    this.publish([src, dst], "portal");
    return stat;
  }

  async deleteFile(key: string): Promise<void> {
    const f = this.files.get(key);
    if (!f && !this.blobs.has(key)) throw new HttpError(404, `Not found: ${key}`);
    this.assertWritable(key);
    this.files.delete(key);
    this.blobs.delete(key);
    this.fileTags.delete(key);
    this.entryStyles.delete(`file:${key}`);
    this.publish([key], "portal");
  }

  private emptyFolders = new Set<string>();

  async listVaultFolders(): Promise<string[]> {
    const out = new Set(this.emptyFolders);
    for (const key of this.allKeys()) {
      const parts = key.split("/").slice(0, -1);
      parts.forEach((_, i) => out.add(parts.slice(0, i + 1).join("/")));
    }
    return [...out].filter((f) => !f.startsWith(".")).sort((a, b) => a.localeCompare(b));
  }

  async createVaultFolder(path: string): Promise<string> {
    const clean = path.replace(/^\/+|\/+$/g, "");
    this.assertWritable(`${clean}/x`);
    if ((await this.listVaultFolders()).includes(clean)) throw new HttpError(409, `'${clean}' already exists`);
    this.emptyFolders.add(clean);
    return clean;
  }

  async moveVaultFolder(src: string, dst: string): Promise<FolderMoved> {
    if (src === "Pawn") throw new HttpError(403, "Pawn/ is Pawn's own folder and must stay");
    if (`${dst}/`.startsWith(`${src}/`)) throw new HttpError(403, "a folder cannot be moved into itself");
    if ((await this.listVaultFolders()).includes(dst)) throw new HttpError(409, `'${dst}' already exists`);
    const files: FolderMoved["files"] = [];
    for (const key of this.allKeys().filter((k) => k.startsWith(`${src}/`))) {
      const to = dst + key.slice(src.length);
      files.push({ src: key, key: to, etag: (await this.moveFile(key, to)).etag });
    }
    for (const f of [...this.emptyFolders]) {
      if (!`${f}/`.startsWith(`${src}/`)) continue;
      this.emptyFolders.delete(f);
      this.emptyFolders.add(dst + f.slice(src.length));
    }
    return { path: dst, files };
  }

  async deleteVaultFolder(path: string, recursive = false): Promise<string[]> {
    if (path === "Pawn") throw new HttpError(403, "Pawn/ is Pawn's own folder and must stay");
    const files = this.allKeys().filter((k) => k.startsWith(`${path}/`));
    if (files.length && !recursive) throw new HttpError(409, `'${path}' holds ${files.length} file(s)`);
    for (const key of files) await this.deleteFile(key);
    for (const f of [...this.emptyFolders]) if (`${f}/`.startsWith(`${path}/`)) this.emptyFolders.delete(f);
    return files;
  }

  async uploadFile(file: File, folder = "", opts: UploadOptions = {}): Promise<FileStat> {
    const base = folder === "/" ? "" : `${folder || SCRATCH}/`;
    const key = base + (opts.path ?? file.name.replace(/\s+/g, "_"));
    this.assertWritable(key);
    if (opts.overwrite === false && this.allKeys().includes(key)) throw new HttpError(409, `'${key}' already exists`);
    let stat: FileStat;
    if (/\.(md|txt|json|ya?ml|csv)$/i.test(file.name)) stat = this.writeKey(key, await file.text());
    else {
      this.blobs.set(key, file);
      this.blobModified.set(key, nowIso());
      stat = { key, etag: this.nextEtag(), size: file.size };
    }
    this.publish([key], "portal");
    return stat;
  }

  async uploadUnzip(file: File, folder = ""): Promise<UnzipResult> {
    const base = folder === "/" ? "" : `${folder || SCRATCH}/`;
    return this.mockUnzip(base + file.name.replace(/\.zip$/i, "").replace(/\s+/g, "_"));
  }

  async unzipFile(key: string, folder: string, overwrite = false): Promise<UnzipResult> {
    if (!this.blobs.has(key)) throw new HttpError(404, `Not found: ${key}`);
    if (!overwrite && this.files.has(`${folder}/README.md`))
      throw new HttpError(409, `1 file(s) already exist in ${folder}/`);
    return this.mockUnzip(folder);
  }

  private mockUnzip(folder: string): UnzipResult {
    const key = `${folder}/README.md`;
    this.assertWritable(key);
    this.writeKey(key, "# Extracted\n\nThe mock does not read archives.\n");
    this.publish([key], "portal");
    return { folder, files: [key], skipped: [] };
  }

  async getFileTags(key: string): Promise<FileTags> {
    if (!this.files.has(key) && !this.blobs.has(key)) throw new HttpError(404, `Not found: ${key}`);
    const tags = this.fileTags.get(key) ?? [];
    let source: FileTags["source"] = "db";
    try {
      if (/\.md$/i.test(key)) {
        this.assertWritable(key);
        source = "frontmatter";
      }
    } catch {
      source = "db";
    }
    return { key, tags, frontmatter: source === "frontmatter" ? tags : [], stored: source === "db" ? tags : [], source };
  }

  async setFileTags(key: string, tags: string[]): Promise<FileTags> {
    await sleep(60);
    const clean = cleanTags(tags);
    if (clean.length) this.fileTags.set(key, clean);
    else this.fileTags.delete(key);
    return this.getFileTags(key);
  }

  async reindexFiles(): Promise<ReindexResult> {
    return { files: this.allKeys().length, indexed: 0, removed: 0 };
  }

  async getWorkspace(): Promise<Workspace> {
    return this.workspace;
  }

  async putWorkspace(layout: Record<string, unknown>, name = "default"): Promise<Workspace> {
    this.workspace = { name, layout, updated_at: nowIso() };
    return this.workspace;
  }

  async listModels(): Promise<ModelCatalog> {
    const all = mockCatalog();
    return { ...all, models: all.models.filter((m) => !m.hidden) };
  }

  async vaultEvents(since: number, timeout: number, signal?: AbortSignal): Promise<VaultEvents> {
    const snap = (): VaultEvents => ({
      seq: this.eventSeq,
      resync: false,
      events: this.events.filter((e) => e.seq > since),
    });
    const now = snap();
    if (now.events.length || timeout <= 0) return now;
    await new Promise<void>((resolve, reject) => {
      const t = setTimeout(resolve, timeout * 1000);
      this.waiters.push(() => {
        clearTimeout(t);
        resolve();
      });
      signal?.addEventListener("abort", () => {
        clearTimeout(t);
        reject(new DOMException("Aborted", "AbortError"));
      });
    });
    return snap();
  }

  // ── inbox ───────────────────────────────────────────────────────────────

  private openIdeas(): Idea[] {
    return this.ideasWith("inbox");
  }

  private ideasWith(status: string): Idea[] {
    const out: Idea[] = [];
    for (const [key, f] of this.files) {
      if (!key.startsWith(`${IDEAS}/`) || !key.endsWith(".md")) continue;
      const meta = frontmatter(f.content);
      if (status !== "all" && meta.status !== status) continue;
      const body = f.content.replace(/^---\n[\s\S]*?\n---\n/, "").trim();
      const lines = body.split("\n");
      const line = lines[0]?.startsWith("#") ? lines.slice(1).join("\n").trim() : body;
      out.push({ path: key, title: headingOf(body, stemOf(key)), line, status: meta.status ?? "", created: stemOf(key).slice(0, 10) });
    }
    return out.sort((a, b) => b.created.localeCompare(a.created) || b.path.localeCompare(a.path));
  }

  private atoms(scope: "inbox" | "all"): CaptureAtom[] {
    const out: CaptureAtom[] = [];
    for (const [key, f] of this.files) {
      if (!key.startsWith(`${CAPTURE_INBOX}/`)) continue;
      const m = frontmatter(f.content);
      if (scope !== "all" && !["inbox", "proposed"].includes(m.status ?? "")) continue;
      out.push({
        path: key,
        title: headingOf(f.content, stemOf(key)),
        status: m.status ?? "",
        collection: m.collection ?? "",
        entity: m.entity ?? "",
        hint: m.hint ?? "",
        type: m.type ?? "",
        snippet_kind: m.kind ?? "",
        source_url: m.source_url ?? "",
        caption: m.caption ?? "",
        created: m.created ?? "",
      });
    }
    return out.sort((a, b) => b.created.localeCompare(a.created));
  }

  async inboxCounts(opts: { vault?: boolean } = {}): Promise<InboxCounts> {
    const vault = opts.vault !== false;
    const open = this.items.filter((i) => OPEN_ITEM.includes(i.status));
    const lanes: Partial<Record<ItemLane, number>> = { inbox: 0, approvals: 0, watch: 0, ledger: 0, feed: 0 };
    for (const i of open) lanes[i.lane ?? "inbox"] = (lanes[i.lane ?? "inbox"] ?? 0) + 1;
    return {
      items: (lanes.inbox ?? 0) + (lanes.approvals ?? 0),
      lanes,
      ideas: vault ? this.openIdeas().length : -1,
      captures: vault ? this.atoms("inbox").length : -1,
    };
  }

  async listItems(p: ItemListParams = {}): Promise<ItemsPage> {
    await sleep(80);
    const statuses = !p.statuses ? OPEN_ITEM : p.statuses === "all" ? null : p.statuses.split(",");
    const q = (p.q ?? "").toLowerCase();
    const rows = this.items
      .filter((i) => !statuses || statuses.includes(i.status))
      .filter((i) => !p.kind || i.kind === p.kind)
      .filter((i) => !p.lane || p.lane.split(",").includes(i.lane ?? "inbox"))
      .filter((i) => !p.source_ref || i.source_ref === p.source_ref)
      .filter((i) => !q || i.text.toLowerCase().includes(q))
      .sort((a, b) => (b.created_at ?? "").localeCompare(a.created_at ?? ""));
    const start = p.offset ?? 0;
    return { items: rows.slice(start, start + (p.limit ?? 100)), total: rows.length };
  }

  async getItem(id: string): Promise<InboxItem> {
    const item = this.items.find((i) => i.id === id || i.short_id === id);
    if (!item) throw new HttpError(404, `No item ${id}.`);
    return { ...item };
  }

  async itemAction(id: string, action: ItemAction, arg?: string): Promise<ItemActionResult> {
    const item = this.items.find((i) => i.id === id);
    if (!item) throw new HttpError(404, `No item ${id}.`);
    const next: Record<ItemAction, string> = {
      file: "filed",
      task: "task",
      todo: "planned",
      later: "snoozed",
      ignore: "dismissed",
      mute: "muted",
      unmute: "new",
      check: "planned",
      done: "done",
      approve: "filed",
      reject: "dismissed",
      delete: "dismissed",
      promote: item.status,
      reopen: item.status === "expired" ? "new" : item.status,
      remind: "planned",
      track: "filed",
      not_mine: item.status,
    };
    item.status = next[action];
    if (action === "promote") item.lane = "inbox";
    if (action === "not_mine") {
      item.lane = "ledger";
      item.payload = { ...item.payload, not_mine: true };
    }
    if (action === "track") item.payload = { ...item.payload, tracked_subject: `subj-${item.id}` };
    if (action === "remind") {
      const day = item.due && /^\d{4}-\d{2}-\d{2}/.test(item.due) ? item.due.slice(0, 10) : dayStamp(1);
      item.payload = { ...item.payload, check_day: arg || day, reminded: true };
    }
    if (action === "later") item.snooze_until = arg || minutesAgo(-60 * 24);
    if (action === "check" || action === "todo") {
      item.status = "planned";
      item.payload = { ...item.payload, check_day: arg && /^\d{4}-\d{2}-\d{2}$/.test(arg) ? arg : dayStamp(1) };
    }
    if (action === "done") item.payload = { ...item.payload, done_at: nowIso() };
    item.updated_at = nowIso();
    if (item.note_key) this.publish([item.note_key], "agent");
    const verb = action === "later" ? `Snoozed ${item.short_id}` : `${action[0].toUpperCase()}${action.slice(1)} ${item.short_id}`;
    return { receipt: `${verb}.`, item: { ...item } };
  }

  async deleteItems(body: ItemsDeleteBody): Promise<{ deleted: number; receipts: string[] }> {
    const ids = body.all_open
      ? this.items.filter((i) => OPEN_ITEM.includes(i.status) && (!body.kind || i.kind === body.kind)).map((i) => i.id)
      : (body.ids ?? []);
    for (const id of ids) {
      const it = this.items.find((i) => i.id === id);
      if (it) it.status = "dismissed";
    }
    this.publish(["Pawn/Items/"], "agent");
    return { deleted: ids.length, receipts: ids.map((id) => `Deleted ${id}.`) };
  }

  private mutes = new Map<string, MutedSource & { ids: string[] }>();

  async bulkItems(ids: string[], action: ItemBulkAction, arg?: string): Promise<ItemsBulkResult> {
    const receipts: string[] = [];
    for (const id of ids) receipts.push((await this.itemAction(id, action, arg)).receipt);
    return { count: receipts.length, receipts };
  }

  async inboxBoard(): Promise<InboxBoard> {
    const today = dayStamp(0);
    const open = (i: InboxItem) => i.status === "new" || i.status === "notified";
    const lane = (i: InboxItem) => i.lane ?? "inbox";
    const incomingRows = this.items.filter((i) => open(i) && lane(i) === "inbox");
    const bySession = new Map<string, InboxItem[]>();
    const incoming: InboxBoard["incoming"] = [];
    for (const i of incomingRows) {
      if (i.source_kind === "session" && i.source_ref) {
        bySession.set(i.source_ref, [...(bySession.get(i.source_ref) ?? []), i]);
      } else incoming.push({ key: `item:${i.id}`, item: { ...i }, created_at: i.created_at });
    }
    for (const [sid, rows] of bySession) {
      const every = this.items.filter((i) => OPEN_ITEM.includes(i.status) && i.source_ref === sid);
      const n = (l: string) => every.filter((i) => lane(i) === l).length;
      incoming.push({
        key: `session:${sid}`,
        source_kind: "session",
        source_ref: sid,
        title: rows[0].source_title || `Session · ${sid}`,
        summary: null,
        created_at: rows.map((r) => r.created_at ?? "").sort().at(-1) || null,
        items: rows.map((r) => ({ ...r })),
        counts: {
          for_you: n("inbox"),
          ledger: n("ledger"),
          impacts: n("watch"),
          fold: n("fold"),
          unknown_speakers: every.filter((i) => /^speaker[_ ]?\d+$/i.test(i.owner ?? "")).length,
        },
      });
    }
    incoming.sort((a, b) => String(b.created_at ?? "").localeCompare(String(a.created_at ?? "")));
    const planned = this.items.filter((i) => i.status === "planned");
    const dayOf = (i: InboxItem) => String(i.payload?.check_day ?? "");
    const week = Array.from({ length: 7 }, (_, k) => dayStamp(k + 1)).map((day) => ({
      day,
      items: planned.filter((i) => dayOf(i) === day).map((i) => ({ ...i })),
    }));
    const groups = new Map<string, InboxBoard["watch"][number]>();
    for (const i of this.items.filter((x) => open(x) && lane(x) === "watch")) {
      const key = (i.owner ?? "").toLowerCase() || "~";
      const g = groups.get(key) ?? { person: i.owner || null, items: [], threads: [], kinds: {} };
      g.items.push({ ...i, reason: i.thread ? `on your thread “${i.thread}”` : "it names you" });
      if (i.thread && !g.threads.includes(i.thread)) g.threads.push(i.thread);
      g.kinds[i.kind] = (g.kinds[i.kind] ?? 0) + 1;
      groups.set(key, g);
    }
    const lanes: Partial<Record<ItemLane, number>> = {};
    for (const i of this.items.filter((x) => OPEN_ITEM.includes(x.status))) lanes[lane(i)] = (lanes[lane(i)] ?? 0) + 1;
    return {
      today,
      limits: { today: 5 },
      watch_days: 7,
      approvals: this.items.filter((i) => open(i) && lane(i) === "approvals").map((i) => ({ ...i })),
      incoming,
      today_items: planned.filter((i) => dayOf(i) && dayOf(i) <= today).map((i) => ({ ...i, carried: dayOf(i) < today })),
      week,
      watch: [...groups.values()].sort((a, b) => b.items.length - a.items.length),
      snoozed: this.items.filter((i) => i.status === "snoozed").map((i) => ({ ...i })),
      done: this.items
        .filter((i) => ["done", "filed", "task"].includes(i.status) && (i.updated_at ?? "").slice(0, 10) >= today)
        .map((i) => ({ ...i })),
      lanes,
    };
  }

  async expireItems(before: string, lanes?: ItemLane[]): Promise<{ count: number; ids: string[] }> {
    const want = lanes ?? ["inbox", "watch", "fold", "feed"];
    const hit = this.items.filter(
      (i) => OPEN_ITEM.includes(i.status) && want.includes(i.lane ?? "inbox") && (i.created_at ?? "") < before,
    );
    for (const i of hit) i.status = "expired";
    return { count: hit.length, ids: hit.map((i) => i.id) };
  }

  async listMutedSources(): Promise<MutedSource[]> {
    return [...this.mutes.values()].map(({ ids: _ids, ...m }) => m);
  }

  async muteSource(sourceKind: string, sourceRef: string, reason = ""): Promise<SourceMuteResult> {
    const key = `${sourceKind}:${sourceRef}`;
    const prev = this.mutes.get(key);
    const ids = this.items
      .filter((i) => i.source_kind === sourceKind && i.source_ref === sourceRef && OPEN_ITEM.includes(i.status))
      .map((i) => i.id);
    for (const it of this.items) if (ids.includes(it.id)) it.status = "muted";
    const all = [...(prev?.ids ?? []), ...ids];
    const entry = {
      source_kind: sourceKind,
      source_ref: sourceRef,
      reason,
      items: all.length,
      observations: all.length,
      subjects: 0,
      created_at: prev?.created_at ?? nowIso(),
      ids: all,
    };
    this.mutes.set(key, entry);
    this.publish(["Pawn/Items/"], "agent");
    const { ids: _ids, ...source } = entry;
    return { receipt: `Muted ${sourceRef}: ${ids.length} item(s).`, source };
  }

  async unmuteSource(sourceKind: string, sourceRef: string): Promise<SourceMuteResult> {
    const key = `${sourceKind}:${sourceRef}`;
    const entry = this.mutes.get(key);
    if (!entry) throw new HttpError(404, `${sourceRef} is not muted`);
    for (const it of this.items) if (entry.ids.includes(it.id) && it.status === "muted") it.status = "new";
    this.mutes.delete(key);
    this.publish(["Pawn/Items/"], "agent");
    const { ids: _ids, ...source } = entry;
    return { receipt: `Unmuted ${sourceRef}.`, source };
  }

  async listIdeas(status = "inbox"): Promise<Idea[]> {
    return this.ideasWith(status);
  }

  async captureIdea(line: string): Promise<string> {
    const text = line.trim();
    if (!text) throw new HttpError(422, "/idea needs one line.");
    const title = text.replace(/[\\/:*?"<>|]/g, "").slice(0, 60).trim();
    const key = `${IDEAS}/${nowIso().slice(0, 10)} ${title}.md`;
    this.writeKey(key, `---\ntags: [idea]\nstatus: inbox\n---\n\n# ${title}\n\n${text}\n`);
    this.publish([key], "portal");
    return `Captured ${key}`;
  }

  async ideaAction(path: string, action: IdeaActionKind, title?: string): Promise<IdeaActionResult> {
    const f = this.files.get(path);
    if (!f) throw new HttpError(404, `Not found: ${path}`);
    const status = { keep: "later", goal: "goal", task: "task", drop: "dropped" }[action];
    const name = (title || headingOf(f.content, stemOf(path))).trim();
    let written: string | null = null;
    let receipt = action === "keep" ? "Kept for later." : "Dropped.";
    if (action === "goal") {
      written = "Goals.md";
      const prev = this.files.get(written)?.content ?? "---\npawn: goals\n---\n\n## Parked\n";
      this.writeKey(written, `${prev.trimEnd()}\n\n### ${name}\n- note: [[${path.replace(/\.md$/, "")}]]\n`);
      receipt = `Parked '${name}' in Goals.md.`;
    } else if (action === "task") {
      written = `Pawn/TaskNotes/Tasks/${name}.md`;
      this.writeKey(written, `---\ntags: [task]\ntitle: "${name}"\nstatus: open\n---\n\nSource: [[${path.replace(/\.md$/, "")}]]\n`);
      receipt = `Task ${written}.`;
    }
    this.writeKey(path, setStatus(f.content, status));
    this.publish(written ? [path, written] : [path], "portal");
    return { receipt, path, written, status };
  }

  async listCaptureAtoms(scope: "inbox" | "all" = "inbox"): Promise<CaptureAtom[]> {
    return this.atoms(scope);
  }

  async listCaptureCollections(): Promise<CaptureCollection[]> {
    return [
      { id: "books", title: "Books" },
      { id: "programming", title: "Programming" },
    ];
  }

  async fileCapture(body: CaptureFileBody): Promise<Record<string, unknown>> {
    const f = this.files.get(body.path);
    if (!f) throw new HttpError(404, `Not found: ${body.path}`);
    this.writeKey(body.path, setStatus(f.content, body.ignore ? "ignored" : "filed"));
    this.publish([body.path], "portal");
    return { path: body.path, status: body.ignore ? "ignored" : "filed" };
  }

  // ── settings ────────────────────────────────────────────────────────────

  private settingsPayload(): SettingsPayload {
    const fields: SettingField[] = MOCK_FIELDS.map((f) => {
      const over = f.path in this.overrides;
      const value = over ? this.overrides[f.path] : MOCK_YAML[f.path];
      const running = this.running[f.path];
      const row: SettingField = {
        ...f,
        value: f.secret ? null : value,
        running: f.secret ? null : running,
        source: over ? "override" : "yaml",
        yaml_value: f.secret ? null : MOCK_YAML[f.path],
        pending_restart: f.apply === "restart" && JSON.stringify(value) !== JSON.stringify(running),
      };
      if (f.secret) row.set = Boolean(value);
      if (f.type === "cron") {
        row.next = /^\S+ \S+ \S+ \S+ \S+$/.test(String(value))
          ? [1, 2, 3].map((d) => new Date(Date.now() + d * 86_400_000).toISOString())
          : [];
      }
      return row;
    });
    return {
      groups: [
        { id: "models", label: "Models" },
        { id: "agent", label: "Agent" },
        { id: "coworker", label: "Coworker" },
        { id: "emergence", label: "Emergence" },
        { id: "capture", label: "Capture & research" },
        { id: "matrix", label: "Matrix bot" },
        { id: "speech", label: "Speech" },
        { id: "portal", label: "Portal" },
      ],
      fields,
      catalog: mockCatalog(),
      override_file: "/home/me/.sallm/settings.override.yaml",
      config_file: "/home/me/pawn/pawnai.yaml",
      restart_required: fields.filter((f) => f.pending_restart).map((f) => f.path),
    };
  }

  async getSettings(): Promise<SettingsPayload> {
    await sleep(80);
    return this.settingsPayload();
  }

  async patchSettings(values: Record<string, unknown>): Promise<SettingsPayload> {
    const errors: Record<string, string> = {};
    for (const [path, value] of Object.entries(values)) {
      const f = MOCK_FIELDS.find((x) => x.path === path);
      if (!f) errors[path] = "Not an editable setting";
      else if (f.type === "cron" && !/^\S+ \S+ \S+ \S+ \S+$/.test(String(value))) errors[path] = `Not a valid cron expression: '${value}'`;
      else if (f.type === "int" && (!Number.isInteger(value) || (f.min !== null && Number(value) < f.min))) errors[path] = `Must be at least ${f.min ?? 0}`;
      else if (f.type === "enum" && !f.choices?.includes(String(value))) errors[path] = `Choose one of: ${f.choices?.join(", ")}`;
    }
    if (Object.keys(errors).length) throw new HttpError(422, JSON.stringify({ errors }));
    for (const [path, value] of Object.entries(values)) {
      const f = MOCK_FIELDS.find((x) => x.path === path)!;
      if (f.secret && !value) continue;
      this.overrides[path] = value;
      if (f.apply !== "restart") this.running[path] = value;
    }
    return this.settingsPayload();
  }

  async resetSetting(path: string): Promise<SettingsPayload> {
    const f = MOCK_FIELDS.find((x) => x.path === path);
    if (!f) throw new HttpError(422, JSON.stringify({ errors: { [path]: "Not an editable setting" } }));
    delete this.overrides[path];
    if (f.apply !== "restart") this.running[path] = MOCK_YAML[path];
    return this.settingsPayload();
  }

  async patchCatalog(body: CatalogPatch): Promise<SettingsPayload> {
    for (const [id, off] of Object.entries(body.hidden ?? {})) {
      if (off) mockHidden.add(id);
      else mockHidden.delete(id);
    }
    mockFetch = body.fetch?.ollama ?? mockFetch;
    return this.settingsPayload();
  }

  async refreshCatalog(): Promise<SettingsPayload> {
    return this.settingsPayload();
  }

  async settingsStatus(): Promise<SettingsStatus> {
    await sleep(120);
    return {
      version: "1.0.0",
      config_file: "/home/me/pawn/pawnai.yaml",
      override_file: "/home/me/.sallm/settings.override.yaml",
      state_dir: "/home/me/.sallm",
      db: { reachable: true, revision: "0027", head: "0027" },
      queues: [
        { name: "agent", source: "agent_queue", topic: "agent", bucket: "pawn-queue", messages: 0, leases: 0, dead_letters: 0, paused: false },
        { name: "diarize", source: "diarize_queue", topic: "diarize", bucket: "pawn-queue", messages: 2, leases: 1, dead_letters: 0, paused: false },
      ],
    };
  }

  async settingsScheduler(): Promise<SchedulerDiagnostics> {
    await sleep(120);
    const ago = (m: number) => new Date(Date.now() - m * 60_000).toISOString();
    const ahead = (m: number) => new Date(Date.now() + m * 60_000).toISOString();
    const days = (h: number) => [0, 1, 2].map((d) => ahead(h * 60 + d * 1440));
    return {
      now: new Date().toISOString(),
      config: { enabled: true, poll_interval_seconds: 30, max_due_per_tick: 5, default_timezone: "Europe/Rome", stale_fire_after_seconds: 3600, allow_agent_auto_apply: false },
      workers: {
        scheduler: { running: true, started_at: ago(300), last_tick_at: ago(0.3), ticks: 600, error: null, poll_interval_seconds: 30, max_due_per_tick: 5, fired: 4, last_claimed: 0, last_fire_at: ago(42) },
        coworker: { running: true, started_at: ago(300), last_tick_at: ago(0.5), ticks: 290, error: null, timezone: "Europe/Rome", last: { night: { at: ago(600), ok: true, result: { sync: "ok", clustering: "2 threads", _calls: 81 } } } },
      },
      crons: [
        { id: "briefing", label: "Morning briefing", cron: "0 8 * * *", timezone: "Europe/Rome", enabled: true, path: "coworker.briefing_cron", gate: "coworker.enabled", next: days(9), running_next: ahead(540), last: { at: ago(900), ok: true, result: null } },
        { id: "weekly", label: "Weekly review", cron: "0 17 * * 5", timezone: "Europe/Rome", enabled: true, path: "coworker.weekly_cron", gate: "coworker.enabled", next: [ahead(3000), ahead(13080), ahead(23160)], running_next: ahead(3000), last: null },
        { id: "night", label: "Emergence night shift", cron: "30 1 * * *", timezone: "Europe/Rome", enabled: true, path: "emergence.night_cron", gate: "emergence.enabled", next: days(14), running_next: ahead(840), last: { at: ago(600), ok: true, result: { sync: "ok", _calls: 81 } } },
      ],
      schedules: [
        { id: "s1", name: "Daily inbox digest", prompt: "Summarise yesterday's open items.", session_id: "chat:digest", model: null, status: "active", schedule_kind: "cron", timezone: "Europe/Rome", run_at: null, interval_seconds: null, cron_expression: "0 9 * * 1-5", next_run_at: ahead(600), last_run_at: ago(840), created_by: "user", output_note: "Pawn/Digest.md" },
        { id: "s2", name: "Check vendor contract", prompt: "Ask whether the vendor contract is signed.", session_id: "chat:vendor", model: "ollama@gemma4:4b", status: "paused", schedule_kind: "interval", timezone: "UTC", run_at: null, interval_seconds: 86400, cron_expression: null, next_run_at: ahead(120), last_run_at: ago(1320), created_by: "agent", output_note: null },
      ],
      fires: [
        { id: "f3", schedule_id: "s1", schedule_name: "Daily inbox digest", scheduled_for: ago(42), status: "completed", attempt: 1, claimed_at: ago(42), started_at: ago(42), completed_at: ago(41), duration_s: 38.2, error: null, agent_run_id: "r3", run_status: "done" },
        { id: "f2", schedule_id: "s2", schedule_name: "Check vendor contract", scheduled_for: ago(1320), status: "failed", attempt: 1, claimed_at: ago(1320), started_at: ago(1320), completed_at: ago(1319), duration_s: 4.1, error: "Model ollama@gemma4:4b timed out", agent_run_id: "r2", run_status: "failed" },
      ],
      fire_counts_24h: { completed: 3, failed: 1 },
      proposals: [{ id: "p1", action: "create", schedule_id: null, proposed_payload: { name: "Friday wrap-up", cron_expression: "0 16 * * 5" }, rationale: "You asked for a weekly wrap-up.", status: "proposed", created_at: ago(200) }],
      runs: [
        { id: "r3", source: "schedule", command: "run", session_id: "chat:digest", schedule_id: "s1", model: "ollama@gemma4:4b", status: "done", error: null, prompt: "Summarise yesterday's open items.", created_at: ago(42), started_at: ago(42), completed_at: ago(41), duration_s: 38.2 },
        { id: "r4", source: "emergence", command: "night", session_id: "emergence:night", schedule_id: null, model: "emergence", status: "done", error: null, prompt: "sync,clustering,synthesis", created_at: ago(600), started_at: ago(600), completed_at: ago(560), duration_s: 2400 },
        { id: "r2", source: "schedule", command: "run", session_id: "chat:vendor", schedule_id: "s2", model: "ollama@gemma4:4b", status: "failed", error: "Model ollama@gemma4:4b timed out", prompt: "Ask whether the vendor contract is signed.", created_at: ago(1320), started_at: ago(1320), completed_at: ago(1319), duration_s: 4.1 },
      ],
      last_night_run: { id: "r4", status: "done", created_at: ago(600), completed_at: ago(560), error: null },
    };
  }

  async settingsConfig(): Promise<ConfigDiagnostics> {
    await sleep(80);
    const config: Record<string, unknown> = {};
    for (const [path, value] of Object.entries({ ...MOCK_YAML, ...this.overrides })) {
      const parts = path.split(".");
      let cur = config;
      for (const p of parts.slice(0, -1)) cur = (cur[p] ??= {}) as Record<string, unknown>;
      cur[parts[parts.length - 1]] = path.endsWith("token") ? "••••••" : value;
    }
    config.db_dsn = "postgresql://pawn:••••••@localhost:5433/pawn";
    config.agent_scheduler = { enabled: true, poll_interval_seconds: 30, max_due_per_tick: 5, default_timezone: "Europe/Rome" };
    return {
      config,
      overrides: { ...this.overrides },
      editable: Object.fromEntries(MOCK_FIELDS.map((f) => [f.path, f.group])),
      config_file: "/home/me/pawn/pawnai.yaml",
      override_file: "/home/me/.sallm/settings.override.yaml",
    };
  }

  private mockBackupRuns: BackupsPayload["runs"] = [
    {
      id: "b2", trigger: "cron", status: "ok", started_at: new Date(Date.now() - 20 * 3600_000).toISOString(),
      finished_at: new Date(Date.now() - 19.8 * 3600_000).toISOString(), path: "/home/me/.sallm/backups/pawn-backup-20261206T033000Z.tar",
      remote_uri: "s3://pawn-backups/pawn-backups/pawn-backup-20261206T033000Z.tar", size_bytes: 9_120_000_000,
      sections: { db: { method: "docker", bytes: 61_000_000 }, vault: { objects: 1003, bytes: 19_900_000 }, audio: { objects: 3531, bytes: 8_900_000_000 }, state: { files: 812, bytes: 190_000_000 } },
      warnings: [], error: null,
    },
    {
      id: "b1", trigger: "portal", status: "failed", started_at: new Date(Date.now() - 44 * 3600_000).toISOString(),
      finished_at: new Date(Date.now() - 44 * 3600_000 + 30_000).toISOString(), path: null, remote_uri: null, size_bytes: null,
      sections: {}, warnings: [], error: "pg_dump exited 1: server version mismatch",
    },
  ];
  private mockBackupUntil = 0;

  async settingsAnalytics(range: AnalyticsRange, _refresh = false): Promise<AnalyticsPayload> {
    await sleep(200);
    return mockAnalytics(range);
  }

  async settingsAnalyticsCalls(q: AnalyticsCallsQuery): Promise<{ kind: "llm" | "tool"; items: AnalyticsCall[] }> {
    await sleep(120);
    const kind = q.kind ?? "llm";
    const items: AnalyticsCall[] = Array.from({ length: 12 }, (_, i) => {
      const base = {
        id: `call-${i}`,
        ts: new Date(Date.now() - i * 17 * 60_000).toISOString(),
        source: q.source ?? (i % 3 ? "api" : "coworker"),
        run_id: i % 4 ? `run-${i}` : null,
        conversation: i % 4 ? "chat:welcome" : null,
        ok: q.failed ? false : i % 7 !== 3,
        elapsed_ms: 300 + ((i * 271) % 2400),
        chat_id: i % 4 ? "c-welcome" : null,
      };
      return kind === "tool"
        ? { ...base, tool: q.tool ?? "sessions_list", skill: "sessions", returncode: base.ok ? 0 : 1, output_chars: 800 + i * 40 }
        : {
            ...base,
            model: q.model ?? "openrouter@deepseek-v4.1-flash",
            purpose: q.purpose ?? (i % 3 ? "agent_turn" : "coworker.extract"),
            prompt_tokens: 4000 + i * 310,
            completion_tokens: 300 + i * 25,
            reasoning_tokens: i % 2 ? 120 : 0,
            error_kind: base.ok ? null : "Timeout",
            cost: 0.0012 + i * 0.0001,
          };
    });
    return { kind, items };
  }

  async settingsStorage(_refresh = false): Promise<StorageHealth> {
    await sleep(_refresh ? 900 : 150);
    const ago = (h: number) => new Date(Date.now() - h * 3600_000).toISOString();
    return {
      computed_at: new Date().toISOString(), cached: !_refresh, elapsed_ms: 4200, overall: "warn",
      health: [
        { id: "db", level: "warn", title: "Database", message: "migration 0043 is behind head 0044: run alembic upgrade head" },
        { id: "queue_diarize", level: "warn", title: "Queue diarize", message: "2 dead letters" },
        { id: "s3_vault", level: "ok", title: "Vault bucket", message: "obsidian: 1003 objects, 19.0 MB, 689 ms" },
        { id: "s3_audio", level: "ok", title: "Audio bucket", message: "recordings: 3531 objects, 8.7 GB, 1717 ms" },
        { id: "disk_state_dir", level: "ok", title: "Disk (State dir)", message: "1.1 TB free of 1.8 TB (60%)" },
        { id: "backup", level: "ok", title: "Backups", message: "last good backup 20 h ago", page: "backups" },
      ],
      database: {
        reachable: true, server_version: "17.9", pgvector: "0.8.2", size_bytes: 317_265_587, connections: 5, max_connections: 100,
        longest_query_s: 0.4, cache_hit_ratio: 0.87, table_count: 93, rows_estimate: 184_623,
        tables: [
          { name: "transcription_segments", total_bytes: 164_970_496, table_bytes: 98_000_000, index_bytes: 60_000_000, rows: 120_000, dead_rows: 300, live_rows: 120_000 },
          { name: "knowledge_chunks", total_bytes: 80_347_136, table_bytes: 50_000_000, index_bytes: 30_000_000, rows: 30_000, dead_rows: 0, live_rows: 30_000 },
          { name: "session_state", total_bytes: 12_148_736, table_bytes: 11_000_000, index_bytes: 100_000, rows: 240, dead_rows: 12, live_rows: 240 },
        ],
        migration: { reachable: true, revision: "0043", head: "0044" },
      },
      buckets: [
        {
          role: "vault", bucket: "obsidian", prefix: "", endpoint: "https://s3.example", reachable: true, latency_ms: 689, objects: 1003, bytes: 19_953_467,
          truncated: false, versioning: "Off", asymmetric_keys: 0, newest_at: ago(0.2), oldest_at: ago(4000),
          breakdown: [
            { group: "Pawn/", objects: 962, bytes: 19_591_388 }, { group: "People/", objects: 15, bytes: 184_643 },
            { group: ".obsidian/", objects: 8, bytes: 106_049 }, { group: "TaskNotes/", objects: 11, bytes: 69_087 },
          ],
          largest: [{ key: "Pawn/Library/audio/a1.mp3", bytes: 4_100_000 }],
        },
        {
          role: "audio", bucket: "recordings", prefix: "", endpoint: "https://s3.example", reachable: true, latency_ms: 1717, objects: 3531, bytes: 9_365_332_890,
          truncated: false, versioning: "Off", newest_at: ago(1), oldest_at: ago(5000),
          breakdown: [
            { group: "260917133848/", objects: 61, bytes: 133_408_074 }, { group: "260917160559/", objects: 57, bytes: 127_552_800 },
            { group: "(other)", objects: 3413, bytes: 9_104_372_016 },
          ],
          largest: [{ key: "260917133848/chunk-0001.wav", bytes: 9_600_000 }],
        },
      ],
      local: {
        state_dir: "/home/me/.sallm", state_bytes: 964_274_278,
        state: [
          { name: "browser", path: "/home/me/.sallm/browser", files: 1042, bytes: 768_865_211 },
          { name: "vectors", path: "/home/me/.sallm/vectors", files: 6864, bytes: 177_659_679 },
          { name: "state.db", path: "/home/me/.sallm/state.db", files: 1, bytes: 12_857_344 },
        ],
        other: [
          { name: "Backups", path: "/home/me/.sallm/backups", files: 6, bytes: 9_120_000_000 },
          { name: "Model cache (Hugging Face)", path: "/home/me/.cache/huggingface/hub", files: 300, bytes: 14_000_000_000 },
        ],
        disks: [
          { paths: [{ label: "State dir", path: "/home/me/.sallm" }, { label: "Backups", path: "/home/me/.sallm/backups" }], total_bytes: 1.8e12, used_bytes: 0.7e12, free_bytes: 1.1e12, free_ratio: 0.6 },
        ],
      },
      queues: [
        { name: "diarize", source: "diarize_queue", topic: "diarize", bucket: "pawn-queue", messages: 2, leases: 1, dead_letters: 2, paused: false },
      ],
    };
  }

  async listSkills(): Promise<SkillsPayload> {
    await sleep(80);
    return this.skills.list();
  }

  async createSkill(body: SkillBody): Promise<SkillRow> {
    await sleep(80);
    return this.skills.create(body);
  }

  async updateSkill(slug: string, body: SkillBody): Promise<SkillRow> {
    await sleep(80);
    return this.skills.update(slug, body);
  }

  async patchSkill(slug: string, body: { enabled?: boolean; auto_select?: boolean | null; autonomy?: SkillAutonomy }): Promise<SkillRow> {
    await sleep(60);
    return this.skills.patch(slug, body);
  }

  async approveSkill(slug: string, sha256: string): Promise<SkillRow> {
    await sleep(60);
    return this.skills.approve(slug, sha256);
  }

  async deleteSkill(slug: string): Promise<{ deleted: string }> {
    await sleep(60);
    return this.skills.remove(slug);
  }

  async installSkillTemplate(id: string): Promise<SkillRow> {
    await sleep(80);
    return this.skills.install(id);
  }

  async slashCommands(): Promise<SlashPayload> {
    await sleep(40);
    return this.skills.slash();
  }

  async getSkillProposal(slug: string): Promise<SkillProposal> {
    await sleep(60);
    return this.skills.proposal(slug);
  }

  async approveSkillProposal(slug: string, sha256: string): Promise<SkillRow> {
    await sleep(80);
    return this.skills.approveProposal(slug, sha256);
  }

  async undoLearned(id: string): Promise<LearnedFact> {
    await sleep(60);
    for (const list of this.messages.values())
      for (const m of list) {
        const learned = (m.context as { learned?: LearnedFact[] }).learned;
        const hit = learned?.find((f) => f.id === id);
        if (hit) return Object.assign(hit, { undone: true });
      }
    throw new HttpError(404, "no such change");
  }

  async ownSpace(): Promise<OwnSpace> {
    await sleep(40);
    return { path: "Pawn/Self.md", enabled: true, exists: true, carry_chars: 420, entries: 6 };
  }

  async resetOwnSpace(): Promise<{ archived: string | null }> {
    await sleep(80);
    return { archived: "Pawn/Self/reset.md" };
  }

  async rejectSkillProposal(slug: string): Promise<{ slug: string; rejected: boolean }> {
    await sleep(60);
    return this.skills.rejectProposal(slug);
  }

  async approveWorkflow(slug: string, sha256: string): Promise<WorkflowRow> {
    await sleep(80);
    return this.skills.approveWorkflow(slug, sha256);
  }

  async patchWorkflow(slug: string, body: { autonomy?: SkillAutonomy; runs_on?: string; approved?: false }): Promise<WorkflowRow> {
    await sleep(60);
    return this.skills.patchWorkflow(slug, body);
  }

  async getWorkflowAction(id: string): Promise<WorkflowAction> {
    await sleep(40);
    return this.skills.getAction(id);
  }

  async resolveWorkflowAction(id: string, verb: "approve" | "reject"): Promise<WorkflowAction> {
    await sleep(400);
    return this.skills.resolveAction(id, verb);
  }

  async recordWorkflow(body: { url: string }): Promise<DemoCommand> {
    await sleep(80);
    return this.skills.startCommand("record", body.url);
  }

  async pickWorkflowArea(body: { url?: string; role: WorkflowSlot["role"] }): Promise<DemoCommand> {
    await sleep(60);
    return this.skills.startCommand("pick", body.url ?? "", body.role);
  }

  async closeWorkflowTab(): Promise<DemoCommand> {
    await sleep(40);
    return this.skills.startCommand("close", "");
  }

  async workflowCommand(id: string): Promise<DemoCommandView> {
    await sleep(30);
    return this.skills.command(id);
  }

  async draftWorkflow(body: { url?: string; name?: string; uses?: RecordedUse[]; param_names?: Record<number, string>; marks?: WorkflowMark[] }): Promise<WorkflowDraft> {
    await sleep(60);
    return this.skills.draft(body);
  }

  async createWorkflow(body: WorkflowBody): Promise<WorkflowRow> {
    await sleep(120);
    return this.skills.saveWorkflow(null, body);
  }

  async saveWorkflow(slug: string, body: WorkflowBody): Promise<WorkflowRow> {
    await sleep(120);
    return this.skills.saveWorkflow(slug, body);
  }

  async deleteWorkflow(slug: string): Promise<{ deleted: string }> {
    await sleep(60);
    return this.skills.deleteWorkflow(slug);
  }

  async dryRunWorkflow(slug: string): Promise<WorkflowAction & { text: string }> {
    await sleep(900);
    return this.skills.dryRun(slug);
  }

  async workflowSkill(slug: string, body: { slash?: string; title?: string; description?: string }): Promise<SkillRow> {
    await sleep(100);
    return this.skills.skillFor(slug, body);
  }

  async settingsBackups(): Promise<BackupsPayload> {
    await sleep(120);
    const running = Date.now() < this.mockBackupUntil;
    if (!running && this.mockBackupUntil && this.mockBackupRuns[0].status === "running") {
      this.mockBackupRuns[0] = { ...this.mockBackupRuns[1], id: `b${Date.now()}`, trigger: "portal", started_at: this.mockBackupRuns[0].started_at, finished_at: new Date().toISOString() };
    }
    return {
      config: {
        enabled: true, cron: "30 3 * * *", timezone: "Europe/Rome", dir: "/home/me/.sallm/backups", keep_last: 7, remote_keep_last: 7,
        remote: "s3://pawn-backups/pawn-backups", pg_dump: "auto",
        include: { db: true, vault: true, audio: true, state: true, matrix_store: true, browser: false, secrets: false }, max_age_hours: 36,
      },
      running,
      progress: running ? { running: true, phase: "audio", bytes: 3_200_000_000, objects: 1200 } : { running: false, phase: "done" },
      next_fire: new Date(Date.now() + 7 * 3600_000).toISOString(),
      runs: this.mockBackupRuns,
      local: this.mockBackupRuns
        .filter((r) => r.status === "ok" && r.path)
        .map((r) => ({ name: r.path!.split("/").pop()!, path: r.path!, size_bytes: r.size_bytes ?? 0, modified_at: r.finished_at, created_at: r.started_at, trigger: r.trigger, sections: r.sections, warnings: 0 })),
      remote: [],
      remote_error: null,
    };
  }

  private mockExtensionReload = new Set<string>();

  async extensionOverview(): Promise<ExtensionOverview> {
    await sleep(100);
    const now = Date.now();
    const iso = (ms: number) => new Date(ms).toISOString();
    return {
      latest: { version: "0.3.6", hash: "a1b2c3", updated_at: iso(now - 3600_000), source: "/srv/pawn/browser-extension/pawn" },
      online_s: 120,
      installs: [
        {
          install_id: "work-chrome", version: "0.3.6", hash: "a1b2c3", browser: "Google Chrome 143", platform: "linux",
          lend: true, device_id: "dev1", server_url: "https://pawn.local:8000", first_seen: iso(now - 86400_000 * 3),
          last_seen: iso(now - 12_000), online: true, seconds_since_seen: 12, state: "current",
          reload_pending: this.mockExtensionReload.has("work-chrome"),
          log: [
            { at: iso(now - 300_000), level: "info", msg: "connected to Pawn: waiting for commands", cmd: "" },
            { at: iso(now - 200_000), level: "info", msg: "copilot.ask: started", cmd: "4f716e6d6c1c" },
            { at: iso(now - 199_000), level: "info", msg: "question sent to Copilot (310 chars, switched Cowork → Chat)", cmd: "4f716e6d6c1c" },
            { at: iso(now - 184_000), level: "info", msg: "Copilot after 15 s: answer 412 chars, 9 updates, 1 pings, last update 0 s ago, page /chat/conversation/abc (chat)", cmd: "4f716e6d6c1c" },
            { at: iso(now - 170_000), level: "info", msg: "copilot.ask: done in 30 s: answer 1830 chars", cmd: "4f716e6d6c1c" },
            { at: iso(now - 90_000), level: "warn", msg: "page range: Frame with ID 0 was removed.; retrying (1/3)", cmd: "" },
          ],
        },
        {
          install_id: "laptop", version: "0.3.4", hash: "old", browser: "Microsoft Edge 142", platform: "win",
          lend: false, device_id: "", server_url: "https://pawn.local:8000", first_seen: iso(now - 86400_000 * 20),
          last_seen: iso(now - 86400_000 * 2), online: false, seconds_since_seen: 172800, state: "outdated",
          reload_pending: this.mockExtensionReload.has("laptop"),
        },
      ],
    };
  }

  async extensionDownload(browser: "chrome" | "firefox"): Promise<{ blob: Blob; filename: string }> {
    await sleep(100);
    return { blob: new Blob(["mock"], { type: "application/zip" }), filename: `pawn-capture${browser === "chrome" ? "" : "-firefox"}-0.3.6.zip` };
  }

  async extensionReload(installId: string): Promise<{ ok: boolean }> {
    await sleep(60);
    this.mockExtensionReload.add(installId);
    return { ok: true };
  }

  async extensionForget(installId: string): Promise<{ ok: boolean }> {
    await sleep(60);
    this.mockExtensionReload.delete(installId);
    return { ok: true };
  }

  async startBackup(): Promise<{ started: boolean }> {
    await sleep(80);
    if (Date.now() < this.mockBackupUntil) throw new HttpError(409, JSON.stringify({ detail: "A backup is already running." }));
    this.mockBackupUntil = Date.now() + 8000;
    this.mockBackupRuns.unshift({
      id: "running", trigger: "portal", status: "running", started_at: new Date().toISOString(), finished_at: null, path: null,
      remote_uri: null, size_bytes: null, sections: {}, warnings: [], error: null,
    });
    return { started: true };
  }

  // ── sessions / day / speakers ─────────────────────────────────────────────

  private seedFoundations(): void {
    const today = dayStamp(0);
    const ada: SpeakerDetail = {
      id: "ada",
      display_name: "Ada",
      aliases: ["A. Lovelace"],
      active: true,
      enrollments: 2,
      seconds: 95,
      sessions: 4,
      last_seen_session: "weekly-sync",
      last_seen_at: atLocal(0, 10, 2),
      people_path: "People/ada.md",
      notes: "Leads the Acme account.",
      enrollment_rows: [
        { id: "enr-ada-1", source_session_id: "weekly-sync", start_time: 12, end_time: 48, duration: 36, quality_score: 0.91, approved_at: minutesAgo(60 * 24) },
        { id: "enr-ada-2", source_session_id: "acme-kickoff", start_time: 40, end_time: 99, duration: 59, quality_score: 0.88, approved_at: minutesAgo(60 * 48) },
      ],
      recent_sessions: [
        { session_id: "weekly-sync", title: "Product weekly", created_at: atLocal(0, 10, 2) },
        { session_id: "acme-kickoff", title: "Acme kickoff", created_at: atLocal(-1, 15, 40) },
      ],
    };
    const bob: SpeakerDetail = {
      id: "bob",
      display_name: "Bob",
      aliases: [],
      active: true,
      enrollments: 1,
      seconds: 40,
      sessions: 2,
      last_seen_session: "acme-kickoff",
      last_seen_at: atLocal(-1, 15, 40),
      people_path: "People/bob.md",
      notes: null,
      enrollment_rows: [
        { id: "enr-bob-1", source_session_id: "acme-kickoff", start_time: 100, end_time: 140, duration: 40, quality_score: 0.8, approved_at: minutesAgo(60 * 30) },
      ],
      recent_sessions: [{ session_id: "acme-kickoff", title: "Acme kickoff", created_at: atLocal(-1, 15, 40) }],
    };
    this.gallery = [ada, bob];
    this.writeKey("People/ada.md", "---\npawn: person\nspeaker_id: ada\n---\n\n# Ada\n\n## Summary\n\nLeads the Acme account.\n");
    this.writeKey("People/bob.md", "---\npawn: person\nspeaker_id: bob\n---\n\n# Bob\n");

    const weeklyLabels: SessionLabel[] = [
      {
        local_label: "SPEAKER_00",
        duration_s: 900,
        sample_text: "I'll send the launch checklist after this.",
        mapped_speaker_id: null,
        mapped_name: null,
        ignored: false,
        has_centroid: true,
        talk_seconds: 900,
        share: 0.36,
        suggested_speaker_id: "bob",
        suggested_score: 0.82,
        samples: [
          { start: 48, end: 70, text: "I'll send the launch checklist after this." },
          { start: 400, end: 418, text: "Can we move the review to Thursday?" },
        ],
      },
      {
        local_label: "Ada",
        duration_s: 1080,
        sample_text: "The budget is signed off.",
        mapped_speaker_id: "ada",
        mapped_name: "Ada",
        ignored: false,
        has_centroid: true,
        talk_seconds: 1080,
        share: 0.43,
        samples: [{ start: 12, end: 40, text: "The budget is signed off." }],
      },
    ];
    const weekly: SessionDetail = {
      session_id: "weekly-sync",
      title: "Product weekly",
      created_at: atLocal(0, 10, 2),
      updated_at: atLocal(0, 10, 44),
      segments: 18,
      duration_seconds: 42 * 60,
      summary: "Launch stays on 1 December. Ada owns the budget; one speaker is still unnamed.",
      transcript_path: "Pawn/Transcripts/Product weekly.md",
      speakers: ["Ada", "SPEAKER_00"],
      unmapped_count: 1,
      needs_speakers: true,
      speakers_trained: false,
      tags: ["work/acme"],
      topics: ["launch", "budget"],
      sentiment: "neutral",
      has_analysis: true,
      labels: weeklyLabels,
      gallery: this.gallery.map((s) => ({ id: s.id, display_name: s.display_name, enrollments: s.enrollments })),
      analysis: {
        summary: "Launch stays on 1 December. Ada owns the budget; one speaker is still unnamed.",
        topics: ["launch", "budget"],
        tags: ["work/acme"],
        sentiment: "neutral",
        key_points: ["Launch date is 1 December", "Budget is signed off"],
      },
      analysis_path: "Pawn/Analyses/Product weekly.md",
      processing: false,
    };
    const kickoff: SessionDetail = {
      session_id: "acme-kickoff",
      title: "Acme kickoff",
      created_at: atLocal(-1, 15, 40),
      updated_at: atLocal(-1, 15, 52),
      segments: 9,
      duration_seconds: 12 * 60,
      summary: "Kickoff with Bob. Speakers are trained.",
      transcript_path: "Pawn/Transcripts/Acme kickoff.md",
      speakers: ["Ada", "Bob"],
      unmapped_count: 0,
      needs_speakers: false,
      speakers_trained: true,
      tags: ["work/acme"],
      topics: ["kickoff"],
      sentiment: "positive",
      has_analysis: true,
      labels: [],
      gallery: weekly.gallery,
      analysis: {
        summary: "Kickoff with Bob. Speakers are trained.",
        topics: ["kickoff"],
        tags: ["work/acme"],
        sentiment: "positive",
        key_points: ["Bob joins the account"],
      },
      processing: false,
    };
    const call: SessionDetail = {
      session_id: "call-bob",
      title: "Call with Bob",
      created_at: atLocal(0, 15, 10),
      updated_at: atLocal(0, 15, 30),
      segments: 4,
      duration_seconds: 20 * 60,
      summary: "A short call that is not on the calendar yet.",
      transcript_path: "Pawn/Transcripts/Call with Bob.md",
      speakers: ["Bob"],
      unmapped_count: 0,
      needs_speakers: false,
      speakers_trained: true,
      tags: ["work/acme"],
      topics: ["call"],
      sentiment: "positive",
      has_analysis: false,
      labels: [],
      gallery: weekly.gallery,
      processing: false,
    };
    this.sessionRows = [weekly, kickoff, call];
    this.transcripts.set("weekly-sync", {
      session_id: "weekly-sync",
      duration: 42 * 60,
      files: [{ index: 0, audio_file: "s3://pawn/weekly-sync.webm", offset: 0, duration: 42 * 60, mime: "audio/webm" }],
      speakers: [
        { label: "Ada", name: "Ada", speaker_id: "ada", ignored: false },
        { label: "SPEAKER_00", name: null, speaker_id: null, ignored: false },
      ],
      turns: [
        {
          id: "turn-ada",
          label: "Ada",
          start: 12,
          end: 48,
          segments: [{ id: "seg-1", start: 12, end: 48, text: "The budget is signed off." }],
        },
        {
          id: "turn-anon",
          label: "SPEAKER_00",
          start: 48,
          end: 90,
          segments: [{ id: "seg-2", start: 48, end: 90, text: "I'll send the launch checklist after this." }],
        },
      ],
      captures: [{ kind: "screenshot", t: 301, text: "Roadmap slide", image_key: "Pawn/Captures/assets/roadmap.png" }],
    });
    this.transcripts.set("call-bob", {
      session_id: "call-bob",
      duration: 20 * 60,
      files: [{ index: 0, audio_file: "s3://pawn/call-bob.webm", offset: 0, duration: 20 * 60, mime: "audio/webm" }],
      speakers: [{ label: "Bob", name: "Bob", speaker_id: "bob", ignored: false }],
      turns: [
        {
          id: "turn-call",
          label: "Bob",
          start: 4,
          end: 20,
          segments: [{ id: "seg-call", start: 4, end: 20, text: "Can we lock the launch date?" }],
        },
      ],
      captures: [],
    });
    this.transcripts.set("acme-kickoff", {
      session_id: "acme-kickoff",
      duration: 12 * 60,
      files: [{ index: 0, audio_file: "s3://pawn/acme.wav", offset: 0, duration: 12 * 60, mime: "audio/wav" }],
      speakers: [
        { label: "Ada", name: "Ada", speaker_id: "ada", ignored: false },
        { label: "Bob", name: "Bob", speaker_id: "bob", ignored: false },
      ],
      turns: [
        {
          id: "turn-bob",
          label: "Bob",
          start: 5,
          end: 40,
          segments: [{ id: "seg-b", start: 5, end: 40, text: "Happy to be here." }],
        },
      ],
      captures: [],
    });

    const weeklyEvent: PlannerEvent = {
      id: "ev-weekly",
      title: "Product weekly",
      start: `${today}T09:00:00`,
      end: `${today}T09:45:00`,
      source: "manual",
      attendees: ["Ada", "Bob"],
      topics: ["launch"],
      organizer: "Ada",
      location: "Teams",
      meeting_url: "https://teams.example/weekly",
      session_id: "weekly-sync",
      focus: true,
      focus_before: 15,
      path: `Pawn/Events/${today}-product-weekly-ev-weekly.md`,
      prep: "",
      day: today,
      has_prep: false,
    };
    const lunch: PlannerEvent = {
      id: "ev-lunch",
      title: "Lunch with Chiara",
      start: `${today}T12:30:00`,
      end: `${today}T13:15:00`,
      source: "manual",
      attendees: ["Chiara"],
      day: today,
      path: `Pawn/Events/${today}-lunch-ev-lunch.md`,
      has_prep: false,
    };
    const offsite: PlannerEvent = {
      id: "ev-offsite",
      title: "Offsite",
      start: today,
      source: "manual",
      day: today,
      path: `Pawn/Events/${today}-offsite-ev-offsite.md`,
      has_prep: false,
    };
    this.plannerEvents = [weeklyEvent, lunch, offsite];
    this.writeKey(weeklyEvent.path!, `---\npawn: event\nid: ev-weekly\ntitle: Product weekly\nstart: ${today}T09:00:00\n---\n\n# Product weekly\n`);
    this.writeKey(
      "Pawn/Transcripts/Product weekly.md",
      "---\npawn: transcript\nsession_id: weekly-sync\n---\n\n# Product weekly\n\nLaunch stays on 1 December.\n",
    );
  }

  private openItemsFor(sessionId: string): number {
    return this.items.filter((i) => i.source_ref === sessionId && OPEN_ITEM.includes(i.status)).length;
  }

  private sessionView(row: SessionDetail): SessionSummary {
    const event = this.plannerEvents.find((e) => e.session_id === row.session_id);
    return {
      ...row,
      items_open: this.openItemsFor(row.session_id),
      event: event ? { id: event.id, title: event.title } : null,
      labels: undefined,
      gallery: undefined,
      analysis: undefined,
    } as SessionSummary;
  }

  private requireSession(id: string): SessionDetail {
    const row = this.sessionRows.find((s) => s.session_id === id);
    if (!row) throw new HttpError(404, `Unknown session: ${id}`);
    return row;
  }

  private requireEvent(id: string): PlannerEvent {
    const ev = this.plannerEvents.find((e) => e.id === id);
    if (!ev) throw new HttpError(404, `event not found: ${id}`);
    return ev;
  }

  private requireSpeaker(id: string): SpeakerDetail {
    const sp = this.gallery.find((s) => s.id === id);
    if (!sp) throw new HttpError(404, `Unknown speaker: ${id}`);
    return sp;
  }

  private sideChatsFor(ref: string, kind: string): { id: string; title: string }[] {
    return [...this.chats.values()]
      .filter((c) => c.origin && !c.origin.promoted && c.origin.kind === kind && c.origin.ref === ref)
      .map((c) => ({ id: c.id, title: c.title }));
  }

  private emitJob(job: Job): void {
    const copy = { ...job, updated_at: nowIso() };
    this.jobRows.set(job.id, copy);
    for (const fn of this.jobListeners) fn({ ...copy });
  }

  private makeJob(kind: string, title: string, status: Job["status"] = "queued"): Job {
    const job: Job = {
      id: uid(),
      kind,
      status,
      title,
      instruction: title,
      conversation: "",
      approved: false,
      created_at: nowIso(),
      updated_at: nowIso(),
    };
    this.emitJob(job);
    return job;
  }

  private audioBytes(): Uint8Array {
    if (!this.wav) this.wav = silentWav(0.25, 8000);
    return this.wav;
  }

  private checksFor(day: string): PlannerCheck[] {
    const today = dayStamp(0);
    const dayOf = (i: InboxItem) => String(i.payload?.check_day ?? "");
    const planned = this.items.filter((i) => i.status === "planned" && dayOf(i));
    const carried = day === today ? planned.filter((i) => dayOf(i) < day) : [];
    const own = planned.filter((i) => dayOf(i) === day);
    const done = this.items.filter((i) => i.status === "done" && dayOf(i) === day);
    return [
      ...carried.sort((a, b) => dayOf(a).localeCompare(dayOf(b))).map((i) => ({ ...i, carried: true })),
      ...[...own, ...done].map((i) => ({ ...i, carried: false })),
    ];
  }

  async createCheck(text: string, date?: string): Promise<InboxItem> {
    const body = text.replace(/\s+/g, " ").trim();
    if (!body) throw new HttpError(422, "a check needs text");
    const n = this.items.length + 1;
    const item: InboxItem = {
      ...seedItem(1000 + n, "check", body),
      id: `chk${n}`,
      short_id: `c${n}`,
      source_kind: "manual",
      source_ref: "planner",
      note_key: null,
      status: "planned",
      payload: { check_day: date || dayStamp(0) },
      created_at: nowIso(),
      updated_at: nowIso(),
    };
    this.items.push(item);
    return { ...item };
  }

  private buildDay(date: string): PlannerDay {
    const day = date || dayStamp(0);
    const events = this.plannerEvents.filter((e) => (e.day || localDay(e.start)) === day);
    const sessions = this.sessionRows
      .filter((s) => localDay(s.created_at) === day)
      .map((s) => this.sessionView(s));
    const linked = new Set(events.map((e) => e.session_id).filter(Boolean) as string[]);
    const blocks: PlannerBlock[] = [
      ...events.map((event) => ({
        kind: "event" as const,
        sort_key: event.start || day,
        event,
        session: sessions.find((s) => s.session_id === event.session_id) ?? null,
        items: this.items.filter((i) => i.source_ref && i.source_ref === event.session_id),
      })),
      ...sessions
        .filter((s) => !linked.has(s.session_id))
        .map((session) => ({
          kind: "session" as const,
          sort_key: session.created_at || day,
          event: null,
          session,
          items: this.items.filter((i) => i.source_ref === session.session_id),
        })),
    ];
    const meetingRefs = new Set(sessions.map((s) => s.session_id));
    const unlinked = sessions.filter((s) => !linked.has(s.session_id));
    const pick = unlinked[0];
    return {
      date: day,
      events,
      sessions,
      blocks,
      other_items: this.items.filter((i) => OPEN_ITEM.includes(i.status) && !meetingRefs.has(i.source_ref)),
      checks: this.checksFor(day),
      suggestions: events
        .filter((e) => !e.session_id)
        .slice(0, 3)
        .map((e) => ({
          event_id: e.id,
          event_path: e.path,
          session_id: pick?.session_id ?? "",
          session_title: pick?.title,
          score: pick ? 0.4 : 0,
        }))
        .filter((s) => s.session_id),
      plan: "- Ship the sessions view\n- Prep Product weekly",
      plan_path: `Pawn/Daily/${day}.md`,
    };
  }

  async listSessions(params: ListSessionsParams = {}): Promise<SessionsPage> {
    await sleep(30);
    let rows = this.sessionRows.filter((s) => !s.deleted_at).map((s) => this.sessionView(s));
    const tags = new Map<string, number>();
    let needs = 0;
    const speakers = new Map<string, number>();
    for (const row of rows) {
      if (row.needs_speakers) needs += 1;
      for (const name of row.speakers ?? []) {
        if (/^SPEAKER_\d+$/i.test(name)) continue;
        speakers.set(name, (speakers.get(name) ?? 0) + 1);
      }
      for (const tag of row.tags ?? []) tags.set(tag, (tags.get(tag) ?? 0) + 1);
    }
    const q = (params.q ?? "").trim().toLowerCase();
    rows = rows.filter((row) => {
      if (params.needs_speakers && !row.needs_speakers) return false;
      if (params.has_analysis && !row.has_analysis) return false;
      if (params.speaker && !(row.speakers ?? []).some((s) => s.toLowerCase() === params.speaker!.toLowerCase())) return false;
      const day = localDay(row.created_at);
      if (params.from && day && day < params.from) return false;
      if (params.to && day && day > params.to) return false;
      if (!q) return true;
      const hay = [row.session_id, row.title, row.summary ?? "", ...(row.speakers ?? []), ...(row.tags ?? []), ...(row.topics ?? [])]
        .join(" ")
        .toLowerCase();
      return hay.includes(q);
    });
    const sort = params.sort ?? "recent";
    rows.sort((a, b) => {
      if (sort === "duration") return (b.duration_seconds ?? 0) - (a.duration_seconds ?? 0);
      const av = a.updated_at ?? a.created_at ?? "";
      const bv = b.updated_at ?? b.created_at ?? "";
      return sort === "oldest" ? av.localeCompare(bv) : bv.localeCompare(av);
    });
    const total = rows.length;
    const offset = params.offset ?? 0;
    const limit = params.limit ?? 50;
    const top = (map: Map<string, number>, n: number) =>
      [...map.entries()]
        .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
        .slice(0, n)
        .map(([name, count]) => ({ name, count }));
    return {
      data: rows.slice(offset, offset + limit),
      facets: { speakers: top(speakers, 12), needs_speakers: needs, tags: top(tags, 20), total },
    };
  }

  async getSession(id: string): Promise<SessionDetail> {
    await sleep(20);
    const row = this.requireSession(id);
    return { ...row, ...this.sessionView(row), labels: row.labels, gallery: row.gallery, analysis: row.analysis, side_chats: this.sideChatsFor(id, "session") };
  }

  async sessionTranscript(id: string, words = false): Promise<SessionTranscript> {
    await sleep(20);
    this.requireSession(id);
    const tr = this.transcripts.get(id);
    if (!tr) throw new HttpError(404, `No transcript for ${id}`);
    if (words) return tr;
    return {
      ...tr,
      turns: tr.turns.map((t) => ({ ...t, segments: t.segments.map(({ words: _w, ...seg }) => seg) })),
    };
  }

  async sessionAudioUrl(id: string): Promise<SessionAudioUrls> {
    await sleep(10);
    this.requireSession(id);
    const bytes = this.audioBytes();
    let binary = "";
    for (const b of bytes) binary += String.fromCharCode(b);
    return {
      session_id: id,
      files: [
        {
          index: 0,
          url: `data:audio/wav;base64,${btoa(binary)}`,
          exp: Math.floor(Date.now() / 1000) + 6 * 3600,
          mime: "audio/wav",
          offset: 0,
          duration: this.transcripts.get(id)?.duration ?? 0,
        },
      ],
    };
  }

  async sessionAudio(id: string, index: number, range?: string): Promise<Response> {
    this.requireSession(id);
    const tr = this.transcripts.get(id);
    const file = tr?.files.find((f) => f.index === index);
    if (!file) throw new HttpError(404, `No audio file ${index}`);
    if (!["audio/wav", "audio/flac", "audio/webm", "audio/ogg", "audio/mp4", "audio/mpeg"].includes(file.mime)) {
      return new Response(JSON.stringify({ detail: `${file.mime} is not playable in the browser` }), {
        status: 415,
        headers: { "Content-Type": "application/json" },
      });
    }
    const sliced = applyByteRange(this.audioBytes(), range);
    const headers: Record<string, string> = {
      "Content-Type": "audio/wav",
      "Accept-Ranges": "bytes",
    };
    if (sliced.contentRange) headers["Content-Range"] = sliced.contentRange;
    return new Response(wavBlob(sliced.body), { status: sliced.status, headers });
  }

  async createSpeaker(displayName: string): Promise<GallerySpeaker> {
    const name = displayName.trim();
    if (!name) throw new HttpError(422, "display_name is required");
    const existing = this.gallery.find((s) => s.display_name.toLowerCase() === name.toLowerCase() || s.id === name.toLowerCase());
    if (existing) return { id: existing.id, display_name: existing.display_name, enrollments: existing.enrollments, created: false };
    const id = name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || uid();
    const row: SpeakerDetail = {
      id,
      display_name: name,
      aliases: [],
      active: true,
      enrollments: 0,
      seconds: 0,
      sessions: 0,
      people_path: `People/${id}.md`,
      notes: null,
      enrollment_rows: [],
      recent_sessions: [],
    };
    this.gallery.push(row);
    return { id, display_name: name, enrollments: 0, created: true };
  }

  async enrollSession(id: string, body: SessionEnrollBody): Promise<Record<string, unknown>> {
    const row = this.requireSession(id);
    const label = row.labels.find((l) => l.local_label === body.from_label);
    if (!label) throw new HttpError(422, `Unknown label ${body.from_label}`);
    let speaker = this.gallery.find((s) => s.id === body.speaker || s.display_name.toLowerCase() === body.speaker.toLowerCase());
    if (!speaker) {
      const created = await this.createSpeaker(body.speaker);
      speaker = this.requireSpeaker(created.id);
    }
    const enrollment: SpeakerEnrollmentRow = {
      id: uid(),
      source_session_id: id,
      start_time: label.samples?.[0]?.start ?? 0,
      end_time: label.samples?.[0]?.end ?? label.duration_s,
      duration: label.talk_seconds ?? label.duration_s,
      quality_score: 0.9,
      approved_at: nowIso(),
    };
    speaker.enrollment_rows.push(enrollment);
    speaker.enrollments = speaker.enrollment_rows.length;
    speaker.seconds += enrollment.duration;
    label.mapped_speaker_id = speaker.id;
    label.mapped_name = speaker.display_name;
    return { enrollment_id: enrollment.id, speaker_id: speaker.id, display_name: speaker.display_name, duration: enrollment.duration };
  }

  async reidentifySession(id: string): Promise<Record<string, unknown>> {
    this.requireSession(id);
    return { session_id: id, updated: true };
  }

  async relabelSession(id: string, body: { from: string; to: string }): Promise<Record<string, unknown>> {
    const row = this.requireSession(id);
    const label = row.labels.find((l) => l.local_label === body.from);
    if (!label) throw new HttpError(422, `Unknown label ${body.from}`);
    label.local_label = body.to;
    label.mapped_name = body.to;
    return { session_id: id, from: body.from, to: body.to, segments_updated: 1 };
  }

  async reprocessSession(id: string, body: SessionReprocessBody): Promise<Record<string, unknown>> {
    const row = this.requireSession(id);
    if (!body.confirm) throw new HttpError(422, "confirm must be true");
    row.processing = true;
    const job = this.makeJob("session_reprocess", `Reprocess ${row.title}`, "running");
    setTimeout(() => {
      row.processing = false;
      job.status = "done";
      this.emitJob(job);
      if (row.transcript_path) this.publish([row.transcript_path], "agent");
    }, 40);
    return { job_id: job.id, session_id: id, mode: body.mode ?? "rediarize", queued: true };
  }

  async ignoreSessionSpeaker(id: string, body: { from: string; ignore?: boolean }): Promise<Record<string, unknown>> {
    const row = this.requireSession(id);
    const label = row.labels.find((l) => l.local_label === body.from);
    if (!label) throw new HttpError(422, `Unknown label ${body.from}`);
    label.ignored = body.ignore !== false;
    return { session_id: id, from_label: body.from, ignored: label.ignored };
  }

  async setSessionTrained(id: string, trained = true): Promise<Record<string, unknown>> {
    const row = this.requireSession(id);
    row.speakers_trained = trained;
    row.needs_speakers = trained ? false : row.unmapped_count! > 0 && !trained;
    if (trained) row.needs_speakers = false;
    return { session_id: id, speakers_trained: trained, needs_speakers: row.needs_speakers };
  }

  private trashState(row: SessionDetail): SessionTrashState {
    return {
      session_id: row.session_id,
      title: row.title_user ? row.title : null,
      deleted_at: row.deleted_at ?? null,
      purge_after: row.purge_after ?? null,
    };
  }

  async renameSession(id: string, title: string | null): Promise<SessionTrashState> {
    await sleep(20);
    const row = this.requireSession(id);
    if (row.auto_title == null) row.auto_title = row.title;
    const text = (title ?? "").replace(/\s+/g, " ").trim();
    row.title = text || row.auto_title || row.session_id;
    row.title_user = Boolean(text);
    return this.trashState(row);
  }

  async trashSession(id: string): Promise<SessionTrashState> {
    await sleep(20);
    const row = this.requireSession(id);
    if (!row.deleted_at) {
      const now = new Date();
      row.deleted_at = now.toISOString();
      row.purge_after = new Date(now.getTime() + 30 * 86_400_000).toISOString();
      row.muted = true;
    }
    return this.trashState(row);
  }

  async trashSessions(ids: string[]): Promise<{ trashed: string[]; errors: Record<string, string> }> {
    const trashed: string[] = [];
    const errors: Record<string, string> = {};
    for (const id of ids) {
      try {
        await this.trashSession(id);
        trashed.push(id);
      } catch (e) {
        errors[id] = String(e);
      }
    }
    return { trashed, errors };
  }

  async restoreSession(id: string): Promise<SessionTrashState> {
    await sleep(20);
    const row = this.requireSession(id);
    if (!row.deleted_at) throw new HttpError(404, `Session ${id} is not in the trash`);
    row.deleted_at = null;
    row.purge_after = null;
    row.muted = false;
    return this.trashState(row);
  }

  async listSessionTrash(): Promise<SessionTrashPage> {
    await sleep(20);
    const now = Date.now();
    const data = this.sessionRows
      .filter((row) => row.deleted_at)
      .sort((a, b) => (b.deleted_at ?? "").localeCompare(a.deleted_at ?? ""))
      .map((row) => ({
        session_id: row.session_id,
        title: row.title,
        title_user: row.title_user,
        deleted_at: row.deleted_at ?? null,
        purge_after: row.purge_after ?? null,
        days_left: row.purge_after ? Math.max(0, Math.ceil((Date.parse(row.purge_after) - now) / 86_400_000)) : null,
        segments: row.segments ?? 0,
        duration_seconds: row.duration_seconds ?? 0,
        created_at: row.created_at ?? null,
      }));
    return { data, trash_days: 30 };
  }

  async purgeSession(id: string, confirm: string): Promise<SessionPurgeResult> {
    await sleep(30);
    if (confirm !== id) throw new HttpError(422, "confirm must equal the session id");
    const row = this.requireSession(id);
    this.sessionRows = this.sessionRows.filter((s) => s !== row);
    this.transcripts.delete(id);
    return { session_id: id, deleted: { segments: row.segments ?? 0 }, errors: [] };
  }

  async emptySessionTrash(): Promise<{ purged: string[]; failed: Record<string, string> }> {
    const purged = this.sessionRows.filter((s) => s.deleted_at).map((s) => s.session_id);
    for (const id of purged) await this.purgeSession(id, id);
    return { purged, failed: {} };
  }

  async extractSession(id: string, body: { items?: boolean; people?: boolean } = {}): Promise<SessionExtractResult> {
    this.requireSession(id);
    return { session_id: id, items: body.items === false ? null : { source_ref: id, items: 1, interrupts: 0 }, people: body.people ? {} : null };
  }

  async reidentifySessions(body: BulkReidentifyBody = {}): Promise<{ job_id: string }> {
    const ids = body.session_ids?.length
      ? body.session_ids
      : this.sessionRows.filter((s) => !body.needs_speakers || s.needs_speakers).slice(0, body.limit ?? 50).map((s) => s.session_id);
    const job = this.makeJob("reidentify", `Reidentify ${ids.length} sessions`, "running");
    setTimeout(() => {
      job.status = "done";
      job.result = ids.join(", ");
      this.emitJob(job);
    }, 30);
    return { job_id: job.id };
  }

  async plannerDay(date = ""): Promise<PlannerDay> {
    await sleep(20);
    return this.buildDay(date || dayStamp(0));
  }

  async listDrops(date = "", days = 1, reminders = false): Promise<DropsTimeline> {
    await sleep(20);
    return this.drops.list(date || dayStamp(0), days, reminders);
  }

  async doneDrop(id: string): Promise<Drop> {
    return this.drops.done(id);
  }

  async snoozeDrop(id: string, body: { minutes?: number; remind_at?: string }): Promise<Drop> {
    return this.drops.snooze(id, body);
  }

  async createDrop(body: DropCreate): Promise<DropReceipt> {
    await sleep(20);
    return this.drops.create(body);
  }

  async patchDrop(id: string, body: DropPatch): Promise<Drop> {
    return this.drops.patch(id, body);
  }

  async deleteDrop(id: string): Promise<{ deleted: string }> {
    return this.drops.remove(id);
  }

  async acceptDrop(id: string): Promise<Drop> {
    return this.drops.accept(id);
  }

  async rejectDrop(id: string): Promise<Drop> {
    return this.drops.reject(id);
  }

  async promoteDrop(id: string): Promise<{ promoted: string }> {
    this.drops.patch(id, { extract: true });
    return { promoted: id };
  }

  private webNote(a: Annotation): WebNote {
    const { page, ...anchor } = (a.anchor ?? {}) as TextAnchor & { page?: { url?: string; title?: string } };
    return {
      id: a.id,
      url: a.target_ref,
      page_url: page?.url || a.target_ref,
      page_title: page?.title || "",
      anchor: anchor.exact ? anchor : null,
      quote: anchor.exact || "",
      body_md: a.body_md,
      tags: [...a.tags],
      color: a.color,
      side_chat_id: a.side_chat_id,
      created_at: a.created_at,
      updated_at: a.updated_at,
    };
  }

  async listWebNotes(p: { q?: string; limit?: number } = {}): Promise<WebNote[]> {
    await sleep(20);
    const needle = (p.q ?? "").trim().toLowerCase();
    return this.annotations
      .filter((a) => a.target_kind === "web")
      .map((a) => this.webNote(a))
      .filter((n) => !needle || [n.body_md, n.quote, n.page_title, n.url, ...n.tags].join(" ").toLowerCase().includes(needle))
      .sort((a, b) => String(b.created_at).localeCompare(String(a.created_at)))
      .slice(0, p.limit ?? 50);
  }

  private shares = new MockShares();

  listShares(): Promise<ShareList> {
    return this.shares.list();
  }

  createShare(body: ShareCreate): Promise<ShareLink> {
    return this.shares.create(body);
  }

  previewShare(body: ShareSource): Promise<{ doc: ShareDoc; warnings: string[] }> {
    return this.shares.preview(body);
  }

  patchShare(id: string, body: SharePatch): Promise<{ share: Share; password: string | null }> {
    return this.shares.patch(id, body);
  }

  reissueShare(id: string): Promise<ShareLink> {
    return this.shares.reissue(id);
  }

  revokeShare(id: string): Promise<{ share: Share }> {
    return this.shares.revoke(id);
  }

  revokeAllShares(): Promise<{ revoked: number }> {
    return this.shares.revokeAll();
  }

  shareAccess(id: string): Promise<ShareAccess[]> {
    return this.shares.access(id);
  }

  async listTrailVisits(p: TrailRange & { q?: string; limit?: number } = {}): Promise<TrailVisit[]> {
    await sleep(30);
    return this.trail.list(p);
  }

  async searchTrail(q: string, p: TrailRange & { limit?: number } = {}): Promise<TrailPage[]> {
    await sleep(60);
    return this.trail.search(q, p);
  }

  async getTrailPage(id: string): Promise<TrailPageDetail> {
    return this.trail.get(id);
  }

  async deleteTrailPage(id: string): Promise<void> {
    this.trail.remove(id);
  }

  async forgetTrail(body: { domain?: string; from?: string; to?: string }): Promise<{ visits: number; pages: number }> {
    return this.trail.forget(body);
  }

  async trailConfig(): Promise<TrailConfig> {
    return this.trail.config();
  }

  async patchWebNote(id: string, body: WebNotePatch): Promise<WebNote> {
    const a = this.annotation(id);
    if (a.target_kind !== "web") throw new HttpError(404, "Web note not found");
    if (body.body_md !== undefined) a.body_md = body.body_md;
    if (body.tags !== undefined) a.tags = cleanTags(body.tags);
    if ("color" in body) a.color = body.color ?? null;
    a.updated_at = nowIso();
    return this.webNote(a);
  }

  async deleteWebNote(id: string): Promise<void> {
    const a = this.annotation(id);
    if (a.target_kind !== "web") throw new HttpError(404, "Web note not found");
    this.annotations = this.annotations.filter((x) => x.id !== id);
  }

  async plannerRange(from: string, to: string): Promise<PlannerRange> {
    const days = eachDay(from, to);
    if (!days.length) throw new HttpError(422, "from and to must be YYYY-MM-DD");
    if (days.length > 14) throw new HttpError(422, "range is at most 14 days");
    return { days: days.map((d) => this.buildDay(d)) };
  }

  async listPlannerEvents(from = "", to = ""): Promise<PlannerEvent[]> {
    return this.plannerEvents.filter((e) => {
      const day = e.day || localDay(e.start);
      if (from && day < from) return false;
      if (to && day > to) return false;
      return true;
    });
  }

  async upsertPlannerEvent(body: PlannerEventCreate): Promise<PlannerEvent> {
    const id = body.id || uid();
    const existing = this.plannerEvents.find((e) => e.id === id);
    const start = body.start || "";
    const ev: PlannerEvent = {
      ...(existing ?? { id, has_prep: false }),
      id,
      title: body.title,
      start,
      end: body.end,
      source: body.source || existing?.source || "manual",
      source_url: body.source_url,
      attendees: body.attendees ?? existing?.attendees ?? [],
      topics: body.topics ?? existing?.topics ?? [],
      organizer: body.organizer,
      location: body.location,
      meeting_url: body.meeting_url,
      session_id: body.session_id ?? existing?.session_id,
      body: body.body ?? existing?.body,
      day: localDay(start) || existing?.day || dayStamp(0),
      path: existing?.path || `Pawn/Events/${localDay(start) || dayStamp(0)}-${id}.md`,
    };
    if (existing) Object.assign(existing, ev);
    else this.plannerEvents.push(ev);
    this.publish([ev.path!], "portal");
    return ev;
  }

  async patchPlannerEvent(id: string, body: PlannerEventPatch): Promise<PlannerEvent> {
    const ev = this.requireEvent(id);
    const prep = ev.prep;
    if (body.title !== undefined) ev.title = body.title;
    if (body.start !== undefined) {
      ev.start = body.start;
      ev.day = localDay(body.start) || ev.day;
    }
    if (body.end !== undefined) ev.end = body.end;
    if (body.attendees !== undefined) ev.attendees = body.attendees;
    if (body.organizer !== undefined) ev.organizer = body.organizer;
    if (body.location !== undefined) ev.location = body.location;
    if (body.meeting_url !== undefined) ev.meeting_url = body.meeting_url;
    if (body.topics !== undefined) ev.topics = body.topics;
    if (body.focus !== undefined) ev.focus = body.focus;
    if (body.focus_before !== undefined) ev.focus_before = body.focus_before;
    if (body.session_id !== undefined) ev.session_id = body.session_id || "";
    if (body.body !== undefined) ev.body = body.body;
    ev.prep = prep;
    if (ev.path) this.publish([ev.path], "portal");
    return ev;
  }

  async linkPlannerEvent(id: string, sessionId: string | null): Promise<PlannerEvent> {
    const ev = this.requireEvent(id);
    ev.session_id = sessionId || "";
    return ev;
  }

  async deletePlannerEvent(id: string): Promise<{ deleted: boolean }> {
    const ev = this.requireEvent(id);
    this.plannerEvents = this.plannerEvents.filter((e) => e.id !== id);
    if (ev.path) this.publish([ev.path], "portal");
    return { deleted: true };
  }

  async prepPlannerEvent(id: string): Promise<Job> {
    const ev = this.requireEvent(id);
    const job = this.makeJob("meeting_prep", `Prep ${ev.title}`, "running");
    ev.prep_job_id = job.id;
    ev.prep_job_status = "running";
    setTimeout(() => {
      job.status = "done";
      job.result = `Prep for ${ev.title}.`;
      ev.prep = job.result ?? "";
      ev.prep_job_status = "done";
      ev.has_prep = true;
      this.emitJob(job);
    }, 40);
    return { ...job };
  }

  async listSpeakers(params: { q?: string; include_inactive?: boolean } = {}): Promise<SpeakerSummary[]> {
    const q = (params.q ?? "").trim().toLowerCase();
    return this.gallery
      .filter((s) => (params.include_inactive || s.active) && (!q || `${s.display_name} ${s.aliases.join(" ")} ${s.id}`.toLowerCase().includes(q)))
      .map(({ enrollment_rows: _e, recent_sessions: _r, ...summary }) => summary);
  }

  async getSpeaker(id: string): Promise<SpeakerDetail> {
    const sp = this.requireSpeaker(id);
    return { ...sp, enrollment_rows: [...sp.enrollment_rows], recent_sessions: [...sp.recent_sessions] };
  }

  async patchSpeaker(id: string, body: SpeakerPatch): Promise<SpeakerDetail & { referenced_sessions?: number; job_id?: string | null }> {
    const sp = this.requireSpeaker(id);
    const previous = sp.display_name;
    if (body.display_name !== undefined) sp.display_name = body.display_name.trim() || sp.display_name;
    if (body.aliases !== undefined) sp.aliases = body.aliases.map((a) => a.trim()).filter(Boolean);
    if (body.notes !== undefined) sp.notes = body.notes;
    const referenced = this.sessionRows.filter((s) => (s.speakers ?? []).includes(previous)).length;
    let job_id: string | null = null;
    if (body.reidentify) job_id = (await this.reidentifySessions({ limit: 50 })).job_id;
    return { ...sp, referenced_sessions: referenced, job_id };
  }

  async deactivateSpeaker(id: string): Promise<SpeakerSummary> {
    const sp = this.requireSpeaker(id);
    sp.active = false;
    const { enrollment_rows: _e, recent_sessions: _r, ...summary } = sp;
    return summary;
  }

  async deleteEnrollment(speakerId: string, enrollmentId: string): Promise<void> {
    const sp = this.requireSpeaker(speakerId);
    const before = sp.enrollment_rows.length;
    sp.enrollment_rows = sp.enrollment_rows.filter((e) => e.id !== enrollmentId);
    if (sp.enrollment_rows.length === before) throw new HttpError(404, `Unknown enrollment ${enrollmentId}`);
    sp.enrollments = sp.enrollment_rows.length;
    sp.seconds = sp.enrollment_rows.reduce((n, e) => n + e.duration, 0);
  }

  async mergeSpeakers(id: string, into: string, reidentify = false): Promise<SpeakerMergeResult> {
    const src = this.requireSpeaker(id);
    const dst = this.requireSpeaker(into);
    if (src.id === dst.id) throw new HttpError(422, "Cannot merge a speaker into itself");
    dst.enrollment_rows.push(...src.enrollment_rows);
    dst.enrollments = dst.enrollment_rows.length;
    dst.seconds += src.seconds;
    dst.sessions += src.sessions;
    const aliases = new Set([...dst.aliases, ...src.aliases, src.display_name]);
    dst.aliases = [...aliases];
    src.active = false;
    src.enrollment_rows = [];
    src.enrollments = 0;
    const affected = this.sessionRows.filter((s) => (s.speakers ?? []).some((n) => n === src.display_name || n === dst.display_name)).map((s) => s.session_id);
    let job_id: string | null = null;
    if (reidentify) job_id = (await this.reidentifySessions({ session_ids: affected })).job_id;
    return { into: dst.id, speaker: { ...dst }, affected_sessions: affected, job_id };
  }

  async ensureSpeakerNote(id: string): Promise<SpeakerPeopleResult> {
    const sp = this.requireSpeaker(id);
    const path = sp.people_path || `People/${id}.md`;
    const created = !this.files.has(path);
    if (created) {
      this.writeKey(
        path,
        `---\npawn: person\nspeaker_id: ${id}\n---\n\n# ${sp.display_name}\n`,
      );
    }
    sp.people_path = path;
    return { path, created };
  }

  async browserDownloads(): Promise<BrowserDownload[]> {
    return [];
  }

  async downloadToLibrary(): Promise<{ item: LibraryItem; created: boolean }> {
    throw new Error("The mock has no server browser.");
  }

  async downloadToVault(): Promise<{ key: string; size: number }> {
    throw new Error("The mock has no server browser.");
  }

  async discardDownload(): Promise<void> {}

  async browserStatus(): Promise<BrowserStatus> {
    return {
      profiles: ["server"],
      enabled: false,
      live_view: "on_demand",
      available: false,
      reason: "The mock has no server browser.",
      idle_s: 300,
      viewer: false,
      port_open: false,
    };
  }

  async assistantsOverview(): Promise<AssistantsOverview> {
    const clips: Record<string, number> = {};
    for (const a of this.assistants)
      for (const [k, n] of Object.entries(a.wake_clips)) clips[k] = (clips[k] ?? 0) + n;
    const tools: AssistantsOverview["tools"] = {
      location_now: { action: false, summary: "current location fix", args: [] },
      status_now: { action: false, summary: "battery / network / ringer now", args: [] },
      sms_send: { action: true, summary: "send an SMS (confirmed on the phone)", args: ["to", "body"] },
      notify: { action: false, summary: "show a notification on the device", args: ["text", "title"] },
      speak: { action: false, summary: "say a sentence aloud on the assistant", args: ["text"] },
      timer_set: { action: false, summary: "start a countdown timer on the assistant", args: ["seconds", "label"] },
      access_approve: { action: true, summary: "approve full voice access for another assistant", args: ["requester", "minutes"] },
    };
    return {
      assistants: this.assistants.map((a) => structuredClone(a)),
      wake: {
        model: this.wakeModels.find((m) => m.active) ?? null,
        models: this.wakeModels.map((m) => ({ ...m })),
        clips,
      },
      handoff_window_s: 600,
      presence_fresh_s: 600,
      tools,
    };
  }

  async readerPairCode(): Promise<ReaderPairCode> {
    return { code: "K7QM4TXR", expires_in: 600, fingerprint: "" };
  }

  async annotationInk(_id: string): Promise<Blob | null> {
    return null;
  }

  async registerAssistant(name: string, kind: AssistantKind): Promise<AssistantRegistration> {
    const id = `dev-${Math.random().toString(36).slice(2, 10)}`;
    const now = new Date().toISOString();
    this.assistants.push({
      device_id: id,
      name: name || kind,
      kind,
      platform: null,
      enabled_categories: [],
      capabilities: [],
      unifiedpush: false,
      created_at: now,
      last_seen: now,
      presence: {},
      presence_at: null,
      thread: null,
      recent_threads: [],
      commands: [],
      access_requests: [],
      wake_clips: {},
    });
    return { device_id: id, device_token: `mock-token-${id}`, name: name || kind, kind };
  }

  async renameAssistant(id: string, name: string): Promise<AssistantSummary> {
    const row = this.requireAssistant(id);
    row.name = name.trim() || row.name;
    return structuredClone(row);
  }

  async revokeAssistant(id: string): Promise<{ deleted: string; events_removed: number }> {
    this.requireAssistant(id);
    this.assistants = this.assistants.filter((a) => a.device_id !== id);
    return { deleted: id, events_removed: 0 };
  }

  async runAssistantCommand(id: string, tool: string, args: Record<string, string>): Promise<AssistantCommandResult> {
    const row = this.requireAssistant(id);
    if (!row.capabilities.includes(tool)) throw new HttpError(422, `'${row.name}' does not offer ${tool}`);
    await sleep(600);
    const now = new Date().toISOString();
    const cmd: AssistantCommand = {
      id: `c-${Date.now()}`,
      tool,
      args,
      action: tool === "sms_send" || tool === "access_approve",
      status: "ok",
      result: {},
      created_at: now,
      expires_at: now,
      completed_at: now,
    };
    row.commands.unshift(cmd);
    return { ...cmd, text: `${tool} ran on ${row.name}.` };
  }

  async assistantCommands(id: string, limit = 50): Promise<AssistantCommand[]> {
    return this.requireAssistant(id).commands.slice(0, limit).map((c) => ({ ...c }));
  }

  async devicePlaces(id: string, opts: { from?: string | null; to?: string | null; trace?: boolean } = {}): Promise<PlacesView> {
    this.requireAssistant(id);
    await sleep(200);
    const end = opts.to ? Date.parse(opts.to) : Date.now();
    const start = opts.from ? Date.parse(opts.from) : end - 86_400_000;
    // A walk around the block in Turin, sampled every minute over two hours before `end`.
    const path: [number, number, number][] = [];
    if (opts.trace !== false && opts.from) {
      for (let i = 0; i <= 120; i++) {
        const a = (i / 120) * 2 * Math.PI;
        const ts = end - (120 - i) * 60_000;
        if (ts >= start) path.push([45.0703 + 0.006 * Math.sin(a), 7.6869 + 0.009 * (1 - Math.cos(a)), ts]);
      }
    }
    const heat = path.filter((_, i) => i % 10 === 0).map(([lat, lon]) => ({ lat, lon, minutes: 10 }));
    return {
      device: id,
      from: opts.from ?? null,
      to: opts.to ?? null,
      tiles: { url: "https://tile.openstreetmap.org/{z}/{x}/{y}.png", attribution: "© OpenStreetMap contributors" },
      marks: [
        {
          lat: 45.07549,
          lon: 7.67823,
          kind: "parking",
          label: "Parking",
          address: "Via San Domenico 15, Torino",
          auto: false,
          accuracy_m: 12,
          ts: new Date(end - 3_600_000).toISOString(),
        },
      ],
      path: path.length ? [path] : [],
      heat,
      heat_cell_m: 150,
      totals: { windows: path.length ? 8 : 0, distance_m: path.length ? 3400 : 0, steps: path.length ? 4800 : 0, still_s: 1800, walking_s: path.length ? 5400 : 0, vehicle_s: 0 },
    };
  }

  async publishWakeModel(file: File, opts: { version?: string; notes?: string } = {}): Promise<WakeModel> {
    const version = opts.version || `v${new Date().toISOString().slice(0, 16).replace(/[-:T]/g, "")}`;
    if (this.wakeModels.some((m) => m.version === version)) throw new HttpError(409, `Version ${version} already exists`);
    for (const m of this.wakeModels) m.active = false;
    const model: WakeModel = {
      version,
      name: "hey_pawn",
      sha256: "a1".padEnd(64, "0"),
      size: file.size,
      notes: opts.notes ?? null,
      thresholds: {},
      active: true,
      created_at: new Date().toISOString(),
      url: `/v1/assistants/wake/models/${version}`,
    };
    this.wakeModels.unshift(model);
    return { ...model };
  }

  async activateWakeModel(version: string): Promise<WakeModel> {
    const model = this.wakeModels.find((m) => m.version === version);
    if (!model) throw new HttpError(404, "Unknown model version");
    for (const m of this.wakeModels) m.active = m === model;
    return { ...model };
  }

  // ── brainmaps ───────────────────────────────────────────────────────────

  async brainmap(board: string, params: BrainGraphParams = {}): Promise<BrainGraph> {
    await sleep(120);
    if (board !== "items") return this.boards.graph(board);
    const g = fileItems(this.brain.graph(), this.boards.list(false), params);
    return params.web ? egoGraph(g, params.web) : g;
  }

  async brainmapSpill(_board: string, subjectId: string): Promise<{ nodes: BrainNode[]; edges: BrainEdge[] }> {
    await sleep(160);
    return this.brain.spill(subjectId);
  }

  async brainmapTie(_board: string, from: string, to: string, role: string): Promise<BrainTieResult> {
    await sleep(140);
    return this.brain.tie(from, to, role);
  }

  async brainmapCut(_board: string, edgeId: string): Promise<{ receipt: string }> {
    await sleep(100);
    return this.brain.cut(edgeId);
  }

  async brainmapSuggestion(
    board: string,
    id: string,
    verdict: "confirm" | "snip",
  ): Promise<{ edge?: BrainEdge | null; receipt: string; reload?: boolean }> {
    await sleep(100);
    if (id.startsWith("prop:")) {
      const res = this.boards.decide(board, id.slice(5), verdict === "confirm" ? "accept" : "reject");
      return { edge: null, receipt: res.receipt, reload: true };
    }
    return this.brain.suggestion(id, verdict);
  }

  async listBoards(archived = false): Promise<Board[]> {
    await sleep(40);
    return this.boards.list(archived);
  }

  async createBoard(body: BoardCreate): Promise<Board> {
    await sleep(60);
    const b = this.boards.create(body);
    if (body.chat_id) {
      const c = this.chat(body.chat_id);
      c.origin = { ...(c.origin ?? {}), board: b.name } as Chat["origin"];
    }
    return b;
  }

  async getBoard(name: string): Promise<Board> {
    return this.boards.read(name);
  }

  async patchBoard(name: string, patch: BoardPatch): Promise<Board> {
    await sleep(40);
    return this.boards.patch(name, patch);
  }

  async deleteBoard(name: string): Promise<{ deleted: string }> {
    await sleep(40);
    this.entryStyles.delete(`board:${name}`);
    return this.boards.remove(name);
  }

  async pinToBoard(name: string, nodeIds: string[], place = false): Promise<Board> {
    await sleep(40);
    return this.boards.pin(name, nodeIds, place);
  }

  async sortBoardTray(name: string, nodeIds: string[], to: "place" | "discard" | "tray", why?: string): Promise<Board> {
    await sleep(40);
    return this.boards.sort(name, nodeIds, to, why);
  }

  async boardTray(name: string, state: "tray" | "discarded" = "tray"): Promise<{ cards: TrayCard[] }> {
    await sleep(60);
    const nodes = new Map(this.brain.graph().nodes.map((n) => [n.id, n]));
    return this.boards.tray(name, state, (id) => nodes.get(id) ?? null);
  }

  async boardLog(name: string, params: { limit?: number } = {}): Promise<{ entries: BoardLogEntry[] }> {
    await sleep(40);
    return this.boards.logList(name, params.limit);
  }

  async undoBoardLog(name: string, id: string): Promise<{ receipt: string; entry: BoardLogEntry }> {
    await sleep(40);
    return this.boards.undo(name, id);
  }

  async removeFromBoard(name: string, nodeIds: string[]): Promise<Board> {
    await sleep(40);
    return this.boards.unpin(name, nodeIds);
  }

  async boardSeen(name: string): Promise<Board> {
    return this.boards.seen(name);
  }

  async setBoardQuestion(name: string, question: string): Promise<Board> {
    await sleep(60);
    return this.boards.setQuestion(name, question);
  }

  async addBoardClaim(name: string, title: string): Promise<{ claim: BrainNode; board: Board }> {
    await sleep(60);
    return this.boards.addClaim(name, title);
  }

  async startBoardShift(name: string): Promise<BoardShift> {
    await sleep(400);
    return this.boards.startShift(name);
  }

  async boardShifts(name: string, limit = 20): Promise<{ shifts: BoardShift[]; running: boolean }> {
    await sleep(40);
    return this.boards.shiftList(name, limit);
  }

  async stopBoardShift(_name: string): Promise<BoardShift> {
    await sleep(40);
    throw new HttpError(409, "Pawn is not working this board.");
  }

  async undoBoardShift(name: string, id: string): Promise<{ undone: number; kept: string[]; shift: BoardShift }> {
    await sleep(60);
    return this.boards.undoShift(name, id);
  }

  async reopenBoard(name: string): Promise<Board> {
    await sleep(40);
    return this.boards.reopen(name);
  }

  async boardReads(name: string, shiftId?: string): Promise<{ reads: BoardRead[]; hosts: string[] }> {
    await sleep(40);
    return this.boards.readList(name, shiftId);
  }

  async setBoardSources(name: string, sources: BoardSources): Promise<Board> {
    await sleep(40);
    return this.boards.setSources(name, sources);
  }

  async denyBoardSource(name: string, site: string): Promise<Board> {
    await sleep(40);
    return this.boards.denySource(name, site);
  }

  async allowOnlyBoardSources(name: string): Promise<Board> {
    await sleep(40);
    return this.boards.allowOnly(name);
  }

  async boardWall(): Promise<BoardWall> {
    await sleep(60);
    return this.boards.wall();
  }

  async boardChat(name: string): Promise<Chat> {
    await sleep(40);
    const existing = this.boards.chatId(name);
    if (existing && this.chats.has(existing)) return { ...this.chat(existing) };
    const board = this.boards.read(name);
    const c = this.addChat(`Board: ${board.title}`, null, [], 0);
    c.origin = { kind: "board", ref: name, quote: board.title } as Chat["origin"];
    c.last_message_at = null;
    this.boards.setChat(name, c.id);
    return { ...c, message_count: 0 };
  }

  async decideBoardProposal(
    name: string,
    id: string,
    verdict: "accept" | "reject",
  ): Promise<{ receipt: string; proposal: BoardProposal }> {
    await sleep(60);
    return this.boards.decide(name, id, verdict);
  }

  async brainmapLasso(_board: string, body: BrainLassoBody): Promise<BrainLassoResult> {
    await sleep(160);
    return this.brain.lasso(body);
  }

  async getBrainmapLayout(_board: string): Promise<BrainLayout> {
    return this.brain.getLayout();
  }

  async putBrainmapLayout(_board: string, layout: BrainLayout): Promise<BrainLayout> {
    return this.brain.putLayout(layout);
  }

  async emergenceSubject(id: string): Promise<EmergenceSubjectDetail> {
    await sleep(120);
    return this.brain.detail(id);
  }

  async emergenceStatus(id: string, status: EmergenceStatus): Promise<{ subject: EmergenceSubject }> {
    await sleep(120);
    return this.brain.status(id, status);
  }

  async emergenceCouncil(id: string): Promise<{ started: string }> {
    await sleep(80);
    return { started: id };
  }

  async getJob(id: string): Promise<Job> {
    const job = this.jobRows.get(id);
    if (!job) throw new HttpError(404, `Unknown job ${id}`);
    return { ...job };
  }

  async jobEvents(onJob: (job: Job) => void, signal?: AbortSignal): Promise<void> {
    this.jobListeners.add(onJob);
    for (const job of this.jobRows.values()) onJob({ ...job });
    try {
      await sleep(86_400_000, signal);
    } finally {
      this.jobListeners.delete(onJob);
    }
  }

  /** Dev helper: simulate an agent write (window.pawnMock.agentWrite()). */
  agentWrite(key = `Pawn/Analyses/Mock ${Date.now()}.md`): void {
    this.writeKey(key, `# Agent output\n\nWritten at ${nowIso()}.\n`);
    this.publish([key], "agent", uid());
  }
}

/** Items board: items pinned to a live user board are filed there and leave it. */
function fileItems(g: BrainGraph, boards: Board[], params: BrainGraphParams): BrainGraph {
  const filed = new Map<string, { name: string; title: string }[]>();
  for (const b of boards) {
    if (b.kind === "items") continue;
    for (const p of b.pins) {
      if (p.startsWith("item:") && !b.hidden.includes(p)) filed.set(p, [...(filed.get(p) ?? []), { name: b.name, title: b.title }]);
    }
  }
  const nodes = g.nodes.map((n) => (filed.has(n.id) ? { ...n, meta: { ...n.meta, boards: filed.get(n.id) } } : n));
  const meta = { name: "items", title: "Items", kind: "items" as const, filed_count: 0, show_filed: !!params.show_filed };
  meta.filed_count = nodes.filter((n) => filed.has(n.id)).length;
  if (params.show_filed || !filed.size) return { ...g, nodes, meta };
  let keep = nodes.filter((n) => !filed.has(n.id) || n.id === params.focus);
  let ids = new Set(keep.map((n) => n.id));
  let edges = g.edges.filter((e) => ids.has(e.from) && ids.has(e.to));
  const tied = new Set(edges.flatMap((e) => [e.from, e.to]));
  keep = keep.filter((n) => (n.kind !== "person" && n.kind !== "session") || tied.has(n.id));
  ids = new Set(keep.map((n) => n.id));
  edges = edges.filter((e) => ids.has(e.from) && ids.has(e.to));
  const suggestions = g.suggestions.filter((x) => ids.has(x.from) && ids.has(x.to));
  return { ...g, nodes: keep, edges, suggestions, meta };
}

/** Usage & analytics fixture: deterministic numbers shaped like a busy week. */
function mockAnalytics(range: AnalyticsRange): AnalyticsPayload {
  const hours = { "24h": 24, "7d": 168, "30d": 720, "90d": 2160 }[range];
  const bucket = range === "24h" ? "hour" : "day";
  const step = bucket === "hour" ? 3600_000 : 86400_000;
  const n = bucket === "hour" ? 24 : hours / 24 + 1;
  const scale = hours / 168;
  const now = Date.now();
  const start = Math.floor((now - hours * 3600_000) / step) * step;
  const models = ["openrouter@deepseek-v4.1-flash", "ollama@gemma4:26b", "openrouter@glm-5.3-flash"];
  const series = Array.from({ length: n }, (_, i) => {
    const wave = 0.5 + 0.5 * Math.sin(i / 2.3);
    return {
      t: new Date(start + i * step).toISOString(),
      tokens: {
        [models[0]]: Math.round(42000 * wave + 8000),
        [models[1]]: Math.round(18000 * (1 - wave) + 3000),
        [models[2]]: i % 3 ? 0 : 9000,
      },
      calls: Math.round(40 * wave + 10),
      turns: Math.round(8 * wave + 2),
      tool_calls: Math.round(22 * wave + 4),
    };
  });
  const k = (x: number) => Math.round(x * scale);
  const ago = (h: number) => new Date(now - h * 3600_000).toISOString();
  return {
    range,
    bucket,
    since: new Date(now - hours * 3600_000).toISOString(),
    until: new Date(now).toISOString(),
    timezone: "Europe/Rome",
    generated_at: new Date(now).toISOString(),
    recording: true,
    ledger_since: ago(24 * 40),
    priced: true,
    totals: {
      llm_calls: k(2140), prompt_tokens: k(5_820_000), completion_tokens: k(412_000), reasoning_tokens: k(96_000),
      tokens: k(6_232_000), llm_errors: k(14), avg_latency_ms: 2310, cost: 1.84 * scale,
      tool_calls: k(1320), tool_failures: k(41), tool_fail_rate: 0.031, turns: k(412), turn_failures: k(6),
      step_limit_stops: k(3), jobs: k(38), device_commands: k(260), browser_commands: k(214), browser_failures: k(9),
      pulse_runs: k(190), pulse_alerts: k(12), workflow_actions: k(18),
    },
    previous: { llm_calls: k(1890), tokens: k(5_100_000), turns: k(380), tool_calls: k(1210), cost: 1.52 * scale, tool_fail_rate: 0.044, llm_errors: k(20) },
    series,
    series_models: models,
    models: [
      { model: models[0], calls: k(1420), prompt_tokens: k(4_100_000), completion_tokens: k(290_000), reasoning_tokens: k(80_000), tokens: k(4_390_000), errors: k(9), avg_ms: 2800, p95_ms: 7400, cost: 1.71 * scale, priced: true, last_used: ago(0.1) },
      { model: models[1], calls: k(610), prompt_tokens: k(1_400_000), completion_tokens: k(98_000), reasoning_tokens: 0, tokens: k(1_498_000), errors: k(4), avg_ms: 1400, p95_ms: 3900, cost: 0, priced: false, last_used: ago(0.4) },
      { model: models[2], calls: k(110), prompt_tokens: k(320_000), completion_tokens: k(24_000), reasoning_tokens: k(16_000), tokens: k(344_000), errors: k(1), avg_ms: 1900, p95_ms: 5200, cost: 0.13 * scale, priced: true, last_used: ago(20) },
    ],
    sources: [
      { source: "api", purpose: "agent_turn", calls: k(980), tokens: k(3_100_000), runs: k(300), cost: 0.98 * scale },
      { source: "coworker", purpose: "coworker.extract", calls: k(420), tokens: k(1_400_000), runs: 0, cost: 0.41 * scale },
      { source: "background", purpose: "pawn-portal-autoname", calls: k(220), tokens: k(260_000), runs: 0, cost: 0.08 * scale },
      { source: "tool", purpose: "session_analyze", calls: k(64), tokens: k(610_000), runs: k(40), cost: 0.19 * scale },
      { source: "scheduler", purpose: "agent_turn", calls: k(160), tokens: k(420_000), runs: k(70), cost: 0.12 * scale },
      { source: "background", purpose: "emergence.passes", calls: k(296), tokens: k(442_000), runs: 0, cost: 0.06 * scale },
    ],
    conversations: [
      { conversation: "chat:welcome", title: "Welcome to Pawn", chat_id: "c-welcome", calls: k(220), tokens: k(820_000), cost: 0.24 * scale, last: ago(0.2) },
      { conversation: "voice:desk:1", title: null, chat_id: null, calls: k(80), tokens: k(190_000), cost: 0.05 * scale, last: ago(3) },
    ],
    tools: [
      { tool: "sessions_list", calls: k(310), failures: k(2), fail_rate: 0.006, avg_ms: 820, p95_ms: 1900, avg_output_chars: 2400, top_skill: "sessions", last_used: ago(0.3), last_error_run_id: "run-3" },
      { tool: "note_search", calls: k(260), failures: k(4), fail_rate: 0.015, avg_ms: 1300, p95_ms: 3400, avg_output_chars: 5200, top_skill: "notes", last_used: ago(1), last_error_run_id: null },
      { tool: "browser_read", calls: k(140), failures: k(18), fail_rate: 0.128, avg_ms: 6400, p95_ms: 21000, avg_output_chars: 38000, top_skill: "browse", last_used: ago(2), last_error_run_id: "run-9" },
      { tool: "session_analyze", calls: k(40), failures: k(1), fail_rate: 0.025, avg_ms: 28000, p95_ms: 61000, avg_output_chars: 900, top_skill: "notes", last_used: ago(5), last_error_run_id: null },
    ],
    runs: {
      by_source: [
        { source: "api", total: k(300), completed: k(296), failed: k(3), running: 1, other: 0, avg_s: 14.2, p95_s: 48, fail_rate: 0.01 },
        { source: "scheduler", total: k(70), completed: k(68), failed: k(2), running: 0, other: 0, avg_s: 32.1, p95_s: 90, fail_rate: 0.029 },
        { source: "matrix", total: k(42), completed: k(41), failed: k(1), running: 0, other: 0, avg_s: 9.4, p95_s: 22, fail_rate: 0.024 },
      ],
      failures: [
        { id: "run-9", source: "api", model: models[0], session_id: "chat:welcome", error: "litellm.Timeout: request timed out after 600s", created_at: ago(5) },
        { id: "run-4", source: "scheduler", model: models[1], session_id: "2026-12-12-standup", error: "ThinkingTruncated: reasoning used the whole budget", created_at: ago(30) },
      ],
    },
    jobs: [
      { kind: "ask", total: k(20), by_status: { done: k(18), failed: k(2) } },
      { kind: "research", total: k(9), by_status: { done: k(8), cancelled: 1 } },
      { kind: "source_save", total: k(9), by_status: { done: k(9) } },
    ],
    browser: {
      commands: [
        { device_id: "server", device: "server", tool: "browse_read", browser: true, total: k(150), ok: k(144), failed: k(4), expired: k(2), pending: 0, avg_ms: 4200, p95_ms: 15000 },
        { device_id: "ext-1", device: "Chrome (laptop)", tool: "connector", browser: true, total: k(40), ok: k(38), failed: k(1), expired: k(1), pending: 0, avg_ms: 2100, p95_ms: 6000 },
        { device_id: "server", device: "server", tool: "browse_act", browser: true, total: k(24), ok: k(22), failed: k(1), expired: 0, pending: 1, avg_ms: 3100, p95_ms: 9000 },
        { device_id: "desk", device: "desk", tool: "assistant_speak", browser: false, total: k(46), ok: k(46), failed: 0, expired: 0, pending: 0, avg_ms: 900, p95_ms: 1500 },
      ],
      pulses: [
        { pulse_id: "p1", name: "GPU prices", runs: k(96), new: k(14), changed: k(30), alerted: k(6) },
        { pulse_id: "p2", name: "Release notes", runs: k(94), new: k(8), changed: k(2), alerted: k(6) },
      ],
      workflows: [{ slug: "m365-copilot", total: k(18), by_status: { ok: k(16), error: k(2) }, ops: { ask: k(18) } }],
      trail: {
        visits: k(640), pages: k(310), dwell_s: k(61_000),
        top_hosts: [
          { domain: "github.com", visits: k(140), dwell_s: k(14_000) },
          { domain: "docs.python.org", visits: k(60), dwell_s: k(9_200) },
          { domain: "news.ycombinator.com", visits: k(80), dwell_s: k(6_100) },
        ],
      },
    },
  };
}
