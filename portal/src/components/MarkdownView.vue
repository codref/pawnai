<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { Notify } from "quasar";
import { renderMarkdown, splitBlocks } from "@/lib/markdown";
import { useFilesStore } from "@/stores/files";
import { openFile } from "@/router";
import { api } from "@/api";
import { pageOf, requestPage } from "@/lib/pdfLinks";
import { codePathCandidate, findPathCandidates, matchKnownKey } from "@/lib/pathLinks";
import BlockView from "./blocks/BlockView.vue";

const props = defineProps<{
  source: string;
  fromKey?: string;
  chatId?: string;
  /** Turn bare vault paths in the text into links (chat answers). */
  linkPaths?: boolean;
  /** Keys known to exist (the chat's resources): bare file names resolve against these. */
  knownKeys?: readonly string[];
}>();
const files = useFilesStore();
const root = ref<HTMLElement | null>(null);
/** Markdown with `pawn-block` fences cut out as live blocks. */
const segments = computed(() =>
  splitBlocks(props.source).map((s) => (s.kind === "md" ? { ...s, html: renderMarkdown(s.text) } : s)),
);
const single = computed(() => (segments.value.length === 1 && segments.value[0].kind === "md" ? segments.value[0].html : null));
const html = computed(() => segments.value.map((s) => (s.kind === "md" ? s.html : "")).join(""));

async function onClick(ev: MouseEvent): Promise<void> {
  const a = (ev.target as HTMLElement).closest("a.wikilink") as HTMLAnchorElement | null;
  if (!a) return;
  ev.preventDefault();
  const target = a.dataset.wikilink ?? "";
  // Bare paths were resolved when linked: their target is already a key.
  const key = a.classList.contains("vault-path") ? target : await files.resolveWikilink(target, props.fromKey ?? "");
  if (key) {
    files.markSeen(key);
    const page = pageOf(target);
    if (page) requestPage(key, page);
    openFile(key);
  } else {
    Notify.create({ message: `No file found for [[${target}]]`, position: "bottom-right" });
  }
}

/** Dim links whose target doesn't exist in the vault. */
async function markMissing(): Promise<void> {
  await nextTick();
  const links = Array.from(root.value?.querySelectorAll<HTMLAnchorElement>("a.wikilink") ?? []);
  for (const a of links) {
    const key = await files.resolveWikilink(a.dataset.wikilink ?? "", props.fromKey ?? "").catch(() => null);
    a.classList.toggle("wikilink-missing", !key);
    if (key) a.title = key;
  }
}

// ── bare paths → links ───────────────────────────────────────────────────
let linkGen = 0;

async function resolvePath(cand: string, hasSlash: boolean): Promise<string | null> {
  const known = matchKnownKey(cand, props.knownKeys ?? []);
  if (known) return known;
  // A bare file name only links to something this chat wrote.
  if (!hasSlash) return null;
  return files.resolveWikilink(cand, props.fromKey ?? "").catch(() => null);
}

function makeLink(key: string): HTMLAnchorElement {
  const a = document.createElement("a");
  a.href = "#";
  a.className = "wikilink vault-path";
  a.dataset.wikilink = key;
  a.title = key;
  return a;
}

function skippable(node: Node, root: HTMLElement): boolean {
  for (let el = node.parentElement; el && el !== root; el = el.parentElement) {
    const tag = el.tagName;
    if (tag === "A" || tag === "PRE" || tag === "CODE" || tag === "SCRIPT" || tag === "STYLE") return true;
    if (el.classList.contains("pawn-block-view")) return true;
  }
  return false;
}

/** Wrap bare vault paths (prose and inline code) that resolve to a file. textContent is unchanged. */
async function linkBarePaths(): Promise<void> {
  if (!props.linkPaths) return;
  const gen = ++linkGen;
  await nextTick();
  const el = root.value;
  if (!el) return;

  // Inline code that is exactly a path.
  for (const code of Array.from(el.querySelectorAll<HTMLElement>("code"))) {
    if (code.closest("pre, a")) continue;
    const cand = codePathCandidate(code.textContent ?? "");
    if (!cand) continue;
    const key = await resolvePath(cand, cand.includes("/"));
    if (gen !== linkGen || !key || !code.isConnected || code.closest("a")) continue;
    const a = makeLink(key);
    code.replaceWith(a);
    a.appendChild(code);
  }

  // Paths in plain text.
  const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
  const nodes: Text[] = [];
  for (let n = walker.nextNode(); n; n = walker.nextNode()) {
    if (!skippable(n, el) && (n.nodeValue ?? "").includes(".")) nodes.push(n as Text);
  }
  for (const node of nodes) {
    const text = node.nodeValue ?? "";
    const hits: { start: number; end: number; key: string }[] = [];
    for (const c of findPathCandidates(text)) {
      for (const v of c.variants) {
        const key = await resolvePath(v, c.hasSlash);
        if (key) {
          hits.push({ start: c.end - v.length, end: c.end, key });
          break;
        }
      }
    }
    if (gen !== linkGen || !hits.length || !node.isConnected) continue;
    // Right to left so earlier offsets stay valid.
    for (const h of hits.reverse()) {
      const tail = node.splitText(h.start);
      tail.splitText(h.end - h.start);
      const a = makeLink(h.key);
      tail.replaceWith(a);
      a.appendChild(tail);
    }
  }
}

// ── `![[image.png]]` → the picture under its link ────────────────────────
const IMAGE_RE = /\.(png|jpe?g|gif|webp|bmp|avif)$/i;
let pictures: string[] = [];
let embedGen = 0;
function dropPictures(): void {
  embedGen++;
  pictures.forEach((u) => URL.revokeObjectURL(u));
  pictures = [];
}

async function showEmbeds(): Promise<void> {
  dropPictures();
  const gen = embedGen;
  for (const a of Array.from(root.value?.querySelectorAll<HTMLAnchorElement>("a.wikilink-embed") ?? [])) {
    a.parentElement?.querySelectorAll("img.vault-embed").forEach((i) => i.previousElementSibling === a && i.remove());
    const target = (a.dataset.wikilink ?? "").split("#")[0];
    if (!IMAGE_RE.test(target)) continue;
    try {
      const key = await files.resolveWikilink(target, props.fromKey ?? "");
      const blob = key ? await api().readFileBlob(key) : null;
      if (gen !== embedGen) return;
      if (!blob || !a.isConnected) continue;
      const img = document.createElement("img");
      img.className = "vault-embed";
      img.alt = target;
      img.src = URL.createObjectURL(blob);
      pictures.push(img.src);
      a.after(img);
    } catch {
      /* the link stays */
    }
  }
}
onBeforeUnmount(dropPictures);

async function afterRender(): Promise<void> {
  void showEmbeds();
  await markMissing();
  await linkBarePaths();
}

onMounted(afterRender);
watch(html, afterRender);
watch(
  () => (props.knownKeys ?? []).join("\n"),
  () => void linkBarePaths(),
);
</script>

<template>
  <!-- The rendered body is what annotation anchors are measured on. -->
  <!-- eslint-disable-next-line vue/no-v-html -->
  <div v-if="single !== null" ref="root" class="markdown" data-pawn-anchor-root @click="onClick" v-html="single" />
  <div v-else ref="root" class="markdown" data-pawn-anchor-root @click="onClick">
    <template v-for="(s, i) in segments" :key="i">
      <!-- eslint-disable-next-line vue/no-v-html -->
      <div v-if="s.kind === 'md'" v-html="s.html" />
      <BlockView v-else :spec="s.spec" :chat-id="chatId" />
    </template>
  </div>
</template>
