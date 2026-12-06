// Appearance of sidebar entries (icon, tint, header) and tag colours
// (docs/PORTAL.md#appearance). Loaded once; writes are optimistic.
import { defineStore } from "pinia";
import { ref } from "vue";
import { api, type EntryStyle, type HeaderStyle, type StyleKind } from "@/api";
import { notifyError } from "@/lib/errors";
import { tagColor as paletteTagColor, tagDots, type TagColor, type TagDots } from "@/lib/palette";

/** What the appearance dialog edits: one entry, or one tag's colour. */
export type AppearanceTarget =
  | { kind: StyleKind; ref: string; title: string; defaultIcon: string }
  | { kind: "tag"; tag: string };

export const useStylesStore = defineStore("styles", () => {
  const entries = ref<Record<string, EntryStyle>>({});
  const tags = ref<Record<string, string>>({});
  const loaded = ref(false);
  /** The open appearance dialog (AppearanceDialog, mounted once in App). */
  const editing = ref<AppearanceTarget | null>(null);

  function openEditor(target: AppearanceTarget): void {
    editing.value = target;
  }

  async function refresh(): Promise<void> {
    try {
      const s = await api().getStyles();
      entries.value = s.entries;
      tags.value = s.tags;
      loaded.value = true;
    } catch (e) {
      notifyError(e, "Could not load appearance");
    }
  }

  function entry(kind: StyleKind, ref_: string): EntryStyle | null {
    return entries.value[`${kind}:${ref_}`] ?? null;
  }

  function tagColor(tag: string): TagColor | null {
    return paletteTagColor(tag, tags.value);
  }

  // Rows re-render often; tag lists rarely change. Memoise per list + map.
  let dotsMap: Record<string, string> | null = null;
  const dotsCache = new Map<string, TagDots>();
  function dotsFor(list: readonly string[] | null | undefined): TagDots {
    if (dotsMap !== tags.value) {
      dotsMap = tags.value;
      dotsCache.clear();
    }
    const items = list ?? [];
    const key = items.join("\u0000");
    let out = dotsCache.get(key);
    if (!out) {
      out = tagDots(items, tags.value);
      dotsCache.set(key, out);
    }
    return out;
  }

  async function setEntry(
    kind: StyleKind,
    ref_: string,
    patch: { icon?: string | null; icon_tint?: string | null; header?: HeaderStyle | null },
  ): Promise<void> {
    const key = `${kind}:${ref_}`;
    const prev = entries.value[key] ?? null;
    const next: EntryStyle = {
      icon: patch.icon !== undefined ? patch.icon : (prev?.icon ?? null),
      icon_tint: patch.icon_tint !== undefined ? patch.icon_tint : (prev?.icon_tint ?? null),
      header: patch.header !== undefined ? patch.header : (prev?.header ?? null),
    };
    const write = (v: EntryStyle | null) => {
      const copy = { ...entries.value };
      if (v && (v.icon || v.icon_tint || v.header)) copy[key] = v;
      else delete copy[key];
      entries.value = copy;
    };
    write(next);
    try {
      write(await api().setEntryStyle({ kind, ref: ref_, ...next }));
    } catch (e) {
      write(prev);
      notifyError(e, "Could not save appearance");
    }
  }

  /** Mirror a server-side move/delete (the server already moved the row). */
  function moveEntry(kind: StyleKind, src: string, dst: string): void {
    const style = entries.value[`${kind}:${src}`];
    if (!style) return;
    const copy = { ...entries.value };
    delete copy[`${kind}:${src}`];
    copy[`${kind}:${dst}`] = style;
    entries.value = copy;
  }

  function dropEntry(kind: StyleKind, ref_: string): void {
    if (!entries.value[`${kind}:${ref_}`]) return;
    const copy = { ...entries.value };
    delete copy[`${kind}:${ref_}`];
    entries.value = copy;
  }

  async function setTag(tag: string, color: string | null): Promise<void> {
    const prev = tags.value[tag] ?? null;
    const write = (v: string | null) => {
      const copy = { ...tags.value };
      if (v) copy[tag] = v;
      else delete copy[tag];
      tags.value = copy;
    };
    write(color);
    try {
      write(await api().setTagStyle(tag, color));
    } catch (e) {
      write(prev);
      notifyError(e, "Could not save tag colour");
    }
  }

  return {
    entries,
    tags,
    loaded,
    editing,
    openEditor,
    refresh,
    entry,
    tagColor,
    dotsFor,
    setEntry,
    setTag,
    moveEntry,
    dropEntry,
  };
});
