// The header search (components/GlobalSearch.vue): chats, messages, vault
// files, sessions, clips and annotations, with `#tag` filters.
import { defineStore } from "pinia";
import { ref, watch } from "vue";
import { api, type SearchResults } from "@/api";
import { notifyError } from "@/lib/errors";

export const useSearchStore = defineStore("search", () => {
  const query = ref("");
  const results = ref<SearchResults | null>(null);
  const searching = ref(false);
  /** The results dropdown is showing. */
  const open = ref(false);
  /** Bumped to ask the input to take focus (Ctrl K, "Search #tag"). */
  const focusSeq = ref(0);

  let timer: ReturnType<typeof setTimeout> | undefined;
  let seq = 0;

  watch(query, (raw) => {
    // Quasar's `clearable` sets the model to null, not "".
    const q = raw ?? "";
    clearTimeout(timer);
    if (!q.trim()) {
      seq++; // drop any in-flight search so it can't repopulate results
      results.value = null;
      searching.value = false;
      return;
    }
    open.value = true;
    timer = setTimeout(async () => {
      const mine = ++seq;
      searching.value = true;
      try {
        const res = await api().search(q.trim());
        if (mine === seq) results.value = res;
      } catch (e) {
        notifyError(e, "Search failed");
      } finally {
        if (mine === seq) searching.value = false;
      }
    }, 250);
  });

  function focus(): void {
    focusSeq.value++;
  }

  function searchTag(path: string): void {
    query.value = `#${path} `;
    open.value = true;
    focus();
  }

  function clear(): void {
    query.value = "";
    open.value = false;
  }

  return { query, results, searching, open, focusSeq, focus, searchTag, clear };
});
