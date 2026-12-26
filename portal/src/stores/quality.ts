import { defineStore } from "pinia";
import { computed, ref } from "vue";
import { api, type QualityIssue, type QualityStatus } from "@/api";
import { notifyError } from "@/lib/errors";
import { openChat } from "@/router";

const POLL_MS = 60_000;

/** Quality issues, listed as System chats in the sidebar (docs/QUALITY.md). */
export const useQualityStore = defineStore("quality", () => {
  const issues = ref<QualityIssue[]>([]);
  const unseen = ref(0);
  const open = computed(() => issues.value.filter((i) => i.status === "open"));
  const closed = computed(() => issues.value.filter((i) => i.status !== "open"));
  let timer: ReturnType<typeof setInterval> | undefined;

  /** Quiet on errors: an older server has no quality API, and the next poll tries again. */
  async function refresh(): Promise<void> {
    try {
      const out = await api().qualityIssues();
      issues.value = out.data;
      unseen.value = out.unseen;
    } catch {
      /* keep the last list */
    }
  }

  function watch(): void {
    void refresh();
    timer ??= setInterval(() => {
      if (document.visibilityState === "visible") void refresh();
    }, POLL_MS);
  }

  async function openIssue(id: string, opts: { pin?: boolean } = {}): Promise<void> {
    try {
      const { chat_id } = await api().openQualityIssue(id);
      openChat(chat_id, opts);
      void refresh();
    } catch (e) {
      notifyError(e, "Could not open the issue");
    }
  }

  async function setStatus(id: string, status: QualityStatus): Promise<QualityIssue | null> {
    try {
      const out = await api().setQualityStatus(id, status);
      void refresh();
      return out;
    } catch (e) {
      notifyError(e, "Could not change the issue");
      return null;
    }
  }

  return { issues, unseen, open, closed, refresh, watch, openIssue, setStatus };
});
