// Public share links: the list behind the Dead drops tab and the "shared" badges.
import { defineStore } from "pinia";
import { computed, ref } from "vue";
import { api, type Share, type ShareKind, type ShareSettings } from "@/api";

export const useSharesStore = defineStore("shares", () => {
  const enabled = ref(false);
  const settings = ref<ShareSettings | null>(null);
  const shares = ref<Share[]>([]);

  const live = computed(() => shares.value.filter((s) => s.state === "active" || s.state === "locked"));

  function activeFor(kind: ShareKind, id: string): Share[] {
    return live.value.filter((s) => s.kind === kind && s.ref === id);
  }

  async function refresh(): Promise<void> {
    const res = await api().listShares();
    enabled.value = res.enabled;
    settings.value = res.settings;
    shares.value = res.shares;
  }

  return { enabled, settings, shares, live, activeFor, refresh };
});
