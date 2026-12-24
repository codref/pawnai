<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from "vue";
import ShareDocView from "./ShareDocView.vue";
import { countdown } from "./render";
import { useDecrypt } from "./useDecrypt";
import type { ShareDoc } from "./types";
import "./page.css";

interface Opened {
  doc: ShareDoc;
  grant: string;
  mode: "frozen" | "live";
  expires_at: string | null;
  opens_left: number | null;
}

const LIVE_POLL_MS = 30_000;

// The token is in the fragment so it never reaches a server log.
const token = location.hash.slice(1);
const phase = ref<"sealed" | "password" | "open" | "lost">(token.length >= 16 ? "sealed" : "lost");
const lost = ref("This link is incomplete.");
const password = ref("");
const error = ref("");
const busy = ref(false);
const data = ref<Opened | null>(null);
const now = ref(Date.now());
const light = ref(false);

const title = useDecrypt(computed(() => data.value?.doc.title ?? ""));
const remaining = computed(() => {
  const at = data.value?.expires_at;
  return at ? Date.parse(at) - now.value : null;
});

const LOST: Record<string, string> = {
  expired: "This drop has expired.",
  revoked: "The sender withdrew this drop.",
  burnt: "This drop has burned: its opens are used up.",
  locked: "Locked after too many wrong passwords. Ask the sender.",
  unknown: "No drop behind this link.",
  disabled: "Nothing here.",
};

function burn(reason: string): void {
  data.value = null;
  lost.value = LOST[reason] ?? "This link is no longer available.";
  phase.value = "lost";
}

async function post(path: string, body: unknown): Promise<{ status: number; body: any }> {
  const resp = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    credentials: "omit",
    cache: "no-store",
  });
  return { status: resp.status, body: await resp.json().catch(() => ({})) };
}

async function open(): Promise<void> {
  if (busy.value) return;
  busy.value = true;
  error.value = "";
  try {
    const res = await post("/v1/share/open", { token, password: password.value || null });
    if (res.status === 200) {
      data.value = res.body as Opened;
      password.value = "";
      phase.value = "open";
      return;
    }
    const reason: string = res.body?.detail?.reason ?? (res.status === 404 ? "unknown" : "");
    if (reason === "password_required") phase.value = "password";
    else if (reason === "bad_password") error.value = "ACCESS DENIED — wrong password";
    else if (reason === "slow_down") error.value = "Too many tries. Wait 15 minutes.";
    else if (res.status >= 500) error.value = "The server is unreachable. Try again.";
    else burn(reason);
  } catch {
    error.value = "No signal. Check your connection.";
  } finally {
    busy.value = false;
  }
}

async function refresh(): Promise<void> {
  const current = data.value;
  if (!current || current.mode !== "live" || document.hidden) return;
  const res = await post("/v1/share/doc", { grant: current.grant }).catch(() => null);
  if (!res || data.value !== current) return;
  if (res.status === 200) {
    const next = res.body as Opened;
    // Same content keeps the same object, so audio does not restart.
    if (JSON.stringify(next.doc) !== JSON.stringify(current.doc)) data.value = next;
  } else if (res.status === 403) {
    data.value = null;
    error.value = "Session ended. Open the drop again.";
    phase.value = "sealed";
  } else if (res.status === 410 || res.status === 423) {
    burn(res.body?.detail?.reason ?? "");
  }
}

let tick: ReturnType<typeof setInterval>;
let poll: ReturnType<typeof setInterval>;
onMounted(() => {
  tick = setInterval(() => {
    now.value = Date.now();
    if (phase.value === "open" && remaining.value !== null && remaining.value <= 0) burn("expired");
  }, 1000);
  poll = setInterval(() => void refresh(), LIVE_POLL_MS);
});
onBeforeUnmount(() => {
  clearInterval(tick);
  clearInterval(poll);
});
</script>

<template>
  <main :class="['dd', 'page', { 'dd-light': light }]">
    <div v-if="phase === 'open' && data" class="wrap">
      <header class="bar">
        <span class="brand">PAWN // DEAD DROP</span>
        <span :class="['stamp', { live: data.mode === 'live' }]">{{ data.mode }}</span>
        <span v-if="remaining !== null" class="stamp">expires in {{ countdown(remaining) }}</span>
        <span v-if="data.opens_left !== null" class="stamp">{{ data.opens_left }} opens left</span>
        <button class="btn small" type="button" @click="light = !light">{{ light ? "dark" : "light" }}</button>
      </header>
      <h1 class="dd-title title">{{ title }}</h1>
      <ShareDocView :doc="data.doc" />
      <footer class="foot">Shared with you through Pawn. Read only. Do not forward the link.</footer>
    </div>

    <form v-else-if="phase !== 'lost'" class="gate" @submit.prevent="open">
      <span class="brand">PAWN // DEAD DROP</span>
      <h1>INCOMING TRANSMISSION</h1>
      <p v-if="phase === 'password'">This drop is sealed. Enter the password you were given.</p>
      <p v-else>Someone left you a dead drop.</p>
      <input
        v-if="phase === 'password'"
        v-model="password"
        type="password"
        autocomplete="off"
        autofocus
        aria-label="Password"
        placeholder="password"
      />
      <button class="btn" type="submit" :disabled="busy || (phase === 'password' && !password)">
        {{ busy ? "decrypting…" : phase === "password" ? "unlock" : "open drop" }}
      </button>
      <p v-if="error" class="error" role="alert">{{ error }}</p>
    </form>

    <div v-else class="gate lost">
      <span class="brand">PAWN // DEAD DROP</span>
      <h1>SIGNAL LOST</h1>
      <p>{{ lost }}</p>
    </div>
  </main>
</template>
