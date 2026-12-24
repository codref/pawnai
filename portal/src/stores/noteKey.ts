import { defineStore } from "pinia";
import { computed, ref, shallowRef } from "vue";
import { api, HttpError, type NoteCryptoParams } from "@/api";
import { localDb } from "@/lib/localDb";
import {
  cryptoAvailable,
  decryptText,
  deriveKey,
  encryptText,
  newCryptoParams,
  newParams,
  parseEnvelope,
  type KdfParams,
} from "@/lib/noteCrypto";

interface HeldKey extends KdfParams {
  key: CryptoKey;
}

export class NoteLockedError extends Error {
  constructor() {
    super("Encrypted notes are locked");
  }
}

interface Prompt {
  mode: "setup" | "unlock";
  params: KdfParams;
  /** Unlock: an envelope the key must open. */
  proof: string;
  done: (ok: boolean) => void;
}

/** The encrypted-notes key: in memory, and in IndexedDB when remembered. */
export const useNoteKeyStore = defineStore("noteKey", () => {
  /** By salt: a note keeps opening with the key it was written with. */
  const held = shallowRef(new Map<string, HeldKey>());
  const current = ref<string>("");
  const prompt = shallowRef<Prompt | null>(null);
  /** Bumped on lock: open encrypted notes drop their text. */
  const lockCount = ref(0);
  const unlocked = computed(() => held.value.size > 0);
  let loading: Promise<void> | null = null;

  const channel = typeof BroadcastChannel === "undefined" ? null : new BroadcastChannel("pawn-note-key");
  if (channel) channel.onmessage = () => clearMemory();

  function hold(k: HeldKey, main: boolean): void {
    held.value = new Map(held.value).set(k.salt, k);
    if (main) current.value = k.salt;
  }

  /** Load remembered keys once. */
  function init(): Promise<void> {
    loading ??= localDb
      .all<HeldKey & { main: boolean }>("keys")
      .then((rows) => rows.forEach((r) => hold({ key: r.key, iter: r.iter, salt: r.salt }, r.main)))
      .catch(() => undefined);
    return loading;
  }

  /** Make a key available, asking if needed. *envelope*: the note to open. */
  async function ensure(envelope?: string): Promise<boolean> {
    if (!cryptoAvailable()) throw new Error("Encrypted notes need the portal opened over HTTPS or localhost");
    await init();
    let mode: Prompt["mode"] = "unlock";
    let params: KdfParams;
    let proof = "";
    if (envelope) {
      params = parseEnvelope(envelope);
      proof = envelope;
    } else {
      if (current.value && held.value.has(current.value)) return true;
      const config = await api().noteCrypto();
      if (config) {
        params = config;
        proof = config.check;
      } else {
        params = newParams();
        mode = "setup";
      }
    }
    if (held.value.has(params.salt)) return true;
    prompt.value?.done(false);
    return new Promise<boolean>((resolve) => {
      prompt.value = {
        mode,
        params: { iter: params.iter, salt: params.salt },
        proof,
        done: (ok) => {
          prompt.value = null;
          resolve(ok);
        },
      };
    });
  }

  /** Dialog answer. Returns an error to show, or null when unlocked. */
  async function submit(passphrase: string, remember: boolean): Promise<string | null> {
    const p = prompt.value;
    if (!p) return null;
    const key = await deriveKey(passphrase, p.params);
    let config: NoteCryptoParams | null = null;
    if (p.mode === "setup") {
      config = await newCryptoParams(key, p.params);
      try {
        await api().setNoteCrypto(config);
      } catch (e) {
        if (!(e instanceof HttpError) || e.status !== 409) throw e;
        const have = await api().noteCrypto();
        if (have) prompt.value = { ...p, mode: "unlock", params: have, proof: have.check };
        return "A passphrase was already set up in another browser. Enter that one.";
      }
    } else {
      try {
        await decryptText(key, p.proof);
      } catch {
        return "Wrong passphrase";
      }
      config = await api().noteCrypto().catch(() => null);
    }
    const main = !config || config.salt === p.params.salt;
    hold({ key, ...p.params }, main);
    if (remember) await localDb.put("keys", p.params.salt, { key, ...p.params, main }).catch(() => undefined);
    p.done(true);
    return null;
  }

  function cancel(): void {
    prompt.value?.done(false);
  }

  /** True when *envelope* opens without asking. */
  async function canOpen(envelope: string): Promise<boolean> {
    await init();
    return held.value.has(parseEnvelope(envelope).salt);
  }

  async function encrypt(text: string): Promise<string> {
    const k = held.value.get(current.value) ?? [...held.value.values()][0];
    if (!k) throw new NoteLockedError();
    return encryptText(k.key, k, text);
  }

  async function decrypt(envelope: string): Promise<string> {
    const k = held.value.get(parseEnvelope(envelope).salt);
    if (!k) throw new NoteLockedError();
    return decryptText(k.key, envelope);
  }

  function clearMemory(): void {
    held.value = new Map();
    current.value = "";
    lockCount.value += 1;
  }

  /** Forget the key here and in every open tab of this browser. */
  async function lock(): Promise<void> {
    const salts = [...held.value.keys()];
    clearMemory();
    await Promise.all(salts.map((s) => localDb.delete("keys", s).catch(() => undefined)));
    channel?.postMessage("lock");
  }

  return { unlocked, prompt, lockCount, init, ensure, submit, cancel, canOpen, encrypt, decrypt, lock };
});
