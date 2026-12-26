// Encrypted notes: PBKDF2-SHA256 → AES-256-GCM with WebCrypto. Only the envelope
// ever leaves the browser. The server checks the envelope's shape
// (`is_encrypted_envelope` in pawn_core/vault.py), nothing else.
import type { NoteCryptoParams } from "@/api/types";

export const KDF = "PBKDF2-SHA256";
export const ITERATIONS = 600_000;
const MARK = "pawn-note";
const VERSION = 1;
const CHECK_TEXT = "pawn-note-check";

export interface KdfParams {
  iter: number;
  salt: string;
}

interface Envelope extends KdfParams {
  enc: typeof MARK;
  v: number;
  kdf: typeof KDF;
  iv: string;
  ct: string;
}

export function cryptoAvailable(): boolean {
  return Boolean(globalThis.crypto?.subtle);
}

function toB64(bytes: Uint8Array): string {
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

function fromB64(text: string): Uint8Array<ArrayBuffer> {
  const s = atob(text);
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

export function newParams(iter = ITERATIONS): KdfParams {
  return { iter, salt: toB64(crypto.getRandomValues(new Uint8Array(16))) };
}

/** The key can be used and stored by the browser, but never read out. */
export async function deriveKey(passphrase: string, p: KdfParams): Promise<CryptoKey> {
  const raw = new TextEncoder().encode(passphrase.normalize("NFC"));
  const base = await crypto.subtle.importKey("raw", raw, "PBKDF2", false, ["deriveKey"]);
  return crypto.subtle.deriveKey(
    { name: "PBKDF2", hash: "SHA-256", salt: fromB64(p.salt), iterations: p.iter },
    base,
    { name: "AES-GCM", length: 256 },
    false,
    ["encrypt", "decrypt"],
  );
}

/** Version and KDF settings are authenticated, so they cannot be swapped. */
function header(p: KdfParams): Uint8Array<ArrayBuffer> {
  return new TextEncoder().encode([MARK, VERSION, KDF, p.iter, p.salt].join("|"));
}

export async function encryptText(key: CryptoKey, p: KdfParams, text: string): Promise<string> {
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const ct = await crypto.subtle.encrypt(
    { name: "AES-GCM", iv, additionalData: header(p) },
    key,
    new TextEncoder().encode(text),
  );
  const env: Envelope = {
    enc: MARK,
    v: VERSION,
    kdf: KDF,
    iter: p.iter,
    salt: p.salt,
    iv: toB64(iv),
    ct: toB64(new Uint8Array(ct)),
  };
  return JSON.stringify(env);
}

export function parseEnvelope(text: string): Envelope {
  let env: Partial<Envelope> | null = null;
  try {
    env = JSON.parse(text) as Partial<Envelope>;
  } catch {
    /* reported below */
  }
  if (env?.enc !== MARK || !env.salt || !env.iv || !env.ct || !env.iter) {
    throw new Error("This is not an encrypted Pawn note");
  }
  if (env.v !== VERSION || env.kdf !== KDF) throw new Error("This note needs a newer version of the portal");
  return env as Envelope;
}

/** Throws when the key is wrong or the text was changed. */
export async function decryptText(key: CryptoKey, envelope: string): Promise<string> {
  const env = parseEnvelope(envelope);
  const plain = await crypto.subtle.decrypt(
    { name: "AES-GCM", iv: fromB64(env.iv), additionalData: header(env) },
    key,
    fromB64(env.ct),
  );
  return new TextDecoder().decode(plain);
}

export async function newCryptoParams(key: CryptoKey, p: KdfParams): Promise<NoteCryptoParams> {
  return { kdf: KDF, ...p, check: await encryptText(key, p, CHECK_TEXT) };
}
