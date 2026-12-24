// The browser database for notes: unsent drafts and the remembered note key.

const NAME = "pawn-notes";
export type LocalStore = "drafts" | "keys";

let opening: Promise<IDBDatabase> | null = null;

function open(): Promise<IDBDatabase> {
  opening ??= new Promise<IDBDatabase>((resolve, reject) => {
    if (typeof indexedDB === "undefined") {
      reject(new Error("IndexedDB is not available"));
      return;
    }
    const req = indexedDB.open(NAME, 1);
    req.onupgradeneeded = () => {
      req.result.createObjectStore("drafts");
      req.result.createObjectStore("keys");
    };
    req.onsuccess = () => {
      req.result.onclose = () => (opening = null);
      resolve(req.result);
    };
    req.onerror = () => reject(req.error ?? new Error("IndexedDB failed"));
  }).catch((e: unknown) => {
    opening = null;
    throw e;
  });
  return opening;
}

/** Run one request; resolves once the transaction is committed. */
async function run<T>(store: LocalStore, mode: IDBTransactionMode, fn: (s: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  const db = await open();
  return new Promise<T>((resolve, reject) => {
    const tx = db.transaction(store, mode);
    const req = fn(tx.objectStore(store));
    tx.oncomplete = () => resolve(req.result);
    tx.onerror = tx.onabort = () => reject(tx.error ?? req.error ?? new Error("IndexedDB failed"));
  });
}

export const localDb = {
  get: <T>(store: LocalStore, key: string): Promise<T | undefined> =>
    run(store, "readonly", (s) => s.get(key) as IDBRequest<T | undefined>),
  all: <T>(store: LocalStore): Promise<T[]> => run(store, "readonly", (s) => s.getAll() as IDBRequest<T[]>),
  put: async (store: LocalStore, key: string, value: unknown): Promise<void> => {
    await run(store, "readwrite", (s) => s.put(value, key));
  },
  delete: async (store: LocalStore, key: string): Promise<void> => {
    await run(store, "readwrite", (s) => s.delete(key));
  },
};
