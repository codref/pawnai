/** The address of a book whose file is on the e-reader (docs/LIBRARY.md#books). */
export function isBook(url: string | null | undefined): boolean {
  return /^book:[0-9a-f]{16,}$/.test(url ?? "");
}
