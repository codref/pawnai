// pdf.js, loaded on first use (its own chunks). The character maps, fonts and
// decoders it fetches at run time are copied to /portal/pdfjs by vite.config.ts.
import type { PDFDocumentProxy, PDFPageProxy } from "pdfjs-dist";
import workerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";

export type { PDFDocumentProxy, PDFPageProxy } from "pdfjs-dist";

type Viewer = typeof import("pdfjs-dist/web/pdf_viewer.mjs");
export type TextLayer = InstanceType<Viewer["TextLayerBuilder"]>;

let libs: Promise<{ lib: typeof import("pdfjs-dist"); viewer: Viewer }> | null = null;

function load() {
  libs ??= (async () => {
    const lib = await import("pdfjs-dist");
    lib.GlobalWorkerOptions.workerSrc = workerUrl;
    // The viewer module reads the library from this global.
    (globalThis as Record<string, unknown>).pdfjsLib = lib;
    return { lib, viewer: await import("pdfjs-dist/web/pdf_viewer.mjs") };
  })().catch((e) => {
    libs = null;
    throw e;
  });
  return libs;
}

export async function openPdf(
  data: ArrayBuffer,
  askPassword: (wrong: boolean) => Promise<string | null>,
): Promise<{ doc: PDFDocumentProxy; destroy: () => void; textLayer: (page: PDFPageProxy) => TextLayer }> {
  const { lib, viewer } = await load();
  const assets = `${import.meta.env.BASE_URL}pdfjs/`;
  const task = lib.getDocument({
    data,
    cMapUrl: `${assets}cmaps/`,
    standardFontDataUrl: `${assets}standard_fonts/`,
    wasmUrl: `${assets}wasm/`,
  });
  task.onPassword = (retry: (password: string) => void, reason: number) => {
    void askPassword(reason === lib.PasswordResponses.INCORRECT_PASSWORD).then((p) => {
      if (p === null) void task.destroy();
      else retry(p);
    });
  };
  const doc = await task.promise;
  return {
    doc,
    destroy: () => void task.destroy(),
    textLayer: (pdfPage) => new viewer.TextLayerBuilder({ pdfPage }),
  };
}

/** The same text the page's text layer will hold, so anchors match both. */
export async function pageText(page: PDFPageProxy): Promise<string> {
  const content = await page.getTextContent({ includeMarkedContent: true, disableNormalization: true });
  return content.items.map((i) => ("str" in i ? i.str : "")).join("");
}
