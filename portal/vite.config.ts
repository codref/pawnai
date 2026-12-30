import { fileURLToPath, URL } from "node:url";
import { readdirSync, readFileSync } from "node:fs";
import { defineConfig, loadEnv, type Plugin } from "vite";
import vue from "@vitejs/plugin-vue";
import { quasar, transformAssetUrls } from "@quasar/vite-plugin";

const PDFJS = fileURLToPath(new URL("./node_modules/pdfjs-dist", import.meta.url));
const PDFJS_DIRS = ["cmaps", "standard_fonts", "wasm"];

/** Files pdf.js fetches by name at run time, served at /portal/pdfjs/. */
function pdfjsAssets(): Plugin {
  return {
    name: "pdfjs-assets",
    generateBundle() {
      for (const dir of PDFJS_DIRS) {
        for (const name of readdirSync(`${PDFJS}/${dir}`)) {
          this.emitFile({ type: "asset", fileName: `pdfjs/${dir}/${name}`, source: readFileSync(`${PDFJS}/${dir}/${name}`) });
        }
      }
    },
    configureServer(server) {
      server.middlewares.use("/portal/pdfjs", (req, res, next) => {
        const [, dir, name] = /^\/(\w+)\/([\w.-]+)$/.exec((req.url ?? "").split("?")[0]) ?? [];
        if (!PDFJS_DIRS.includes(dir) || !readdirSync(`${PDFJS}/${dir}`).includes(name)) return next();
        if (name.endsWith(".wasm")) res.setHeader("Content-Type", "application/wasm");
        res.end(readFileSync(`${PDFJS}/${dir}/${name}`));
      });
    },
  };
}

// pawn-server serves the build at /portal (ApiSection.portal_dir → portal/dist).
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  const target = env.PAWN_API_URL || "http://localhost:8000";
  return {
    base: "/portal/",
    plugins: [vue({ template: { transformAssetUrls } }), quasar(), pdfjsAssets()],
    resolve: { alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) } },
    build: {
      target: "es2022",
      outDir: "dist",
      emptyOutDir: true,
      chunkSizeWarningLimit: 1500,
      rollupOptions: {
        // share.html is the public page (served at /s): its own bundle, no portal code.
        input: {
          main: fileURLToPath(new URL("./index.html", import.meta.url)),
          share: fileURLToPath(new URL("./share.html", import.meta.url)),
        },
      },
    },
    server: {
      port: 5173,
      proxy: {
        "/v1": { target, changeOrigin: true, ws: true },
        "/health": { target, changeOrigin: true },
      },
    },
  };
});
