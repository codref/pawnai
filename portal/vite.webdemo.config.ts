// The recorded browser demo for the website (demo/browser/). Built into the
// site's static folder, never into dist, and never with source maps.
import { defineConfig, mergeConfig } from "vite";
import base from "./vite.config";

const site = process.env.PAWN_SITE;
if (!site) throw new Error("Set PAWN_SITE to the website checkout");

export default defineConfig((env) => {
  const config = mergeConfig(base(env), {
    base: "/demo/",
    define: { "import.meta.env.VITE_PAWN_SEED": '"demo"', "import.meta.env.VITE_PAWN_MOCK": '""' },
    build: { outDir: `${site}/static/demo`, emptyOutDir: false, sourcemap: false },
  });
  // Only the app: the page for shared links stays out.
  config.build.rollupOptions.input = { main: config.build.rollupOptions.input.main };
  return config;
});
