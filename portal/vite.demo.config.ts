// Portal build for the demo server (demo/README.md). Never writes to dist,
// which the live server serves, and never empties its output folder.
import { homedir } from "node:os";
import { defineConfig, mergeConfig } from "vite";
import base from "./vite.config";

const home = process.env.PAWN_DEMO_HOME ?? `${homedir()}/.local/share/pawn-demo`;

export default defineConfig((env) =>
  mergeConfig(base(env), { build: { outDir: `${home}/portal`, emptyOutDir: false } }),
);
