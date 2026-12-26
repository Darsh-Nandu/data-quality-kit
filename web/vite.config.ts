import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";
import { viteSingleFile } from "vite-plugin-singlefile";

// Everything ends up in one HTML file, so a saved report needs no server and no network.
export default defineConfig({
  plugins: [react(), viteSingleFile()],
  build: { target: "es2022", assetsInlineLimit: Number.MAX_SAFE_INTEGER },
  server: { proxy: { "/api": "http://127.0.0.1:8787" } },
});
