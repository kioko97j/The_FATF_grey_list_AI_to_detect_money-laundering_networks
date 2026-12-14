import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The server listens on this computer only: case data must not be reachable from the network.
export default defineConfig({ plugins: [react()], base: "./", server: { host: "127.0.0.1", port: 5173 }, preview: { host: "127.0.0.1" } });
