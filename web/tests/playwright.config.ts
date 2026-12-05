import { defineConfig } from "@playwright/test";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../..",
);
const localHandoff = process.env.ORBITFORGE_AMBOSELI_E2E === "1";
export default defineConfig({
  testDir: ".",
  testMatch: "**/*.spec.ts",
  timeout: 45000,
  workers: 1,
  retries: 0,
  outputDir: path.join(root, "test-results"),
  use: {
    baseURL: localHandoff ? "http://127.0.0.1:8000" : "http://127.0.0.1:8001",
    viewport: { width: 1440, height: 1000 },
    trace: "retain-on-failure",
  },
  webServer: localHandoff ? undefined : {
    command: "uv run python serve.py --port 8001",
    cwd: root,
    url: "http://127.0.0.1:8001/api/v1/health",
    env: { ORBITFORGE_DATA_DIR: path.join(root, "test-results", "runtime") },
    reuseExistingServer: false,
    timeout: 30000,
  },
});
