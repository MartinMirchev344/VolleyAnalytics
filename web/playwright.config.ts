import { fileURLToPath } from "node:url";

import { defineConfig, devices } from "@playwright/test";

const port = 8123;
const root = fileURLToPath(new URL("..", import.meta.url));

// The tests drive the Microsoft Edge installed on this computer against the real app,
// served on a freshly seeded test schema (tests/e2e_server.py; needs TEST_DATABASE_URL).
export default defineConfig({
  testDir: "e2e",
  workers: 1, // the tests share one seeded database
  reporter: [["list"]],
  use: {
    ...devices["Desktop Edge"],
    channel: "msedge",
    baseURL: `http://127.0.0.1:${port}`,
    trace: "retain-on-failure",
  },
  webServer: {
    command: `"${root}.venv/Scripts/python.exe" "${root}tests/e2e_server.py" --port ${port}`,
    url: `http://127.0.0.1:${port}/api/health`,
    reuseExistingServer: false,
    timeout: 120_000,
    stdout: "pipe",
  },
});
