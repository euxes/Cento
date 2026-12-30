import { defineConfig, devices } from './web/node_modules/@playwright/test'

const baseURL = process.env.CENTO_BASE_URL || 'http://127.0.0.1:8000'

export default defineConfig({
  testDir: './e2e',
  fullyParallel: false,
  forbidOnly: !!process.env.CI,
  retries: 0,
  workers: 1,
  timeout: 45_000,
  expect: {
    timeout: 15_000,
  },
  reporter: [['list']],
  use: {
    baseURL,
    viewport: { width: 1440, height: 900 },
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
  },
  projects: [
    {
      name: 'chromium',
      use: { ...devices['Desktop Chrome'], viewport: { width: 1440, height: 900 } },
    },
  ],
  webServer: process.env.CENTO_SKIP_WEBSERVER
    ? undefined
    : {
        command: `${process.env.CENTO_PYTHON || '.venv/bin/python'} -m cento.cli serve --host 127.0.0.1 --port 8000 --quiet`,
        url: `${baseURL}/healthz`,
        reuseExistingServer: true,
        timeout: 30_000,
      },
})
