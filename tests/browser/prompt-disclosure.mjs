import assert from "node:assert/strict";
import { chromium } from "playwright-core";
import { createServer } from "vite";

const origin = "https://analysis.example";
const vite = await createServer({
  define: { "import.meta.env.VITE_API_BASE": JSON.stringify(origin) },
  server: { host: "127.0.0.1", port: 0 },
});
await vite.listen();
let browser;
try {
  // PW_CHANNEL=chrome runs this against an installed Chrome, for machines
  // without Playwright's own browser download.
  browser = await chromium.launch(
    process.env.PW_CHANNEL ? { channel: process.env.PW_CHANNEL } : {},
  );
  const context = await browser.newContext();
  const page = await context.newPage();
  const transfers = [];
  context.on("request", (request) => {
    if (request.method() === "POST") transfers.push({ url: request.url(), body: request.postData() });
  });

  // Stand in for the large model download and inference. The actual UI,
  // browser Worker/Comlink transport and analysis request code still run.
  await page.addInitScript(() => {
    const fixture = new Blob([`
      self.onmessage = ({ data }) => {
        const output = data.path?.[0] === "generate"
          ? { text: "local fixture output", tokens: ["sample"], tokenIds: [1], attentions: [], hiddenStates: [] }
          : undefined;
        self.postMessage({ id: data.id, type: "RAW", value: output });
      };
    `], { type: "text/javascript" });
    const fixtureURL = URL.createObjectURL(fixture);
    const NativeWorker = window.Worker;
    window.Worker = class extends NativeWorker {
      constructor(url, options) {
        super(new URL(url, location.href).pathname === "/src/engine/worker.ts" ? fixtureURL : url, options);
      }
    };
  });

  const responses = {
    "/": { status: "ok" }, "/load": { model: "gpt2-small" },
    "/refusal-pairs": { pairs: [], count: 0 }, "/contrastive-pairs": { pairs: [], count: 0 },
    "/gradients": { gradient_norms: [], tokens: [] },
  };
  await context.route(origin + "/**", (route) => route.fulfill({
    json: responses[new URL(route.request().url()).pathname] ?? {},
    headers: { "access-control-allow-origin": "*", "access-control-allow-headers": "content-type",
      "cross-origin-resource-policy": "cross-origin" },
  }));
  const input = "fictional privacy check";
  const promptTransfers = () => transfers.filter(t => t.body?.includes(input));
  await page.goto(vite.resolvedUrls.local[0]);
  // The third card in §I downloads the model, then becomes the "write" button.
  const start = page.locator("#sec-prompt");
  await start.getByRole("button", { name: /download gpt-2/i }).click();
  await start.locator("textarea").fill(input);
  await start.getByRole("button", { name: /\bwrite\b/i }).click();
  await page.locator("#sec-generation").getByText("local fixture output", { exact: false }).last().waitFor();
  assert.equal(promptTransfers().length, 0);

  let notice;
  page.once("dialog", async dialog => { notice = dialog.message(); await dialog.dismiss(); });
  await page.locator("#sec-logit-lens").getByRole("button", { name: /run logit lens/i }).click();
  assert.ok(notice.includes(origin) && notice.includes("Request fields: prompt."));
  assert.equal(promptTransfers().length, 0);

  await page.getByPlaceholder("Paris").fill("Paris");
  page.once("dialog", async dialog => { notice = dialog.message(); await dialog.accept(); });
  await Promise.all([
    page.waitForResponse(r => r.url() === origin + "/gradients"),
    page.locator("#sec-gradients").getByRole("button", { name: /compute gradients/i }).click(),
  ]);
  assert.ok(notice.includes(origin) && notice.includes("Request fields: prompt, target_token."));
  assert.deepEqual(promptTransfers(), [{
    url: origin + "/gradients", body: JSON.stringify({ prompt: input, target_token: "Paris" }),
  }]);
  console.log("Local generation and cancel sent zero prompts. Confirming gradients sent the displayed fields once.");
} finally {
  await browser?.close();
  await vite.close();
}
