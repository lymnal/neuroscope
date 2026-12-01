// Renders the favicons and the social card into public/.
//
//   node scripts/build-brand-assets.mjs
//
// These are static files, committed, and only need rebuilding when the
// wordmark or palette changes. They are drawn by a browser so that they are
// set in the site's own typefaces (Fraunces, Newsreader) rather than whatever
// serif the machine reading an SVG happens to have. Needs Google Chrome
// installed and network access to Google Fonts.
import { mkdir } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright-core";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const out = resolve(root, "public");

const INK = "#0d0e14";
const GRAPHITE = "#e9eaf0";
const VERMILLION = "#bd4931";

const FONTS =
  "https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400&family=Fraunces:ital,opsz,wght@0,9..144,300;0,9..144,400;1,9..144,400&family=Newsreader:ital,opsz,wght@0,6..72,400;1,6..72,400&display=block";

const page = (body, css) => `<!doctype html><html><head><meta charset="utf-8">
<link href="${FONTS}" rel="stylesheet">
<style>
  * { box-sizing: border-box; margin: 0; }
  html, body { background: ${INK}; }
  ${css}
</style></head><body>${body}</body></html>`;

// "N." — the wordmark's first letter and its vermillion full stop.
const icon = (size) =>
  page(
    `<div class="icon">N<span>.</span></div>`,
    `.icon {
       width: ${size}px; height: ${size}px;
       display: flex; align-items: center; justify-content: center;
       background: ${INK}; color: ${GRAPHITE};
       font-family: "Fraunces", serif; font-weight: 400;
       font-variation-settings: "opsz" 144, "SOFT" 30;
       font-size: ${size * 0.74}px; line-height: 1;
       padding-bottom: ${size * 0.04}px; padding-left: ${size * 0.03}px;
     }
     .icon span { color: ${VERMILLION}; font-style: italic; }`,
  );

// 12 × 12: GPT-2 small has twelve layers of twelve attention heads. The
// shading is a fixed pattern, decoration only — it encodes no measurement.
const cells = Array.from({ length: 144 }, (_, i) => {
  const row = Math.floor(i / 12);
  const col = i % 12;
  const wave =
    0.5 + 0.5 * Math.sin(row * 0.9 + col * 0.55) * Math.cos(col * 0.35 - row * 0.2);
  const opacity = (0.06 + 0.5 * wave * wave).toFixed(3);
  const accent = row === 8 && col === 5;
  return `<i style="background:${accent ? VERMILLION : "#6aa3c8"};opacity:${accent ? 1 : opacity}"></i>`;
}).join("");

const card = page(
  `<main>
     <div class="bloom"></div>
     <section>
       <p class="eyebrow">Mechanistic Interpretability <b>·</b> <span>An Open Workbench</span></p>
       <h1>NeuroScope<em>.</em></h1>
       <p class="deck">A browser-resident reading room for a language model&rsquo;s internals.</p>
     </section>
     <div class="grid" aria-hidden="true">${cells}</div>
     <footer>
       <span>neuroscope-interp.netlify.app</span>
       <span>GPT-2 in your browser tab <b>·</b> six refusal-ablation methods compared</span>
     </footer>
   </main>`,
  `main {
     position: relative; width: 1200px; height: 630px; overflow: hidden;
     background: ${INK}; color: ${GRAPHITE}; padding: 72px 80px;
   }
   .bloom {
     position: absolute; inset: 0;
     background:
       radial-gradient(circle at 10% -10%, rgba(189,73,49,0.30), transparent 42%),
       radial-gradient(circle at 96% 112%, rgba(56,116,156,0.26), transparent 44%);
   }
   section { position: relative; max-width: 700px; }
   .eyebrow {
     font-family: "Fraunces", serif; font-size: 15px; letter-spacing: 0.3em;
     text-transform: uppercase; white-space: nowrap; color: ${VERMILLION};
   }
   .eyebrow span { color: #64748b; }
   b { font-weight: 400; color: #334155; padding: 0 0.4em; }
   h1 {
     margin-top: 26px;
     font-family: "Fraunces", serif; font-weight: 400;
     font-variation-settings: "opsz" 144, "SOFT" 30;
     font-size: 138px; line-height: 0.95; letter-spacing: -0.01em;
   }
   h1 em { color: ${VERMILLION}; }
   .deck {
     margin-top: 34px; max-width: 620px;
     font-family: "Newsreader", serif; font-style: italic;
     font-size: 38px; line-height: 1.3; color: #cbd5e1;
   }
   .grid {
     position: absolute; right: 80px; top: 84px;
     display: grid; grid-template-columns: repeat(12, 22px); gap: 6px;
   }
   .grid i { width: 22px; height: 22px; display: block; }
   footer {
     position: absolute; left: 80px; right: 80px; bottom: 56px;
     display: flex; justify-content: space-between; align-items: baseline;
     border-top: 1px solid #23252f; padding-top: 22px;
     font-family: "JetBrains Mono", monospace; font-size: 17px; color: #94a3b8;
     white-space: nowrap;
   }
   footer span:first-child { color: ${GRAPHITE}; }`,
);

await mkdir(out, { recursive: true });
const browser = await chromium.launch({ channel: "chrome" });

async function render(html, width, height, file) {
  const tab = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 });
  await tab.setContent(html, { waitUntil: "networkidle" });
  await tab.evaluate(() => document.fonts.ready);
  await tab.screenshot({ path: resolve(out, file), clip: { x: 0, y: 0, width, height } });
  await tab.close();
  console.log(`wrote public/${file} (${width}×${height})`);
}

await render(icon(32), 32, 32, "favicon-32.png");
await render(icon(192), 192, 192, "favicon-192.png");
await render(icon(180), 180, 180, "apple-touch-icon.png");
await render(card, 1200, 630, "og.png");
await browser.close();
