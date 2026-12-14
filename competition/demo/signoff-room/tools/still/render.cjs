// Renders the desk view as overlapping tiles of a frame larger than one canvas, plus two half-size frames
// with and without bloom, for stitch.py. Needs Playwright and the site served at <url>.
//   node tools/still/render.cjs <url> <outDir> <frameWidth> <frameHeight> [tileWidth=2048] [tileHeight=1208] [waitMs=150000]
// Sizes are CSS pixels; tiles render at 2 device pixels each, so 3840 x 2160 gives a 7680 x 4320 still.
const fs = require("fs");
const path = require("path");
const { chromium } = require("playwright");

const [url, outDir, frameWidth, frameHeight, tileWidth = 2048, tileHeight = 1208, waitMs = 150000] = process.argv
  .slice(2)
  .map((v, i) => (i < 2 ? v : Number(v)));
const MIN_OVERLAP = 128;
const DEVICE_SCALE = 2;

function offsets(frame, tile) {
  if (tile >= frame) return [0];
  const count = Math.ceil((frame - MIN_OVERLAP) / (tile - MIN_OVERLAP));
  return Array.from({ length: count }, (_, i) => Math.round((i * (frame - tile)) / (count - 1)));
}

async function open(browser, query, width, height, scale) {
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: scale });
  page.on("pageerror", (e) => console.error("page error:", e.message));
  await page.goto(`${url}/?${query}`);
  await page.waitForTimeout(waitMs);
  return page;
}

(async () => {
  fs.mkdirSync(outDir, { recursive: true });
  const browser = await chromium.launch({
    args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"],
  });
  const width = Math.min(tileWidth, frameWidth);
  const height = Math.min(tileHeight, frameHeight);
  const tiles = [];
  const page = await open(browser, `still=${frameWidth},${frameHeight}&dpr=${DEVICE_SCALE}&msaa=0`, width, height, DEVICE_SCALE);
  for (const y of offsets(frameHeight, height)) {
    for (const x of offsets(frameWidth, width)) {
      await page.evaluate(([px, py]) => window.stillView(px, py), [x, y]);
      await page.waitForTimeout(1500);
      const file = `tile-${x}-${y}.png`;
      await page.screenshot({ path: path.join(outDir, file), timeout: 600000 });
      tiles.push({ x, y, file });
      console.log("tile", x, y);
    }
  }
  await page.close();
  for (const [file, query] of [
    ["lens-bloom.png", "vignette=0&msaa=0"],
    ["lens-plain.png", "bloom=0&vignette=0&msaa=0"],
  ]) {
    const frame = await open(browser, query, frameWidth / 2, frameHeight / 2, 1);
    await frame.screenshot({ path: path.join(outDir, file), timeout: 600000 });
    await frame.close();
    console.log(file);
  }
  const manifest = { frame: [frameWidth, frameHeight], tile: [width, height], scale: DEVICE_SCALE, tiles };
  fs.writeFileSync(path.join(outDir, "tiles.json"), JSON.stringify(manifest, null, 2));
  await browser.close();
})();
