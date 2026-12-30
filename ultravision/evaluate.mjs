// Shipping shaders on held-out stills, with ablations, plus synchronous GPU timing.
// node evaluate.mjs LIB INPUTS OUTPUTS quality|time
// OFFSET=128 restores the constant used before the correction (129).
import { createRequire } from "node:module";
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { createServer } from "node:http";
import { once } from "node:events";
const [lib, inputs, outputs, mode] = process.argv.slice(2);
const require = createRequire(lib + "/");
const { build } = require("esbuild"), { chromium } = require("playwright-core");
mkdirSync(outputs, { recursive: true });
const variant = async (name, body) => (await build({
  stdin: { contents: 'export { webGL } from "./vision-gl"; export { webGPU } from "./vision-gpu"; export { preset } from "./ultravision";', resolveDir: lib, loader: "ts" },
  bundle: true, write: false, format: "iife", globalName: name,
  plugins: [{ name: "v", setup(b) { b.onLoad({ filter: /vision-gl\.ts$/ }, ({ path }) => ({ contents: readFileSync(path, "utf8").replace("129./255.", (process.env.OFFSET || 129) + "./255."), loader: "ts" }));
    if (body) b.onLoad({ filter: /vision-upscale\.ts$/ }, ({ path }) => ({
    contents: readFileSync(path, "utf8").replace(/return \{ lines: Math[^}]*\};/, body), loader: "ts" })); } }],
})).outputFiles[0].text;
const code = [await variant("full"), await variant("finish", "return { lines: 0, contrast: detail / 100 };"),
  await variant("net", "return { lines: 1, contrast: 0 };")];
const server = createServer((_, r) => r.end("<!doctype html>")).listen(0, "127.0.0.1");
await once(server, "listening");
const soft = mode === "quality";
const browser = await chromium.launch({ channel: "chrome", headless: true, args: soft
  ? ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
  : ["--enable-gpu", "--ignore-gpu-blocklist", "--use-angle=gl", "--ozone-platform=x11", ...(process.env.GPUFLAGS || "").split(" ").filter(Boolean)] });
try {
  const page = await browser.newPage();
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  for (const c of code) await page.addScriptTag({ content: c });
  await page.evaluate(() => {
    window.load = async (data) => { const i = new Image(); i.src = "data:image/png;base64," + data; await i.decode();
      const c = document.createElement("canvas"); c.width = i.width; c.height = i.height; c.getContext("2d").drawImage(i, 0, 0);
      return Object.assign(c, { videoWidth: i.width, videoHeight: i.height }); };
    const plain = (o) => ({ ...o, smooth: 0, color: 0, lines: 0, deband: 0 });
    window.methods = { balanced: [full, (p) => p], finish: [finish, (p) => p], network: [net, plain] };
  });
  const b64 = (f) => readFileSync(`${inputs}/${f}.png`).toString("base64");
  if (soft) {
    for (const [n, s, W, H] of [["flat", null, 1280, 720], ...JSON.parse(readFileSync(inputs + "/names.json")).flatMap((n) => [360, 480, 720].map((s) => [n, s, 1920, 1080]))]) {
      const file = s ? `${n}_${s}` : n;
      const out = await page.evaluate(async ([data, W, H]) => {
        const input = await load(data), res = {};
        const c = document.createElement("canvas"); c.width = W; c.height = H; const x = c.getContext("2d");
        x.imageSmoothingQuality = "low"; x.drawImage(input, 0, 0, W, H); res.native = c.toDataURL();
        for (const [name, [v, f]] of Object.entries(methods)) {
          const k = document.createElement("canvas"); k.width = W; k.height = H;
          const r = v.webGL(k, f(v.preset("Balanced")), false); r.draw(input, W, H); res[name] = k.toDataURL(); r.dispose(); }
        return res; }, [b64(file), W, H]);
      for (const [k, v] of Object.entries(out)) writeFileSync(`${outputs}/${file}_${k}.png`, Buffer.from(v.split(",")[1], "base64"));
    }
  } else {
    const n = JSON.parse(readFileSync(inputs + "/names.json"))[7];
    const rows = await page.evaluate(async ([data]) => {
      const rows = []; const q = (a, p) => a[Math.min(a.length - 1, Math.floor(p * a.length))];
      for (const [s, W, H] of [[360, 1920, 1080], [480, 1920, 1080], [720, 1920, 1080], [720, 2560, 1440], [1080, 3840, 2160]]) {
        const base = await load(data[s]);
        for (const [name, [v, f]] of Object.entries(methods)) {
          const k = document.createElement("canvas"); k.width = W; k.height = H;
          const r = v.webGL(k, f(v.preset("Balanced")), false), gl = k.getContext("webgl2"), px = new Uint8Array(4);
          const dbg = gl.getExtension("WEBGL_debug_renderer_info");
          const t = [];
          for (let i = 0; i < 330; i++) { const a = performance.now(); r.draw(base, W, H); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); if (i >= 30) t.push(performance.now() - a); if (i % 30 === 0) await new Promise((z) => setTimeout(z)); }
          t.sort((a, b) => a - b);
          rows.push({ gpu: gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL), source: s, output: H, method: name, median: +q(t, .5).toFixed(2), p95: +q(t, .95).toFixed(2) });
          r.dispose();
        }
      }
      return rows; }, [Object.fromEntries([360, 480, 720].map((s) => [s, b64(`${n}_${s}`)]).concat([[1080, b64(`${n}_ref`)]]))]);
    writeFileSync(`${outputs}/timing-${process.env.LABEL}.json`, JSON.stringify(rows, null, 1));
    for (const r of rows) console.log(r.gpu.slice(0, 60), r.source, r.output, r.method, r.median, r.p95);
  }
} finally { await browser.close(); server.close(); }
