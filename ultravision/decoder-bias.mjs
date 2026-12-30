import { createRequire } from "node:module"; import { readFileSync } from "node:fs"; import { execFileSync } from "node:child_process"; import { createServer } from "node:http"; import { once } from "node:events";
const { chromium } = createRequire(process.argv[2] + "/")("playwright-core"); const names = JSON.parse(readFileSync("ina/names.json"));
const A = ["-vf", "scale=sws_flags=accurate_rnd+full_chroma_int+full_chroma_inp+bicubic:out_color_matrix=bt709:out_range=tv"];
const server = createServer((q, r) => { if (q.url === "/v.mp4") { const b = readFileSync("v.mp4"); r.writeHead(200, { "content-type": "video/mp4", "content-length": b.length }); r.end(b); } else r.end("<!doctype html>"); }).listen(0, "127.0.0.1"); await once(server, "listening");
const b = await chromium.launch({ channel: "chrome", headless: true, args: process.argv[3] ? process.argv[3].split(" ") : [] }); const d = [];
try { const p = await b.newPage(); await p.goto(`http://127.0.0.1:${server.address().port}/`);
for (const n of names) { execFileSync("ffmpeg", ["-y", "-loglevel", "error", "-i", `ina/${n}_ref.png`, "-vf", "scale=1280:720:flags=bicubic+accurate_rnd", "cs.png"]);
 execFileSync("ffmpeg", ["-y", "-loglevel", "error", "-loop", "1", "-i", "cs.png", "-t", "0.5", "-r", "24", ...A, "-pix_fmt", "yuv420p", "-c:v", "libx264", "-tune", "animation", "-crf", "10", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv", "-movflags", "+faststart", "v.mp4"]);
 d.push(await p.evaluate(async (png) => { const v = document.createElement("video"); v.muted = true; v.src = "/v.mp4?" + Math.random(); v.src = "/v.mp4"; await v.play(); await new Promise((r) => v.requestVideoFrameCallback(r)); v.pause();
  const g = (s) => { const c = document.createElement("canvas"); c.width = 1280; c.height = 720; const x = c.getContext("2d"); x.drawImage(s, 0, 0); const a = x.getImageData(0, 0, 1280, 720).data; let t = 0; for (let i = 0; i < a.length; i += 4) t += .2126 * a[i] + .7152 * a[i + 1] + .0722 * a[i + 2]; return t / (a.length / 4); };
  const i = new Image(); i.src = "data:image/png;base64," + png; await i.decode(); return g(v) - g(i); }, readFileSync("cs.png").toString("base64"))); }
} finally { await b.close(); server.close(); }
console.log("Chrome decode luma bias mean", (d.reduce((a, b) => a + b) / d.length).toFixed(3), "min", Math.min(...d).toFixed(3), "max", Math.max(...d).toFixed(3));
