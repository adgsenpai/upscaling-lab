# UltraVision

A 956-parameter network and a bounded finishing pass that enlarge video in the browser with WebGL2 or WebGPU. Ported from the ADGSTUDIOS web player. The paper is in `../paper/v1`.

`lib/vision-gl.ts` and `lib/vision-gpu.ts` subtract `129/255` from the stored correction. The player used `128/255`, which brightened flat areas by one level.

```bash
# Needs esbuild, playwright-core and Chrome, plus Python with NumPy and Pillow, and ffmpeg
python3 ultravision/prepare.py IMAGES in
OFFSET=128 node ultravision/evaluate.mjs "$PWD/ultravision/lib" in shipped quality
node ultravision/evaluate.mjs "$PWD/ultravision/lib" in corrected quality
python3 ultravision/analyse.py ultravision/lib/vision-net.ts in shipped corrected
LABEL=gpu node ultravision/evaluate.mjs "$PWD/ultravision/lib" in corrected time
```

A third argument to `prepare.py` selects FFmpeg's default conversion, which darkens pictures by about one level. Results are in `results/`. The `art-*` tables come from promotional artwork that is not redistributed.
