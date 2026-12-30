// Estimate block motion on a tiny copy. Keep the full-size pair on the GPU.
export const width = 96,
  height = 54,
  block = 6;
type Pixels = Uint8ClampedArray;

export function flow(previous: Pixels, current: Pixels) {
  const pixels = width * height;
  if (previous.length !== pixels * 4 || current.length !== pixels * 4) return;
  const a = new Uint8Array(pixels),
    b = new Uint8Array(pixels);
  let difference = 0;
  for (let i = 0; i < pixels; i++) {
    const j = i * 4;
    a[i] = (previous[j] + 2 * previous[j + 1] + previous[j + 2]) >> 2;
    b[i] = (current[j] + 2 * current[j + 1] + current[j + 2]) >> 2;
    for (let k = j; k < j + 3; k++)
      difference += Math.abs(previous[k] - current[k]);
  }
  // Skip scene cuts and held animation cels.
  if (!difference || difference > pixels * 3 * 46) return;

  const field = new Uint8Array((pixels * 4) / (block * block));
  let moving = false,
    pos = 0;
  for (let y = 0; y < height; y += block) {
    for (let x = 0; x < width; x += block) {
      let best = Infinity,
        dx = 0,
        dy = 0;
      // Find the matching patch in the earlier frame. Penalize displacement
      // so that uniform areas and repeated patterns stay still.
      for (
        let v = Math.max(-3, -y);
        v <= Math.min(3, height - y - block);
        v++
      ) {
        for (
          let u = Math.max(-3, -x);
          u <= Math.min(3, width - x - block);
          u++
        ) {
          let score = (Math.abs(u) + Math.abs(v)) * 24;
          const delta = v * width + u;
          for (let row = 0; row < block && score < best; row++) {
            const start = (y + row) * width + x;
            for (let i = start; i < start + block; i++)
              score += Math.abs(a[i + delta] - b[i]);
          }
          if (score < best) {
            best = score;
            dx = u;
            dy = v;
          }
        }
      }
      const reliable = best < 18 * block * block;
      field[pos++] = 128 + (reliable ? dx : 0);
      field[pos++] = 128 + (reliable ? dy : 0);
      field[pos++] = reliable ? 255 : 0;
      field[pos++] = 255;
      moving ||= reliable && !!(dx || dy);
    }
  }
  return moving ? field : undefined;
}

export function interval(previous: number, time: number, target: number) {
  const ms = (time - previous) * 1000;
  // Single-speed 20–60 Hz input only. Never span a seek or a long stall.
  return [48, 60, 120].includes(target) &&
    ms >= 16 &&
    ms <= 50.01 &&
    ms * target >= 1500
    ? ms
    : 0;
}
