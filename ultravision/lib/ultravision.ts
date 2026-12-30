export const presets = {
  Original: [0, 0, 0, 0, 0],
  Balanced: [25, 15, 4, 18, 15],
  Remastered: [42, 28, 8, 32, 24],
  Extreme: [60, 36, 12, 42, 36],
} as const;
export type Vision = {
  mode: keyof typeof presets | "Custom";
  height: number;
  detail: number;
  smooth: number;
  color: number;
  lines: number;
  deband: number;
};
export function preset(mode: keyof typeof presets, height = 1080): Vision {
  const [detail, smooth, color, lines, deband] = presets[mode];
  return { mode, height, detail, smooth, color, lines, deband };
}
export function settings(raw: string): Vision {
  try {
    const {
      mode,
      height,
      detail,
      smooth,
      color,
      lines = 0,
      deband = 0,
    } = JSON.parse(raw);
    if ([0, 1080, 1440, 2160].includes(height)) {
      if (typeof mode === "string" && Object.hasOwn(presets, mode))
        return preset(mode as keyof typeof presets, height);
      if (
        mode === "Custom" &&
        [detail, smooth, color, lines, deband].every(
          (v) => Number.isInteger(v) && v >= 0 && v <= 100,
        )
      )
        return { mode, height, detail, smooth, color, lines, deband };
    }
  } catch {}
  return preset("Original");
}
export function dimensions(
  width: number,
  height: number,
  target: number,
  limit: number,
) {
  const scale = Math.min(
    limit / width,
    limit / height,
    3840 / width,
    2160 / height,
    target ? target / height : 1,
  );
  return [
    Math.max(1, Math.round(width * scale)),
    Math.max(1, Math.round(height * scale)),
  ];
}
