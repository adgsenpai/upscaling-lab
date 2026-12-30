import { layers } from "./vision-net";

// A small convolutional network rebuilds line art at twice the source size.
// Every layer fits in 8-bit textures, so no float render target is needed.
export const passes = layers.length;

// Statements that evaluate one layer. The caller declares `p`, the outputs
// r0 and r1, `luma`, and at(group, x, y), which reads one input texel. The
// text is valid GLSL (with two type aliases) and valid WGSL.
export function layer(index: number) {
  const { weight, bias } = layers[index];
  const first = index === 0;
  const lines: string[] = [];
  const groups = (n: number) => Array.from({ length: n / 4 }, (_, i) => i * 4);
  const four = (from: number, value: (i: number) => number) =>
    `vec4f(${[0, 1, 2, 3].map((i) => value(from + i)).join(",")})`;
  for (const out of groups(bias.length))
    lines.push(`r${out / 4}=${four(out, (o) => bias[o])};`);
  for (const input of first ? [0] : groups(weight[0].length))
    for (let tap = 0; tap < 9; tap++) {
      lines.push(`p=at(${input / 4},${(tap % 3) - 1},${((tap / 3) | 0) - 1});`);
      for (const out of groups(bias.length))
        lines.push(
          `r${out / 4}+=` +
            (first
              ? `${four(out, (o) => weight[o][0][tap])}*dot(p.rgb,luma);`
              : `mat4x4f(${[0, 1, 2, 3]
                  .map((i) => four(out, (o) => weight[o][input + i][tap]))
                  .join(",")})*p;`),
        );
    }
  return lines.join("\n");
}

// Rebuild only when the picture is enlarged and the doubled frame fits.
export function doubles(
  width: number,
  height: number,
  outputWidth: number,
  limit: number,
) {
  return (
    outputWidth > width &&
    width * 2 <= Math.min(limit, 3840) &&
    height * 2 <= Math.min(limit, 2160)
  );
}

// The first quarter of the Detail range fades the rebuilt lines in. The rest
// adds local contrast on top of them.
export function strengths(detail: number) {
  return { lines: Math.min(1, detail / 25), contrast: detail / 100 };
}
