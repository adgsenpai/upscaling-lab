"""Fit the small line reconstruction network in ultravision/lib/vision-net.ts.

Needs Python 3.10+, jax, pillow and ffmpeg. Not used by the site or CI.
  taskset -c 0 python ultravision/train.py ultravision/lib/vision-net.ts
  python ultravision/train.py --show drawings.png
Every training and validation picture is drawn by the code below from a seed.
No artwork, photograph, font or other model is read. Every layer is a clipped
8-bit texture, so the same arithmetic runs on any WebGL2 or WebGPU device.
More cores train faster but round sums differently; one core gives the
committed weights.
"""
import colorsys, json, multiprocessing, random, subprocess, sys, tempfile
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

SCALES = [(1, 3), (4, 9), (1, 2), (2, 3), (3, 4)]  # source / display
WIDTH, LAYERS = 8, 2
STEPS, BATCH, RATE = 28000, 16, 8e-3
HALO = 2.0  # weight of overshoot in the loss
TRAIN, CHECK = range(160), range(1000, 1024)  # drawing seeds
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
SIZE, EDGE = 24, 4  # source patch and the context around it
SIDE, FINE = 432, 4  # drawing size, and how much larger it is drawn
FULL = SIDE * FINE


# Drawing. Lengths are in display pixels until they reach the canvas.


def curve(rng, at, angle, length, bend, points=32):
    """A path that turns steadily with a slight wobble."""
    t = np.linspace(0, 1, points)
    way = angle + bend * t + 0.25 * bend * np.sin(rng.uniform(2, 7) * t + rng.uniform(0, 6))
    return at + np.cumsum(np.stack([np.cos(way), np.sin(way)], 1), 0) * length / points


def blob(rng, at, radius, rough):
    t = np.linspace(0, 2 * np.pi, 72)
    r = 1 + sum(rough / k * rng.normal() * np.cos(k * t + rng.uniform(0, 6)) for k in range(2, 7))
    squash, turn = rng.uniform(0.5, 1), rng.uniform(0, np.pi)
    x, y = radius * r * np.cos(t), radius * r * np.sin(t) * squash
    return at + np.stack([x * np.cos(turn) - y * np.sin(turn), x * np.sin(turn) + y * np.cos(turn)], 1)


def fill(draw, path, colour):
    draw.polygon([(float(x), float(y)) for x, y in path * FINE], fill=colour)


def stroke(rng, draw, path, width, colour, taper="both"):
    """Ink with a changing width, as a pen leaves it."""
    t = np.linspace(0, 1, len(path))
    shape = {"both": np.sin(np.pi * t) ** 0.6, "end": (1 - t) ** 0.7, "none": np.ones_like(t)}[taper]
    shape = shape * (1 + 0.35 * np.sin(rng.uniform(2, 9) * t + rng.uniform(0, 6)))
    way = np.gradient(path, axis=0)
    side = np.stack([-way[:, 1], way[:, 0]], 1) / (np.linalg.norm(way, axis=1, keepdims=True) + 1e-6)
    side = side * (width * shape / 2)[:, None]
    fill(draw, np.concatenate([path + side, (path - side)[::-1]]), colour)


def shade(colour, amount):
    return tuple(int(min(255, max(0, c * amount))) for c in colour)


def colours(rng):
    hue, value = rng.random(), rng.uniform(0.8, 3)
    out = []
    for _ in range(7):
        h = (hue + rng.choice([0, 0, 0.08, 0.5, 0.6]) + rng.normal(0, 0.03)) % 1
        rgb = colorsys.hsv_to_rgb(h, rng.beta(1.3, 2), rng.beta(value, 1.2))
        out.append(tuple(int(c * 255) for c in rgb))
    return out


def noise(rng, cells, side=FULL):
    """Smooth random values from 0 to 1 with about `cells` bumps on a side."""
    grid = Image.fromarray(rng.random((cells + 1, cells + 1)).astype(np.float32))
    return np.asarray(grid.resize((side, side), Image.BICUBIC))


def painted(rng, tones):
    """A soft background: a gradient and clouds between a few colours."""
    side = FULL // 4
    y, x = np.mgrid[0:side, 0:side] / side
    turn = rng.uniform(0, 2 * np.pi)
    mix = 0.5 + 0.6 * (np.cos(turn) * (x - 0.5) + np.sin(turn) * (y - 0.5))
    fall = rng.uniform(0.35, 0.8)
    strength = rng.choice([0, 0.3, 0.9])
    for k in range(6):
        mix = mix + strength * fall ** (k + 1) * (noise(rng, 3 * 2**k, side) - 0.5)
    stops = np.linspace(0, 1, 3)
    rgb = np.stack([np.interp(mix, stops, [t[c] for t in tones[:3]]) for c in range(3)], -1)
    return Image.fromarray(rgb.astype(np.uint8)).resize((FULL, FULL), Image.BICUBIC)


def leaves(rng, draw, tones, count, at, spread):
    """Overlapping shapes of many sizes, as in foliage, crowds and detail."""
    small = rng.uniform(0.8, 2.5)
    for _ in range(count):
        radius = min(60, small / np.sqrt(rng.uniform(1e-3, 1)))
        spot = at + rng.uniform(-spread, spread, 2)
        colour = shade(tones[rng.integers(len(tones))], rng.uniform(0.6, 1.3))
        if rng.random() < 0.3:
            path = curve(rng, spot, rng.uniform(0, 6.3), radius * 5, rng.normal(0, 1), 10)
            stroke(rng, draw, path, radius * 0.7, colour)
        else:
            fill(draw, blob(rng, spot, radius, 0.3)[:: rng.choice([4, 8, 18])], colour)


def figure(rng, image, tones, ink, at):
    """A flat area with a hard shadow, a highlight and an outline."""
    radius = rng.uniform(15, 130)
    path = blob(rng, at, radius, 0.35)
    base = tones[rng.integers(len(tones))]
    mask = Image.new("L", image.size)
    fill(ImageDraw.Draw(mask), path, 255)
    image.paste(base, mask=mask)
    for amount in (rng.uniform(0.55, 0.9), rng.uniform(1.05, 1.5)):
        if rng.random() < 0.7:
            part = Image.new("L", image.size)
            fill(ImageDraw.Draw(part), blob(rng, at + rng.normal(0, radius * 0.6, 2), radius * 0.8, 0.4), 255)
            if rng.random() < 0.2:
                part = part.filter(ImageFilter.GaussianBlur(radius * FINE / 8))
            image.paste(shade(base, amount), mask=ImageChops.multiply(mask, part))
    draw = ImageDraw.Draw(image)
    if rng.random() < 0.85:
        stroke(rng, draw, path, rng.uniform(0.7, 4.5), ink, "none")
    for _ in range(rng.integers(0, 6)):  # folds
        path = curve(rng, at + rng.normal(0, radius * 0.5, 2), rng.uniform(0, 6.3), radius, rng.normal(0, 1))
        stroke(rng, draw, path, rng.uniform(0.6, 3), ink, rng.choice(["both", "end"]))


def hair(rng, image, tones, ink, at):
    draw = ImageDraw.Draw(image)
    base = tones[rng.integers(len(tones))]
    angle, bend = rng.uniform(0, 6.3), rng.normal(0, 1.2)
    length, width = rng.uniform(60, 260), rng.uniform(5, 26)
    line = rng.uniform(0.5, 2.5)
    for _ in range(rng.integers(8, 30)):
        start = at + rng.normal(0, width * 1.5, 2)
        path = curve(rng, start, angle + rng.normal(0, 0.35), length * rng.uniform(0.5, 1), bend + rng.normal(0, 0.4))
        stroke(rng, draw, path, width + 2 * line, ink, "end")
        stroke(rng, draw, path, width, shade(base, rng.choice([0.75, 1, 1, 1.25])), "end")
        for _ in range(rng.integers(0, 4)):
            near = path[4:] + rng.normal(0, width / 5, 2)
            stroke(rng, draw, near, line, [shade(base, 0.5), shade(base, 1.5), ink][rng.integers(3)])


def eye(rng, image, tones, ink, at):
    draw = ImageDraw.Draw(image)
    size, squash = rng.uniform(6, 34), rng.uniform(0.6, 1)
    colour = tones[rng.integers(len(tones))]
    rings = [(1.5, (245, 245, 245)), (1.08, ink), (1, shade(colour, 0.6)), (0.8, colour), (0.4, ink)]
    for r, tone in rings:
        t = np.linspace(0, 2 * np.pi, 40)
        fill(draw, at + size * r * np.stack([squash * np.cos(t), np.sin(t)], 1), tone)
    for x, y, r in ((-0.4, -0.4, 0.3), (0.3, 0.45, 0.15)):
        fill(draw, blob(rng, at + size * np.array([x, y]), size * r, 0.05), (255, 255, 255))
    t = np.linspace(np.pi * 1.05, np.pi * 1.95, 24)
    for k in range(rng.integers(1, 4)):
        lid = at + size * (1.4 + 0.25 * k) * np.stack([np.cos(t), np.sin(t) * 0.8], 1)
        stroke(rng, draw, lid, size * 0.25 / (k + 1), ink)


def hatching(rng, image, tones, ink, at):
    draw = ImageDraw.Draw(image)
    angle, gap = rng.uniform(0, 6.3), rng.uniform(2, 9)
    length, bend = rng.uniform(15, 120), rng.normal(0, 0.4)
    across = np.array([-np.sin(angle), np.cos(angle)])
    width = gap * rng.uniform(0.2, 0.5)
    for k in range(rng.integers(6, 40)):
        path = curve(rng, at + across * gap * k, angle, length * rng.uniform(0.6, 1), bend, 12)
        stroke(rng, draw, path, width, ink, rng.choice(["both", "end"]))


def lettering(rng, image, tones, ink, at):
    """Invented glyphs built from strokes between points on a small grid."""
    draw = ImageDraw.Draw(image)
    size = rng.uniform(7, 60)
    width = size * rng.uniform(0.08, 0.24)
    colour, rim = (ink, None) if rng.random() < 0.5 else (tones[0], ink)
    for row in range(rng.integers(1, 5)):
        for column in range(rng.integers(3, 14)):
            corner = at + size * np.array([column * 0.85, row * 1.3])
            spots = corner + size * rng.integers(0, 3, (rng.integers(3, 7), 2)) * [0.3, 0.45]
            path = [(float(x), float(y)) for x, y in spots * FINE]
            if rim:
                draw.line(path, rim, max(1, int((width + size * 0.12) * FINE)), "curve")
            draw.line(path, colour, max(1, int(width * FINE)), "curve")


def tone(rng, image, tones, ink, at):
    """Printed dots or lines inside a shape."""
    mask = Image.new("L", image.size)
    fill(ImageDraw.Draw(mask), blob(rng, at, rng.uniform(25, 110), 0.3), 255)
    gap = rng.uniform(3, 9)
    y, x = np.mgrid[0:FULL, 0:FULL] / FINE
    turn = rng.uniform(0, 1.6)
    u, v = x * np.cos(turn) + y * np.sin(turn), y * np.cos(turn) - x * np.sin(turn)
    wave = np.cos(2 * np.pi * u / gap) + (np.cos(2 * np.pi * v / gap) if rng.random() < 0.6 else 0)
    dots = Image.fromarray(((wave > rng.uniform(-0.3, 1)) * 255).astype(np.uint8))
    image.paste(tones[0] if rng.random() < 0.5 else ink, mask=ImageChops.multiply(mask, dots))


def building(rng, image, tones, ink, at):
    """Straight edges in perspective, with windows."""
    draw = ImageDraw.Draw(image)
    right = rng.uniform(40, 200) * np.array([1, rng.uniform(-0.5, 0.5)])
    down = rng.uniform(60, 260) * np.array([0.03, 1])
    wall, glass = tones[0], shade(tones[1], rng.uniform(0.5, 1.4))
    lean = rng.uniform(0, 0.3)

    def corner(u, v):
        return at + right * u + down * (v + lean * u * (0.5 - v))

    def panel(a, b, c, d, colour):
        fill(draw, np.array([corner(a, c), corner(b, c), corner(b, d), corner(a, d)]), colour)

    panel(0, 1, 0, 1, wall)
    across, tall = rng.integers(2, 12), rng.integers(2, 16)
    frame = rng.uniform(0.1, 0.35)
    for i in range(across):
        for j in range(tall):
            lit = glass if rng.random() < 0.8 else shade(glass, 1.6)
            panel((i + frame) / across, (i + 1 - frame) / across, (j + frame) / tall, (j + 1 - frame) / tall, lit)
    if rng.random() < 0.7:
        for a, b in ((0, 0), (0, 1)), ((1, 0), (1, 1)), ((0, 0), (1, 0)), ((0, 1), (1, 1)):
            stroke(rng, draw, np.linspace(corner(*a), corner(*b), 12), rng.uniform(0.6, 2.5), ink, "none")


def foliage(rng, image, tones, ink, at):
    leaves(rng, ImageDraw.Draw(image), tones[: rng.integers(2, 5)], 500, at, rng.uniform(30, 110))


def sparks(rng, image, tones, ink, at):
    draw = ImageDraw.Draw(image)
    colour = shade(tones[0], 2)
    for _ in range(rng.integers(10, 120)):
        spot = rng.uniform(0, SIDE, 2)
        fill(draw, blob(rng, spot, 0.5 / np.sqrt(rng.uniform(0.02, 1)), 0.1), colour)


# Repeated names are drawn more often.
THINGS = [figure, figure, figure, hair, hair, hair, eye, eye, hatching, lettering,
          tone, building, foliage, foliage, sparks]


def drawing(seed):
    """One finished picture, drawn large and then reduced."""
    rng = np.random.default_rng(seed)
    tones = colours(rng)
    ink = shade(tones[0], rng.uniform(0, 0.35)) if rng.random() < 0.9 else (250, 250, 250)
    image = painted(rng, tones)
    if rng.random() < 0.35:
        leaves(rng, ImageDraw.Draw(image), tones, 4000, SIDE / 2, SIDE / 2 + 10)
    if rng.random() < 0.4:
        image = image.filter(ImageFilter.GaussianBlur(FINE * rng.uniform(0.5, 5)))
    for _ in range(rng.integers(8, 28)):
        thing = THINGS[rng.integers(len(THINGS))]
        thing(rng, image, [tones[i] for i in rng.permutation(len(tones))], ink, rng.uniform(0, SIDE, 2))
    if rng.random() < 0.2:  # light and brush texture over everything
        light = sum(noise(rng, c) - 0.5 for c in (4, 90, 200)) * rng.uniform(5, 25)
        image = Image.fromarray(np.clip(np.asarray(image) + light[..., None], 0, 255).astype(np.uint8))
    if rng.random() < 0.5:  # not every drawing is perfectly crisp
        image = image.filter(ImageFilter.GaussianBlur(FINE * rng.uniform(0.2, 0.8)))
    image = image.resize((SIDE, SIDE), [Image.BOX, Image.BICUBIC, Image.LANCZOS][rng.integers(3)])
    if rng.random() < 0.3:
        grain = rng.normal(0, rng.uniform(0.5, 4), (SIDE, SIDE, 1))
        image = Image.fromarray(np.clip(np.asarray(image) + grain, 0, 255).astype(np.uint8))
    return image


# Data.


def luma(image):
    return np.asarray(image, np.float32) @ LUMA / 255


def pairs(seed):
    """Shrink and encode one drawing as a streaming frame would be."""
    image, rng = drawing(seed), random.Random(seed)
    fixed = seed in CHECK
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        small, coded, decoded = (f"{tmp}/{n}" for n in ("s.png", "c.mkv", "d.png"))
        for a, b in SCALES:
            shrink = Image.BICUBIC if fixed else rng.choice([Image.BICUBIC, Image.LANCZOS, Image.BOX])
            image.resize((SIDE * a // b, SIDE * a // b), shrink).save(small)
            run = ["ffmpeg", "-y", "-loglevel", "error"]
            subprocess.run([*run, "-i", small, "-pix_fmt", "yuv420p", "-c:v", "libx264", "-threads", "1", "-tune",
                            "animation", "-crf", str(20 if fixed else rng.randint(14, 25)), coded], check=True)
            subprocess.run([*run, "-i", coded, "-frames:v", "1", decoded], check=True)
            out.append((luma(Image.open(decoded).convert("RGB")), luma(image)))
    return out


def collect(seeds):
    """Source and target stacks for each scale."""
    with multiprocessing.get_context("spawn").Pool() as pool:
        drawings = pool.map(pairs, seeds)
    return {s: tuple(np.stack(side) for side in zip(*(d[i] for d in drawings))) for i, s in enumerate(SCALES)}


def batch(data, scale, rng, count):
    a, b = scale
    xs, ys = [], []
    for _ in range(count):
        k = rng.integers(len(data[0]))
        x, y = data[0][k], data[1][k]
        # Patches start on a grid shared by both sizes.
        i, j = (int(rng.integers((n - SIZE) // a + 1)) * a for n in x.shape)
        n = SIZE * b // a
        px, py = x[i:i + SIZE, j:j + SIZE], y[i * b // a:i * b // a + n, j * b // a:j * b // a + n]
        turn, flip = rng.integers(4), rng.integers(2)
        px, py = np.rot90(px, turn), np.rot90(py, turn)
        if flip:
            px, py = px.T, py.T
        xs.append(px)
        ys.append(py)
    return np.stack(xs), np.stack(ys)


# Network. The same steps as the shaders.


def store(x):
    """An 8-bit texture: clamp and round, with a gradient that passes through."""
    kept = jnp.clip(x, 0, 1)
    soft = kept + 0.02 * (x - kept)
    return soft + jax.lax.stop_gradient(jnp.round(kept * 255) / 255 - soft)


def conv(x, layer):
    x = jnp.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
    return jax.lax.conv_general_dilated(x, layer["w"], (1, 1), "VALID",
                                        dimension_numbers=("NHWC", "HWIO", "NHWC")) + layer["b"]


def resample(x, size):
    """Bilinear sampling on both axes, as a texture unit does it."""
    for axis in (1, 2):
        at = (jnp.arange(size) + 0.5) * x.shape[axis] / size - 0.5
        i = jnp.floor(at).astype(int)
        shape = [1, 1, 1]
        shape[axis] = size
        lo = jnp.take(x, jnp.clip(i, 0, x.shape[axis] - 1), axis)
        hi = jnp.take(x, jnp.clip(i + 1, 0, x.shape[axis] - 1), axis)
        x = lo + (hi - lo) * (at - i).reshape(shape)
    return x


def double(net, x):
    h = x[..., None]
    for layer in net[:-1]:
        h = store(conv(h, layer))
    r = store(conv(h, net[-1])) - 128 / 255
    n, y, w, _ = r.shape
    r = r.reshape(n, y, w, 2, 2).transpose(0, 1, 3, 2, 4).reshape(n, y * 2, w * 2)
    return jnp.clip(resample(x, y * 2) + r, 0, 1)


def reach(y, pick, start):
    """Largest or smallest value within two pixels."""
    return jax.lax.reduce_window(y, start, pick, (1, 5, 5), (1, 1, 1), "SAME")


def loss(net, x, y):
    out = resample(double(net, x), y.shape[1])
    # Values past the reference's own neighbourhood would show as a halo.
    over = jax.nn.relu(out - reach(y, jax.lax.max, -jnp.inf)) + jax.nn.relu(reach(y, jax.lax.min, jnp.inf) - out)
    skip = EDGE * y.shape[1] // SIZE
    e, over = (v[:, skip:-skip, skip:-skip] for v in (out - y, over))
    return jnp.mean(jnp.sqrt(e * e + 1e-5)) + HALO * jnp.mean(over)


def begin(seed):
    rng = np.random.default_rng(seed)
    sizes = [1] + [WIDTH] * LAYERS + [4]
    net = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        last = i == LAYERS
        w = rng.normal(0, 0.02 if last else (0.9 / (9 * a)) ** 0.5, (3, 3, a, b))
        if not last:
            w -= w.mean((0, 1, 2)) * 0.8
        net.append({"w": jnp.asarray(w, jnp.float32), "b": jnp.full(b, 0.5 if last else 0.3, jnp.float32)})
    return net


@jax.jit
def step(net, m, v, t, x, y, rate):
    value, g = jax.value_and_grad(loss)(net, x, y)
    m = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
    v = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
    net = jax.tree.map(lambda p, a, b: p - rate * (a / (1 - 0.9**t)) / (jnp.sqrt(b / (1 - 0.999**t)) + 1e-8), net, m, v)
    return net, m, v, value


def fit(data, state, steps, rate, seed):
    rng = np.random.default_rng(seed)
    recent = []
    for _ in range(steps):
        net, m, v, t = state
        t += 1
        scale = SCALES[t % len(SCALES)]
        net, m, v, value = step(net, m, v, t, *batch(data[scale], scale, rng, BATCH), rate(t))
        state = net, m, v, t
        recent.append(value)
        if t % 1000 == 0:
            print(t, float(np.mean(recent[-1000:])), flush=True)
    return state, float(np.mean(recent[-500:]))


def train(data):
    # So few channels can start badly. Race several starts, then finish one.
    tries = []
    for seed in range(8):
        net = begin(seed)
        zero = jax.tree.map(jnp.zeros_like, net)
        tries.append(fit(data, (net, zero, zero, 0), 1000, lambda t: RATE * min(1, t / 100), 3))
    print([round(score, 5) for _, score in tries], flush=True)
    state = min(tries, key=lambda item: item[1])[0]
    last = 1000 + STEPS
    return fit(data, state, STEPS, lambda t: RATE * 0.5 * (1 + np.cos(np.pi * t / last)) + 1e-5, 4)[0][0]


def check(data, nets):
    """The measurements of tests/vision-quality.mjs, on drawings only."""
    print("scale    method        psnr   halo   edge")
    total = {}
    for (a, b), (x, y) in data.items():
        methods = {"native": resample(x, SIDE), "lanczos3": np.stack(
            [np.clip(Image.fromarray(v).resize((SIDE, SIDE), Image.LANCZOS), 0, 1) for v in x])}
        for name, net in nets.items():
            methods[name] = resample(double(net, x), SIDE)
        high, low = reach(y, jax.lax.max, -jnp.inf), reach(y, jax.lax.min, jnp.inf)
        inner = np.s_[:, 4:-4, 4:-4]
        near = (high - low > 24 / 255)[inner]
        slope = lambda v: jnp.hypot(*(jnp.gradient(v, axis=k) for k in (1, 2)))[inner] * 255
        rise = slope(y)
        for name, out in methods.items():
            error = jnp.mean((out - y)[inner] ** 2, (1, 2))
            over = jnp.maximum(0, jnp.maximum(out - high, low - out))[inner] * 255
            row = [float(jnp.mean(-10 * jnp.log10(error))), float(over[near].mean()),
                   float(slope(out)[rise > 12].sum() / rise[rise > 12].sum())]
            total.setdefault(name, []).append(row)
            print(f"{a}/{b:<6} {name:<12} {row[0]:6.2f} {row[1]:6.3f} {row[2]:6.3f}")
    for name, rows in total.items():
        print("all      {:<12} {:6.2f} {:6.3f} {:6.3f}".format(name, *np.mean(rows, 0)), flush=True)


def write(net, path):
    tidy = lambda values: np.round(np.asarray(values, float), 4).tolist()
    # [output][input][tap], taps in rows from the top left
    layers = [{"bias": tidy(l["b"]), "weight": tidy(l["w"].reshape(9, *l["w"].shape[2:]).transpose(2, 1, 0))}
              for l in net]
    Path(path).write_text(
        "// Generated by ultravision/train.py. Do not edit.\n"
        "// Each layer holds weight[output][input][tap] for a 3 x 3 kernel.\n"
        "// prettier-ignore\n"
        "export const layers: { bias: number[]; weight: number[][][] }[] = "
        + json.dumps(layers, separators=(",", ":")) + ";\n")


def main():
    if sys.argv[1] == "--show":
        sheet = Image.new("RGB", (SIDE * 4, SIDE * 3))
        for i in range(12):
            sheet.paste(drawing(i), (i % 4 * SIDE, i // 4 * SIDE))
        return sheet.save(sys.argv[2])
    net = train(collect(TRAIN))
    write(net, sys.argv[1])
    check(collect(CHECK), {"network": net})


if __name__ == "__main__":
    main()
