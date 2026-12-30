"""Vectorised operators, theory checks and a natural-image evaluation (NumPy, Pillow).

python3 -m src.evaluation theory
python3 -m src.evaluation images DIR   # every image in DIR, one variant per artwork
"""
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

KAPPA, EPS, TAU = 4., .01, .1


def ghost(x):
    """Affine extension by one sample at both ends of the last axis."""
    return np.concatenate([2*x[..., :1]-x[..., 1:2], x, 2*x[..., -1:]-x[..., -2:-1]], -1)


def interleave(x, mid):
    out = np.empty(x.shape[:-1] + (2*x.shape[-1]-1,))
    out[..., ::2], out[..., 1::2] = x, mid
    return out


def linear(x):
    return interleave(x, (x[..., :-1]+x[..., 1:])/2)


def cubic(x):
    z = ghost(x)
    a, b, c, d = z[..., :-3], z[..., 1:-2], z[..., 2:-1], z[..., 3:]
    return interleave(x, (-a+9*b+9*c-d)/16)


def bar(x, kappa=KAPPA):
    z = ghost(x)
    a, b, c, d = z[..., :-3], z[..., 1:-2], z[..., 2:-1], z[..., 3:]
    lin, cub = (b+c)/2, (-a+9*b+9*c-d)/16
    w = 1/(1+kappa*(abs(a-2*b+c)+abs(b-2*c+d)))
    return interleave(x, np.clip(lin+w*(cub-lin), np.minimum(b, c), np.maximum(b, c)))


def lanczos3(x):
    t = np.arange(6)-2.5
    h = np.sinc(t)*np.sinc(t/3)
    h /= h.sum()
    z = np.pad(x, [(0, 0)]*(x.ndim-1)+[(2, 3)], mode="reflect")
    n = x.shape[-1]-1
    return interleave(x, sum(h[k]*z[..., k:k+n] for k in range(6)))


def separable(x, op):
    return op(op(x).T).T


def corners(x):
    return x[:-1, :-1], x[:-1, 1:], x[1:, :-1], x[1:, 1:]


def center(x, eps=EPS):
    a, b, c, d = corners(x)
    u, v = abs(a-d), abs(b-c)
    return ((v+eps)*(a+d)/2+(u+eps)*(b+c)/2)/(u+v+2*eps)


def directional(x):
    out = separable(x, bar)
    out[1::2, 1::2] = center(x)
    return out


def graph_energy(x):
    p = np.pad(x, 1, mode="edge")
    n, m = x.shape
    w = np.stack([np.stack([p[j:j+n-1, i:i+m-1] for i in range(4)]) for j in range(4)])
    lap = np.zeros_like(w)
    dy, dx = w[:-1]-w[1:], w[:, :-1]-w[:, 1:]
    lap[:-1] += dy; lap[1:] -= dy
    lap[:, :-1] += dx; lap[:, 1:] -= dx
    top = 8*math.cos(math.pi/8)**2
    z = w-w.mean((0, 1))
    return (lap**2).sum((0, 1))/(top**2*(z**2).sum((0, 1))+1e-12)


def gated(x, beta=0., tau=TAU):
    out = separable(x, bar)
    a, b, c, d = corners(x)
    r = abs(a-b-c+d)
    w = r/(r+tau)
    if beta:
        w = w*np.exp(-beta*graph_energy(x))
    out[1::2, 1::2] += w*(center(x)-out[1::2, 1::2])
    return out


METHODS = {"bilinear": lambda x: separable(x, linear), "cubic": lambda x: separable(x, cubic),
           "lanczos3": lambda x: separable(x, lanczos3), "bar": lambda x: separable(x, bar),
           "directional": directional, "hybrid": gated, "graph_gated": lambda x: gated(x, 3.)}


def blur(x, sigma):
    r = math.ceil(4*sigma)
    h = np.exp(-.5*(np.arange(-r, r+1)/sigma)**2)
    h /= h.sum()
    for _ in range(2):
        z = np.pad(x, [(0, 0), (r, r)], mode="reflect")
        x = sum(h[k]*z[:, k:k+x.shape[1]] for k in range(2*r+1)).T
    return x


def ssim(a, b):
    f = lambda z: blur(z, 1.5)
    ma, mb = f(a), f(b)
    va, vb, cab = f(a*a)-ma*ma, f(b*b)-mb*mb, f(a*b)-ma*mb
    return float((((2*ma*mb+1e-4)*(2*cab+9e-4))/((ma*ma+mb*mb+1e-4)*(va+vb+9e-4))).mean())


def score(truth, pred):
    t, p = truth[8:-8, 8:-8], pred[8:-8, 8:-8]
    over = np.maximum(p-1, 0)+np.maximum(-p, 0)
    return {"psnr": float(-10*math.log10(((t-p)**2).mean())), "ssim": ssim(t, p),
            "out_of_range": float((over > 1e-12).mean())}


def images(folder):
    from PIL import Image
    files = {}
    for path in sorted(Path(folder).iterdir()):
        if path.is_symlink() or path.suffix.lower() not in (".png", ".jpg", ".webp"):
            continue
        # One variant per artwork: strip the light/dark suffix, keep the last (Light) entry.
        files[re.sub(r"[-_](Very_Dark|Dark|Light|Dimmed|light|dark)(?=[_.])", "", path.stem+".")] = path
    out = {}
    for path in files.values():
        rgb = np.asarray(Image.open(path).convert("RGB"), float)/255
        y = rgb @ [.2126, .7152, .0722]
        n, m = y.shape[0]//2, y.shape[1]//2
        y = (y[:2*n:2, :2*m:2]+y[1:2*n:2, :2*m:2]+y[:2*n:2, 1:2*m:2]+y[1:2*n:2, 1:2*m:2])/4
        j, i = (n-1025)//2, (m-1025)//2
        truth = y[j:j+1025, i:i+1025]
        entry = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for mode, source in (("point", truth), ("gaussian", blur(truth, .8))):
            low = source[::2, ::2]
            entry[mode] = {k: score(truth, f(low)) for k, f in METHODS.items()}
        out[path.name] = entry
    rng = np.random.default_rng(0)
    summary = {}
    for mode in ("point", "gaussian"):
        table = {k: np.array([[e[mode][k][q] for q in ("psnr", "ssim", "out_of_range")]
                              for e in out.values()]) for k in METHODS}
        summary[mode] = {}
        for k, v in table.items():
            diff = (v-table["bar"])[:, 0]
            boot = diff[rng.integers(0, len(diff), (10000, len(diff)))].mean(1)
            summary[mode][k] = {"psnr": v[:, 0].mean(), "ssim": v[:, 1].mean(), "out_of_range": v[:, 2].mean(),
                                "delta_psnr_vs_bar": diff.mean(), "ci95": list(np.quantile(boot, [.025, .975])),
                                "wins_vs_bar": int((diff > 0).sum())}
    return {"count": len(out), "summary": summary, "images": out}


def path_laplacian(n):
    a = np.diag(np.ones(n-1), 1)
    a = a+a.T
    return np.diag(a.sum(0))-a


def theory():
    from src import boundary, hybrid as ref_hybrid, nonperiodic, directional as ref_directional, temporal
    out = {}
    rng = np.random.default_rng(1)
    x = rng.random((9, 11))
    out["agreement_with_reference"] = {
        "bar": float(abs(METHODS["bar"](x)-np.array(boundary.separable(x.tolist(), boundary.corrected))).max()),
        "directional": float(abs(directional(x)-np.array(ref_directional.reconstruct(x.tolist()))).max()),
        "hybrid": float(abs(gated(x)-np.array(ref_hybrid.hybrid(x.tolist()))).max()),
        "graph_gated": float(abs(gated(x, 3.)-np.array(
            nonperiodic.frequency(x.tolist(), 3, energy_fn=nonperiodic.energy))).max())}
    # Interior midpoint order of accuracy, away from and across a critical point.
    orders = {}
    for name, f, lo, hi in (("monotone", np.sin, -.7, .7), ("critical_point", np.cos, -.7, .8)):
        orders[name] = {}
        for method, op in (("linear", linear), ("cubic", cubic), ("bar", bar)):
            errors = []
            for n in (16, 32, 64, 128, 256, 512):
                g = np.linspace(lo, hi, n+1)
                fine = np.linspace(lo, hi, 2*n+1)
                errors.append(float(abs(op(f(g))-f(fine))[3:-3].max()))
            orders[name][method] = {"errors": errors, "order": [math.log2(a/b) for a, b in zip(errors, errors[1:])]}
    out["order"] = orders
    # Bound of the fourth-order theorem for sin: M2=max|sin''|, M4=max|sin''''| on [-.7,.7].
    m = math.sin(.7)
    out["order_bound"] = [(1.4/n)**4*(KAPPA*m*m/4+3*m/128) for n in (16, 32, 64, 128, 256, 512)]
    # Path-graph spectrum and gate extremes on 4x4 patches.
    lap = np.kron(path_laplacian(4), np.eye(4))+np.kron(np.eye(4), path_laplacian(4))
    val, vec = np.linalg.eigh(lap)
    formula = sorted(4*math.sin(math.pi*k/8)**2+4*math.sin(math.pi*l/8)**2 for k in range(4) for l in range(4))
    out["spectrum"] = {"max_eigenvalue_error": float(abs(val-formula).max()), "lambda_2": float(val[1]),
                       "lambda_max": float(val[-1]), "energy_min": float((val[1]/val[-1])**2),
                       "energy_top_eigenvector": nonperiodic.energy(vec[:, -1].reshape(4, 4).tolist()),
                       "energy_fiedler": nonperiodic.energy(vec[:, 1].reshape(4, 4).tolist())}
    # Singular values of the periodic linear and cubic midpoint prolongations.
    n = 64
    shift = np.roll(np.eye(n), 1, 1)
    sv = {}
    for name, mid in (("linear", (np.eye(n)+shift)/2),
                      ("cubic", (-shift.T+9*np.eye(n)+9*shift-shift@shift)/16)):
        s = np.linalg.svd(np.vstack([np.eye(n), mid]), compute_uv=False)
        sv[name] = [float(s.min()), float(s.max())]
    out["prolongation_singular_values"] = sv
    # Transient variance of constant-weight recursive averaging against the measured benchmark.
    a, T = .8, 20
    q = (1-a)/(1+a)
    mean = q+(1-q)*sum(a**(2*t) for t in range(T))/T
    b = temporal.benchmark()["static"]
    out["ema_variance"] = {"predicted_ratio": mean, "measured_ratio": b["ema"]/b["current"]}
    return out


if __name__ == "__main__":
    print(json.dumps(theory() if sys.argv[1] == "theory" else images(sys.argv[2]), indent=1))
