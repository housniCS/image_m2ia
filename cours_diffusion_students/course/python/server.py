#!/usr/bin/env python3
"""
Local course server: serves the slides (slides/ folder) AND runs the Python code of the demos
when a button is clicked in the slideshow.

    python python/server.py                # then open http://localhost:8000
    python python/server.py --port 8080 --device cpu

Standard library + torch only (no Flask). Images are returned as uint8 28x28,
base64-encoded, and drawn on <canvas> elements by slides/deck.js.

API (GET, JSON responses):
    /api/status
    /api/generate?model=iadb_d&n=6&T=32&seed=1&schedule=uniform&solver=euler
    /api/steps_compare?model=iadb_d&Ts=1,2,4,8,16,32&n=6&seed=1
    /api/forward?idx=0&T=16&seed=1
    /api/step?model=iadb_d&idx=0&alpha=0.4&dalpha=0.2&seed=1
    /api/features?model=iadb_d&idx=0&alpha=0.5&seed=1&k=6
    /api/denoise?model=iadb_d&idx=0&alpha0=0.5&T=16&seed=1
    /api/trajectories?model=iadb_d&n=120&T=48&seed=1
    /api/ae_restore?model=dae&idx=0&n=8&sigma=0.5&seed=1
    /api/loss_profile?model=iadb_d&n=256&K=24&seed=1
    /api/eta_compare?model=iadb_d&etas=0,0.5,1&Ts=4,16,64&n=4&seed=1&nseed=1
    /api/cfg?cls=7&ws=0,1,3,6&n=8&T=32&seed=1
    /api/interp?a=0&b=1&steps=9
    /api/evaluate?model=iadb_d&n=1000&T=32&seed=1&eta=0     (model=real: held-out real images, the reference floor)
    /api/spectra?models=gan,iadb_d,latent_iadb,vae&n=1000
    /api/detect?models=gan,iadb_d,latent_iadb,vae&n=500
    /api/treering?radius=5&attack=none&strength=0.1&n=200&seed=1
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import mimetypes
import threading
import traceback
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
import torch.nn.functional as F

from common import (CKPT_DIR, ROOT, as_digit, quantize, available_checkpoints, blend, estimates, frechet_distance, get_device,
                    invert_ode, load_checkpoint, load_mnist, precision_recall, residual, roc_auc, sample, to_uint8,
                    treering_distance, treering_embed, treering_key)

SLIDES = ROOT / "slides"
LOCK = threading.Lock()  # one computation at a time (shared CPU/GPU)
STATE: dict = dict(device=None, models={}, test=None, basis=None, ref_feats={}, det={}, tr={})


# --------------------------------------------------------------------------- #
#  Utilities
# --------------------------------------------------------------------------- #
def enc(t: torch.Tensor) -> str:
    return base64.b64encode(t.contiguous().cpu().numpy().tobytes()).decode()


def get_model(name: str):
    if name not in STATE["models"]:
        if not (CKPT_DIR / f"{name}.pt").exists():
            raise ValueError(f"Missing checkpoint: {name}. Run: python python/train.py --models {name}")
        STATE["models"][name] = load_checkpoint(name, STATE["device"])
    return STATE["models"][name]


def test_data():
    if STATE["test"] is None:
        x, y = load_mnist(train=False, limit=2000)
        STATE["test"] = (x.to(STATE["device"]), y)
    return STATE["test"]


def noise(shape, seed):
    g = torch.Generator().manual_seed(int(seed))
    return torch.randn(*shape, generator=g).to(STATE["device"])


def noise_gen(seed):
    """Generator for the noise injected DURING stochastic sampling (independent of the starting-noise seed)."""
    dev = STATE["device"]
    return torch.Generator(device=dev if dev.type in ("cuda", "cpu") else "cpu").manual_seed(int(seed))


def arg(p, key, default, cast=str):
    return cast(p[key][0]) if key in p else default


def frames28(traj):  # [K,B,1,32,32] -> uint8 [K,B,28,28]
    return to_uint8(traj).squeeze(2)


# --------------------------------------------------------------------------- #
#  API endpoints
# --------------------------------------------------------------------------- #
def api_status(p):
    out = []
    for name in available_checkpoints():
        _, cfg, _ = get_model(name)
        out.append(dict(name=name, kind=cfg["kind"], variant=cfg.get("variant")))
    return dict(device=str(STATE["device"]), checkpoints=out)


def run_sampler(name, n, T, seed, schedule, solver, alpha_start=0.0, x_init=None, eta=0.0, nseed=0):
    """Generates with any kind of model; returns (frames [K,n,28,28], x1hat or None, alphas)."""
    net, cfg, extra = get_model(name)
    kind = cfg["kind"]
    if kind in ("iadb", "reflow"):
        z = noise((n, 1, 32, 32), seed) if x_init is None else x_init
        traj, x1h, alphas = sample(net, cfg["variant"], z, T, schedule, solver, alpha_start, eta=eta,
                                   noise_gen=noise_gen(nseed))
        return frames28(traj), (frames28(x1h) if len(x1h) else None), alphas
    if kind == "latent_iadb":
        ae, _, _ = get_model(cfg["ae_name"])
        D = cfg["latent_dim"]
        mean, std = extra["z_mean"].to(STATE["device"]), extra["z_std"].to(STATE["device"])
        traj, x1h, alphas = sample(net, "d", noise((n, D), seed), T, schedule, solver, eta=eta, noise_gen=noise_gen(nseed))

        def dec(t):  # [K,n,D] -> uint8 [K,n,28,28]
            K = t.shape[0]
            img = ae.decode((t.reshape(K * n, D) * std + mean))
            return to_uint8(img).reshape(K, n, 28, 28)

        return dec(traj), dec(x1h), alphas
    if kind in ("ae", "vae"):  # direct sampling: no iteration
        D = cfg["latent_dim"]
        eps = noise((n, D), seed)
        if kind == "vae":
            z = eps
        else:  # AE: fit a Gaussian to the training codes (the "naive" solution)
            cov = extra["z_cov"].to(STATE["device"]) + 1e-5 * torch.eye(D, device=STATE["device"])
            z = extra["z_mean"].to(STATE["device"]) + eps @ torch.linalg.cholesky(cov).T
        return to_uint8(net.decode(z)).unsqueeze(0), None, [1.0]
    if kind == "gan":
        z = noise((n, cfg.get("zdim", 64)), seed)
        return to_uint8(net(z)).unsqueeze(0), None, [1.0]
    raise ValueError(f"This model ({kind}) does not generate images from noise.")


def api_generate(p):
    name = arg(p, "model", "iadb_d")
    n = min(arg(p, "n", 6, int), 32)
    T = min(max(arg(p, "T", 32, int), 1), 512)
    frames, x1h, alphas = run_sampler(name, n, T, arg(p, "seed", 0, int), arg(p, "schedule", "uniform"),
                                      arg(p, "solver", "euler"), eta=arg(p, "eta", 0.0, float),
                                      nseed=arg(p, "nseed", 0, int))
    return dict(model=name, n=n, T=len(alphas) - 1, alphas=alphas, nframes=frames.shape[0], frames=enc(frames),
                x1hat=enc(x1h) if x1h is not None else None, h=28, w=28)


def api_steps_compare(p):
    name = arg(p, "model", "iadb_d")
    Ts = [min(max(int(t), 1), 512) for t in arg(p, "Ts", "1,2,4,8,16,32,64", str).split(",")]
    n, seed = min(arg(p, "n", 6, int), 16), arg(p, "seed", 0, int)
    rows = []
    for T in Ts:  # same noise for every T: only the number of steps is compared
        fr, _, _ = run_sampler(name, n, T, seed, arg(p, "schedule", "uniform"), arg(p, "solver", "euler"))
        rows.append(fr[-1])
    return dict(model=name, Ts=Ts, n=n, imgs=enc(torch.stack(rows)), h=28, w=28)


def api_forward(p):
    """Noising process: x_α = (1-α) x0 + α x1, α from 0 (noise) to 1 (image), displayed the other way round."""
    x, _ = test_data()
    idx, T = arg(p, "idx", 0, int) % len(x), min(arg(p, "T", 16, int), 256)
    x1 = x[idx:idx + 1]
    x0 = noise((1, 1, 32, 32), arg(p, "seed", 0, int))
    alphas = [t / T for t in range(T + 1)]
    fr = torch.stack([blend(x0, x1, torch.tensor([a], device=x.device)) for a in alphas])
    return dict(T=T, alphas=alphas, nframes=T + 1, frames=enc(frames28(fr)), n=1, h=28, w=28)


def api_step(p):
    """One noising then denoising step, seen from the inside (one step of algorithm 4)."""
    name = arg(p, "model", "iadb_d")
    net, cfg, _ = get_model(name)
    x, _ = test_data()
    idx = arg(p, "idx", 0, int) % len(x)
    a, da = arg(p, "alpha", 0.4, float), arg(p, "dalpha", 0.2, float)
    a2 = min(1.0, a + da)
    x1 = x[idx:idx + 1]
    x0 = noise((1, 1, 32, 32), arg(p, "seed", 0, int))
    at = torch.tensor([a], device=x.device)
    xa = blend(x0, x1, at)
    with torch.no_grad():
        x0b, x1b = estimates(cfg["variant"], net(xa, at), xa, at)
    xn = (1 - a2) * x0b + a2 * x1b  # = x_α + Δα (x̄1 - x̄0): one Euler step
    img = lambda t: enc(to_uint8(t).reshape(28, 28))
    return dict(alpha=a, alpha_next=a2, h=28, w=28, x1=img(x1), x0=img(x0), xa=img(xa), x1bar=img(x1b),
                x0bar=img(x0b), xnext=img(xn), xnext_true=img(blend(x0, x1, torch.tensor([a2], device=x.device))))


def api_features(p):
    """What the U-Net sees inside: a few feature maps at each level, for one noisy digit, + the first-layer filters."""
    name = arg(p, "model", "iadb_d")
    net, cfg, _ = get_model(name)
    if not hasattr(net, "d1"):
        raise ValueError(f"{name} is not a U-Net")
    x, _ = test_data()
    idx = arg(p, "idx", 0, int) % len(x)
    a = arg(p, "alpha", 0.5, float)
    k = arg(p, "k", 6, int)
    x1 = x[idx:idx + 1]
    x0 = noise((1, 1, 32, 32), arg(p, "seed", 0, int))
    at = torch.tensor([a], device=x.device)
    xa = blend(x0, x1, at)
    acts = {}
    layers = [("d1", "encoder 32×32"), ("d2", "encoder 16×16"), ("m2", "bottleneck 8×8"), ("u2", "decoder 16×16"),
              ("u1", "decoder 32×32")]
    hooks = [getattr(net, n).register_forward_hook(lambda m, i, o, n=n: acts.__setitem__(n, o[0])) for n, _ in layers]
    try:
        out = net(xa, at)
    finally:
        for hk in hooks:
            hk.remove()
    _, x1b = estimates(cfg["variant"], out, xa, at)
    levels = []
    for n, title in layers:
        f = acts[n]  # [C,H,W]
        order = f.flatten(1).std(1).argsort(descending=True)[:k]  # the most active channels
        g = f[order]
        lo, hi = g.flatten(1).amin(1)[:, None, None], g.flatten(1).amax(1)[:, None, None]
        u8 = ((g - lo) / (hi - lo + 1e-8) * 255).round().byte()
        levels.append(dict(name=n, title=title, channels=int(f.shape[0]), h=int(f.shape[1]), w=int(f.shape[2]),
                           maps=enc(u8)))
    w = net.inc.weight[:, 0]  # [C,3,3] first-layer filters
    wm = w.abs().flatten(1).amax(1)[:, None, None] + 1e-8
    filt = ((w / wm + 1) * 127.5).round().byte()  # grey = 0, white = positive, black = negative
    img = lambda t: enc(to_uint8(t).reshape(28, 28))
    return dict(alpha=a, xa=img(xa), x1=img(x1), x1bar=img(x1b), levels=levels, filters=enc(filt),
                nfilters=int(w.shape[0]), params=sum(q.numel() for q in net.parameters()))


def api_denoise(p):
    """Noises a real image down to α0, then denoises it iteratively up to α=1."""
    name = arg(p, "model", "iadb_d")
    net, cfg, _ = get_model(name)
    x, _ = test_data()
    idx = arg(p, "idx", 0, int) % len(x)
    a0 = min(max(arg(p, "alpha0", 0.5, float), 0.0), 0.98)
    T = min(max(arg(p, "T", 16, int), 1), 512)
    x1 = x[idx:idx + 1]
    x0 = noise((1, 1, 32, 32), arg(p, "seed", 0, int))
    xa = blend(x0, x1, torch.tensor([a0], device=x.device))
    fr, x1h, alphas = run_sampler(name, 1, T, 0, arg(p, "schedule", "uniform"), arg(p, "solver", "euler"), a0, xa)
    return dict(T=T, n=1, alphas=alphas, nframes=T + 1, frames=enc(fr), x1hat=enc(x1h), original=enc(to_uint8(x1)),
                h=28, w=28)


def basis():
    """2D projection, the 'pseudo-space of images': axis 1 = direction noise -> mean image, axis 2 = 1st principal component."""
    if STATE["basis"] is None:
        x, y = load_mnist(train=True, limit=10000)
        X = x.flatten(1)
        m = X.mean(0)
        e1 = m / m.norm()
        Xc = X - m
        Xr = Xc - (Xc @ e1)[:, None] * e1[None]
        _, vecs = torch.linalg.eigh(Xr.T @ Xr / (len(X) - 1))
        e2 = vecs[:, -1]
        means = torch.stack([X[y == c].mean(0) for c in range(10)])
        STATE["basis"] = (e1.to(STATE["device"]), e2.to(STATE["device"]), means.to(STATE["device"]), X[:300])
    return STATE["basis"]


def api_trajectories(p):
    name = arg(p, "model", "iadb_d")
    net, cfg, _ = get_model(name)
    if cfg["kind"] not in ("iadb", "reflow"):
        raise ValueError("Trajectories: pixel models only (iadb_*).")
    n, T = min(arg(p, "n", 120, int), 400), min(arg(p, "T", 48, int), 256)
    e1, e2, means, data = basis()
    z = noise((n, 1, 32, 32), arg(p, "seed", 0, int))
    traj, _, _ = sample(net, cfg["variant"], z, T, arg(p, "schedule", "uniform"), arg(p, "solver", "euler"))
    flat = traj.flatten(2)  # [T+1, n, 1024]
    proj = torch.stack([flat @ e1, flat @ e2], -1).permute(1, 0, 2)  # [n, T+1, 2]
    cls = torch.cdist(flat[-1], means).argmin(1)
    d2 = data.to(STATE["device"])
    dproj = torch.stack([d2 @ e1, d2 @ e2], -1)
    nproj = torch.stack([torch.randn(300, 1024, device=STATE["device"]) @ e1,
                         torch.randn(300, 1024, device=STATE["device"]) @ e2], -1)
    r = lambda t: [[round(v, 2) for v in row] for row in t.tolist()]
    return dict(n=n, T=T, traj=[r(t) for t in proj], cls=cls.tolist(), data=r(dproj), noise=r(nproj))


def api_ae_restore(p):
    name = arg(p, "model", "dae")
    net, cfg, _ = get_model(name)
    x, _ = test_data()
    n, i0 = min(arg(p, "n", 8, int), 16), arg(p, "idx", 0, int) % (len(x) - 16)
    xs = x[i0:i0 + n]
    noisy = xs + arg(p, "sigma", 0.5, float) * noise(xs.shape, arg(p, "seed", 0, int))
    with torch.no_grad():
        rec = net(noisy)[0]
    sq = lambda t: to_uint8(t).reshape(n, 28, 28)
    return dict(n=n, h=28, w=28, orig=enc(sq(xs)), noisy=enc(sq(noisy)), recon=enc(sq(rec)))


def api_loss_profile(p):
    """
    Test loss as a function of α: for K bins of α, mix n held-out images with fresh noise and measure the
    per-pixel MSE of the network's estimates. Every variant is first converted to (x̄0, x̄1), so the curves are
    comparable across variants:  mse_v = |(x̄1 - x̄0) - (x1 - x0)|²,  mse_x1 = |x̄1 - x1|²,  mse_x0 = |x̄0 - x0|².
    """
    name = arg(p, "model", "iadb_d")
    net, cfg, _ = get_model(name)
    if cfg["kind"] not in ("iadb", "reflow"):
        raise ValueError("Loss profile: pixel models only (iadb_*).")
    x, _ = test_data()
    n, K = min(arg(p, "n", 256, int), len(x)), min(max(arg(p, "K", 24, int), 2), 64)
    x1 = x[:n]
    x0 = noise(x1.shape, arg(p, "seed", 1, int))
    alphas = [(k + 0.5) / K for k in range(K)]
    out = dict(mse_v=[], mse_x1=[], mse_x0=[])
    for a in alphas:
        at = torch.full((n,), a, device=x.device)
        xa = blend(x0, x1, at)
        x0b, x1b = estimates(cfg["variant"], net(xa, at), xa, at)
        out["mse_v"].append(((x1b - x0b) - (x1 - x0)).pow(2).mean().item())
        out["mse_x1"].append((x1b - x1).pow(2).mean().item())
        out["mse_x0"].append((x0b - x0).pow(2).mean().item())
    return dict(model=name, alphas=alphas, n=n, **out)


def api_eta_compare(p):
    """Same starting noise; rows = η (0 = ODE / DDIM, 1 = DDPM-like), columns = number of steps T."""
    name = arg(p, "model", "iadb_d")
    etas = [min(max(float(e), 0.0), 1.0) for e in arg(p, "etas", "0,0.5,1").split(",")]
    Ts = [min(max(int(t), 1), 512) for t in arg(p, "Ts", "4,16,64").split(",")]
    n, seed, nseed = min(arg(p, "n", 4, int), 12), arg(p, "seed", 0, int), arg(p, "nseed", 0, int)
    rows = []
    for e in etas:
        for T in Ts:
            fr, _, _ = run_sampler(name, n, T, seed, "uniform", "euler", eta=e, nseed=nseed)
            rows.append(fr[-1])
    return dict(model=name, etas=etas, Ts=Ts, n=n, imgs=enc(torch.stack(rows)), h=28, w=28)


def classify(x32):
    """Predicted class of [B,1,32,32] images, or None if the evaluation classifier is not trained."""
    if not (CKPT_DIR / "clf.pt").exists():
        return None
    clf, _, _ = get_model("clf")
    return clf(x32.clamp(-1, 1)).argmax(1)


def api_cfg(p):
    """Classifier-free guidance: same noise for every row, one row per guidance weight w."""
    name = arg(p, "model", "iadb_d_cond")
    net, cfg, _ = get_model(name)
    if not cfg.get("num_classes"):
        raise ValueError(f"{name} is not a conditional model (train iadb_d_cond).")
    cls = min(max(arg(p, "cls", 7, int), 0), 9)
    ws = [min(max(float(w), 0.0), 20.0) for w in arg(p, "ws", "0,1,3,6").split(",")]
    n, T, seed = min(arg(p, "n", 8, int), 16), min(max(arg(p, "T", 32, int), 1), 256), arg(p, "seed", 0, int)
    z = noise((n, 1, 32, 32), seed)
    y = torch.full((n,), cls, device=z.device, dtype=torch.long)
    rows, acc = [], []
    for w in ws:
        traj, _, _ = sample(net, cfg["variant"], z, T, y=y, w=w, keep_traj=False)
        rows.append(to_uint8(traj[-1]).reshape(n, 28, 28))
        pred = classify(traj[-1])
        acc.append(None if pred is None else (pred == cls).float().mean().item())
    return dict(model=name, cls=cls, ws=ws, n=n, acc=acc, imgs=enc(torch.stack(rows)), h=28, w=28)


def api_interp(p):
    """Interpolation between two test digits: in pixel space, in the AE latent space, in the VAE latent space."""
    x, _ = test_data()
    ia, ib = arg(p, "a", 0, int) % len(x), arg(p, "b", 1, int) % len(x)
    K = min(max(arg(p, "steps", 9, int), 3), 15)
    ts = torch.linspace(0, 1, K, device=x.device)
    xa, xb = x[ia:ia + 1], x[ib:ib + 1]
    rows, names = [blend(xa.expand(K, -1, -1, -1), xb.expand(K, -1, -1, -1), ts)], ["pixels"]
    for m in ("ae", "vae"):
        if (CKPT_DIR / f"{m}.pt").exists():
            net, _, _ = get_model(m)
            za, zb = net.encode(xa)[0], net.encode(xb)[0]
            rows.append(net.decode((1 - ts)[:, None] * za + ts[:, None] * zb))
            names.append(m)
    imgs = torch.stack([to_uint8(r).reshape(K, 28, 28) for r in rows])
    return dict(K=K, rows=names, imgs=enc(imgs), h=28, w=28)


def final_samples(name, n, T, seed, eta=0.0, bs=250):
    """n final samples [n,1,32,32] in [-1,1] (no trajectory kept), by batches; name='real' -> held-out real images."""
    if name == "real":  # other held-out test images, disjoint from the reference: the floor
        return eval_split()[1][:n].to(STATE["device"])
    net, cfg, extra = get_model(name)
    kind, out = cfg["kind"], []
    for i in range(0, n, bs):
        m, s = min(bs, n - i), seed * 1000 + i
        if kind in ("iadb", "reflow"):
            traj, _, _ = sample(net, cfg["variant"], noise((m, 1, 32, 32), s), T, eta=eta, noise_gen=noise_gen(s),
                                keep_traj=False)
            out.append(traj[-1])
        elif kind == "latent_iadb":
            ae, _, _ = get_model(cfg["ae_name"])
            mean, std = extra["z_mean"].to(STATE["device"]), extra["z_std"].to(STATE["device"])
            traj, _, _ = sample(net, "d", noise((m, cfg["latent_dim"]), s), T, eta=eta, noise_gen=noise_gen(s),
                                keep_traj=False)
            out.append(ae.decode(traj[-1] * std + mean))
        elif kind in ("ae", "vae"):
            D, eps = cfg["latent_dim"], noise((m, cfg["latent_dim"]), s)
            if kind == "vae":
                z = eps
            else:
                cov = extra["z_cov"].to(STATE["device"]) + 1e-5 * torch.eye(D, device=STATE["device"])
                z = extra["z_mean"].to(STATE["device"]) + eps @ torch.linalg.cholesky(cov).T
            out.append(net.decode(z))
        elif kind == "gan":
            out.append(net(noise((m, cfg.get("zdim", 64)), s)))
        else:
            raise ValueError(f"{name} is not a generator.")
    return torch.cat(out).clamp(-1, 1)


def eval_split():
    """Test set shuffled with a fixed seed (its two halves come from different writers), split into
    (reference images, other real images)."""
    if "split" not in STATE:
        x, _ = load_mnist(train=False)
        x = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(0))]
        STATE["split"] = (x[:5000], x[5000:])
    return STATE["split"]


def api_evaluate(p):
    """
    FID / precision / recall / class histogram of a generator, in the feature space of the MNIST classifier
    ('FID-MNIST': same formula as FID, the Inception network replaced by our classifier). Reference: n test images.
    The values depend on n (the estimator is biased): only compare numbers measured with the same n.
    """
    if not (CKPT_DIR / "clf.pt").exists():
        raise ValueError("Missing evaluation classifier. Run: python python/train.py --models clf")
    clf, _, _ = get_model("clf")
    name = arg(p, "model", "iadb_d")
    n, T = min(max(arg(p, "n", 1000, int), 100), 2000), min(max(arg(p, "T", 32, int), 1), 256)
    if n not in STATE["ref_feats"]:
        STATE["ref_feats"][n] = clf.features(eval_split()[0][:n].to(STATE["device"]))
    real = STATE["ref_feats"][n]
    x = final_samples(name, n, T, arg(p, "seed", 0, int), arg(p, "eta", 0.0, float))
    feats = torch.cat([clf.features(x[i:i + 500]) for i in range(0, n, 500)])
    pred = torch.cat([clf.head(feats[i:i + 500]).argmax(1) for i in range(0, n, 500)])
    hist = torch.bincount(pred, minlength=10).float() / n
    prec, rec = precision_recall(real, feats)
    return dict(model=name, n=n, T=T, fid=frechet_distance(real, feats), precision=prec, recall=rec,
                hist=hist.tolist(), examples=enc(to_uint8(x[:12]).reshape(-1, 28, 28)), h=28, w=28)


# --------------------------------------------------------------------------- #
#  Detection of generated images
# --------------------------------------------------------------------------- #
def det_set(name, n):
    """n images of a source in the common 'digit' format (8-bit, black border), cached. Fakes use seeds never seen by
    the trained detector; real = held-out test images."""
    key = (name, n)
    if key not in STATE["det"]:
        if name == "real":
            x = eval_split()[1][:n].to(STATE["device"])
        else:
            x = as_digit(final_samples(name, n, 32, 4242))
        STATE["det"][key] = x
    return STATE["det"][key]


def log_power(r):
    """Mean power spectrum of residuals [B,1,28,28] -> log [28,28]."""
    return torch.fft.fft2(r).abs().pow(2).mean(0)[0].clamp(min=1e-10).log()


def spectral_scores(r_fit_fake, r_fit_real, r_test):
    """Spectral fingerprint detector: project each image's log power spectrum on log(P_fake / P_real) (fitted on other images)."""
    w = log_power(r_fit_fake) - log_power(r_fit_real)
    return (torch.fft.fft2(r_test).abs().pow(2)[:, 0].clamp(min=1e-10).log() * w).flatten(1).sum(1)


def fingerprint_scores(r_fit_fake, r_fit_real, r_test):
    """Marra et al. (2019): fingerprint = average residual; score = normalised correlation with (fp_fake - fp_real)."""
    fp = r_fit_fake.mean(0) - r_fit_real.mean(0)
    return (r_test * fp).flatten(1).sum(1) / (r_test.flatten(1).norm(dim=1) + 1e-8)


def disk_cached(deps):
    """Cache the JSON result on disk (checkpoints/cache/), invalidated when one of the checkpoints it uses changes.
    deps(p) -> list of checkpoint names the result depends on."""
    return lambda fn: _disk_cached(fn, deps)


def _disk_cached(fn, deps):
    def wrapper(p):
        files = [CKPT_DIR / f"{m}.pt" for m in deps(p)]
        stamp = max((f.stat().st_mtime for f in files if f.exists()), default=0)
        key = fn.__name__ + "_" + "_".join(f"{k}={p[k][0]}" for k in sorted(p))
        path = CKPT_DIR / "cache" / (key.replace("/", "-").replace(",", "+") + ".json")
        if path.exists() and path.stat().st_mtime > stamp:
            return json.loads(path.read_text())
        out = fn(p)
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(out))
        return out
    wrapper.__name__ = fn.__name__
    return wrapper


_models = lambda p: [m for m in arg(p, "models", "gan,iadb_d,latent_iadb,vae").split(",") if m]


@disk_cached(lambda p: _models(p) + ["ae"])
def api_spectra(p):
    """Per source: log power-spectrum ratio of the noise residuals w.r.t. real images, fingerprint, residual examples,
    and the AUC of the two residual detectors (fitted on the first half, tested on the second half)."""
    models = [m for m in arg(p, "models", "gan,iadb_d,latent_iadb,vae").split(",") if m]
    n = min(max(arg(p, "n", 1000, int), 200), 2000)
    real = residual(det_set("real", 2 * n))
    rr_fit, rr_test = real[:n], real[n:]
    out = []
    for m in models:
        x = det_set(m, 2 * n)
        rf = residual(x)
        ratio = torch.fft.fftshift(log_power(rf) - log_power(real))
        fp = rf[:n].mean(0)[0] - rr_fit.mean(0)[0]
        a_spec = roc_auc(spectral_scores(rf[:n], rr_fit, rf[n:]), spectral_scores(rf[:n], rr_fit, rr_test))
        a_fp = roc_auc(fingerprint_scores(rf[:n], rr_fit, rf[n:]), fingerprint_scores(rf[:n], rr_fit, rr_test))
        out.append(dict(model=m, ratio=ratio.flatten().tolist(), fingerprint=fp.flatten().tolist(),
                        resid=rf[:6, 0].flatten().tolist(), imgs=enc(to_uint8(x[:6]).reshape(-1, 28, 28)),
                        auc_spectral=a_spec, auc_fingerprint=a_fp))
    return dict(n=n, size=28, sources=out, real_resid=real[:6, 0].flatten().tolist(),
                real_imgs=enc(to_uint8(det_set("real", 2 * n)[:6]).reshape(-1, 28, 28)))


@disk_cached(lambda p: _models(p) + ["ae", "iadb_d", "det_gan"])
def api_detect(p):
    """AUC of 4 detectors x generators. Cached: the first call takes a while (generation + ODE inversions)."""
    models = [m for m in arg(p, "models", "gan,iadb_d,latent_iadb,vae").split(",") if m]
    n = min(max(arg(p, "n", 500, int), 100), 1000)
    flow, _, _ = get_model("iadb_d")
    ae, _, _ = get_model("ae")
    cnn = get_model("det_gan")[0] if (CKPT_DIR / "det_gan.pt").exists() else None

    def scores(x):
        z = torch.cat([invert_ode(flow, x[i:i + 250]) for i in range(0, len(x), 250)])
        rec = torch.cat([(ae(x[i:i + 500])[0] - x[i:i + 500]).pow(2).flatten(1).mean(1) for i in range(0, len(x), 500)])
        return dict(cnn=None if cnn is None else cnn(x), aeroblade=-rec, inversion=z.pow(2).flatten(1).mean(1))

    real = det_set("real", 2 * n)
    s_real = scores(real[n:])
    rr = residual(real)
    rows = {k: {} for k in ("cnn", "spectral", "aeroblade", "inversion")}
    for m in models:
        x = det_set(m, 2 * n)
        s = scores(x[n:])
        for k in ("cnn", "aeroblade", "inversion"):
            rows[k][m] = None if s[k] is None else roc_auc(s[k], s_real[k])
        rf = residual(x)
        rows["spectral"][m] = roc_auc(spectral_scores(rf[:n], rr[:n], rf[n:]), spectral_scores(rf[:n], rr[:n], rr[n:]))
    return dict(n=n, models=models, auc=rows)


def api_treering(p):
    """Tree-Ring watermark on the deterministic model iadb_d: key in the Fourier transform of the starting noise,
    detection by ODE inversion. n watermarked + n clean images; optional attack before detection."""
    net, _, _ = get_model("iadb_d")
    band = arg(p, "band", "3-8")
    lo, hi = (min(max(int(v), 1), 15) for v in band.split("-"))
    kind = "rings" if arg(p, "key", "rand") == "rings" else "rand"
    n, seed = min(max(arg(p, "n", 200, int), 50), 500), arg(p, "seed", 2, int)
    attack, strength = arg(p, "attack", "none"), min(max(arg(p, "strength", 0.1, float), 0.0), 1.0)
    mask, key = treering_key(lo, hi, 1000 + seed, STATE["device"], kind)
    ck = (lo, hi, kind, n, seed)
    if ck not in STATE["tr"]:
        STATE["tr"].clear()
        z_wm = treering_embed(noise((n, 1, 32, 32), seed), mask, key)
        z_cl = noise((n, 1, 32, 32), seed + 7919)
        gen = lambda z: torch.cat([sample(net, "d", z[i:i + 250], 32, solver="midpoint", keep_traj=False)[0][-1]
                                   for i in range(0, n, 250)])
        STATE["tr"][ck] = (z_wm, quantize(gen(z_wm)), quantize(gen(z_cl)))  # saved as 8-bit images
    z_wm, x_wm, x_cl = STATE["tr"][ck]

    def attacked(x):
        if attack == "noise":  # additive Gaussian noise, std = strength
            x = x + strength * noise(x.shape, 99)
        elif attack == "blur":  # box blur, size 1 + 2k
            k = 1 + 2 * round(strength * 3)
            x = F.avg_pool2d(F.pad(x, (k // 2,) * 4, mode="replicate"), k, 1)
        elif attack == "shift":  # translation by max(1, round(strength * 4)) pixels
            k = max(1, round(strength * 4))
            x = torch.roll(x, shifts=(k, k), dims=(2, 3))
        elif attack == "crop":  # keep the 28x28 centre, pad back with black: a 2-pixel crop
            x = as_digit(x)
        elif attack == "regen":  # regeneration attack: re-noise to α0 = 1 - strength, then denoise with the model
            a0 = 1 - max(strength, 0.05)
            xa = blend(noise(x.shape, 98), x, torch.full((x.shape[0],), a0, device=x.device))
            x = sample(net, "d", xa, 16, alpha_start=a0, keep_traj=False)[0][-1]
        return quantize(x)

    a_wm, a_cl = attacked(x_wm), attacked(x_cl)
    inv = lambda x: torch.cat([invert_ode(net, x[i:i + 250]) for i in range(0, n, 250)])
    zi_wm, zi_cl = inv(a_wm), inv(a_cl)
    d_wm, d_cl = treering_distance(zi_wm, mask, key), treering_distance(zi_cl, mask, key)
    spec = lambda z: torch.fft.fftshift(torch.fft.fft2(z).abs().mean(0)[0]).flatten().tolist()
    keyimg = torch.fft.fftshift(torch.where(mask, key.real, torch.zeros_like(key.real))).flatten().tolist()
    six = lambda x: enc(to_uint8(x[:6]).reshape(-1, 28, 28))
    hist = lambda x: (None if classify(x) is None else torch.bincount(classify(x), minlength=10).tolist())
    return dict(n=n, band=[lo, hi], key_kind=kind, fixed=float(mask.float().mean()), attack=attack, strength=strength,
                auc=roc_auc(-d_wm, -d_cl), hist_wm=hist(x_wm), hist_cl=hist(x_cl),
                d_wm=d_wm.tolist(), d_cl=d_cl.tolist(), key=keyimg, spec_z0=spec(z_wm), spec_wm=spec(zi_wm),
                spec_cl=spec(zi_cl), wm=six(a_wm), cl=six(a_cl), h=28, w=28)


ROUTES = dict(features=api_features, spectra=api_spectra, detect=api_detect, treering=api_treering, eta_compare=api_eta_compare, cfg=api_cfg, interp=api_interp, evaluate=api_evaluate, status=api_status, generate=api_generate, steps_compare=api_steps_compare, forward=api_forward,
              step=api_step, denoise=api_denoise, trajectories=api_trajectories, ae_restore=api_ae_restore,
              loss_profile=api_loss_profile)


# --------------------------------------------------------------------------- #
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *a):
        print("  ", self.address_string(), fmt % a)

    def _send(self, code, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        if url.path.startswith("/api/"):
            route = ROUTES.get(url.path[5:])
            if route is None:
                return self._send(404, b'{"error":"unknown route"}', "application/json")
            try:
                with LOCK, torch.no_grad():
                    out = route(urllib.parse.parse_qs(url.query))
                return self._send(200, json.dumps(out).encode(), "application/json")
            except Exception as e:  # send the error to the UI instead of crashing
                traceback.print_exc()
                return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
        rel = urllib.parse.unquote(url.path).lstrip("/") or "index.html"
        f = (SLIDES / rel).resolve()
        if SLIDES.resolve() not in f.parents and f != SLIDES.resolve() or not f.is_file():
            return self._send(404, b"not found", "text/plain")
        ctype = mimetypes.guess_type(str(f))[0] or "application/octet-stream"
        if f.suffix in (".js", ".mjs"):
            ctype = "text/javascript"
        self._send(200, f.read_bytes(), ctype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--open", action="store_true", help="open the browser")
    ap.add_argument("--warm", action="store_true",
                    help="precompute the slow detection results (part 11) before class; they are cached on disk")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # logs appear immediately, even when not run in a terminal
    STATE["device"] = get_device(args.device)
    ck = available_checkpoints()
    print(f"device: {STATE['device']}")
    print(f"checkpoints found ({len(ck)}): {', '.join(ck) or 'NONE -> run python python/train.py'}")
    url = f"http://localhost:{args.port}"
    def warm():  # precompute the 2D projection (and load MNIST test) so that the first clicks are fast
        try:
            with LOCK, torch.no_grad():
                basis(); test_data()
            if args.warm:  # one lock per step: the slides stay usable in between
                print("warm-up: detection results of part 11 (a few minutes, cached on disk)...")
                for fn, q in ((api_spectra, {"models": ["gan,iadb_d,latent_iadb,vae"], "n": ["1000"]}),
                              (api_detect, {"models": ["gan,iadb_d,latent_iadb,vae"], "n": ["500"]})):
                    with LOCK, torch.no_grad():
                        fn(q)
                print("warm-up done")
        except Exception as e:
            print("warm-up failed:", e)
    threading.Thread(target=warm, daemon=True).start()
    print(f"course: {url}   (Ctrl+C to stop)")
    if args.open:
        webbrowser.open(url)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
