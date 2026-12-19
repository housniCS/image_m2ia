#!/usr/bin/env python3
"""
Trains and exports all the models used during the course (MNIST).

    python python/train.py --list                         # list of models
    python python/train.py --preset quick                 # everything, very short (check that it runs)
    python python/train.py --preset full                  # everything, "course" training (run it beforehand!)
    python python/train.py --models iadb_d iadb_b --epochs 30
    python python/train.py --models gan --device cpu

The (EMA) weights are exported to checkpoints/<name>.pt with their configuration;
server.py reloads them automatically. Every epoch rewrites the checkpoint and a
preview checkpoints/<name>_samples.png: training can be interrupted at any time.
"""
from __future__ import annotations

import argparse
import copy
import time

import torch
import torch.nn.functional as F
from torchvision.utils import save_image

from common import (CKPT_DIR, EMA, OUT_CHANNELS, AutoEncoder, Classifier, Detector, Discriminator, Generator, LatentNet,
                    UNet, as_digit, blend, crop, get_device, load_checkpoint, load_mnist, sample, save_checkpoint,
                    target_for)

# --------------------------------------------------------------------------- #
#  Model catalogue
# --------------------------------------------------------------------------- #
MODELS = {
    # --- IADB diffusion on MNIST (U-Net): the 4 variants of Table 1 of the paper ---
    "iadb_d": dict(kind="iadb", variant="d", desc="IADB variant (d): predicts x1-x0 (recommended, = flow matching)"),
    "iadb_b": dict(kind="iadb", variant="b", desc="IADB variant (b): predicts x0 = the noise (DDIM equivalent / ε-prediction)"),
    "iadb_c": dict(kind="iadb", variant="c", desc="IADB variant (c): predicts x1 = the denoised image (DDPM x0-prediction)"),
    "iadb_a": dict(kind="iadb", variant="a", desc="IADB variant (a): predicts (x0, x1), the naive unstable version"),
    # --- Ablation: the network does not receive α ---
    "iadb_d_notime": dict(kind="iadb", variant="d", use_time=False, desc="Variant (d) WITHOUT conditioning on α"),
    # --- Rectified flow: re-train on (noise, generated image) pairs to straighten the trajectories ---
    "iadb_d_reflow": dict(kind="reflow", variant="d", source="iadb_d", desc="Reflow (rectified flow) starting from iadb_d"),
    # --- Class-conditional model, trained with label dropout -> classifier-free guidance ---
    "iadb_d_cond": dict(kind="iadb", variant="d", num_classes=10, desc="Variant (d) conditioned on the digit class (CFG, 10% unconditional)"),
    # --- Auto-encoders ---
    "ae": dict(kind="ae", desc="Auto-encoder (latent 16)"),
    "dae": dict(kind="dae", desc="Denoising auto-encoder (restoring noisy images)"),
    "vae": dict(kind="vae", desc="VAE (latent 16, regularised: we can sample N(0,I))"),
    # --- Latent diffusion ---
    "latent_iadb": dict(kind="latent_iadb", variant="d", ae_name="ae", desc="IADB in the latent space of the auto-encoder"),
    # --- GAN ---
    "gan": dict(kind="gan", desc="Minimal DCGAN (to compare / show instability)"),
    # --- Evaluation only (not a generator) ---
    "clf": dict(kind="clf", desc="MNIST classifier: features for FID / precision / recall, class histogram"),
    # --- Detection of generated images: supervised detector trained on real vs GAN images ONLY ---
    "det_gan": dict(kind="det", source="gan", desc="Real/fake CNN detector trained on GAN images only (generalisation test)"),
}
# training order (dependencies first)
ORDER = ["iadb_d", "iadb_b", "iadb_c", "iadb_a", "iadb_d_notime", "iadb_d_reflow", "iadb_d_cond",
         "ae", "dae", "vae", "latent_iadb", "gan", "clf", "det_gan"]

PRESETS = {
    "quick": dict(unet_epochs=2, ae_epochs=3, latent_epochs=15, gan_epochs=3, reflow_pairs=2000, reflow_epochs=1, clf_epochs=1, det_epochs=1),
    "full": dict(unet_epochs=40, ae_epochs=20, latent_epochs=100, gan_epochs=25, reflow_pairs=30000, reflow_epochs=10, clf_epochs=4, det_epochs=4),
}


# --------------------------------------------------------------------------- #
#  Utilities
# --------------------------------------------------------------------------- #
def log(name, msg):
    print(f"[{name}] {msg}", flush=True)


def save_grid(name, imgs, nrow=8):
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    save_image((crop(imgs).clamp(-1, 1) + 1) / 2, CKPT_DIR / f"{name}_samples.png", nrow=nrow, padding=1)


def with_weights(net, state):
    m = copy.deepcopy(net)
    m.load_state_dict(state)
    return m.eval()


def batches(n, bs, device):
    perm = torch.randperm(n, device=device)
    for i in range(n // bs):
        yield perm[i * bs:(i + 1) * bs]


def make_opt(net, lr):
    return torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.999))


# --------------------------------------------------------------------------- #
#  Trainers
# --------------------------------------------------------------------------- #
def fit_flow(name, net, data, variant, epochs, bs, lr, device, config, extra=None, pairs=None, sampler=None,
             labels=None, p_uncond=0.1):
    """
    IADB training loop (Algorithm 3 of the paper).
      - draw x0 ~ N(0,I), x1 ~ data, α ~ U[0,1]
      - x_α = (1-α) x0 + α x1
      - minimise || D(x_α, α) - target ||²   with the target depending on the variant
    The minimiser of this ℓ² loss is the posterior mean E[target | x_α] (never 0: its floor is the posterior variance).
    `pairs=(x0s, x1s)`: if given (reflow), x0 and x1 are drawn from these coupled pairs instead of independently.
    `labels`: if given (conditional model), the network also receives the class, replaced by the "null" class with
    probability p_uncond: ONE network learns both the conditional and the unconditional velocity (classifier-free guidance).
    """
    opt, ema = make_opt(net, lr), EMA(net)
    n = data.shape[0] if pairs is None else pairs[0].shape[0]
    t0, step = time.time(), 0
    for ep in range(epochs):
        net.train()
        run = 0.0
        for k, idx in enumerate(batches(n, bs, device)):
            if pairs is None:
                x1 = data[idx]
                x0 = torch.randn_like(x1)
            else:
                x0, x1 = pairs[0][idx], pairs[1][idx]
            a = torch.rand(x1.shape[0], device=device)
            xa = blend(x0, x1, a)
            if labels is None:
                pred = net(xa, a)
            else:
                y = labels[idx]
                drop = torch.rand(y.shape[0], device=device) < p_uncond
                pred = net(xa, a, torch.where(drop, torch.full_like(y, net.num_classes), y))
            loss = F.mse_loss(pred, target_for(variant, x0, x1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            ema.update(net)
            run += loss.item()
            step += 1
            if step % 100 == 0:
                log(name, f"ep. {ep + 1}/{epochs}  step {step}  loss {run / (k + 1):.4f}  ({time.time() - t0:.0f}s)")
        save_checkpoint(name, config, ema.state_dict(), extra)
        if sampler is not None:
            sampler(with_weights(net, ema.state_dict()))
        log(name, f"epoch {ep + 1}/{epochs} done, mean loss {run / max(1, n // bs):.4f} -> checkpoint written")


def train_iadb(name, cfg, data, args, p, device):
    variant, use_time, ncls = cfg["variant"], cfg.get("use_time", True), cfg.get("num_classes", 0)
    net = UNet(OUT_CHANNELS[variant], args.base, use_time=use_time, num_classes=ncls).to(device)
    config = dict(kind="iadb", variant=variant, base=args.base, use_time=use_time, num_classes=ncls)

    def preview(m):
        z = torch.randn(64, 1, 32, 32, device=device)
        if ncls:  # one column per class (rows of 8: classes 0..7 then 8, 9, ...), guidance w = 3
            y = torch.arange(64, device=device) % 10
            traj, _, _ = sample(m, variant, z, T=32, y=y, w=3.0)
        else:
            traj, _, _ = sample(m, variant, z, T=32)
        save_grid(name, traj[-1])

    epochs = args.epochs or p["unet_epochs"]
    fit_flow(name, net, data, variant, epochs, args.batch_size, args.lr, device, config, sampler=preview,
             labels=args.labels if ncls else None)


def train_reflow(name, cfg, data, args, p, device):
    """Rectified flow: generate (x0, ODE(x0)) pairs with the source model, then re-train on them."""
    src, _, _ = load_checkpoint(cfg["source"], device)
    n = p["reflow_pairs"]
    log(name, f"generating {n} pairs (noise -> image) with {cfg['source']} (T=32, midpoint)...")
    x0s, x1s = [], []
    for i in range(0, n, 500):
        z = torch.randn(min(500, n - i), 1, 32, 32, device=device)
        traj, _, _ = sample(src, cfg["variant"], z, T=32, solver="midpoint")
        x0s.append(z)
        x1s.append(traj[-1].clamp(-1, 1))
    pairs = (torch.cat(x0s), torch.cat(x1s))
    net = copy.deepcopy(src).train()  # start from the weights of the source model
    config = dict(kind="reflow", variant=cfg["variant"], base=args.base, source=cfg["source"])

    def preview(m):
        z = torch.randn(64, 1, 32, 32, device=device)
        traj, _, _ = sample(m, cfg["variant"], z, T=4)
        save_grid(name, traj[-1])

    fit_flow(name, net, None, cfg["variant"], p["reflow_epochs"] if not args.epochs else args.epochs,
             args.batch_size, args.lr * 0.5, device, config, pairs=pairs, sampler=preview)


def train_ae(name, cfg, data, args, p, device):
    kind = cfg["kind"]
    ae = AutoEncoder(args.latent_dim, variational=(kind == "vae")).to(device)
    opt = make_opt(ae, args.lr * 2)
    epochs = args.epochs or p["ae_epochs"]
    n, t0, step = data.shape[0], time.time(), 0
    for ep in range(epochs):
        ae.train()
        for idx in batches(n, args.batch_size, device):
            x = data[idx]
            if kind == "dae":  # corrupt the input (random σ) but reconstruct the CLEAN image
                sigma = torch.empty(x.shape[0], 1, 1, 1, device=device).uniform_(0.1, 1.0)
                inp = x + sigma * torch.randn_like(x)
            else:
                inp = x
            rec, mu, logvar = ae(inp)
            if kind == "vae":
                sse = F.mse_loss(rec, x, reduction="none").flatten(1).sum(1).mean()
                kl = (-0.5 * (1 + logvar - mu**2 - logvar.exp()).sum(1)).mean()
                loss = 2.0 * sse + args.vae_beta * kl
            else:
                loss = F.mse_loss(rec, x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % 100 == 0:
                log(name, f"ep. {ep + 1}/{epochs}  step {step}  loss {loss.item():.4f}  ({time.time() - t0:.0f}s)")
        # latent statistics (to sample "naively" in the latent space of an AE)
        ae.eval()
        with torch.no_grad():
            z = torch.cat([ae.encode(data[i:i + 2000])[0] for i in range(0, n, 2000)])
            zc = z - z.mean(0)
            extra = dict(z_mean=z.mean(0).cpu(), z_cov=(zc.T @ zc / (len(z) - 1)).cpu())
            save_grid(name + "_recon", torch.cat([data[:32], ae(data[:32])[0].clamp(-1, 1)]), nrow=16)
        config = dict(kind=kind, latent_dim=args.latent_dim)
        save_checkpoint(name, config, {k: v.cpu() for k, v in ae.state_dict().items()}, extra)
        log(name, f"epoch {ep + 1}/{epochs} done -> checkpoint written")


def train_latent(name, cfg, data, args, p, device):
    """Latent diffusion: train IADB (variant d) on the z codes of the auto-encoder, not on pixels."""
    ae, ae_cfg, _ = load_checkpoint(cfg["ae_name"], device)
    with torch.no_grad():
        z = torch.cat([ae.encode(data[i:i + 2000])[0] for i in range(0, data.shape[0], 2000)])
    mean, std = z.mean(0), z.std(0) + 1e-6
    zs = (z - mean) / std  # standardised latents: same scale as the N(0,I) noise
    net = LatentNet(ae_cfg["latent_dim"]).to(device)
    config = dict(kind="latent_iadb", variant="d", latent_dim=ae_cfg["latent_dim"], ae_name=cfg["ae_name"])
    extra = dict(z_mean=mean.cpu(), z_std=std.cpu())

    def preview(m):
        z0 = torch.randn(64, ae_cfg["latent_dim"], device=device)
        traj, _, _ = sample(m, "d", z0, T=32)
        with torch.no_grad():
            save_grid(name, ae.decode(traj[-1] * std + mean))

    fit_flow(name, net, zs, "d", args.epochs or p["latent_epochs"], args.batch_size, args.lr, device, config,
             extra=extra, sampler=preview)


def train_gan(name, cfg, data, args, p, device):
    zdim = 64
    G, D = Generator(zdim).to(device), Discriminator().to(device)
    oG = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999))
    oD = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999))
    epochs = args.epochs or p["gan_epochs"]
    n, t0, step = data.shape[0], time.time(), 0
    for ep in range(epochs):
        G.train()
        for idx in batches(n, args.batch_size, device):
            real = data[idx]
            fake = G(torch.randn(real.shape[0], zdim, device=device))
            # discriminator: tell real from fake
            lossD = F.softplus(-D(real)).mean() + F.softplus(D(fake.detach())).mean()
            oD.zero_grad(set_to_none=True)
            lossD.backward()
            oD.step()
            # generator: fool the discriminator
            lossG = F.softplus(-D(fake)).mean()
            oG.zero_grad(set_to_none=True)
            lossG.backward()
            oG.step()
            step += 1
            if step % 100 == 0:
                log(name, f"ep. {ep + 1}/{epochs}  step {step}  D {lossD.item():.3f}  G {lossG.item():.3f}  ({time.time() - t0:.0f}s)")
        G.eval()
        with torch.no_grad():
            save_grid(name, G(torch.randn(64, zdim, device=device)))
        save_checkpoint(name, dict(kind="gan", zdim=zdim), {k: v.cpu() for k, v in G.state_dict().items()})
        log(name, f"epoch {ep + 1}/{epochs} done -> checkpoint written")


def train_clf(name, cfg, data, args, p, device):
    """Plain supervised classifier, used only as a feature extractor to evaluate the generators."""
    net = Classifier().to(device)
    opt = make_opt(net, 1e-3)
    epochs = args.epochs or p["clf_epochs"]
    n, step = data.shape[0], 0
    test, ytest = load_mnist(train=False, device=device, limit=2000)
    for ep in range(epochs):
        net.train()
        for idx in batches(n, args.batch_size, device):
            x = data[idx] + 0.05 * torch.randn_like(data[idx])  # light noise: more robust features
            loss = F.cross_entropy(net(x), args.labels[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % 100 == 0:
                log(name, f"ep. {ep + 1}/{epochs}  step {step}  loss {loss.item():.4f}")
        net.eval()
        with torch.no_grad():
            acc = (net(test).argmax(1) == ytest).float().mean().item()
        save_checkpoint(name, dict(kind="clf"), {k: v.cpu() for k, v in net.state_dict().items()}, dict(test_acc=acc))
        log(name, f"epoch {ep + 1}/{epochs} done, test accuracy {acc:.4f} -> checkpoint written")


def train_det(name, cfg, data, args, p, device):
    """Binary real/fake classifier. Fakes come from ONE generator (cfg['source']); every image is put in the same format
    (8-bit, black border) so that the detector cannot use these trivial shortcuts."""
    G, gcfg, _ = load_checkpoint(cfg["source"], device)
    n = min(data.shape[0], 30000)
    with torch.no_grad():
        fakes = torch.cat([as_digit(G(torch.randn(500, gcfg.get("zdim", 64), device=device))) for _ in range(n // 500)])
    reals = data[:n]
    net = Detector().to(device)
    opt = make_opt(net, 1e-3)
    epochs, step, bs = args.epochs or p["det_epochs"], 0, args.batch_size // 2
    for ep in range(epochs):
        net.train()
        for idx in batches(n, bs, device):
            x = torch.cat([reals[idx], fakes[idx]])
            y = torch.cat([torch.zeros(len(idx)), torch.ones(len(idx))]).to(device)
            loss = F.binary_cross_entropy_with_logits(net(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % 100 == 0:
                log(name, f"ep. {ep + 1}/{epochs}  step {step}  loss {loss.item():.4f}")
        save_checkpoint(name, dict(kind="det", source=cfg["source"]), {k: v.cpu() for k, v in net.state_dict().items()})
        log(name, f"epoch {ep + 1}/{epochs} done -> checkpoint written")


TRAINERS = dict(det=train_det, clf=train_clf, iadb=train_iadb, reflow=train_reflow, ae=train_ae, dae=train_ae, vae=train_ae,
                latent_iadb=train_latent, gan=train_gan)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["all"], help="model names or 'all' (see --list)")
    ap.add_argument("--preset", choices=list(PRESETS), default="full")
    ap.add_argument("--epochs", type=int, default=None, help="override the number of epochs (for all models)")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--base", type=int, default=32, help="base width of the U-Net (32: ~1.2 M parameters)")
    ap.add_argument("--latent-dim", type=int, default=16)
    ap.add_argument("--vae-beta", type=float, default=1.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N images (quick tests)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        for k in ORDER:
            print(f"{k:16s} {MODELS[k]['desc']}")
        return
    names = ORDER if "all" in args.models else [m for m in ORDER if m in args.models]
    unknown = set(args.models) - set(ORDER) - {"all"}
    if unknown:
        raise SystemExit(f"unknown models: {sorted(unknown)} (see --list)")

    torch.manual_seed(args.seed)
    device = get_device(args.device)
    print(f"device: {device}   preset: {args.preset}   models: {names}")
    data, args.labels = load_mnist(train=True, device=device, limit=args.limit)
    print(f"data: {tuple(data.shape)}")
    p = PRESETS[args.preset]
    for name in names:
        cfg = MODELS[name]
        log(name, f"=== {cfg['desc']} ===")
        TRAINERS[cfg["kind"]](name, cfg, data, args, p, device)
    print("done. Start the course:  python python/server.py")


if __name__ == "__main__":
    main()
