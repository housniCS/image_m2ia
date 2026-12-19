"""
Provided code for the practical session "Diffusion models with α-(de)blending" (nothing to write here).

    data        load_mnist, real_images
    network     UNet (small U-Net conditioned on α, optionally on the class), EMA
    files       save_model, load_model, load_pretrained
    generators  generate(name, n, T) for the pretrained models of the lecture ("iadb_d", "gan", "vae")
    sampling    sample_stochastic (Part 3.3)
    metrics     features, predict_class, fid  (Part 2)
    display     show, show_rows, plot_curves

Convention (lecture and paper): x0 ~ N(0, I) is the noise (α = 0), x1 is a digit (α = 1),
x_α = (1 - α) x0 + α x1, and the network predicts x1 - x0.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("TP_DATA", HERE / "data"))
PRETRAINED_DIR = HERE / "pretrained"


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = get_device()


# --------------------------------------------------------------------------- #
#  Data
# --------------------------------------------------------------------------- #
def load_mnist(train: bool = True, device=DEVICE):
    """MNIST digits as [N,1,32,32] tensors in [-1, 1] (28x28 padded with black), and their labels."""
    from torchvision import datasets

    ds = datasets.MNIST(DATA_DIR, train=train, download=True)
    x = ds.data.float() / 127.5 - 1.0
    x = F.pad(x[:, None], (2, 2, 2, 2), value=-1.0)
    return x.to(device), ds.targets.to(device)


_REAL = {}


def real_images(n: int, device=DEVICE, other: bool = False) -> torch.Tensor:
    """n held-out test digits (shuffled with a fixed seed), never used for training: the REFERENCE set of the metrics.
    other=True: n other test digits, disjoint from the reference (to measure real vs real)."""
    if "x" not in _REAL:
        x, _ = load_mnist(train=False, device="cpu")
        _REAL["x"] = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(0))]
    start = 5000 if other else 0
    return _REAL["x"][start:start + min(n, 5000)].to(device)


# --------------------------------------------------------------------------- #
#  Network: small U-Net conditioned on α (same architecture as in the lecture)
# --------------------------------------------------------------------------- #
def timestep_embedding(a: torch.Tensor, dim: int, scale: float = 1000.0) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=a.device) / half)
    args = (a * scale)[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, tdim: int):
        super().__init__()
        self.n1 = nn.GroupNorm(8, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout)
        self.n2 = nn.GroupNorm(8, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, t):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t(t)[:, :, None, None]  # α (and the class) injected in every block
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    """D(x_α, α) -> 32x32 image (the direction x1 - x0). base=16: 0.34 M parameters, base=32: 1.2 M.
    num_classes > 0: also conditioned on the class y (index num_classes = "no class", for guidance)."""

    def __init__(self, out_ch: int = 1, base: int = 16, tdim: int = 128, use_time: bool = True, num_classes: int = 0):
        super().__init__()
        c1, c2, c3 = base, base * 2, base * 4
        self.tdim, self.use_time, self.num_classes = tdim, use_time, num_classes
        self.temb = nn.Sequential(nn.Linear(tdim, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.cemb = nn.Embedding(num_classes + 1, tdim) if num_classes else None
        self.inc = nn.Conv2d(1, c1, 3, padding=1)
        self.d1 = ResBlock(c1, c1, tdim)
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.d2 = ResBlock(c2, c2, tdim)
        self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.m1 = ResBlock(c3, c3, tdim)
        self.m2 = ResBlock(c3, c3, tdim)
        self.up2 = nn.ConvTranspose2d(c3, c2, 4, stride=2, padding=1)
        self.u2 = ResBlock(c2 * 2, c2, tdim)
        self.up1 = nn.ConvTranspose2d(c2, c1, 4, stride=2, padding=1)
        self.u1 = ResBlock(c1 * 2, c1, tdim)
        self.out = nn.Sequential(nn.GroupNorm(8, c1), nn.SiLU(), nn.Conv2d(c1, out_ch, 3, padding=1))

    def forward(self, x, a, y=None):
        """x: [B,1,32,32], a: [B] levels α in [0,1], y: [B] classes or None."""
        if self.use_time:
            t = self.temb(timestep_embedding(a, self.tdim))
        else:
            t = torch.zeros(x.shape[0], self.tdim, device=x.device)
        if self.cemb is not None:
            if y is None:
                y = torch.full((x.shape[0],), self.num_classes, device=x.device, dtype=torch.long)
            t = t + self.cemb(y)
        h0 = self.d1(self.inc(x), t)
        h1 = self.d2(self.down1(h0), t)
        h = self.m2(self.m1(self.down2(h1), t), t)
        h = self.u2(torch.cat([self.up2(h), h1], 1), t)
        h = self.u1(torch.cat([self.up1(h), h0], 1), t)
        return self.out(h)


class EMA:
    """Exponential moving average of the weights: the averaged weights give clearly better samples."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay, self.n = decay, 0
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1 - d)
            else:
                self.shadow[k].copy_(v)

    def state_dict(self):
        return {k: v.cpu() for k, v in self.shadow.items()}


# --------------------------------------------------------------------------- #
#  Files
# --------------------------------------------------------------------------- #
def save_model(ema: EMA, net: UNet, path, extra: dict | None = None):
    """Saves the EMA weights and what is needed to rebuild the network."""
    config = dict(kind="iadb", variant="d", base=net.inc.out_channels, num_classes=net.num_classes)
    torch.save(dict(config=config, state=ema.state_dict(), extra=extra or {}), path)


def load_model(path, device=DEVICE) -> UNet:
    """Loads a model saved by save_model (your model_a.pt / model_b.pt) or a pretrained diffusion model."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    net = UNet(1, cfg.get("base", 32), use_time=cfg.get("use_time", True), num_classes=cfg.get("num_classes", 0))
    net.load_state_dict(ck["state"])
    return net.to(device).eval()


# ---- other pretrained models of the lecture (only used through generate / features) ----
class _AutoEncoder(nn.Module):
    def __init__(self, latent_dim=16, variational=False, base=32):
        super().__init__()
        c1, c2, c3 = base, base * 2, base * 4
        self.latent_dim, self.variational, self.c3 = latent_dim, variational, c3
        self.enc = nn.Sequential(nn.Conv2d(1, c1, 4, 2, 1), nn.SiLU(), nn.Conv2d(c1, c2, 4, 2, 1), nn.SiLU(),
                                 nn.Conv2d(c2, c3, 4, 2, 1), nn.SiLU(), nn.Flatten())
        self.fc_mu = nn.Linear(c3 * 16, latent_dim)
        self.fc_logvar = nn.Linear(c3 * 16, latent_dim) if variational else None
        self.fc_dec = nn.Linear(latent_dim, c3 * 16)
        self.dec = nn.Sequential(nn.SiLU(), nn.ConvTranspose2d(c3, c2, 4, 2, 1), nn.SiLU(),
                                 nn.ConvTranspose2d(c2, c1, 4, 2, 1), nn.SiLU(), nn.ConvTranspose2d(c1, 1, 4, 2, 1), nn.Tanh())

    def decode(self, z):
        return self.dec(self.fc_dec(z).view(-1, self.c3, 4, 4))


class _Generator(nn.Module):
    def __init__(self, zdim=64, base=64):
        super().__init__()
        self.zdim, self.base = zdim, base
        self.fc = nn.Linear(zdim, base * 2 * 16)
        self.net = nn.Sequential(
            nn.BatchNorm2d(base * 2), nn.ReLU(),
            nn.ConvTranspose2d(base * 2, base, 4, 2, 1), nn.BatchNorm2d(base), nn.ReLU(),
            nn.ConvTranspose2d(base, base // 2, 4, 2, 1), nn.BatchNorm2d(base // 2), nn.ReLU(),
            nn.ConvTranspose2d(base // 2, 1, 4, 2, 1), nn.Tanh())

    def forward(self, z):
        return self.net(self.fc(z).view(-1, self.base * 2, 4, 4))


class _Classifier(nn.Module):
    def __init__(self, base=32, feat=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, base, 3, padding=1), nn.SiLU(), nn.Conv2d(base, base, 3, padding=1), nn.SiLU(), nn.MaxPool2d(2),
            nn.Conv2d(base, 2 * base, 3, padding=1), nn.SiLU(), nn.Conv2d(2 * base, 2 * base, 3, padding=1), nn.SiLU(),
            nn.MaxPool2d(2), nn.Conv2d(2 * base, 4 * base, 3, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4 * base, feat), nn.SiLU())
        self.head = nn.Linear(feat, 10)


_PRE = {}


def load_pretrained(name: str, device=DEVICE):
    """'iadb_d' (the lecture's diffusion model, 40 epochs, base 32), 'gan', 'vae', 'clf' (MNIST classifier)."""
    if name not in _PRE:
        ck = torch.load(PRETRAINED_DIR / f"{name}.pt", map_location="cpu", weights_only=False)
        cfg = ck["config"]
        if name == "iadb_d":
            m = load_model(PRETRAINED_DIR / "iadb_d.pt", device)
        else:
            m = {"gan": lambda: _Generator(cfg.get("zdim", 64)), "vae": lambda: _AutoEncoder(cfg.get("latent_dim", 16), True),
                 "clf": lambda: _Classifier()}[name]()
            m.load_state_dict(ck["state"])
            m = m.to(device).eval()
        _PRE[name] = m
    return _PRE[name]


# --------------------------------------------------------------------------- #
#  Provided generators (Part 2)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _euler(net, z, T):
    x = z
    for t in range(T):
        a = torch.full((x.shape[0],), t / T, device=x.device)
        x = x + (1 / T) * net(x, a)
    return x


@torch.no_grad()
def generate(name: str, n: int, T: int = 32, seed: int = 0, device=DEVICE) -> torch.Tensor:
    """n images [n,1,32,32] in [-1,1] from a pretrained generator: 'gan', 'vae', 'iadb_d' (with T steps), or 'real'."""
    if name == "real":  # other real digits, disjoint from the reference set
        return real_images(n, device, other=True)
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(0, n, 500):
        m = min(500, n - i)
        if name == "gan":
            out.append(load_pretrained("gan")(torch.randn(m, 64, generator=g).to(device)))
        elif name == "vae":
            out.append(load_pretrained("vae").decode(torch.randn(m, 16, generator=g).to(device)))
        elif name == "iadb_d":
            out.append(_euler(load_pretrained("iadb_d"), torch.randn(m, 1, 32, 32, generator=g).to(device), T))
        else:
            raise ValueError(name)
    return torch.cat(out).clamp(-1, 1)


def noises(n: int, seed: int = 0, device=DEVICE) -> torch.Tensor:
    """n starting noises z ~ N(0, I), [n,1,32,32]. A fixed seed gives the SAME noises: use it to compare experiments."""
    return torch.randn(n, 1, 32, 32, generator=torch.Generator().manual_seed(seed)).to(device)


@torch.no_grad()
def batched(fn, n: int, seed: int = 0, bs: int = 250) -> torch.Tensor:
    """Applies a sampler fn(z) -> images to n fixed noises, by batches (to save memory). Returns [n,1,32,32]."""
    z = noises(n, seed)
    return torch.cat([fn(z[i:i + bs]) for i in range(0, n, bs)]).clamp(-1, 1)


# --------------------------------------------------------------------------- #
#  Provided sampler (Part 3.3): same network, part of the noise replaced by fresh noise at each step
# --------------------------------------------------------------------------- #
@torch.no_grad()
def sample_stochastic(net, z, T: int, eta: float = 1.0, seed: int = 0, schedule: str = "uniform"):
    """eta = 0: deterministic (the ODE, Euler); eta = 1: DDPM-like ancestral sampling. Returns the final images.
    At each step: guesses x̄0 (noise) and x̄1 (image) from the network, then re-blend at the next level with
    x̄1 + a mix of x̄0 and FRESH noise (the mix keeps the right amount of noise, 1 - α)."""
    g = torch.Generator().manual_seed(seed)
    alphas = levels(T, schedule)
    x = z
    for t in range(T):
        a, an = alphas[t], alphas[t + 1]
        v = net(x, torch.full((x.shape[0],), a, device=x.device))
        x0b, x1b = x - a * v, x + (1 - a) * v
        ve = (1 - a) ** 2 - (a / an) ** 2 * (1 - an) ** 2
        s = eta * (1 - an) * math.sqrt(max(ve, 0.0)) / (1 - a)
        c = math.sqrt(max((1 - an) ** 2 - s * s, 0.0))
        x = an * x1b + c * x0b + s * torch.randn(x.shape, generator=g).to(x.device)
    return x


def levels(T: int, schedule: str = "uniform") -> list[float]:
    """α_0 = 0 < α_1 < ... < α_T = 1. 'cosine': α_t = 1 - cos(t/T · π/2), smaller steps near the noise."""
    s = np.linspace(0, 1, T + 1)
    if schedule == "cosine":
        s = 1 - np.cos(s * np.pi / 2)
    s[-1] = 1.0
    return [float(v) for v in s]


# --------------------------------------------------------------------------- #
#  Metrics (Part 2): features of an MNIST classifier, as Inception is used for photos
# --------------------------------------------------------------------------- #
@torch.no_grad()
def features(images: torch.Tensor) -> torch.Tensor:
    """[n,1,32,32] -> [n,128] feature vectors of the classifier (penultimate layer)."""
    clf = load_pretrained("clf")
    return torch.cat([clf.net(images[i:i + 500].clamp(-1, 1)) for i in range(0, len(images), 500)])


@torch.no_grad()
def predict_class(images: torch.Tensor) -> torch.Tensor:
    """[n,1,32,32] -> [n] predicted digit (0..9)."""
    clf = load_pretrained("clf")
    return torch.cat([clf.head(clf.net(images[i:i + 500].clamp(-1, 1))).argmax(1) for i in range(0, len(images), 500)])


def fid(real_feats: torch.Tensor, fake_feats: torch.Tensor) -> float:
    """Fréchet distance between Gaussians fitted to the two feature sets (the FID formula):
    ||μ_r - μ_g||² + Tr(Σ_r + Σ_g - 2 (Σ_r^½ Σ_g Σ_r^½)^½). Lower is better; 0 = same Gaussian."""
    f1, f2 = real_feats.double(), fake_feats.double()
    m1, m2 = f1.mean(0), f2.mean(0)
    c1, c2 = torch.cov(f1.T), torch.cov(f2.T)
    e, V = torch.linalg.eigh(c1)
    s1 = V @ torch.diag(e.clamp(min=0).sqrt()) @ V.T
    tr = torch.linalg.eigvalsh(s1 @ c2 @ s1).clamp(min=0).sqrt().sum()
    return float((m1 - m2).pow(2).sum() + torch.trace(c1) + torch.trace(c2) - 2 * tr)


# --------------------------------------------------------------------------- #
#  Display
# --------------------------------------------------------------------------- #
def _grid(images: torch.Tensor, nrow: int) -> np.ndarray:
    x = images.detach().float().cpu().clamp(-1, 1)[:, 0, 2:-2, 2:-2]  # 28x28 content
    n = len(x)
    rows = math.ceil(n / nrow)
    g = -torch.ones(rows * 29 + 1, nrow * 29 + 1)
    for i in range(n):
        r, c = divmod(i, nrow)
        g[1 + r * 29:1 + r * 29 + 28, 1 + c * 29:1 + c * 29 + 28] = x[i]
    return ((g + 1) / 2).numpy()


def show(images: torch.Tensor, nrow: int = 16, title: str | None = None, scale: float = 0.45):
    """Displays a batch [n,1,32,32] of images in [-1,1] as a grid."""
    import matplotlib.pyplot as plt

    g = _grid(images, nrow)
    plt.figure(figsize=(g.shape[1] * scale / 10, g.shape[0] * scale / 10))
    plt.imshow(g, cmap="gray", vmin=0, vmax=1)
    plt.axis("off")
    if title:
        plt.title(title)
    plt.show()


def show_rows(rows: list[torch.Tensor], labels: list[str], scale: float = 0.45, title: str | None = None):
    """One row of images per tensor, with a label on the left (e.g. one row per number of steps)."""
    import matplotlib.pyplot as plt

    n = max(len(r) for r in rows)
    fig, axes = plt.subplots(len(rows), 1, figsize=(n * 29 * scale / 10 + 1.5, len(rows) * 30 * scale / 10))
    axes = np.atleast_1d(axes)
    for ax, r, lab in zip(axes, rows, labels):
        ax.imshow(_grid(r, n), cmap="gray", vmin=0, vmax=1)
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_ylabel(lab, rotation=0, ha="right", va="center")
        for s in ax.spines.values():
            s.set_visible(False)
    if title:
        fig.suptitle(title)
    plt.tight_layout()
    plt.show()


def plot_curves(curves: dict, xlabel: str = "T (number of steps)", ylabel: str = "FID", logx: bool = True, logy: bool = True):
    """curves = {label: (xs, ys)}: one line per entry."""
    import matplotlib.pyplot as plt

    plt.figure(figsize=(6, 4))
    for lab, (xs, ys) in curves.items():
        plt.plot(xs, ys, "o-", label=lab)
    if logx:
        plt.xscale("log", base=2)
    if logy:
        plt.yscale("log")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.show()
