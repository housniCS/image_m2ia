"""
Code shared between training (train.py) and the demo server (server.py).

Convention (that of the paper "Iterative α-(de)Blending", Heitz et al. 2023):
    x0 ~ p0 = Gaussian noise N(0, I)        (α = 0)
    x1 ~ p1 = images MNIST                  (α = 1)
    x_α = (1 - α) x0 + α x1                 (α-blending)

Beware: this is the opposite of the DDPM notation, where x0 is the image and x_T the noise.

The 28x28 MNIST images are normalised to [-1, 1] then padded by
2 pixels (value -1) to get 32x32, more convenient for a U-Net.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT / "checkpoints"
DATA_DIR = ROOT / "data"

IMG = 32  # internal size (28 + padding)


def get_device(name: str | None = None) -> torch.device:
    if name and name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --------------------------------------------------------------------------- #
#  Data
# --------------------------------------------------------------------------- #
def _fake_mnist(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Synthetic images (random strokes) -- ONLY to test the pipeline without network access."""
    g = torch.Generator().manual_seed(seed)
    imgs = torch.zeros(n, 28, 28)
    labels = torch.randint(0, 10, (n,), generator=g)
    yy, xx = torch.meshgrid(torch.arange(28.0), torch.arange(28.0), indexing="ij")
    for i in range(n):
        c = labels[i].item()
        cx, cy = 14 + (c % 5 - 2) * 2, 14 + (c // 5 - 0.5) * 6
        r = 5 + c % 3
        ring = ((torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) - r).abs() < 1.5).float()
        imgs[i] = ring
    return (imgs * 255).byte(), labels


def load_mnist(train: bool = True, device=None, limit: int | None = None):
    """Returns (x [N,1,32,32] in [-1,1], labels [N])."""
    if os.environ.get("MNIST_FAKE") == "1":
        data, labels = _fake_mnist(limit or (6000 if train else 1000), 0 if train else 1)
    else:
        from torchvision import datasets

        ds = datasets.MNIST(DATA_DIR, train=train, download=True)
        data, labels = ds.data, ds.targets
        if limit:
            data, labels = data[:limit], labels[:limit]
    x = data.float() / 127.5 - 1.0
    x = F.pad(x[:, None], (2, 2, 2, 2), value=-1.0)
    if device is not None:
        x, labels = x.to(device), labels.to(device)
    return x, labels


def crop(x: torch.Tensor) -> torch.Tensor:
    """32x32 -> 28x28 (removes the padding)."""
    return x[..., 2:-2, 2:-2]


def to_uint8(x: torch.Tensor) -> torch.Tensor:
    """[-1,1] -> uint8 [0,255] (values outside [-1,1] clipped), 28x28 image."""
    return ((crop(x).clamp(-1, 1) + 1) * 127.5).round().byte()


# --------------------------------------------------------------------------- #
#  Network: small U-Net conditioned on α
# --------------------------------------------------------------------------- #
def timestep_embedding(a: torch.Tensor, dim: int, scale: float = 1000.0) -> torch.Tensor:
    """Sinusoidal embedding of α ∈ [0,1] (multiplied by `scale`, as for an integer timestep)."""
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
        h = h + self.t(t)[:, :, None, None]  # α is injected in every block
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    """U-Net 32x32 -> 32x32: (x_α, α) -> output depending on the variant (see OUT_CHANNELS)."""

    def __init__(self, out_ch: int = 1, base: int = 32, tdim: int = 128, use_time: bool = True, num_classes: int = 0):
        super().__init__()
        c1, c2, c3 = base, base * 2, base * 4
        self.tdim, self.use_time, self.num_classes = tdim, use_time, num_classes
        self.temb = nn.Sequential(nn.Linear(tdim, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        # class conditioning: one learned vector per class + one "null" class (index num_classes) for
        # classifier-free guidance; it is simply added to the α embedding.
        self.cemb = nn.Embedding(num_classes + 1, tdim) if num_classes else None
        self.inc = nn.Conv2d(1, c1, 3, padding=1)
        self.d1 = ResBlock(c1, c1, tdim)
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)  # 32 -> 16
        self.d2 = ResBlock(c2, c2, tdim)
        self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)  # 16 -> 8
        self.m1 = ResBlock(c3, c3, tdim)
        self.m2 = ResBlock(c3, c3, tdim)
        self.up2 = nn.ConvTranspose2d(c3, c2, 4, stride=2, padding=1)  # 8 -> 16
        self.u2 = ResBlock(c2 * 2, c2, tdim)
        self.up1 = nn.ConvTranspose2d(c2, c1, 4, stride=2, padding=1)  # 16 -> 32
        self.u1 = ResBlock(c1 * 2, c1, tdim)
        self.out = nn.Sequential(nn.GroupNorm(8, c1), nn.SiLU(), nn.Conv2d(c1, out_ch, 3, padding=1))

    def forward(self, x, a, y=None):
        if self.use_time:
            t = self.temb(timestep_embedding(a, self.tdim))
        else:  # ablation: the network does NOT receive α
            t = torch.zeros(x.shape[0], self.tdim, device=x.device)
        if self.cemb is not None:  # y = class label, or None / num_classes = unconditional
            if y is None:
                y = torch.full((x.shape[0],), self.num_classes, device=x.device, dtype=torch.long)
            t = t + self.cemb(y)
        h0 = self.d1(self.inc(x), t)
        h1 = self.d2(self.down1(h0), t)
        h = self.m2(self.m1(self.down2(h1), t), t)
        h = self.u2(torch.cat([self.up2(h), h1], 1), t)
        h = self.u1(torch.cat([self.up1(h), h0], 1), t)
        return self.out(h)


# --------------------------------------------------------------------------- #
#  IADB variants (Table 1 of the paper)
# --------------------------------------------------------------------------- #
#   (a) learn (x̄0, x̄1)    -> unstable (the network's errors accumulate)
#   (b) learn x̄0           -> equivalent to DDIM (noise prediction), division by α
#   (c) learn x̄1           -> prediction of the denoised image, division by 1-α
#   (d) learn x̄1 - x̄0      -> the recommended variant (no division), = flow matching
VARIANTS = ("a", "b", "c", "d")
OUT_CHANNELS = {"a": 2, "b": 1, "c": 1, "d": 1}
EPS = 1e-3


def _bc(a, x):
    """Reshape α [B] so that it broadcasts over x (images [B,C,H,W] or vectors [B,D])."""
    return a.view(-1, *([1] * (x.dim() - 1)))


def blend(x0, x1, a):
    a = _bc(a, x0)
    return (1 - a) * x0 + a * x1


def target_for(variant: str, x0, x1):
    return {"a": lambda: torch.cat([x0, x1], 1), "b": lambda: x0, "c": lambda: x1, "d": lambda: x1 - x0}[variant]()


def estimates(variant: str, out, x, a):
    """(x̄0, x̄1) deduced from the network output. We always have x = (1-α) x̄0 + α x̄1."""
    a = _bc(a, x)
    if variant == "a":
        return out[:, :1], out[:, 1:]
    if variant == "b":
        x0 = out
        return x0, (x - (1 - a) * x0) / a.clamp(min=EPS)
    if variant == "c":
        x1 = out
        return (x - a * x1) / (1 - a).clamp(min=EPS), x1
    v = out  # variant d
    return x - a * v, x + (1 - a) * v


def euler_step(variant: str, out, x, a_t: float, a_n: float):
    """First-order update, as written in Table 1 of the paper."""
    if variant == "a":
        return (1 - a_n) * out[:, :1] + a_n * out[:, 1:]
    if variant == "b":
        return out + (a_n / a_t) * (x - out)
    if variant == "c":
        return out + ((1 - a_n) / (1 - a_t)) * (x - out)
    return x + (a_n - a_t) * out


def make_alphas(T: int, schedule: str = "uniform", alpha_start: float = 0.0, variant: str = "d") -> list[float]:
    """Grid α_0 < ... < α_T = 1. 'cosine' = 1 - cos(t/T · π/2) (Algorithm 5 of the paper)."""
    s = np.linspace(0.0, 1.0, T + 1)
    if schedule == "cosine":
        s = 1 - np.cos(s * np.pi / 2)
    elif schedule == "quadratic":
        s = s**2
    elif schedule != "uniform":
        raise ValueError(f"unknown schedule: {schedule}")
    al = alpha_start + (1 - alpha_start) * s
    al[-1] = 1.0  # avoid 0.9999999 due to floating point
    if variant == "b":  # division by α_0: the paper starts at ε > 0 to avoid dividing by 0
        al[0] = max(al[0], EPS)
    return [float(v) for v in al]


def stochastic_std(a_t: float, a_n: float, eta: float) -> float:
    """
    Std of the noise re-injected when going from α_t to α_n (> α_t), DDIM-η style.
    η = 1 is the DDPM posterior q(x_{α_n} | x_{α_t}, x1) with x1 replaced by the network's x̄1 (ancestral sampling);
    η = 0 gives the deterministic update (the ODE). Valid because p0 = N(0, I).
    """
    if eta <= 0:
        return 0.0
    ve = (1 - a_t) ** 2 - (a_t / a_n) ** 2 * (1 - a_n) ** 2  # variance added by the forward map α_n -> α_t
    return eta * (1 - a_n) * math.sqrt(max(ve, 0.0)) / max(1 - a_t, 1e-8)


@torch.no_grad()
def sample(net, variant: str, x_init, T: int = 32, schedule: str = "uniform", solver: str = "euler",
           alpha_start: float = 0.0, eta: float = 0.0, y=None, w: float = 1.0, noise_gen=None, keep_traj: bool = True):
    """
    Integrates the ODE from α_start to 1.
    solver = 'euler' (Algorithm 4) or 'midpoint' (2nd-order Runge-Kutta, Algorithm 5).
    eta    > 0: stochastic sampling (fresh noise injected at every step; Euler only), eta = 1 ≈ DDPM.
    y, w   : class labels (conditional model) and classifier-free guidance weight
             out = out(∅) + w · (out(y) - out(∅));  w = 0 unconditional, w = 1 conditional, w > 1 guided.
    noise_gen: torch.Generator for the injected noise (reproducible stochastic runs).
    Returns (traj [T+1,B,...], x1hat [T,B,...], alphas); x1hat[t] = estimate x̄1 of the final image at step t.
    With keep_traj=False, traj only holds the final state and x1hat is empty (cheaper, for evaluation).
    """
    alphas = make_alphas(T, schedule, alpha_start, variant)
    x = x_init
    B = x.shape[0]
    traj, x1hats = [x], []

    def call(xx, aa):
        at = torch.full((B,), aa, device=xx.device)
        if y is None:
            return net(xx, at)
        out_c = net(xx, at, y)
        if w == 1.0:
            return out_c
        out_u = net(xx, at, None)
        return out_u + w * (out_c - out_u)

    def fresh_noise(like):
        if noise_gen is None:
            return torch.randn_like(like)
        return torch.randn(like.shape, generator=noise_gen, device=noise_gen.device).to(like.device)

    for i in range(T):
        a_t, a_n = alphas[i], alphas[i + 1]
        out = call(x, a_t)
        x0b, x1b = estimates(variant, out, x, torch.full((B,), a_t, device=x.device))
        if keep_traj:
            x1hats.append(x1b)
        s = stochastic_std(a_t, a_n, eta)
        if s > 0:  # re-blend x̄1 with a mix of x̄0 and fresh noise: total noise std stays (1 - α_n)
            c = math.sqrt(max((1 - a_n) ** 2 - s * s, 0.0))
            x = a_n * x1b + c * x0b + s * fresh_noise(x)
        elif solver == "euler":
            x = euler_step(variant, out, x, a_t, a_n)
        elif solver == "midpoint":
            a_m = 0.5 * (a_t + a_n)
            xm = x + (a_m - a_t) * (x1b - x0b)
            om = call(xm, a_m)
            x0m, x1m = estimates(variant, om, xm, torch.full((B,), a_m, device=x.device))
            x = x + (a_n - a_t) * (x1m - x0m)
        else:
            raise ValueError(f"unknown solver: {solver}")
        if keep_traj:
            traj.append(x)
    if not keep_traj:
        return x[None], x[:0], alphas
    return torch.stack(traj), torch.stack(x1hats), alphas


# --------------------------------------------------------------------------- #
#  Auto-encoders (AE / VAE / denoising AE)
# --------------------------------------------------------------------------- #
class AutoEncoder(nn.Module):
    """Conv encoder 32x32 -> z (latent_dim); symmetric decoder. variational=True -> VAE (mu, logvar)."""

    def __init__(self, latent_dim: int = 16, variational: bool = False, base: int = 32):
        super().__init__()
        self.latent_dim, self.variational = latent_dim, variational
        c1, c2, c3 = base, base * 2, base * 4
        self.enc = nn.Sequential(
            nn.Conv2d(1, c1, 4, 2, 1), nn.SiLU(),   # 16
            nn.Conv2d(c1, c2, 4, 2, 1), nn.SiLU(),  # 8
            nn.Conv2d(c2, c3, 4, 2, 1), nn.SiLU(),  # 4
            nn.Flatten(),
        )
        self.fc_mu = nn.Linear(c3 * 16, latent_dim)
        self.fc_logvar = nn.Linear(c3 * 16, latent_dim) if variational else None
        self.fc_dec = nn.Linear(latent_dim, c3 * 16)
        self.c3 = c3
        self.dec = nn.Sequential(
            nn.SiLU(), nn.ConvTranspose2d(c3, c2, 4, 2, 1), nn.SiLU(),  # 8
            nn.ConvTranspose2d(c2, c1, 4, 2, 1), nn.SiLU(),             # 16
            nn.ConvTranspose2d(c1, 1, 4, 2, 1), nn.Tanh(),              # 32
        )

    def encode(self, x):
        h = self.enc(x)
        mu = self.fc_mu(h)
        if self.variational:
            return mu, self.fc_logvar(h)
        return mu, None

    def decode(self, z):
        return self.dec(self.fc_dec(z).view(-1, self.c3, 4, 4))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu if logvar is None else mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z), mu, logvar


# --------------------------------------------------------------------------- #
#  Diffusion in the latent space: residual MLP conditioned on α
# --------------------------------------------------------------------------- #
class LatentNet(nn.Module):
    def __init__(self, dim: int = 16, hidden: int = 256, blocks: int = 4, tdim: int = 64):
        super().__init__()
        self.tdim = tdim
        self.inp = nn.Linear(dim, hidden)
        self.temb = nn.Sequential(nn.Linear(tdim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.blocks = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
             for _ in range(blocks)]
        )
        self.out = nn.Linear(hidden, dim)

    def forward(self, z, a):
        h = self.inp(z) + self.temb(timestep_embedding(a, self.tdim))
        for b in self.blocks:
            h = h + b(h)
        return self.out(h)


# --------------------------------------------------------------------------- #
#  GAN (DCGAN minimal)
# --------------------------------------------------------------------------- #
class Generator(nn.Module):
    def __init__(self, zdim: int = 64, base: int = 64):
        super().__init__()
        self.zdim, self.base = zdim, base
        self.fc = nn.Linear(zdim, base * 2 * 16)
        self.net = nn.Sequential(
            nn.BatchNorm2d(base * 2), nn.ReLU(),
            nn.ConvTranspose2d(base * 2, base, 4, 2, 1), nn.BatchNorm2d(base), nn.ReLU(),  # 8
            nn.ConvTranspose2d(base, base // 2, 4, 2, 1), nn.BatchNorm2d(base // 2), nn.ReLU(),  # 16
            nn.ConvTranspose2d(base // 2, 1, 4, 2, 1), nn.Tanh(),  # 32
        )

    def forward(self, z):
        return self.net(self.fc(z).view(-1, self.base * 2, 4, 4))


class Discriminator(nn.Module):
    def __init__(self, base: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, base // 2, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(base // 2, base, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(base, base * 2, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Flatten(), nn.Linear(base * 2 * 16, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


# --------------------------------------------------------------------------- #
#  MNIST classifier: used ONLY to evaluate the generators (features for FID / precision / recall,
#  predicted class for the class histogram). Same role as the Inception network for FID on photos.
# --------------------------------------------------------------------------- #
class Classifier(nn.Module):
    def __init__(self, base: int = 32, feat: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, base, 3, padding=1), nn.SiLU(), nn.Conv2d(base, base, 3, padding=1), nn.SiLU(),
            nn.MaxPool2d(2),  # 16
            nn.Conv2d(base, 2 * base, 3, padding=1), nn.SiLU(), nn.Conv2d(2 * base, 2 * base, 3, padding=1), nn.SiLU(),
            nn.MaxPool2d(2),  # 8
            nn.Conv2d(2 * base, 4 * base, 3, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4 * base, feat), nn.SiLU(),
        )
        self.head = nn.Linear(feat, 10)

    def features(self, x):
        return self.net(x)

    def forward(self, x):
        return self.head(self.net(x))


def frechet_distance(f1: torch.Tensor, f2: torch.Tensor) -> float:
    """FID formula: ||μ1-μ2||² + Tr(C1 + C2 - 2 (C1^½ C2 C1^½)^½), between Gaussians fitted to two feature sets."""
    f1, f2 = f1.double(), f2.double()
    m1, m2 = f1.mean(0), f2.mean(0)
    c1, c2 = torch.cov(f1.T), torch.cov(f2.T)
    e, V = torch.linalg.eigh(c1)
    s1 = V @ torch.diag(e.clamp(min=0).sqrt()) @ V.T
    tr_sqrt = torch.linalg.eigvalsh(s1 @ c2 @ s1).clamp(min=0).sqrt().sum()
    return float((m1 - m2).pow(2).sum() + torch.trace(c1) + torch.trace(c2) - 2 * tr_sqrt)


def precision_recall(real: torch.Tensor, fake: torch.Tensor, k: int = 3) -> tuple[float, float]:
    """
    Kynkäänniemi et al. (2019). Each set defines a 'manifold' = union of balls reaching its k-th nearest neighbour.
    precision = fraction of generated samples inside the real manifold   (quality / fidelity)
    recall    = fraction of real samples inside the generated manifold   (diversity / coverage)
    """
    def radii(f):
        d = torch.cdist(f, f)
        return d.kthvalue(k + 1, dim=1).values  # +1: the point itself is at distance 0

    rr, rf = radii(real), radii(fake)
    d = torch.cdist(fake, real)  # [Nf, Nr]
    precision = (d <= rr[None]).any(1).float().mean().item()
    recall = (d.T <= rf[None]).any(1).float().mean().item()
    return precision, recall


# --------------------------------------------------------------------------- #
#  Detection of generated images (part 11 of the course)
# --------------------------------------------------------------------------- #
def quantize(x: torch.Tensor) -> torch.Tensor:
    """Round to 8-bit levels, like a saved PNG. Real MNIST images are 8-bit: unquantised fakes would be trivial to spot."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round() / 127.5 - 1


def as_digit(x: torch.Tensor) -> torch.Tensor:
    """Same format for every source: 8-bit values, 28x28 content, border reset to -1 (the generators do not output an
    exactly black border: another shortcut a detector would learn)."""
    return F.pad(crop(quantize(x)), (2, 2, 2, 2), value=-1.0)


def residual(x: torch.Tensor) -> torch.Tensor:
    """Noise residual r = x - f(x) on the 28x28 content, f = local mean (Laplacian high-pass): the content is removed,
    the high-frequency 'noise' of the image remains."""
    x = crop(x)
    k = torch.tensor([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], device=x.device, dtype=x.dtype)[None, None] / 4
    return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), k)


def roc_auc(fake_scores: torch.Tensor, real_scores: torch.Tensor) -> float:
    """Area under the ROC curve = P(score of a random fake > score of a random real); 0.5 = chance."""
    s = torch.cat([fake_scores, real_scores]).float()
    r = s.argsort().argsort().float() + 1
    nf, nr = len(fake_scores), len(real_scores)
    return float((r[:nf].sum() - nf * (nf + 1) / 2) / (nf * nr))


@torch.no_grad()
def invert_ode(net, x: torch.Tensor, T: int = 32) -> torch.Tensor:
    """Deterministic inversion image -> noise: integrate dx/dα = v(x, α) BACKWARDS from α = 1 to 0 (midpoint / RK2)."""
    B = x.shape[0]
    v = lambda xx, a: net(xx, torch.full((B,), a, device=xx.device))
    for i in range(T, 0, -1):
        a, d = i / T, 1 / T
        xm = x - d / 2 * v(x, a)
        x = x - d * v(xm, a - d / 2)
    return x


def _radius(n: int, device) -> torch.Tensor:
    f = torch.fft.fftfreq(n, device=device) * n
    return torch.sqrt(f[:, None] ** 2 + f[None] ** 2)


def treering_key(lo: int, hi: int, seed: int, device, kind: str = "rand", n: int = 32):
    """Watermark key in the 2D Fourier transform of the starting noise, on the band lo <= |f| < hi (Wen et al. 2023).
    kind = 'rings': one constant value per ring (rotation invariant, the original Tree-Ring; the noise is no longer
                    Gaussian: a radially symmetric low-frequency pattern);
    kind = 'rand' : the FFT of a fixed secret Gaussian noise (the watermarked noise stays exactly N(0, I) per sample).
    Returns (mask [n,n] bool, key [n,n] complex)."""
    R = _radius(n, device)
    g = torch.Generator().manual_seed(seed)
    if kind == "rings":
        key = torch.zeros(n, n, device=device)
        for r in range(lo, hi + 1):
            key[(R >= r - 0.5) & (R < r + 0.5)] = float(torch.randn(1, generator=g)) * n
        key = key.to(torch.complex64)
    else:
        key = torch.fft.fft2(torch.randn(n, n, generator=g).to(device))
    return (R >= lo) & (R < hi), key


def treering_embed(z: torch.Tensor, mask, key) -> torch.Tensor:
    Fz = torch.fft.fft2(z)
    Fz[..., mask] = key[mask].to(Fz.dtype)
    return torch.fft.ifft2(Fz).real  # key and noise spectra are Hermitian: the result is real


def treering_distance(z: torch.Tensor, mask, key) -> torch.Tensor:
    """Mean |FFT(z) - key| on the mask; LOW = watermark present."""
    return (torch.fft.fft2(z)[..., mask] - key[mask]).abs().mean(-1).flatten()


class Detector(nn.Module):
    """Small CNN real (0) / generated (1) — a miniature of the CNNSpot-type detectors."""

    def __init__(self, base: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, base, 3, padding=1), nn.LeakyReLU(0.2), nn.Conv2d(base, base, 3, padding=1), nn.LeakyReLU(0.2),
            nn.AvgPool2d(2),
            nn.Conv2d(base, 2 * base, 3, padding=1), nn.LeakyReLU(0.2), nn.AvgPool2d(2),
            nn.Conv2d(2 * base, 2 * base, 3, padding=1), nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(2 * base, 1),
        )

    def forward(self, x):  # x: [B,1,32,32]; only the 28x28 content is looked at
        return self.net(crop(x)).squeeze(1)


# --------------------------------------------------------------------------- #
#  Checkpoints
# --------------------------------------------------------------------------- #
def save_checkpoint(name: str, config: dict, state: dict, extra: dict | None = None):
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"config": config, "state": state, "extra": extra or {}}, CKPT_DIR / f"{name}.pt")


def build_model(config: dict) -> nn.Module:
    kind = config["kind"]
    if kind in ("iadb", "reflow"):
        return UNet(OUT_CHANNELS[config["variant"]], config.get("base", 32), use_time=config.get("use_time", True),
                    num_classes=config.get("num_classes", 0))
    if kind in ("ae", "vae", "dae"):
        return AutoEncoder(config.get("latent_dim", 16), variational=(kind == "vae"))
    if kind == "latent_iadb":
        return LatentNet(config.get("latent_dim", 16))
    if kind == "gan":
        return Generator(config.get("zdim", 64))
    if kind == "clf":
        return Classifier()
    if kind == "det":
        return Detector()
    raise ValueError(kind)


def load_checkpoint(name: str, device):
    path = CKPT_DIR / f"{name}.pt"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ck["config"])
    model.load_state_dict(ck["state"])
    return model.to(device).eval(), ck["config"], ck.get("extra", {})


def available_checkpoints() -> list[str]:
    return sorted(p.stem for p in CKPT_DIR.glob("*.pt"))


class EMA:
    """Exponential moving average of the weights: clearly improves sample quality."""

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
