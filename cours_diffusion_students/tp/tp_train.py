#!/usr/bin/env python3
"""
Practical session -- training script (Part 1 and Part 4). Run it in a TERMINAL, it saves the model while it trains:

    python tp_train.py --minutes 10 --out model_a.pt                       # Part 1: base model
    python tp_train.py --reflow model_a.pt --minutes 6 --out model_b.pt    # Part 4: rectified flow
    python tp_train.py --classes --minutes 10 --out model_c.pt             # bonus: class-conditional model

The EMA weights are saved every 500 steps and at the end: you can load the file in the notebook at any time.
Convention: x0 ~ N(0, I) is the noise (α = 0), x1 a digit (α = 1), x_α = (1 - α) x0 + α x1.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
from tp_common import DEVICE, EMA, UNet, load_mnist, load_model, save_model  # noqa: E402


def blend(x0, x1, a):
    """x_α = (1 - α) x0 + α x1.   x0, x1: [B,1,32,32];  a: [B] (one level per image)."""
    # TODO 1.1: reshape a so that it broadcasts over the images, then return the blend
    raise NotImplementedError("TODO 1.1: blend")


def loss_fn(net, x0, x1, y=None):
    """One training batch of Algorithm 3: draw one α ~ U[0,1] per image, blend, and return the mean squared error
    between the network's output D(x_α, α) and the direction x1 - x0.   (y: classes, only for the bonus.)"""
    # TODO 1.2: draw α, build x_α with blend, call net(x_α, α, y), return the MSE with the target x1 - x0
    raise NotImplementedError("TODO 1.2: loss_fn")


@torch.no_grad()
def make_pairs(net, n: int, T: int = 16, bs: int = 500):
    """Part 4 (rectified flow): draw n noises z and generate, with `net` and T Euler steps, the image each one gives.
    Returns (z [n,1,32,32], images [n,1,32,32]): the training will use THESE coupled pairs instead of independent ones."""
    # TODO 4.1: by batches of bs, draw z ~ N(0, I) (on DEVICE), run your sampler (as in the notebook, 3.1),
    #           keep z and the final image (clamped to [-1, 1]); concatenate and return both
    raise NotImplementedError("TODO 4.1: make_pairs")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, default=10.0, help="training time budget (wall clock)")
    ap.add_argument("--out", default="model_a.pt")
    ap.add_argument("--base", type=int, default=16, help="width of the U-Net (16: 0.34 M parameters)")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--reflow", default=None, help="Part 4: model whose (noise, image) pairs are used for training")
    ap.add_argument("--pairs", type=int, default=10000, help="number of pairs for --reflow")
    ap.add_argument("--classes", action="store_true", help="bonus: condition on the class (10%% dropped -> guidance)")
    args = ap.parse_args()
    torch.manual_seed(0)
    print(f"device: {DEVICE}")

    data, labels = load_mnist(train=True)
    if args.reflow:  # start from the weights of the first model, train on its own pairs
        net = load_model(args.reflow)
        t0 = time.time()
        x0s, x1s = make_pairs(net, args.pairs)
        print(f"{len(x0s)} pairs generated in {time.time() - t0:.0f} s")
        net.train()
        lr = 5e-4
    else:
        net = UNet(base=args.base, num_classes=10 if args.classes else 0).to(DEVICE).train()
        lr = 1e-3
    print(f"parameters: {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M")
    ema = EMA(net, decay=0.999)
    opt = None  # TODO 1.3: an Adam optimiser on the parameters of net, with learning rate lr

    def next_batch():
        """(x0, x1, y): independent noise and digits for the base training, coupled pairs for --reflow."""
        B = args.batch_size
        if args.reflow:
            idx = torch.randint(0, len(x0s), (B,), device=DEVICE)
            return x0s[idx], x1s[idx], None
        idx = torch.randint(0, len(data), (B,), device=DEVICE)
        x1 = data[idx]
        y = None
        if args.classes:  # label replaced by the "no class" token (10) 10% of the time
            y = torch.where(torch.rand(B, device=DEVICE) < 0.1, torch.full_like(labels[idx], 10), labels[idx])
        return torch.randn_like(x1), x1, y

    start, step, running = time.time(), 0, 0.0
    while time.time() - start < args.minutes * 60:
        x0, x1, y = next_batch()
        # TODO 1.3: compute the loss, reset the gradients, backpropagate, take an optimiser step, update the EMA
        raise NotImplementedError("TODO 1.3: training step")
        step += 1
        running += loss.item()
        if step % 100 == 0:
            print(f"step {step:5d}   loss {running / 100:.4f}   ({time.time() - start:.0f} s)", flush=True)
            running = 0.0
        if step % 500 == 0:
            save_model(ema, net, args.out, extra=dict(steps=step))
    save_model(ema, net, args.out, extra=dict(steps=step))
    print(f"done: {step} steps in {time.time() - start:.0f} s -> {args.out}")


if __name__ == "__main__":
    main()
