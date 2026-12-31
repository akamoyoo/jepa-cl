#!/usr/bin/env python3
"""
Round 17 / World2.

Examples:
    python world2.py --arm A --out runs/A
    python world2.py --arm F --out runs/F
    python plot2.py runs/A runs/F --out runs/timeline.png

Quick smoke test:
    python world2.py --arm A --steps 80 --warmup 20 \
        --lo 15 --hi 20 --eval-every 10 --n 8 \
        --test-n 28 --probe-n 64 --epochs 2 --reg D \
        --out runs/smoke

No numpy, matplotlib, or imports from r17.py.
Requires modern PyTorch (2.x) and Pillow.

Time convention:
    t = number of completed learner updates.
    A segment [start, end) governs updates start ... end-1.
    At a boundary we can evaluate both outgoing and incoming
    regimes at exactly the same model checkpoint.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw


# ------------------------------------------------------------ configuration

S = 32
NA = 7
CH = [3, 64, 128, 256, 256]
KS = [5, 3, 3, 3]

BASE = "base"
AVAILABLE = ("appearance", "dynamics", "hidden")
ACTIONS = ("up", "down", "left", "right", "cw", "ccw", "stay")

dev = None


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=["A", "F", "F_all", "F_reset_pred"], default="A")
    p.add_argument("--fixed", type=int, default=0, metavar="L")
    p.add_argument("--sham-first", action="store_true")
    p.add_argument("--changes", default="appearance,dynamics,hidden")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--seed", type=int, default=91)
    p.add_argument("--out", default="world2_run")
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--lo", type=int, default=300)
    p.add_argument("--hi", type=int, default=420)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--test-n", type=int, default=224)
    p.add_argument("--probe-n", type=int, default=512)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--refit-every", type=int, default=2000,
                   help="0 disables intermediate refits; final refit remains")
    p.add_argument("--hidden-p", type=float, default=.05)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--ema", type=float, default=.99)
    p.add_argument("--reg", choices=["DS", "D"], default="DS")
    p.add_argument("--sadl-w", type=float, default=.01)
    p.add_argument("--sadl-n", type=int, default=4096)
    p.add_argument("--device", default="auto")
    p.add_argument("--no-gif", action="store_true")
    p.add_argument("--fast", action="store_true",
                   help="permit nondeterministic CUDA kernels and TF32")
    a = p.parse_args()

    a.changes = list(dict.fromkeys(
        s.strip() for s in a.changes.split(",") if s.strip()
    ))

    if "rule" in a.changes:
        raise NotImplementedError(
            "rule is deliberately reserved for milestone 2. "
            "Specify its observable state and action aliases first."
        )

    if not a.changes or any(s not in AVAILABLE for s in a.changes):
        p.error("--changes must contain appearance,dynamics,hidden")

    if not 1 <= a.warmup <= a.steps:
        p.error("require 1 <= warmup <= steps")
    if not 1 <= a.lo <= a.hi:
        p.error("require 1 <= lo <= hi")
    if min(a.n, a.test_n, a.probe_n, a.epochs, a.eval_every) < 1:
        p.error("batch sizes, epochs and eval-every must be positive")
    if a.sadl_n < 2 or not 0 <= a.hidden_p <= 1:
        p.error("invalid sadl-n or hidden-p")
    if a.refit_every < 0 or not 0 <= a.ema < 1:
        p.error("invalid refit-every or ema")
    if not 0 <= a.seed < 2**40:
        p.error("seed must be in [0, 2**40)")

    if a.fixed < 0 or (a.sham_first and not a.fixed):
        p.error("--sham-first requires --fixed L > 0; L cannot be negative")
    if a.fixed and (a.steps - a.warmup) % (2 * a.fixed):
        p.error("post-warmup steps must be a multiple of 2L")
    return a


def gen(seed):
    return torch.Generator(device=dev).manual_seed(seed)


def seed_for(a, offset):
    return a.seed * 100000 + offset


def make_schedule(a):
    """Separate RNGs keep durations independent of factor ordering."""
    order_rng = random.Random(seed_for(a, 11))
    length_rng = random.Random(seed_for(a, 12))

    schedule = [dict(start=0, end=a.warmup, regime=BASE)]
    t = a.warmup

    if a.fixed:
        for j, start in enumerate(range(t, a.steps, a.fixed)):
            r = BASE if j % 2 else a.changes[(j // 2) % len(a.changes)]
            if j == 0 and a.sham_first:
                r = BASE
            schedule.append(dict(start=start, end=start + a.fixed, regime=r))
        return schedule

    while t < a.steps:
        order = list(a.changes)
        order_rng.shuffle(order)

        for name in order:
            for regime in (name, BASE):
                if t >= a.steps:
                    return schedule
                end = min(a.steps, t + length_rng.randint(a.lo, a.hi))
                schedule.append(dict(start=t, end=end, regime=regime))
                t = end

    return schedule


def dump(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)


# ------------------------------------------------------------ persistent world

class World:
    """
    A persistent batch of worlds.

    State contains positions, orientations, background, colours, and
    a hidden bit for every environment. Sensor observations are cached.
    At an appearance switch the same noisy latent image is re-rendered
    through the new observation function.

    All regimes consume exactly the same number of random draws.
    """

    def __init__(self, n, seed, hidden_p=.05):
        self.n = n
        self.seed = seed
        self.g = gen(seed)
        self.kw = dict(device=dev, generator=self.g)
        self.hidden_p = hidden_p

        q = torch.arange(S, device=dev)
        self.yy, self.xx = torch.meshgrid(q, q, indexing="ij")

        self.moves = torch.tensor(
            [[0, -2], [0, 2], [-2, 0], [2, 0],
             [0, 0], [0, 0], [0, 0]], device=dev
        )
        self.rot = torch.tensor([0, 0, 0, 0, 1, -1, 0], device=dev)

        # A four-cycle on translations and reversal of rotation.
        self.alt = torch.tensor([3, 2, 0, 1, 5, 4, 6], device=dev)
        self.mirror = torch.tensor([0, 1, 3, 2, 4, 5, 6], device=dev)

        self.bg = F.interpolate(
            torch.rand(n, 3, 4, 4, **self.kw),
            (S, S), mode="bilinear", align_corners=False
        )
        self.bg = .12 + .43 * self.bg
        self.bg[:, 0] *= .6

        self.pos = torch.randint(S, (n, 3, 2), **self.kw)
        self.ori = torch.randint(4, (n, 3), **self.kw)
        self.color = .55 + .25 * torch.rand(n, 3, 3, **self.kw)
        self.color[:, 0] = torch.tensor([.98, .32, .18], device=dev)

        self.mode = torch.rand(n, **self.kw) < .5
        self.frame = self.render()
        self.t = 0

    def render(self):
        im = self.bg
        for j in (2, 1, 0):
            x = (self.xx - self.pos[:, j, 0, None, None] + 16) % 32 - 16
            y = (self.yy - self.pos[:, j, 1, None, None] + 16) % 32 - 16
            r = self.ori[:, j, None, None]

            u = torch.where(
                r == 0, x,
                torch.where(r == 1, y, torch.where(r == 2, -x, -y))
            )
            v = torch.where(
                r == 0, y,
                torch.where(r == 1, -x, torch.where(r == 2, -y, x))
            )
            mask = (
                ((u >= -3) & (u <= -1) & (v.abs() <= 3)) |
                ((v >= 1) & (v <= 3) & (u.abs() <= 3))
            )
            paint = self.color[:, j, :, None, None]
            im = torch.where(mask[:, None], paint, im)

        im = (im + .04 * torch.randn(im.shape, **self.kw)).clamp(0, 1)
        return (im - .4) / .25

    def observe(self, regime):
        # In normalized coordinates this is I -> 1-I.
        return .8 - self.frame if regime == "appearance" else self.frame

    @torch.no_grad()
    def step(self, regime, action=None):
        x0 = self.observe(regime)

        # Distractors always have ordinary, independent actions.
        acts = torch.randint(NA, (self.n, 3), **self.kw)
        if action is not None:
            assert action.shape == (self.n,)
            assert action.dtype == torch.long
            acts[:, 0] = action

        a = acts[:, 0].clone()
        effect = a

        if regime == "dynamics":
            effect = self.alt[a]
        elif regime == "hidden":
            effect = torch.where(self.mode, self.mirror[a], a)
        elif regime == "rule":
            # MILESTONE 2 STUB. No silent fallback to base dynamics.
            raise NotImplementedError("rule")

        acts[:, 0] = effect
        self.pos = (self.pos + self.moves[acts]) % S
        self.ori = (self.ori + self.rot[acts]) % 4

        # The latent process also runs while it has no effect.
        # In particular, entering hidden does not reset the bit.
        flip = torch.rand(self.n, **self.kw) < self.hidden_p
        self.mode = self.mode ^ flip

        self.frame = self.render()
        self.t += 1
        return x0, a, self.observe(regime)


@torch.no_grad()
def heldout(a, regime, n, offset):
    """
    One transition from each of n independent worlds.

    Reusing the same seed across regimes provides paired latent scenes.
    Different offsets provide separate train/probe/test namespaces.
    """
    w = World(n, seed_for(a, offset), a.hidden_p)
    labels = torch.arange(n, device=dev) % NA
    perm = torch.randperm(n, generator=gen(seed_for(a, offset + 1)),
                          device=dev)
    return w.step(regime, labels[perm])


def make_banks(a):
    names = [BASE] + a.changes
    train_seed = seed_for(a, 100)
    fit_seed = seed_for(a, 1000)
    test_seed = seed_for(a, 2000)

    assert len({train_seed, fit_seed, test_seed}) == 3

    fit = {r: heldout(a, r, a.probe_n, 1000) for r in names}
    test = {r: heldout(a, r, a.test_n, 2000) for r in names}

    for r in names:
        assert torch.equal(test[r][1], test[BASE][1])
        assert torch.equal(fit[r][1], fit[BASE][1])
        assert not torch.equal(fit[r][0][0], test[r][0][0])

        if r in ("dynamics", "hidden"):
            assert torch.equal(test[r][0], test[BASE][0])

    if "appearance" in names:
        assert torch.allclose(test["appearance"][0], .8 - test[BASE][0])
        assert torch.allclose(test["appearance"][2], .8 - test[BASE][2])

    return fit, test


# ------------------------------------------------------------ JEPA / l1 + DS

def unit(x):
    return F.normalize(x, dim=1)


def flat(h):
    return h.permute(0, 2, 3, 1).reshape(-1, h.shape[1])


def cnn_block(x, w, b):
    k = KS[b]
    wn = F.normalize(w, dim=1).view(CH[b + 1], CH[b], k, k)
    u = F.conv2d(x, wn, padding=k // 2)
    h = F.relu(u - u.mean(1, keepdim=True))
    return F.max_pool2d(h, 2) if b < 2 else h


def vicreg(h):
    z = flat(h)
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + 1e-4)
    cov = z.T @ z / (len(z) - 1)
    off = cov - torch.diag(cov.diagonal())
    return F.relu(1 - std).mean() + .04 * off.square().sum() / z.shape[1]


def logdet_spd(A):
    # All matrices passed here are positive definite by construction.
    # cholesky_ex avoids a host synchronization for the error check.
    L, _ = torch.linalg.cholesky_ex(A)
    return 2 * L.diagonal().log().sum()


def excitation(U, gamma=9., eps=1e-6):
    U = U.float()
    n, d = U.shape
    m = min(d, n - 1)
    u = U - U.mean(0)
    cov = u.T @ u / n
    energy = U.square().mean().clamp_min(eps)
    A = torch.eye(d, device=U.device) + gamma * cov / energy
    return logdet_spd(A) / (m * math.log1p(gamma * d / m))


def transmission(H, Z, gamma=9., rho=1e-3, eps=1e-6):
    H, Z = H.float(), Z.detach().float()
    n, dh = H.shape
    dz = Z.shape[1]
    m = min(dh, dz, n - 1)

    H = H - H.mean(0)
    Z = Z - Z.mean(0)
    sh, sz, shz = H.T @ H / n, Z.T @ Z / n, H.T @ Z / n
    th = sh.diagonal().mean().clamp_min(eps)
    tz = sz.diagonal().mean().clamp_min(eps)

    Ih = torch.eye(dh, device=H.device)
    Iz = torch.eye(dz, device=H.device)
    lh, _ = torch.linalg.cholesky_ex(sh + rho * th * Ih)
    lz, _ = torch.linalg.cholesky_ex(sz + rho * tz * Iz)

    K = torch.linalg.solve_triangular(lh, shz, upper=False)
    K = torch.linalg.solve_triangular(lz, K.T, upper=False).T
    A = Iz + gamma * (K.T @ K)
    return logdet_spd(A) / (m * math.log1p(gamma))


def reg_term(h, z, a, rng):
    demand = vicreg(z)
    if a.reg == "D":
        return demand

    H, Z = flat(h), flat(z)
    if len(H) > a.sadl_n:
        idx = torch.randperm(len(H), generator=rng, device=h.device)
        idx = idx[:a.sadl_n]
        H, Z = H[idx], Z[idx]

    with torch.no_grad():
        # VICReg on zeros is exactly 1 - sqrt(1e-4).
        qreg = (1 - demand.detach() / .99).clamp(0, 1)
        q = torch.sqrt((qreg + 1e-6) * (excitation(Z) + 1e-6))

    k = torch.minimum(excitation(H), transmission(H, Z.detach()))
    supply = F.relu(torch.log(q + 1e-6) - torch.log(k + 1e-6)).square()
    return demand + a.sadl_w * supply


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.W = nn.ParameterList([
            nn.Parameter(F.normalize(
                torch.randn(CH[b + 1], CH[b] * KS[b] ** 2), dim=1
            )) for b in range(4)
        ])
        self.proj = nn.ModuleList([
            nn.Conv2d(c, c, 1) for c in CH[1:]
        ])

    def encode(self, x):
        hs = []
        for b, w in enumerate(self.W):
            x = cnn_block(x, w, b)
            hs.append(x)
        return hs


def predict_all(pc, z):
    return pc(z).reshape(len(z), NA, z.shape[1], *z.shape[-2:])


def predict_disp(pc, z, act):
    out = predict_all(pc, z)
    return out[torch.arange(len(act), device=act.device), act]


class Learner:
    def __init__(self, a):
        self.a = a
        self.enc = Encoder().to(dev)
        self.teacher = copy.deepcopy(self.enc).requires_grad_(False)
        self.pred = nn.ModuleList([
            nn.Conv2d(c, NA * c, 3, padding=1) for c in CH[1:]
        ]).to(dev)

        self.opt = torch.optim.AdamW(
            list(self.enc.parameters()) + list(self.pred.parameters()),
            lr=a.lr, weight_decay=1e-4
        )
        self.rng = gen(seed_for(a, 3000))
        self.frozen = False
        self.snapshot = None
        self.initial = (copy.deepcopy(self.pred.state_dict())
                        if a.arm == "F_reset_pred" else None)

    def reset_pred(self):
        self.pred.load_state_dict(self.initial)
        self.opt.state.clear()  # only pred trains after freeze


    def freeze(self):
        self.frozen = True
        self.enc.requires_grad_(False)
        self.locked = [self.enc, self.teacher]
        if self.a.arm == "F_all":
            self.locked.append(self.pred.requires_grad_(False))
        self.snapshot = [
            p.detach().clone()
            for m in self.locked for p in m.parameters()
        ]

    @torch.no_grad()
    def assert_frozen(self):
        if self.frozen:
            current = [
                p for m in self.locked for p in m.parameters()
            ]
            assert len(current) == len(self.snapshot)
            assert all(torch.equal(p, q)
                       for p, q in zip(current, self.snapshot)), \
                "frozen parameters changed"

    @torch.no_grad()
    def ema_update(self):
        for p, q in zip(self.enc.parameters(), self.teacher.parameters()):
            q.lerp_(p, 1 - self.a.ema)

    def step_grad(self, x0, act, x1):
        self.opt.zero_grad(set_to_none=True)

        with torch.no_grad():
            ts = self.teacher.encode(torch.cat([x0, x1]))

        loss = 0.
        stats = []
        h = x0

        for b in range(4):
            h = cnn_block(h, self.enc.W[b], b)
            z = self.enc.proj[b](h)

            with torch.no_grad():
                t0, t1 = unit(self.teacher.proj[b](ts[b])).chunk(2)
                target = t1 - t0

            p = predict_disp(self.pred[b], unit(z), act)
            err = (p - target).square().sum(1).mean()
            energy = target.square().sum(1).mean()
            stats.append(torch.stack([err.detach(), energy.detach()]))

            loss = loss + err
            if not self.frozen:
                loss = loss + reg_term(h, z, self.a, self.rng)

            # l1: no gradients are propagated into previous blocks.
            h = h.detach()

        if self.frozen and self.a.arm == "F_all":
            return torch.stack(stats)
        loss.backward()
        self.opt.step()

        if not self.frozen:
            self.ema_update()

        # [4, 2] on device, measured BEFORE this update.
        return torch.stack(stats)

    @torch.no_grad()
    def policy_actions(self, x, policy):
        """
        Future hook:
            policy(x, per_action_predictions) -> LongTensor[N]

        No time, regime, hidden bit or simulator state is passed.
        An uncertainty estimator may be maintained inside policy.
        """
        h = self.enc.encode(x)[-1]
        z = unit(self.enc.proj[-1](h))
        preds = predict_all(self.pred[-1], z)
        return policy(x, preds)


# ------------------------------------------------------------ consumers

def standardize(h):
    return (
        (h - h.mean((2, 3), keepdim=True)) /
        (h.std((2, 3), keepdim=True) + 1e-6)
    )


class SpatialProbe(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.reduce = nn.Conv2d(channels, 32, 1)
        self.compare = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, NA)
        )

    def forward(self, x0, x1):
        u, v = self.reduce(x0), self.reduce(x1)
        return self.compare(torch.cat([u, v, v - u, u * v], 1))


@torch.no_grad()
def spatial_features(model, data, bs=128):
    x, y, v = data
    f0, f1 = [], []
    for i in range(0, len(y), bs):
        h = model.enc.encode(torch.cat([x[i:i + bs], v[i:i + bs]]))[-1]
        u, w = h.chunk(2)
        f0.append(u)
        f1.append(w)
    return torch.cat(f0), torch.cat(f1), y


def fit_spatial_probe(features, a, mode):
    x, v, y = features
    if mode == "std":
        x, v = standardize(x), standardize(v)

    # Fixed fitting statistics are part of the frozen consumer.
    mu = x.mean((0, 2, 3), keepdim=True)
    sd = x.std((0, 2, 3), keepdim=True).clamp_min(1e-5)
    x, v = (x - mu) / sd, (v - mu) / sd

    # Probe fitting must not perturb the learner's RNG.
    devices = [torch.cuda.current_device()] if dev.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed_for(a, 4000))
        net = SpatialProbe(x.shape[1]).to(dev)

    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    rng = gen(seed_for(a, 4001))

    for _ in range(a.epochs):
        for ix in torch.randperm(len(y), generator=rng,
                                 device=dev).split(128):
            loss = F.cross_entropy(net(x[ix], v[ix]), y[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    net.eval().requires_grad_(False)
    return net, mu, sd


@torch.no_grad()
def probe_acc(pack, u, v, y):
    net, mu, sd = pack
    logits = net((u - mu) / sd, (v - mu) / sd)
    return (logits.argmax(1) == y).float().mean()


class Consumers:
    def __init__(self, model, fit_data, a):
        feats = spatial_features(model, fit_data)
        self.probes = {
            mode: fit_spatial_probe(feats, a, mode)
            for mode in ("raw", "std")
        }

        # Entire endpoint convention is fixed at warmup.
        # Both endpoints below use current ONLINE encoder features,
        # then this fixed projector. No evolving teacher target leaks in.
        self.pj = copy.deepcopy(model.enc.proj[-1]).requires_grad_(False)
        self.pc = copy.deepcopy(model.pred[-1]).requires_grad_(False)

    @torch.no_grad()
    def score(self, u, v, y):
        result = {}
        for mode in ("raw", "std"):
            h0, h1 = (u, v) if mode == "raw" else (
                standardize(u), standardize(v)
            )

            result["probe_" + mode] = probe_acc(
                self.probes[mode], h0, h1, y
            )

            z0, z1 = unit(self.pj(h0)), unit(self.pj(h1))
            out = predict_all(self.pc, z0)
            loss = (out - (z1 - z0)[:, None]).square().flatten(2).sum(2)
            result["native_" + mode] = (
                loss.argmin(1) == y
            ).float().mean()

        return result


# ------------------------------------------------------------ held-out evaluation

@torch.no_grad()
def evaluate(model, consumers, data, bs=64):
    x, y, v = data
    totals = torch.zeros(4, 4, device=dev)
    counts = torch.zeros(4, device=dev)
    frozen = {}

    for i in range(0, len(y), bs):
        x0, x1, act = x[i:i + bs], v[i:i + bs], y[i:i + bs]
        n = len(act)
        idx = torch.arange(n, device=dev)

        hs = model.enc.encode(torch.cat([x0, x1]))
        ts = model.teacher.encode(torch.cat([x0, x1]))

        for b in range(4):
            h0, h1 = hs[b].chunk(2)
            z = unit(model.enc.proj[b](h0))
            t0, t1 = unit(model.teacher.proj[b](ts[b])).chunk(2)
            target = t1 - t0

            out = predict_all(model.pred[b], z)
            losses = (out - target[:, None]).square().flatten(2).sum(2)

            true = losses[idx, act].sum()
            marginal = (out.mean(1) - target).square().sum()
            energy = target.square().sum()
            hit = (losses.argmin(1) == act).float().sum()

            totals[b] += torch.stack([true, marginal, energy, hit])
            counts[b] += n * target.shape[2] * target.shape[3]

        u, w = hs[-1].chunk(2)
        scores = consumers.score(u, w, act)
        for k, val in scores.items():
            frozen[k] = frozen.get(k, 0.) + val * n

    true, marginal, energy, hit = totals.unbind(1)
    e = energy.clamp_min(1e-8)
    valid = (energy > 1e-8).cpu().tolist()

    result = {
        "inverse_acc": (hit / len(y)).cpu().tolist(),
        "gain_marginal": ((marginal - true) / e).cpu().tolist(),
        "skill": (1 - true / e).cpu().tolist(),
        "energy": (energy / counts).cpu().tolist(),
        "prediction_error": (true / counts).cpu().tolist(),
        "energy_valid": valid,
    }
    for key in ("skill", "gain_marginal"):
        result[key] = [
            value if ok else None
            for value, ok in zip(result[key], valid)
        ]

    result.update({k: float(s / len(y)) for k, s in frozen.items()})
    return result


def refit(model, train_data, test_data, a):
    train_feats = spatial_features(model, train_data)
    u, v, y = spatial_features(model, test_data)
    result = {}

    for mode in ("raw", "std"):
        pack = fit_spatial_probe(train_feats, a, mode)
        h0, h1 = (u, v) if mode == "raw" else (
            standardize(u), standardize(v)
        )
        result[mode] = float(probe_acc(pack, h0, h1, y))

    return result


# ------------------------------------------------------------ GIF demonstration

def pil_frame(x, size=160):
    pixels = ((x * .25 + .4).clamp(0, 1) * 255).byte()
    pixels = pixels.permute(1, 2, 0).contiguous().cpu()
    im = Image.frombytes("RGB", (S, S,  ), bytes(pixels.flatten().tolist()))
    return im.resize((size, size), Image.Resampling.NEAREST)


@torch.no_grad()
def make_gif(a, name, out):
    # Same scene and requested actions on both sides.
    # Left stays in base. Right switches at frame 12.
    seed = seed_for(a, 5000)
    left = World(1, seed, a.hidden_p)
    right = World(1, seed, a.hidden_p)

    # A demonstration seed can otherwise give a long inactive interval.
    # Set both initial bits equally, independently of the training worlds.
    if name == "hidden":
        left.mode.fill_(True)
        right.mode.fill_(True)

    seq = [3, 3, 1, 4, 2, 2, 0, 5, 2, 3, 2, 3,
           3, 3, 2, 2, 3, 3, 4, 0, 1, 5, 2, 3,
           2, 2, 3, 3, 0, 4, 1, 5, 3, 2, 3, 2]
    frames = []

    for t, action in enumerate(seq):
        regime = BASE if t < 12 else name
        act = torch.tensor([action], device=dev)
        active = bool(right.mode[0]) if name == "hidden" else False

        _, _, x = left.step(BASE, act)
        _, _, y = right.step(regime, act)
        canvas = Image.new("RGB", (344, 219), "#101821")
        d = ImageDraw.Draw(canvas)
        d.text((8, 6), "BASE", fill="#b6c6de")
        d.text((176, 6), regime.upper(), fill="#ffcc76")
        canvas.paste(pil_frame(x[0]), (8, 25))
        canvas.paste(pil_frame(y[0]), (176, 25))

        txt = f"t={t:02d}  action={ACTIONS[action]}"
        if regime == "hidden":
            txt += f"  mirror={int(active)}"
        d.text((8, 191), txt, fill="white")
        d.rectangle((8, 210, 335, 213), fill="#334355")
        d.rectangle((8, 210, 8 + int(327 * (t + 1) / len(seq)), 213),
                    fill="#6fe0b0" if t < 12 else "#ffb562")
        frames.append(canvas)

    frames[0].save(out / f"{name}.gif", save_all=True,
                   append_images=frames[1:], duration=210, loop=0)


# ------------------------------------------------------------ summaries

FROZEN_KEYS = ("probe_raw", "probe_std", "native_raw", "native_std")


def brief(metrics):
    return {
        "own": metrics["inverse_acc"][-1],
        **{k: metrics[k] for k in FROZEN_KEYS}
    }


def difference(before, after):
    return {k: after[k] - before[k] for k in before}


def summarize(a, schedule, records, trace):
    by_segment = {i: {} for i in range(len(schedule))}
    for row in records:
        by_segment[row["segment"]][row["age"]] = row

    warm = by_segment[0][a.warmup]["metrics"][BASE]
    reference = brief(warm)
    episodes = []
    visits = {}

    for i, seg in enumerate(schedule):
        if i == 0:
            continue

        r = seg["regime"]
        rows = by_segment[i]
        duration = seg["end"] - seg["start"]
        first, last = rows[0], rows[duration]
        entry = brief(first["metrics"][r])
        end = brief(last["metrics"][r])

        # Base is already familiar after warmup.
        visit = visits.get(r, 1 if r == BASE else 0) + 1
        visits[r] = visit

        old_drops = {}
        for old, metrics in first["metrics"].items():
            if old == r:
                continue
            before = brief(metrics)
            after = brief(last["metrics"][old])
            old_drops[old] = {k: before[k] - after[k] for k in FROZEN_KEYS}

        part = trace[seg["start"]:seg["end"]]
        err = part[:, :, 0]
        energy = part[:, :, 1]
        episodes.append({
            "segment": i,
            "regime": r,
            "after": schedule[i - 1]["regime"],
            "visit": visit,
            "return": visit > 1,
            "start": seg["start"],
            "duration": duration,
            "entry": entry,
            "end": end,
            "learned_gain": difference(entry, end),
            "at": {
                str(k): brief(rows[k]["metrics"][r])
                for k in (0, 100, 300) if k in rows
            },
            "old_consumer_drop_during_segment": old_drops,
            "base_drop_from_warmup": {
                k: reference[k] - last["metrics"][BASE][k]
                for k in FROZEN_KEYS
            },
            "cumulative_surprise": err.sum(0).tolist(),
            "cumulative_normalized_surprise":
                (err / energy.clamp_min(1e-8)).sum(0).tolist(),
            "mean_normalized_surprise":
                (err / energy.clamp_min(1e-8)).mean(0).tolist(),
        })

    by_change = {}
    for r in a.changes:
        entries = [e for e in episodes if e["regime"] == r]
        returns = [
            e for e in episodes
            if e["regime"] == BASE and e["after"] == r
        ]
        by_change[r] = {
            "visits": len(entries),
            "first_visit": entries[0] if entries else None,
            "revisits": entries[1:],
            "base_returns_after_change": returns,
        }

    return {
        "arm": a.arm,
        "seed": a.seed,
        "warmup": reference,
        "episodes": episodes,
        "by_change": by_change,
        "cumulative_surprise": trace[:, :, 0].sum(0).tolist(),
        "post_warmup_cumulative_surprise":
            trace[a.warmup:, :, 0].sum(0).tolist(),
        "paired_comparison": "Run plot2.py with both arm directories.",
    }


# ------------------------------------------------------------ main

def main(policy=None):
    global dev
    a = arguments()
    device = a.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)

    if dev.type == "cuda" and dev.index is not None:
        torch.cuda.set_device(dev)

    torch.manual_seed(a.seed)

    if dev.type == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 1))

    torch.use_deterministic_algorithms(not a.fast)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = not a.fast
    torch.backends.cuda.matmul.allow_tf32 = a.fast
    torch.backends.cudnn.allow_tf32 = a.fast

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    schedule = make_schedule(a)
    assert schedule == make_schedule(a)
    assert schedule[0]["regime"] == BASE
    assert schedule[-1]["end"] == a.steps
    assert all(
        u["end"] == v["start"] and (a.sham_first or u["regime"] != v["regime"])
        for u, v in zip(schedule, schedule[1:])
    )

    policy_name = "uniform" if policy is None else getattr(
        policy, "__name__", "custom"
    )

    config = {
        **vars(a),
        "policy": policy_name,
        "actual_device": str(dev),
        "torch_version": str(torch.__version__),
        "train_seed": seed_for(a, 100),
        "fit_seed": seed_for(a, 1000),
        "test_seed": seed_for(a, 2000),
        "schema": 1,
    }
    dump(out / "config.json", config)
    dump(out / "schedule.json", schedule)

    for i, s in enumerate(schedule):
        print(f'{i:2d}  {s["start"]:5d}..{s["end"]:5d}  {s["regime"]}',
              flush=True)

    started = time.perf_counter()
    model = Learner(a)
    worlds = World(a.n, seed_for(a, 100), a.hidden_p)
    fit, test = make_banks(a)

    # Disjoint RNG namespaces, independent simulator objects and frames.
    for r in test:
        assert not torch.equal(worlds.frame[0], test[r][0][0])
        assert not torch.equal(worlds.frame[0], fit[r][0][0])

    if not a.no_gif:
        for r in a.changes:
            make_gif(a, r, out)

    consumers = None
    seen = []
    records = []
    t = 0
    trace = torch.empty((a.steps, 4, 2), device=dev)
    last_flush = 0
    refitted = set()

    with open(out / "eval.jsonl", "w", encoding="utf-8") as log, \
         open(out / "surprise.jsonl", "w", encoding="utf-8") as stream:

        def flush_trace(end, segment, regime):
            nonlocal last_flush
            if end <= last_flush:
                return

            chunk = trace[last_flush:end].cpu()
            if not torch.isfinite(chunk).all():
                raise FloatingPointError(
                    f"Nonfinite prediction statistics before step {end}"
                )

            for j, pair in enumerate(chunk.tolist()):
                row = {
                    "step": last_flush + j + 1,
                    "segment": segment,
                    "regime": regime,
                    "error": [p[0] for p in pair],
                    "energy": [p[1] for p in pair],
                    "normalized": [p[0] / max(p[1], 1e-8) for p in pair],
                }
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            last_flush = end

        def checkpoint(i, seg, event):
            age = t - seg["start"]
            regime = seg["regime"]
            flush_trace(t, i, regime)

            metrics = {r: evaluate(model, consumers, test[r])
                       for r in seen}

            refits = {}
            do_refit = (
                t == a.steps or
                (a.refit_every > 0 and t % a.refit_every == 0)
            )

            if do_refit and t > a.warmup:
                for r in dict.fromkeys([BASE, regime]):
                    if (t, r) not in refitted:
                        refits[r] = refit(model, fit[r], test[r], a)
                        refitted.add((t, r))

            row = {
                "step": t,
                "arm": a.arm,
                "segment": i,
                "age": age,
                "regime": regime,
                "event": event,
                "metrics": metrics,
                "refit": refits,
            }
            records.append(row)
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()

            if event in ("exit", "warmup"):
                model.assert_frozen()

            score = metrics[regime]["inverse_acc"][-1]
            old = metrics[BASE]["probe_std"]
            elapsed = time.perf_counter() - started
            print(f"{a.arm} t={t:5d} {event:7s} {regime:10s} "
                  f"own={score:.3f} old_std={old:.3f} "
                  f"{elapsed:.1f}s", flush=True)

        for i, seg in enumerate(schedule):
            r = seg["regime"]
            assert t == seg["start"] == worlds.t

            if r not in seen:
                seen.append(r)

            if i > 0:
                if a.arm == "F_reset_pred":
                    model.reset_pred()  # exit is pre-reset, entry is post-reset
                checkpoint(i, seg, "entry")

            while t < seg["end"]:
                action = None
                if policy is not None:
                    action = model.policy_actions(worlds.observe(r), policy)

                x0, act, x1 = worlds.step(r, action)
                trace[t] = model.step_grad(x0, act, x1)
                t += 1
                age = t - seg["start"]

                if i == 0:
                    if t == a.warmup:
                        consumers = Consumers(model, fit[BASE], a)
                        if a.arm != "A":
                            model.freeze()
                        checkpoint(i, seg, "warmup")
                    elif t % a.eval_every == 0:
                        flush_trace(t, i, r)
                    continue

                if t == seg["end"]:
                    checkpoint(i, seg, "exit")
                elif (age in (100, 300) or t % a.eval_every == 0 or
                      (a.refit_every > 0 and t % a.refit_every == 0)):
                    checkpoint(i, seg, "eval")

    assert t == a.steps == worlds.t == last_flush
    model.assert_frozen()

    cpu_trace = trace.cpu().double()
    summary = summarize(a, schedule, records, cpu_trace)
    summary["elapsed_seconds"] = time.perf_counter() - started
    dump(out / "summary.json", summary)

    print(f"Finished {a.arm} in {summary['elapsed_seconds']:.1f}s")
    print(f"Results in {out}")


if __name__ == "__main__":
    main()
