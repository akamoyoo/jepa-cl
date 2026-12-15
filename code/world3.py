#!/usr/bin/env python3
"""
World3 v1: continuous inertial visual prediction.

Dependencies:
    Python 3.10+
    PyTorch 2.x
    Pillow

Examples:
    python world3.py --model single --arm A --out runs/single
    python world3.py --model recurrent --arm A --out runs/recurrent
    python world3.py --model shuffle --arm A --out runs/shuffle

Time convention:
    t counts completed environment transitions.
    There is no learner notification of a regime boundary,
    except for explicitly requested freezing/reset controls.

The visual frontend uses only RGB pixels.
Simulator labels are used exclusively for evaluation.

No backpropagation through time.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import copy
import json
import math
import random
import time
from collections import deque
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw


NA = 7
GRID = 8
D = GRID * GRID
HORIZONS = (1, 4, 16)
ACTION_NAMES = ("up", "down", "left", "right", "cw", "ccw", "stay")
STD_VERSION = "featurewise-population-v1"
DEV = None


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="recurrent",
                   choices=["single", "two", "eight",
                            "recurrent", "shuffle"])
    p.add_argument("--arm", default="A",
                   choices=["A", "F", "F_all", "F_reset_pred", "F_rand"])
    p.add_argument("--steps", type=int, default=3400)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--fixed", type=int, default=600)
    p.add_argument("--seed", type=int, default=91)
    p.add_argument("--out", default="world3_run")
    p.add_argument("--device", default="auto")
    p.add_argument("--size", type=int, choices=[32, 64], default=32)
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--test-n", type=int, default=256)
    p.add_argument("--probe-n", type=int, default=512)
    p.add_argument("--rho", type=float, default=.50)
    p.add_argument("--alt-rho", type=float, default=.875)
    p.add_argument("--impulse", type=float, default=2.)
    p.add_argument("--vmax", type=float, default=4.)
    p.add_argument("--memory", type=float, default=.65)
    p.add_argument("--dim", type=int, default=96)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--ridge", type=float, default=.01)
    p.add_argument("--burn", type=int, default=24)
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--sham-first", action="store_true")
    p.add_argument("--reset-optimizer", action="store_true")
    p.add_argument("--reset-memory", action="store_true")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--fast", action="store_true")
    p.add_argument("--save-banks", action="store_true")
    p.add_argument("--warmup-eval-every", type=int, default=0)
    p.add_argument("--freeze-at", type=int)
    p.add_argument("--norm-horizon", action="store_true")
    a = p.parse_args()
    if a.warmup_eval_every < 0:
        p.error("Require warmup-eval-every >= 0")
    if a.freeze_at is not None and (
        a.arm != "F" or not 0 <= a.freeze_at <= a.steps
    ):
        p.error("--freeze-at requires F and 0 <= N <= steps")

    if not 1 <= a.warmup <= a.steps:
        p.error("Require 1 <= warmup <= steps")
    if min(a.fixed, a.n, a.test_n, a.probe_n,
           a.dim, a.log_every, a.threads) < 1:
        p.error("Positive sizes required")
    if a.n < 2 or a.test_n < 2 or a.probe_n < 2:
        p.error("At least two environments required")
    if a.test_n % 2 or a.probe_n % 2:
        p.error("Use even test-n and probe-n")
    if a.burn < 8:
        p.error("Use burn >= 8")
    if not 0 <= a.memory < 1:
        p.error("Require 0 <= memory < 1")
    if not all(0 <= r < 1 for r in (a.rho, a.alt_rho)):
        p.error("Require 0 <= rho < 1")
    if min(a.impulse, a.vmax, a.ridge, a.lr) <= 0:
        p.error("Positive physical and learning parameters required")
    return a


def generator(seed):
    return torch.Generator(device=DEV).manual_seed(seed)


def dump(path, obj):
    with open(path, "w", encoding="utf8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def schedule(a):
    result = [(0, a.warmup, "base")]
    start = a.warmup
    j = 0
    while start < a.steps:
        end = min(start + a.fixed, a.steps)
        regime = "alt" if j % 2 == 0 else "base"
        if a.sham_first and j == 0:
            regime = "base"
        result.append((start, end, regime))
        start = end
        j += 1
    return result


def rho_for(a, name):
    return a.rho if name == "base" else a.alt_rho


def scalar(x):
    return float(x.detach().cpu())


def accuracy(logits, y):
    return scalar((logits.argmax(1) == y).float().mean())


def clone_state(module):
    return {
        k: v.detach().clone()
        for k, v in module.state_dict().items()
    }


def relative_update(module, old):
    num = torch.zeros((), device=DEV)
    den = torch.zeros((), device=DEV)
    for k, v in module.state_dict().items():
        if v.is_floating_point():
            num += (v - old[k]).square().sum()
            den += old[k].square().sum()
    return scalar((num / den.clamp_min(1e-12)).sqrt())


def effective_rank(x):
    x = x.float() - x.float().mean(0)
    s = torch.linalg.svdvals(x)
    p = s.square()
    p = p / p.sum().clamp_min(1e-12)
    return scalar((-(p * p.clamp_min(1e-12).log()).sum()).exp())


class World:
    """World2-style toroidal scene with controlled translational inertia."""

    def __init__(self, a, n, seed):
        self.a = a
        self.n = n
        self.s = a.size
        self.g = generator(seed)
        self.kw = dict(device=DEV, generator=self.g)

        q = torch.arange(self.s, device=DEV)
        self.yy, self.xx = torch.meshgrid(q, q, indexing="ij")

        self.moves = torch.tensor(
            [[0., -1.], [0., 1.], [-1., 0.], [1., 0.],
             [0., 0.], [0., 0.], [0., 0.]], device=DEV
        )
        self.rot = torch.tensor(
            [0, 0, 0, 0, 1, -1, 0], device=DEV
        )

        self.bg = F.interpolate(
            torch.rand(n, 3, 4, 4, **self.kw),
            size=(self.s, self.s),
            mode="bilinear", align_corners=False
        )
        self.bg = .12 + .43 * self.bg
        self.bg[:, 0] *= .6

        self.pos = torch.randint(
            self.s, (n, 3, 2), **self.kw
        ).float()
        self.vel = torch.zeros(n, 2, device=DEV)
        self.ori = torch.randint(4, (n, 3), **self.kw)
        self.color = .55 + .25 * torch.rand(n, 3, 3, **self.kw)
        self.color[:, 0] = torch.tensor(
            [.98, .32, .18], device=DEV
        )

        self.t = 0
        self.frame = self.render()

    def render(self):
        im = self.bg
        half = self.s // 2

        for j in (2, 1, 0):
            px = self.pos[:, j, 0, None, None].round()
            py = self.pos[:, j, 1, None, None].round()

            x = (self.xx - px + half) % self.s - half
            y = (self.yy - py + half) % self.s - half
            r = self.ori[:, j, None, None]

            u = torch.where(
                r == 0, x,
                torch.where(r == 1, y,
                            torch.where(r == 2, -x, -y))
            )
            v = torch.where(
                r == 0, y,
                torch.where(r == 1, -x,
                            torch.where(r == 2, -y, x))
            )

            mask = (
                ((u >= -3) & (u <= -1) & (v.abs() <= 3)) |
                ((v >= 1) & (v <= 3) & (u.abs() <= 3))
            )
            paint = self.color[:, j, :, None, None]
            im = torch.where(mask[:, None], paint, im)

        im = (im + .04 * torch.randn(im.shape, **self.kw)).clamp(0, 1)
        return (im - .4) / .25

    def state_dict(self):
        return {
            "pos": self.pos.clone(),
            "vel": self.vel.clone(),
            "ori": self.ori.clone(),
            "color": self.color.clone(),
            "bg": self.bg.clone(),
            "frame": self.frame.clone(),
            "rng": self.g.get_state(),
            "t": self.t,
        }

    def load_state_dict(self, state):
        for key in ("pos", "vel", "ori", "color", "bg", "frame"):
            setattr(self, key, state[key].clone())
        self.g.set_state(state["rng"])
        self.t = state["t"]

    def fork(self):
        other = copy.copy(self)
        other.g = generator(0)
        other.kw = dict(device=DEV, generator=other.g)
        other.load_state_dict(self.state_dict())
        return other

    def advance(self, vel, rho, act):
        v = rho * vel + self.a.impulse * self.moves[act]
        return v * (self.a.vmax / v.norm(dim=1, keepdim=True).clamp_min(1e-8)).clamp(max=1.)

    @torch.no_grad()
    def step(self, rho, action=None):
        acts = torch.randint(NA, (self.n, 3), **self.kw)
        if action is not None:
            acts[:, 0] = action

        act = acts[:, 0].clone()
        self.vel = self.advance(self.vel, rho, act)

        self.pos[:, 0] = (self.pos[:, 0] + self.vel) % self.s
        self.pos[:, 1:] = (
            self.pos[:, 1:] + 2. * self.moves[acts[:, 1:]]
        ) % self.s
        self.ori = (self.ori + self.rot[acts]) % 4

        self.frame = self.render()
        self.t += 1
        return act, self.frame


@torch.no_grad()
def visual(x):
    """
    Fixed RGB-only visual latent.

    Red chromatic contrast isolates the controlled object approximately.
    No simulator position, velocity or segmentation is supplied.
    """
    rgb = x * .25 + .4
    red = rgb[:, 0:1]
    green = rgb[:, 1:2]
    blue = rgb[:, 2:3]
    salience = torch.sigmoid(
        24. * (red - .5 * (green + blue) - .38)
    )
    z = F.adaptive_avg_pool2d(salience, (GRID, GRID))
    return z.flatten(1) * 4.


class FastState:
    """
    Parameter-free detached history.

    All variants expose the same context dimensionality.
    The recurrent variant uses a short and a long visual trace.
    """

    def __init__(self, a, seed):
        self.a = a
        self.g = generator(seed)
        self.reset()

    def reset(self):
        self.queue = deque(maxlen=7)
        self.trace = None

    def state_dict(self):
        return {
            "queue": [x.clone() for x in self.queue],
            "trace": None if self.trace is None else self.trace.clone(),
            "rng": self.g.get_state(),
        }

    def load_state_dict(self, state):
        self.queue = deque(
            [x.clone() for x in state["queue"]], maxlen=7
        )
        self.trace = state["trace"]
        self.g.set_state(state["rng"])

    @torch.no_grad()
    def read(self, z, donor=None):
        model = self.a.model
        zero = torch.zeros_like(z)

        if model == "single" or not self.queue:
            return torch.cat([zero] * 7, dim=1)

        previous = self.queue[-1]
        if model == "two":
            return torch.cat([z - previous] + [zero] * 6, dim=1)

        if model == "eight":
            history = list(reversed(self.queue))
            differences = [z - x for x in history]
            return torch.cat(
                differences + [zero] * (7 - len(differences)), dim=1
            )

        trace = self.trace
        if model == "shuffle":
            if donor is None:
                n = len(z)
                offset = torch.randint(
                    1, n, (), generator=self.g, device=DEV
                )
                donor = (torch.arange(n, device=DEV) + offset) % n
            previous = previous[donor]
            trace = trace[donor]

        return torch.cat(
            [z - previous, z - trace] + [zero] * 5, dim=1
        )

    @torch.no_grad()
    def push(self, z):
        z = z.detach()
        self.queue.append(z)
        if self.trace is None:
            self.trace = z.clone()
        else:
            m = self.a.memory
            self.trace = (m * self.trace + (1. - m) * z).detach()


class Encoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.current = nn.Sequential(
            nn.Linear(D, 128),
            nn.GELU(),
        )
        self.context = nn.Sequential(
            nn.Linear(7 * D, 128),
            nn.GELU(),
        )
        self.mix = nn.Sequential(
            nn.Linear(256, 192),
            nn.GELU(),
            nn.Linear(192, dim),
        )

    def forward(self, z, context):
        c = self.current(z)
        h = self.context(context)
        return self.mix(torch.cat([c, h], dim=1))


class Predictor(nn.Module):
    def __init__(self, dim, width=192, horizons=HORIZONS):
        super().__init__()
        self.heads = nn.ModuleDict({
            str(h): nn.Sequential(
                nn.Linear(dim + NA * h, width),
                nn.GELU(),
                nn.Linear(width, width),
                nn.GELU(),
                nn.Linear(width, D),
            )
            for h in horizons
        })

    def forward(self, state, actions):
        h = actions.shape[1]
        onehot = F.one_hot(actions, NA).float().flatten(1)
        return self.heads[str(h)](
            torch.cat([state, onehot], dim=1)
        )


class RunningStats:
    """Causal feature statistics from training observations only."""

    def __init__(self, dim):
        self.mean = torch.zeros(dim, device=DEV)
        self.var = torch.ones(dim, device=DEV)
        self.count = 0

    @torch.no_grad()
    def update(self, x):
        mean = x.mean(0)
        var = x.var(0, unbiased=False)
        if self.count == 0:
            self.mean.copy_(mean)
            self.var.copy_(var)
        else:
            rate = .02
            delta = mean - self.mean
            self.var = (
                (1. - rate) * self.var + rate * var
                + rate * (1. - rate) * delta.square()
            )
            self.mean.lerp_(mean, rate)
        self.count += 1

    def state_dict(self):
        return {
            "mean": self.mean.clone(),
            "var": self.var.clone(),
            "count": self.count,
            "version": STD_VERSION,
        }


def standardized(x, stats):
    return (
        (x - stats["mean"])
        / (stats["var"] + 1e-5).sqrt()
    )


class Learner:
    """
    Online updates using delayed visual targets.

    A stored training item contains detached visual observations
    and detached fast state, never an old autograd graph.

    Each completed transition can supervise horizons 1, 4 and 16.
    """

    def __init__(self, a):
        self.a = a
        self.enc = Encoder(a.dim).to(DEV)
        self.pred = Predictor(a.dim).to(DEV)
        self.initial_pred = clone_state(self.pred)
        self.fast = FastState(a, a.seed + 200)
        self.stats = RunningStats(a.dim)
        self.pending = deque(maxlen=max(HORIZONS))
        self.persistence = {}
        self.freeze_step = (0 if a.arm == "F_rand" else
                            a.warmup if a.freeze_at is None else a.freeze_at)
        self.freeze_if_needed(0)
        self.reset_optimizer()

    def reset_optimizer(self):
        self.opt = torch.optim.AdamW(
            list(self.enc.parameters()) + list(self.pred.parameters()),
            lr=self.a.lr, weight_decay=1e-4
        )

    def freeze_if_needed(self, t):
        if t != self.freeze_step:
            return
        if self.a.arm != "A":
            self.enc.requires_grad_(False)
        if self.a.arm == "F_all":
            self.pred.requires_grad_(False)

    def boundary(self):
        if self.a.arm == "F_reset_pred":
            self.pred.load_state_dict(self.initial_pred)
            for p in self.pred.parameters():
                self.opt.state.pop(p, None)

        if self.a.reset_optimizer:
            self.reset_optimizer()

        if self.a.reset_memory:
            self.fast.reset()

    @torch.no_grad()
    def observe(self, z):
        context = self.fast.read(z)
        self.fast.push(z)
        state = self.enc(z, context)
        self.stats.update(state)
        return context

    def update(self, z, context, action, target):
        self.pending.append((
            z.detach(), context.detach(), action.detach()
        ))
        history = list(self.pending)
        losses = {}

        with torch.set_grad_enabled(
            any(p.requires_grad for p in self.pred.parameters())
            or any(p.requires_grad for p in self.enc.parameters())
        ):
            for h in HORIZONS:
                if len(history) < h:
                    continue

                source, stored_context, _ = history[-h]
                actions = torch.stack(
                    [item[2] for item in history[-h:]], dim=1
                )
                state = self.enc(source, stored_context)
                delta = self.pred(state, actions)
                residual = target - source
                losses[h] = (
                    (delta - residual).square().sum(1).mean()
                )

                if self.a.norm_horizon:
                    p = residual.detach().square().sum(1).mean()
                    avg = self.persistence.get(h, p).lerp(p, .02)
                    self.persistence[h] = avg
                    losses[h] = losses[h] / avg.clamp_min(1e-8)

            total = torch.stack(list(losses.values())).mean()

            if total.requires_grad:
                self.opt.zero_grad(set_to_none=True)
                total.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.enc.parameters())
                    + list(self.pred.parameters()), 5.
                )
                self.opt.step()

        return {
            str(h): loss.detach()
            for h, loss in losses.items()
        }


def position_label(w):
    p = w.pos[:, 0]
    return (
        (p[:, 0] >= w.s / 2).long()
        + 2 * (p[:, 1] >= w.s / 2).long()
    )


def velocity_label(w):
    vx, vy = w.vel.unbind(1)
    return torch.stack(
        [-vy, vy, -vx, vx], dim=1
    ).argmax(1)


@torch.no_grad()
def make_natural(a, n, rho, seed):
    """
    Independent continuous trajectories with different environments.
    Features are cached, simulator labels are evaluation-only.
    """
    w = World(a, n, seed)
    past = []

    for _ in range(a.burn):
        past.append(visual(w.frame))
        w.step(rho)

    z = visual(w.frame)
    position = position_label(w)
    velocity = velocity_label(w)
    moving = w.vel.norm(dim=1) > .15

    actions = []
    future = {}

    for h in range(1, max(HORIZONS) + 1):
        act, frame = w.step(rho)
        actions.append(act)
        if h in HORIZONS:
            future[h] = visual(frame)

    return {
        "past": torch.stack(past),
        "z": z,
        "pos": position,
        "vel": velocity,
        "moving": moving,
        "actions": torch.stack(actions, dim=1),
        "future": future,
        "seed": seed,
    }


@torch.no_grad()
def make_paired(a, n, rho, seed):
    """Reflect horizontal actions and translate starts on the torus."""
    m = n // 2
    left = World(a, m, seed)
    right = left.fork()
    g = generator(seed + 101)
    flip = torch.tensor([0, 1, 3, 2, 4, 5, 6], device=DEV)
    acts = torch.randint(NA, (a.burn, m), device=DEV, generator=g)
    # Condition only on a defined sign. Replay the same clipped dynamics.
    for _ in range(100):
        v = torch.zeros_like(left.vel)
        dx = torch.zeros_like(v[:, 0])
        for act in acts:
            v = left.advance(v, rho, act)
            dx += v[:, 0]
        bad = v[:, 0] == 0
        if not bad.any():
            break
        acts = torch.where(bad, torch.randint(
            NA, acts.shape, device=DEV, generator=g), acts)
    else:
        raise RuntimeError("Cannot sample nonzero horizontal velocity")

    # Sort by sign, retaining a uniform continuous endpoint.
    acts = torch.where(v[:, 0] > 0, flip[acts], acts)
    dx = torch.where(v[:, 0] > 0, -dx, dx)
    anchor = left.pos[:, 0, 0] + torch.rand(m, device=DEV, generator=g)
    left.pos[:, 0, 0] = (anchor - dx) % left.s
    right.pos[:, 0, 0] = (anchor + dx) % left.s
    left.frame, right.frame = left.render(), right.render()
    past = []
    for act, reflected in zip(acts, flip[acts]):
        past.append(torch.cat([visual(left.frame), visual(right.frame)]))
        left.step(rho, act)
        right.step(rho, reflected)

    for w in (left, right):
        err = (w.pos[:, 0, 0] - anchor + w.s / 2) % w.s - w.s / 2
        assert err.abs().max() < 2e-5 * a.burn
        w.pos[:, 0, 0] = anchor % w.s  # remove wrap roundoff only
        w.frame = w.render()
    assert torch.equal(left.vel[:, 0], -right.vel[:, 0])
    assert torch.equal(left.vel[:, 1], right.vel[:, 1])
    return finish_pair(left, right, past, rho, seed, None)


@torch.no_grad()
def make_impulse(a, n, rho, seed):
    m = n // 2
    w = World(a, m, seed)

    # Randomize distractors and initial scene.
    for _ in range(a.burn):
        w.step(rho)

    # Define a visual anchor with zero controlled velocity.
    w.vel.zero_()
    w.pos[:, 0] = w.pos[:, 0].round() % w.s
    anchor = w.pos[:, 0].clone()
    w.frame = w.render()

    left = w.fork()
    right = w.fork()

    speed = min(a.impulse, a.vmax)

    # The last action is an impulse. The previous seven or more
    # observations are stationary for the controlled object.
    left.pos[:, 0, 0] = (anchor[:, 0] + speed) % w.s
    right.pos[:, 0, 0] = (anchor[:, 0] - speed) % w.s

    left.frame = left.render()
    right.frame = right.render()

    stay = torch.full((m,), 6, dtype=torch.long, device=DEV)
    go_left = torch.full_like(stay, 2)
    go_right = torch.full_like(stay, 3)

    past = []
    for _ in range(a.burn - 1):
        past.append(torch.cat([
            visual(left.frame), visual(right.frame)
        ]))
        left.step(rho, stay)
        right.step(rho, stay)

    past.append(torch.cat([
        visual(left.frame), visual(right.frame)
    ]))

    left.step(rho, go_left)
    right.step(rho, go_right)

    # Avoid floating-point wrap differences at the common anchor.
    left.pos[:, 0] = anchor
    right.pos[:, 0] = anchor
    left.frame = left.render()
    right.frame = right.render()

    assert torch.equal(left.vel, -right.vel)
    return finish_pair(left, right, past, rho, seed, stay)


def finish_pair(left, right, past, rho, seed, stay):
    m = left.n
    assert torch.equal(left.frame, right.frame)
    assert torch.equal(left.ori, right.ori)
    assert torch.equal(left.pos, right.pos)

    z = torch.cat([visual(left.frame), visual(right.frame)])
    y = torch.cat([
        torch.zeros(m, dtype=torch.long, device=DEV),
        torch.ones(m, dtype=torch.long, device=DEV),
    ])

    future = {}
    shared = []
    for h in range(1, max(HORIZONS) + 1):
        act, _ = left.step(rho, stay)
        other, _ = right.step(rho, stay)
        assert torch.equal(act, other)
        shared.append(act)
        if h in HORIZONS:
            future[h] = torch.cat([
                visual(left.frame), visual(right.frame)
            ])

    # The same donor history is assigned to both twins.
    # The donor comes from another scene whenever possible.
    idx = torch.arange(m, device=DEV)
    donor_g = generator(seed + 719)
    if m > 1:
        shift = torch.randint(1, m, (), generator=donor_g, device=DEV)
        idx = (idx + shift) % m

    sign = torch.randint(2, (m,), generator=donor_g, device=DEV)
    donor = idx + sign * m
    donor = torch.cat([donor, donor])

    assert torch.equal(z[:m], z[m:])

    return {
        "past": torch.stack(past),
        "z": z,
        "y": y,
        "donor": donor,
        "actions": torch.stack(shared, 1).repeat(2, 1),
        "future": future,
        "seed": seed,
        "rho": rho,
    }


@torch.no_grad()
def build_bank(a, name):
    rho = rho_for(a, name)

    # Use matching random streams across regimes and arms.
    origin = a.seed * 10000 + 3000

    return {
        "natural_fit": make_natural(a, a.probe_n, rho, origin + 1),
        "natural_test": make_natural(a, a.test_n, rho, origin + 2),
        "impulse_fit": make_impulse(a, a.probe_n, rho, origin + 3),
        "impulse_test": make_impulse(a, a.test_n, rho, origin + 4),
        "pair_fit": make_paired(a, a.probe_n, rho, origin + 5),
        "pair_test": make_paired(a, a.test_n, rho, origin + 6),
        "stream": ceiling_stream(a, rho, origin + 7),
    }


@torch.no_grad()
def features(model, data):
    fast = FastState(model.a, data["seed"] + 901)
    for z in data["past"]:
        fast.push(z)
    z = data["z"]
    context = fast.read(z, donor=data.get("donor"))
    return model.enc(z, context)


@torch.no_grad()
def ceiling_stream(a, rho, seed):
    w = World(a, 128, seed)
    fast = FastState(a, seed + 1)
    for _ in range(a.burn):
        fast.push(visual(w.frame))
        w.step(rho)
    zs, cs, acts = [], [], []
    for _ in range(32 + 4):
        z = visual(w.frame)
        zs.append(z)
        cs.append(fast.read(z))
        fast.push(z)
        acts.append(w.step(rho)[0])
    z = torch.stack(zs)
    return (z[:32].flatten(0, 1), torch.cat(cs[:32]),
            torch.stack(acts).unfold(0, 4, 1)[:32].flatten(0, 1),
            {h: (z[h:h+32] - z[:32]).flatten(0, 1) for h in (1, 4)})


@torch.no_grad()
def ceiling(model, bank):
    z, context, actions, targets = bank["stream"]
    x = model.enc(z, context)
    stats = dict(mean=x.mean(0), var=x.var(0, unbiased=False))
    x = standardized(x, stats)
    seed = bank["natural_fit"]["seed"] + 800
    # Modules initialize on CPU. Never reseed the learner's CUDA stream.
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        pred = Predictor(model.a.dim, 384, (1, 4)).to(DEV)
    g = generator(seed + 1)
    opt = torch.optim.AdamW(pred.parameters(), lr=.002)
    with torch.enable_grad():
        for _ in range(160):
            i = torch.randint(len(x), (256,), device=DEV, generator=g)
            loss = sum(F.mse_loss(pred(x[i], actions[i, :h]), y[i])
                       for h, y in targets.items())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return pred, stats


class Ridge:
    """Closed-form linear classification with an unpenalized intercept."""

    def __init__(self, x, y, classes, ridge, old=None):
        self.old = old
        target = F.one_hot(y, classes).float()
        if old is not None:
            target = target - old(x)
            # Columns of weight span the old readout's input directions.
            w = old.weight.double()
            self.proj = (torch.eye(len(w), device=DEV, dtype=w.dtype)
                         - w @ torch.linalg.pinv(w, rtol=1e-6)).float()
            x = x @ self.proj
        self.mean = x.mean(0)
        centered = x - self.mean
        self.bias = target.mean(0)
        target = target - self.bias

        eye = torch.eye(x.shape[1], device=DEV)
        gram = centered.T @ centered
        strength = ridge * len(x)
        self.weight = torch.linalg.solve(
            gram + strength * eye,
            centered.T @ target
        )

    def __call__(self, x):
        if self.old is not None:
            return self.old(x) + (x @ self.proj - self.mean) @ self.weight + self.bias
        return (x - self.mean) @ self.weight + self.bias


def fit_probes(a, natural, pair, nf, pf, old=None):
    old = old or {}
    mask = natural["moving"]
    if not mask.any():
        mask = torch.ones_like(mask)

    return {
        "pos": Ridge(nf, natural["pos"], 4, a.ridge, old.get("pos")),
        "vel": Ridge(nf[mask], natural["vel"][mask], 4, a.ridge, old.get("vel")),
        **{k: Ridge(x, pair["y"], 2, a.ridge, old.get(k))
           for k, x in pf.items()},
    }


def score_probes(probes, natural, pair, nf, pf):
    mask = natural["moving"]
    result = {
        "pos": accuracy(probes["pos"](nf), natural["pos"]),
        **{k: accuracy(probes[k](x), pair["y"]) for k, x in pf.items()},
    }
    result["vel"] = (
        accuracy(probes["vel"](nf[mask]), natural["vel"][mask])
        if mask.any() else None
    )
    return result


def pair_features(model, bank, split):
    return {k: features(model, bank[k + "_" + split])
            for k in ("pair", "impulse")}


def std_pairs(pf, stats):
    return {k: standardized(x, stats) for k, x in pf.items()}


class Consumers:
    """Readout weights and baseline statistics frozen after warmup."""

    @torch.no_grad()
    def __init__(self, model, bank):
        self.a = model.a
        self.stats = model.stats.state_dict()
        self.old_pred = copy.deepcopy(model.pred).requires_grad_(False)

        natural = bank["natural_fit"]
        pair = bank["pair_fit"]
        nf = features(model, natural)
        pf = pair_features(model, bank, "fit")
        self.snapshot = copy.copy(model)
        self.snapshot.enc = copy.deepcopy(model.enc).requires_grad_(False)

        self.raw = fit_probes(self.a, natural, pair, nf, pf)
        self.std = fit_probes(
            self.a, natural, pair,
            standardized(nf, self.stats),
            std_pairs(pf, self.stats)
        )

    @torch.no_grad()
    def score(self, model, bank, nf, pf):
        natural = bank["natural_test"]
        pair = bank["pair_test"]
        live = model.stats.state_dict()

        result = {
            "raw": score_probes(
                self.raw, natural, pair, nf, pf
            ),
            "std": score_probes(
                self.std, natural, pair,
                standardized(nf, self.stats),
                std_pairs(pf, self.stats)
            ),
            "online_std": score_probes(
                self.std, natural, pair,
                standardized(nf, live),
                std_pairs(pf, live)
            ),
        }

        fit_n = bank["natural_fit"]
        fit_p = bank["pair_fit"]
        fit_nf = features(model, fit_n)
        fit_pf = pair_features(model, bank, "fit")

        for key, enc in (("plus", model), ("snapshot_plus", self.snapshot)):
            fn, fp, tn, tp = fit_nf, fit_pf, nf, pf
            if enc is self.snapshot:
                fn, fp = features(enc, fit_n), pair_features(enc, bank, "fit")
                tn, tp = features(enc, natural), pair_features(enc, bank, "test")
            addon = fit_probes(
                self.a, fit_n, fit_p, standardized(fn, self.stats),
                std_pairs(fp, self.stats), self.std
            )
            result[key] = score_probes(
                addon, natural, pair, standardized(tn, self.stats),
                std_pairs(tp, self.stats)
            )

        # Refit is deliberately identified as supervised adaptation.
        mu = fit_nf.mean(0)
        var = fit_nf.var(0, unbiased=False)
        stats = {"mean": mu, "var": var}

        refit = fit_probes(
            self.a, fit_n, fit_p,
            standardized(fit_nf, stats),
            std_pairs(fit_pf, stats)
        )
        result["refit"] = score_probes(
            refit, natural, pair,
            standardized(nf, stats),
            std_pairs(pf, stats)
        )
        return result


@torch.no_grad()
def inverse_score(pred, state, data):
    n = len(state)
    candidates = torch.arange(NA, device=DEV)
    actions = candidates[None, :].expand(n, NA).reshape(-1, 1)

    expanded = (
        state[:, None, :]
        .expand(n, NA, state.shape[1])
        .reshape(n * NA, -1)
    )
    output = pred(expanded, actions).reshape(n, NA, D)
    target = data["future"][1] - data["z"]
    error = (output - target[:, None]).square().sum(2)

    y = data["actions"][:, 0]
    result = {
        "accuracy": scalar((error.argmin(1) == y).float().mean()),
        "action_error": [],
    }
    own = error.gather(1, y[:, None]).squeeze(1)

    for j in range(NA):
        mask = y == j
        result["action_error"].append(
            scalar(own[mask].mean()) if mask.any() else None
        )
    return result


@torch.no_grad()
def paired_forecast(pred, state, data, h):
    """
    Two-alternative forced choice with half credit for ties.
    Equal targets are reported separately.
    """
    n = len(state)
    m = n // 2
    z = data["z"]
    target = data["future"][h]
    actions = data["actions"][:, :h]

    estimated = z + pred(state, actions)
    alternative = torch.cat([target[m:], target[:m]])

    correct_error = (estimated - target).square().sum(1)
    wrong_error = (estimated - alternative).square().sum(1)
    separation = (target - alternative).square().sum(1)

    valid = separation > 1e-8
    diff = wrong_error - correct_error
    score = (
        (diff > 1e-6).float()
        + .5 * (diff.abs() <= 1e-6).float()
    )
    score = torch.where(valid, score, torch.full_like(score, .5))

    # Minimum expected squared error under an exactly ambiguous input.
    midpoint_floor = separation.mean() / 4.

    return {
        "choice": scalar(score.mean()),
        "valid_fraction": scalar(valid.float().mean()),
        "mse": scalar(correct_error.mean()),
        "single_mse_floor": scalar(midpoint_floor),
        "target_separation": scalar(separation.mean()),
    }


@torch.no_grad()
def evaluate(model, consumers, bank, exit_eval):
    natural = bank["natural_test"]
    pair = bank["pair_test"]

    nf = features(model, natural)
    pf = pair_features(model, bank, "test")
    if consumers is None:
        fit = bank["natural_fit"]
        x = features(model, fit)
        stats = dict(mean=x.mean(0), var=x.var(0, unbiased=False))
        probes = fit_probes(model.a, fit, bank["pair_fit"], standardized(x, stats),
                            std_pairs(pair_features(model, bank, "fit"), stats))
        result = {"refit": score_probes(
            probes, natural, pair, standardized(nf, stats), std_pairs(pf, stats)
        )}
    else:
        result = consumers.score(model, bank, nf, pf)
        result["old_native"] = inverse_score(consumers.old_pred, nf, natural)
    result["rank"] = effective_rank(nf)
    result["own"] = inverse_score(model.pred, nf, natural)

    result["future"] = {}

    for h in HORIZONS:
        actions = natural["actions"][:, :h]
        residual = natural["future"][h] - natural["z"]
        output = model.pred(nf, actions)
        loss = (output - residual).square().sum(1).mean()
        persistence = residual.square().sum(1).mean()

        result["future"][str(h)] = {
            "mse": scalar(loss),
            "persistence": scalar(persistence),
            "normalized": scalar(loss / persistence.clamp_min(1e-8)),
        }

    if exit_eval:
        strong, stats = ceiling(model, bank)
    for key, name in (("pair", "natural"), ("impulse", "impulse")):
        x = pf[key]
        data = bank[key + "_test"]
        l, r = x.chunk(2)
        gap = scalar((l - r).square().mean().sqrt())
        scores = {str(h): paired_forecast(model.pred, x, data, h)
                  for h in HORIZONS}
        detail = {"state_gap": gap, "future": scores}
        result[name] = detail
        if key == "pair":
            result["pair_state_gap"] = gap
            result["paired_future"] = scores
        if exit_eval:
            detail["C"] = {
                str(h): paired_forecast(strong, standardized(x, stats), data, h)
                for h in (1, 4)
            }
        if model.a.model in ("single", "shuffle"):
            if not torch.equal(l, r):
                raise RuntimeError(f"{name} input identity violated")
            for k in ("raw", "std", "online_std", "refit", "plus", "snapshot_plus"):
                if k in result and result[k][key] != .5:
                    raise RuntimeError(f"{name} velocity leakage in {k}")
            for item in [*scores.values(), *detail.get("C", {}).values()]:
                if item["choice"] != .5:
                    raise RuntimeError(f"{name} future leakage")

    return result


def timeline(a, records, plan, path):
    width = 1300
    height = 100 + 6 * len({r for _, _, r in plan}) * 205
    left = 82
    right = width - 35
    top = 90
    panel_height = 180
    panel_gap = 25

    im = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(im)

    def xpos(t):
        return left + (right - left) * t / max(a.steps, 1)

    panels = []
    for k, name in (("pair", "natural"), ("impulse", "impulse")):
        panels.append((name + " sign", [
            (label, color, lambda r, j=j, k=k: r.get(j, {}).get(k))
            for j, label, color in [
                ("std", "old", "#1769aa"), ("plus", "old+res", "#d97706"),
                ("snapshot_plus", "snapshot+res", "#9a55bd"),
                ("refit", "refit", "#238636"), ("raw", "raw", "#556677")]
        ], .5))
        panels.append((name + " choice", [
            (f"{j} h={h}", color, lambda r, j=j, h=h, name=name:
             r[name].get(j, {}).get(str(h), {}).get("choice"))
            for j, h, color in [
                ("future", 1, "#1769aa"), ("future", 4, "#d97706"),
                ("future", 16, "#238636"), ("C", 1, "#9a55bd"),
                ("C", 4, "#af2431")]
        ], .5))
    panels += [
        (
            "Natural trajectory diagnostics",
            [
                ("position", "#1769aa", lambda r: r.get("std", {}).get("pos")),
                ("velocity", "#d97706", lambda r: r.get("std", {}).get("vel")),
                ("inverse", "#238636", lambda r: r["own"]["accuracy"]),
            ],
            .25
        ),
        (
            "Retention",
            [
                ("raw velocity", "#9a55bd", lambda r: r.get("raw", {}).get("vel")),
                ("std velocity", "#1769aa", lambda r: r.get("std", {}).get("vel")),
                ("online std", "#238636",
                 lambda r: r.get("online_std", {}).get("vel")),
            ],
            .25
        ),
    ]

    draw.text(
        (left, 15),
        f"World3 v1    model={a.model}    arm={a.arm}    "
        f"seed={a.seed}    sham={a.sham_first}",
        fill="#152238"
    )
    draw.text(
        (left, 36),
        f"base rho={a.rho}    alternate rho={a.alt_rho}    "
        f"warmup={a.warmup}    segment={a.fixed}",
        fill="#41566c"
    )

    rows = [(bank, *p) for bank in ("base", "alt")
            if any(bank in r["metrics"] for r in records) for p in panels]
    for index, (regime, title, series, chance) in enumerate(rows):
        title = regime + " / " + title
        y0 = top + index * (panel_height + panel_gap)
        y1 = y0 + panel_height - 30

        def ypos(value):
            return y1 - float(value) * (y1 - y0)

        for start, end, name in plan:
            color = "#fce8d5" if name == "alt" else "#edf4fb"
            draw.rectangle(
                [xpos(start), y0, xpos(end), y1],
                fill=color
            )
            draw.line(
                [xpos(start), y0, xpos(start), y1],
                fill="#b7c2cf"
            )

        for value in (0., .25, .5, .75, 1.):
            y = ypos(value)
            draw.line([left, y, right, y], fill="#d6dce3")
            draw.text((35, y - 5), f"{value:.2f}", fill="#64748b")

        draw.line(
            [left, ypos(chance), right, ypos(chance)],
            fill="#8b98a7", width=2
        )
        draw.text((left, y0 - 18), title, fill="#14263e")

        for j, (label, color, extract) in enumerate(series):
            lx = left + 260 + j * 170
            draw.line([lx, y0 - 12, lx + 22, y0 - 12],
                      fill=color, width=3)
            draw.text((lx + 27, y0 - 18), label, fill=color)

            previous = None

            for record in records:
                if regime not in record["metrics"]:
                    continue
                value = extract(record["metrics"][regime])
                if value is None:
                    continue

                point = (xpos(record["t"]), ypos(value))
                if previous is not None:
                    draw.line([previous, point], fill=color, width=3)
                x, y = point
                draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=color)
                previous = point

        for start, _, _ in plan:
            draw.text(
                (xpos(start) - 8, y1 + 5), str(start), fill="#53677d"
            )
        draw.text((right - 24, y1 + 5), str(a.steps), fill="#53677d")

    im.save(path)


def save_checkpoint(path, model, world, t, consumers):
    payload = {
        "t": t,
        "config": vars(model.a),
        "encoder": model.enc.state_dict(),
        "predictor": model.pred.state_dict(),
        "optimizer": model.opt.state_dict(),
        "fast_state": model.fast.state_dict(),
        "pending": list(model.pending),
        "online_statistics": model.stats.state_dict(),
        "persistence": model.persistence,
        "world": world.state_dict(),
        "torch_rng": torch.get_rng_state(),
    }

    if DEV.type == "cuda":
        payload["cuda_rng"] = torch.cuda.get_rng_state()

    if consumers is not None:
        payload["snapshot_encoder"] = consumers.snapshot.enc.state_dict()
        payload["frozen_statistics"] = consumers.stats
        payload["frozen_predictor"] = consumers.old_pred.state_dict()

        for name in ("raw", "std"):
            probes = getattr(consumers, name)
            payload["probes_" + name] = {
                task: {
                    "mean": probe.mean,
                    "bias": probe.bias,
                    "weight": probe.weight,
                }
                for task, probe in probes.items()
            }

    torch.save(payload, path)


def main():
    global DEV

    a = arguments()
    DEV = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if a.device == "auto" else a.device
    )

    torch.set_num_threads(a.threads)
    random.seed(a.seed)
    torch.manual_seed(a.seed)

    if DEV.type == "cuda":
        torch.cuda.manual_seed_all(a.seed)
        torch.backends.cuda.matmul.allow_tf32 = a.fast
        torch.backends.cudnn.allow_tf32 = a.fast

    if not a.fast:
        torch.use_deterministic_algorithms(True, warn_only=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plan = schedule(a)

    dump(out / "config.json", {
        **vars(a),
        "device_used": str(DEV),
        "standardization": STD_VERSION,
        "horizons": list(HORIZONS),
        "schedule": plan,
        "torch_version": str(torch.__version__),
    })

    print(
        f"World3 model={a.model} arm={a.arm} seed={a.seed} "
        f"device={DEV} steps={a.steps}",
        flush=True
    )

    started = time.perf_counter()
    world = World(a, a.n, a.seed + 100)
    model = Learner(a)

    needed = sorted({r for _, _, r in plan})
    banks = {}

    for name in needed:
        print(f"Building held-out bank: {name}", flush=True)
        banks[name] = build_bank(a, name)
        if a.save_banks:
            torch.save(banks[name], out / f"bank_{name}.pt")

    consumers = None
    records = []
    seen = set()
    t = 0
    training_seconds = 0.
    evaluation_seconds = 0.

    old_enc = clone_state(model.enc)
    old_pred = clone_state(model.pred)

    def synchronize():
        if DEV.type == "cuda":
            torch.cuda.synchronize()

    with (
        open(out / "metrics.jsonl", "w", encoding="utf8") as metrics_file,
        open(out / "train.jsonl", "w", encoding="utf8") as train_file
    ):
        def record(segment, regime, offset, event):
            nonlocal old_enc, old_pred, evaluation_seconds

            synchronize()
            before = time.perf_counter()

            metrics = {
                name: evaluate(model, consumers, banks[name], event == "exit")
                for name in sorted(seen)
            }

            enc_update = relative_update(model.enc, old_enc)
            pred_update = relative_update(model.pred, old_pred)
            old_enc = clone_state(model.enc)
            old_pred = clone_state(model.pred)

            synchronize()
            evaluation_seconds += time.perf_counter() - before

            row = {
                "t": t,
                "segment": segment,
                "offset": offset,
                "event": event,
                "regime": regime,
                "rho": rho_for(a, regime),
                "model": a.model,
                "arm": a.arm,
                "seed": a.seed,
                "sham_first": a.sham_first,
                "encoder_update": enc_update,
                "predictor_update": pred_update,
                "train_seconds": training_seconds,
                "eval_seconds": evaluation_seconds,
                "elapsed_seconds": time.perf_counter() - started,
                "metrics": metrics,
            }

            records.append(row)
            metrics_file.write(json.dumps(row, allow_nan=False) + "\n")
            metrics_file.flush()

            parts = [f"t={t:5d} {event} {regime} +{offset}"]
            for name, r in metrics.items():
                parts.append(f"| {name} inverse={r['own']['accuracy']:.3f} rank={r['rank']:.1f}")
                for k, label in (("pair", "natural"), ("impulse", "impulse")):
                    parts.append(label)
                    for j in ("std", "plus", "snapshot_plus", "refit"):
                        if j in r:
                            parts.append(f"{j}={r[j][k]:.3f}")
                    for j in ("future", "C"):
                        for h, v in r[label].get(j, {}).items():
                            parts.append(f"{j}{h}={v['choice']:.3f}")
            print(" ".join(parts), flush=True)

        for segment, (start, end, regime) in enumerate(plan):
            assert t == start
            rho = rho_for(a, regime)
            seen.add(regime)

            if segment == 0 and a.warmup_eval_every:
                record(segment, regime, 0, "initial")
            if segment > 0:
                model.boundary()
                record(segment, regime, 0, "entry")

            losses_sum = {}
            losses_count = {}
            synchronize()
            block_start = time.perf_counter()

            while t < end:
                z = visual(world.frame)
                context = model.observe(z)
                action, frame = world.step(rho)
                target = visual(frame)

                losses = model.update(z, context, action, target)
                t += 1
                model.freeze_if_needed(t)
                offset = t - start

                for h, loss in losses.items():
                    losses_sum[h] = losses_sum.get(h, 0.) + loss
                    losses_count[h] = losses_count.get(h, 0) + 1

                if t % a.log_every == 0 or t == end:
                    line = {
                        "t": t,
                        "segment": segment,
                        "regime": regime,
                        "rho": rho,
                        "loss": {
                            h: scalar(value / losses_count[h])
                            for h, value in losses_sum.items()
                        },
                    }

                    if not all(
                        math.isfinite(v) for v in line["loss"].values()
                    ):
                        raise RuntimeError(f"Non-finite loss at step {t}")

                    train_file.write(
                        json.dumps(line, allow_nan=False) + "\n"
                    )
                    train_file.flush()
                    losses_sum.clear()
                    losses_count.clear()

                checkpoint = (
                    offset in (10, 100, 300)
                    or (a.eval_every > 0 and offset % a.eval_every == 0)
                )

                if segment == 0:
                    checkpoint = (a.warmup_eval_every > 0
                                  and t % a.warmup_eval_every == 0)
                if checkpoint and t < end:
                    synchronize()
                    training_seconds += time.perf_counter() - block_start
                    record(segment, regime, offset, "probe")
                    synchronize()
                    block_start = time.perf_counter()

            synchronize()
            training_seconds += time.perf_counter() - block_start

            if segment == 0:
                consumers = Consumers(model, banks["base"])
                save_checkpoint(
                    out / "warmup.pt", model, world, t, consumers
                )

            record(segment, regime, end - start, "exit")
            timeline(a, records, plan, out / "timeline.png")

    save_checkpoint(out / "final.pt", model, world, t, consumers)

    summary = {
        "model": a.model,
        "arm": a.arm,
        "seed": a.seed,
        "steps": t,
        "sham_first": a.sham_first,
        "train_seconds": training_seconds,
        "eval_seconds": evaluation_seconds,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_cuda_mb": (
            torch.cuda.max_memory_allocated() / 2**20
            if DEV.type == "cuda" else None
        ),
        "final": records[-1]["metrics"],
    }

    dump(out / "summary.json", summary)
    print(f"Finished: {out}", flush=True)


if __name__ == "__main__":
    main()
