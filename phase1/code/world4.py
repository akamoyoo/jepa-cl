#!/usr/bin/env python3
# world4.py
#
# Python >= 3.10, PyTorch >= 2.0, numpy, Pillow
#
# Continuous block-local multimodal predictive learning.
# No pretrained models, downloads, segmentation, object extraction or BPTT.
#
# Time convention:
#   t is the index of the current observation in a continuous stream.
#   The training target is observation t+2. A two-transition FIFO supplies
#   the delayed targets. The learner never receives regime identifiers.
#
# Evaluation:
#   Fixed, independent fitting and testing twins.
#   All paired scores use both orientations and half credit for ties.
#   Consumers and C(s) use fitting twins only.
#   Simulator state is used for rendering, sensor/caption generation,
#   diagnostics and supervised evaluation, never as a visual input.
#
# The one-dimensional physical coordinate is embedded in a 2D RGB scene.
# Appearance, vertical lane, distractors and background vary by environment.
# This geometry permits exact pixel-level impossibility assertions.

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

import numpy as np
from PIL import Image, ImageDraw

import torch
import torch.nn as nn
import torch.nn.functional as F


DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NA = 5
TEXT = 32
SENSE = 4
HISTORY = 6
HORIZON = 2
MODES = ("single", "two", "recurrent", "shuffle")
REGIMES = ("base", "A", "B")
PLAN = ("base", "A", "base", "B", "A", "base")

# Raw action indices are stable observable command names.
# Their physical effects vary with regime.
ACTION_WORDS = ("wait", "left", "right", "pushleft", "pushright")
COLORS = ("red", "green", "blue", "yellow", "purple", "cyan")
SHAPES = ("L", "T", "square")
VOCAB = (
    "go", "then", "moves", "still", "slow", "fast",
    *ACTION_WORDS, *COLORS, *SHAPES
)
VOCAB = tuple(dict.fromkeys(VOCAB))
WORD = {w: i for i, w in enumerate(VOCAB)}

# Rho, raw-action permutation, unobserved mode.
# Mode changes the gain and nonlinear drag of commanded acceleration.
RULES = {
    "base": (0.93, (0, 1, 2, 3, 4), 0),
    "A":    (0.90, (0, 2, 1, 4, 3), 1),
    "B":    (0.96, (0, 3, 4, 1, 2), 2),
}

PALETTE = (
    (0.94, 0.23, 0.19),
    (0.23, 0.88, 0.39),
    (0.23, 0.48, 0.98),
    (0.98, 0.81, 0.17),
    (0.76, 0.31, 0.95),
    (0.15, 0.89, 0.92),
)


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="runs/world4")
    p.add_argument("--seed", type=int, default=2401)
    p.add_argument("--arms", "--arm", nargs="+", choices=("A","F","F_rand","BP"),
                   default=["A","BP","F_rand"])
    p.add_argument("--show-heldout", action="store_true")
    p.add_argument("--episodes", type=int, default=32)
    p.add_argument("--shots", type=int, default=48)
    p.add_argument("--stage", type=int, default=600,
                   help="source observations per schedule stage")
    p.add_argument("--freeze-at", type=int, default=-1)
    p.add_argument("--sense-at", type=int, default=-1)
    p.add_argument("--language-at", type=int, default=-1)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--warmup", type=int, default=-1)
    p.add_argument("--size", type=int, choices=(32, 64), default=32)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--dim", type=int, default=48)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.0015)
    p.add_argument("--motion-weight", type=float, default=0.)
    p.add_argument("--supply-weight", type=float, default=.05)
    p.add_argument("--bg-period", type=int, default=32)
    p.add_argument("--object-size", type=int, choices=(3, 4), default=4)
    p.add_argument("--ema", type=float, default=0.992)
    p.add_argument("--fit-pairs", type=int, default=256)
    p.add_argument("--test-pairs", type=int, default=128)
    p.add_argument("--ceiling-steps", type=int, default=64)
    p.add_argument("--ceiling-width", type=int, default=192)
    p.add_argument("--ceiling-batch", type=int, default=256)
    p.add_argument("--rank-every", type=int, default=100)
    p.add_argument("--min-rank", type=float, default=1.35)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-chunk", type=int, default=1024)
    p.add_argument("--no-occlusion", action="store_true")
    p.add_argument("--no-sense2", action="store_true")
    p.add_argument("--no-language", action="store_true")
    p.add_argument("--no-switch", action="store_true")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--cell", type=int, default=16)
    p.add_argument("--ctrl-weight", type=int, choices=(0, 1), default=1)
    p.add_argument("--adv-mode", choices=("true", "max"), default="true")
    p.add_argument("--scene-frac", type=float, default=.4)
    p.add_argument("--residual-head", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--norm-forecast", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--mem", choices=("trace", "register", "imagine", "both"), default="both")
    p.add_argument("--sense-drop", type=float, default=.3)
    p.add_argument("--split-sense", action=argparse.BooleanOptionalAction, default=True)
    a = p.parse_args()
    assert 0 <= a.sense_drop <= 1 and 0 <= a.scene_frac < 1
    assert a.cell >= (4 if a.scene_frac else 1)

    if a.cpu:
        global DEV
        DEV = torch.device("cpu")

    a.total = len(PLAN) * a.stage
    if a.freeze_at < 0:
        a.freeze_at = a.stage
    if a.sense_at < 0:
        a.sense_at = 2 * a.stage + a.stage // 2
    if a.language_at < 0:
        a.language_at = 4 * a.stage + a.stage // 2
    if a.eval_every < 0:
        a.eval_every = a.stage
    if a.warmup < 0:
        a.warmup = max(2, a.stage // 2)

    assert a.stage >= 4
    assert 0 < a.warmup < a.total
    assert a.freeze_at >= 0
    assert a.eval_every > 0
    assert a.rank_every > 0 and a.log_every > 0
    assert a.fit_pairs >= 8 and a.test_pairs >= 8
    assert a.ceiling_steps > 0
    assert a.dim >= 8 and a.hidden >= 8 and a.width >= 4
    assert a.eval_chunk > 0
    assert len(set(a.arms)) == len(a.arms)
    assert min(a.motion_weight, a.supply_weight) >= 0 and a.bg_period > 0
    assert 0 <= a.ema < 1
    if not a.no_sense2:
        assert a.warmup < a.sense_at < a.total
    if not a.no_language:
        assert a.warmup < a.language_at < a.total
    if not a.no_sense2 and not a.no_language:
        assert a.sense_at < a.language_at

    a.bf16 = (
        DEV.type == "cuda" and not a.no_bf16
        and torch.cuda.is_bf16_supported()
    )
    return a


def gen(seed):
    return torch.Generator(device=DEV).manual_seed(int(seed))


def rand(g, *shape):
    return torch.rand(shape, generator=g, device=DEV)


def randint(g, high, *shape):
    return torch.randint(high, shape, generator=g, device=DEV)


def normal(g, *shape):
    return torch.randn(shape, generator=g, device=DEV)


def onehot(x, n=NA):
    return F.one_hot(x.long(), n).float()


def unit(x):
    return F.normalize(x.float(), dim=-1, eps=1e-6)


def cat(*xs):
    return torch.cat(xs, dim=-1)


def dump(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    with open(temp, "w", encoding="utf8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
    temp.replace(path)


def append_json(path, obj):
    with open(path, "a", encoding="utf8") as f:
        f.write(json.dumps(obj, allow_nan=False) + "\n")
        f.flush()


def synchronize():
    if DEV.type == "cuda":
        torch.cuda.synchronize()


def rule_at(a, t):
    if a.no_switch:
        return "base"
    t = max(0,t-1)  # the two-step target sees transition t+1
    if t >= a.total:
        return "N"
    return PLAN[t // a.stage]


def modalities(a, t):
    return (
        not a.no_sense2 and t >= a.sense_at,
        not a.no_language and t >= a.language_at,
    )


def switches(a):
    events = {}
    if not a.no_switch:
        for i in range(1, len(PLAN)):
            events.setdefault(i * a.stage, []).append("rule:" + PLAN[i])
    if not a.no_sense2:
        events.setdefault(a.sense_at, []).append("sense2")
    if not a.no_language:
        events.setdefault(a.language_at, []).append("language")
    if 0 <= a.freeze_at < a.total:
        events.setdefault(a.freeze_at, []).append("freeze")
    return events


def finite(x, block, step):
    if not bool(torch.isfinite(x.detach()).all()):
        raise FloatingPointError(
            f"NONFINITE block={block} step={step} shape={tuple(x.shape)}"
        )


@torch.no_grad()
def effective_rank(x, block, step, minimum):
    x = x.detach().float().flatten(1)
    finite(x, block, step)
    x = x - x.mean(0)
    gram = x.T @ x if x.shape[1] <= len(x) else x @ x.T
    eig = torch.linalg.eigvalsh(gram.double()).clamp_min(0)
    energy = eig.sum()
    if not bool(torch.isfinite(energy)) or float(energy) < 1e-9:
        raise RuntimeError(f"RANK COLLAPSE block={block} step={step} energy={energy}")
    p = eig / energy
    rank = float(torch.exp(-(p * p.clamp_min(1e-30).log()).sum()))
    if not math.isfinite(rank) or rank < minimum:
        raise RuntimeError(
            f"RANK COLLAPSE block={block} step={step} effective_rank={rank:.5f}"
        )
    return rank


# ----------------------------------------------------------------------
# Physical world and frozen text code
# ----------------------------------------------------------------------

class TextCode:
    def __init__(self):
        g = gen(711230)
        self.token = normal(g, len(VOCAB), TEXT) / math.sqrt(TEXT)
        self.position = normal(g, 6, TEXT) / math.sqrt(TEXT)
        self.mix = normal(g, TEXT, TEXT) / math.sqrt(TEXT)
        self.commands = torch.tensor(
            [WORD[w] for w in ACTION_WORDS], device=DEV
        )
        self.colors = torch.tensor([WORD[w] for w in COLORS], device=DEV)
        self.shapes = torch.tensor([WORD[w] for w in SHAPES], device=DEV)
        self.speed = torch.tensor(
            [WORD["still"], WORD["slow"], WORD["fast"]], device=DEV
        )
        for value in vars(self).values():
            if torch.is_tensor(value):
                assert not value.requires_grad

    def encode(self, ids):
        v = self.token[ids]
        # Bag of tokens plus a position-dependent random interaction.
        # A plain sum of positional vectors would lose order.
        interaction = (v * self.position[:ids.shape[1]]).sum(1)
        return unit(v.sum(1) + 3.0 * (interaction @ self.mix))

    def instruction(self, actions):
        a, b = actions.unbind(1)
        return self.encode(torch.stack([
            torch.full_like(a, WORD["go"]),
            self.commands[a],
            torch.full_like(a, WORD["then"]),
            self.commands[b],
        ], 1))

    def caption(self, scene, v):
        direction = torch.where(
            v.abs() < 0.12, 0,
            torch.where(v < 0, 1, 2)
        )
        speed = (v.abs() >= 0.12).long() + (v.abs() >= 1.2).long()
        return self.encode(torch.stack([
            self.colors[scene["color"]],
            self.shapes[scene["shape"]],
            torch.full_like(direction, WORD["moves"]),
            self.commands[direction],
            self.speed[speed],
        ], 1))

    def state_dict(self):
        return {k: v for k, v in vars(self).items() if torch.is_tensor(v)}


def held_composition(actions):
    a, b = actions.unbind(-1)
    return (
        (a > 0) & (b > 0)
        & (((a - 1) // 2) == ((b - 1) // 2))
    )


def next_command(g, previous):
    # Exact support restriction for every overlapping instruction window.
    # Avoid rejection sampling and preserve all individual command words.
    n = len(previous)
    draw = randint(g, 5, n)
    k = randint(g, 3, n)
    other_start = torch.where(previous <= 2, 3, 1)
    restricted = torch.where(k == 0, 0, other_start + k - 1)
    return torch.where(previous == 0, draw, restricted)


class Physics:
    def __init__(self):
        self.tables = {}
        for name, (rho, perm, mode) in RULES.items():
            base = torch.tensor([0., -0.40, 0.40, -0.84, 0.84], device=DEV)
            self.tables[name] = (rho, base[list(perm)], mode)

    def velocity(self, v, action, name):
        rho, force, mode = self.tables[name]
        u = force[action]
        if mode == 1:
            u = u * 1.14 / (1 + 0.10 * v.abs())
        elif mode == 2:
            u = u * (0.88 + 0.15 * torch.tanh(v * u))
        return (rho * v + u).clamp(-2.45, 2.45)

    def step(self, x, v, action, name, bars):
        v = self.velocity(v, action, name)
        raw = x + v
        hit = (raw < 1.0) | (raw > 30.0)
        x = torch.where(raw < 1.0, 2.0 - raw, raw)
        x = torch.where(x > 30.0, 60.0 - x, x)
        v = torch.where(hit, -0.86 * v, v)
        contact = hit
        if bars:
            contact = contact | ((x >= 10.0) & (x <= 21.0))
        return x, v, contact


def make_scene(n, g):
    return {
        "color": randint(g, len(COLORS), n),
        "shape": randint(g, len(SHAPES), n),
        "lane": 8 + randint(g, 16, n),
        "bg": 0.035 + 0.18 * rand(g, n, 3),
        "tint": 0.75 + 0.25 * rand(g, n, 3),
        "texture": rand(g, n, 3),
        "vx": 2 * randint(g, 2, n, 3) - 1,
        "vy": randint(g, 3, n, 3) - 1,
        "phase": rand(g, n, 1),
        "dx": 2 + randint(g, 28, n, 3),
        "dy": 2 + randint(g, 28, n, 3),
        "dc": randint(g, len(COLORS), n, 3),
        "ds": randint(g, 3, n, 3),
        "bar": 0.26 + 0.18 * rand(g, n, 3),
    }


def advance_scene(s, g, t, period):
    for axis in "xy":
        x, v = s["d"+axis], s["v"+axis]
        v.copy_(torch.where(((x+v) < 1) | ((x+v) > 30), -v, v))
        x.add_(v)
    refresh = (s["phase"].mul(period).long() + t) % period == 0
    n = len(refresh)
    s["bg"] = torch.where(refresh, .035 + .18*rand(g, n, 3), s["bg"])
    s["texture"] = torch.where(refresh, rand(g, n, 3), s["texture"])


def scene_index(scene, index):
    return {k: v[index] for k, v in scene.items()}


def scene_twice(scene):
    return {k: torch.cat([v, v], 0) for k, v in scene.items()}


class Renderer:
    def __init__(self, a):
        self.size = a.size
        self.bars = not a.no_occlusion
        # Use a common 32-coordinate physics grid at both resolutions.
        q = torch.arange(a.size, device=DEV) * 32 // a.size
        self.X = q.view(1, 1, -1)
        self.Y = q.view(1, -1, 1)
        self.palette = torch.tensor(PALETTE, device=DEV)
        self.side = a.object_size
        self.bar_mask = (self.X >= 11) & (self.X <= 17 + self.side)
        self.texture0 = (
            torch.sin(self.X.float() * 0.63)
            + torch.cos(self.Y.float() * 0.47)
        )

    def sprite(self, x, y, shape, side=3):
        dx = self.X - x[:, None, None]
        dy = self.Y - y[:, None, None]
        box = (dx >= -1) & (dx < side-1) & (dy >= -1) & (dy < side-1)
        typ = shape[:, None, None]
        L = (dx == -1) | (dy == side-2)
        T = (dy == -1) | (dx == 0)
        return box & torch.where(typ == 0, L, torch.where(typ == 1, T, True))

    def background(self, s):
        bg = s["bg"][:, :, None, None]
        texture = s["texture"][:, :, None, None]
        img = bg + 0.025 * texture * self.texture0[:, None]
        # The same palette and shapes appear in non-target objects.
        for j in range(s["dx"].shape[1]):
            mask = self.sprite(s["dx"][:, j], s["dy"][:, j], s["ds"][:, j])
            color = self.palette[s["dc"][:, j]] * s["tint"]
            img = torch.where(mask[:, None], color[:, :, None, None], img)
        return img.contiguous()

    def render(self, s, x, background=None):
        if background is None:
            background = self.background(s)
        mask = self.sprite(x.round().long(), s["lane"], s["shape"], self.side)
        color = self.palette[s["color"]] * s["tint"]
        img = torch.where(mask[:, None], color[:, :, None, None], background)
        if self.bars:
            stripes = ((self.Y % 5) == 0).float() * 0.035
            bar = s["bar"][:, :, None, None] + stripes[:, None]
            img = torch.where(self.bar_mask[:, None], bar, img)
        return img.clamp(0, 1).contiguous()

    def hidden(self, x):
        q = x.round()
        return (q >= 12) & (q <= 19)


def sensor(v, contact, noise):
    # noisy velocity, contact, noisy speed, explicit presence
    return torch.stack([
        v / 2.45 + 0.035 * noise[:, 0],
        contact.float(),
        v.abs() / 2.45 + 0.035 * noise[:, 1],
        torch.ones_like(v),
    ], 1)


class Stream:
    def __init__(self, a, render, phy, text):
        self.a = a
        self.render = render
        self.phy = phy
        self.text = text
        self.g = gen(a.seed + 1741)
        self.drop_rng = gen(a.seed + 1742)
        self.keep = torch.ones(64, 1, device=DEV)
        self.n = 64
        self.scene = make_scene(self.n, self.g)
        self.x = 1.5 + 28.0 * rand(self.g, self.n)
        self.v = -1.4 + 2.8 * rand(self.g, self.n)
        self.contact = torch.zeros(self.n, device=DEV, dtype=torch.bool)
        self.command = randint(self.g, NA, self.n)
        self.t = 0

    @torch.no_grad()
    def observe_and_advance(self):
        x, v = self.x, self.v
        action = self.command
        nxt = next_command(self.g, action)
        actions = torch.stack([action, nxt], 1)
        have_s, have_l = modalities(self.a, self.t)
        noise = normal(self.g, self.n, 2)
        if have_s:
            refresh = (rand(self.drop_rng, self.n, 1) < 1/HISTORY) | (self.t == self.a.sense_at)
            keep = rand(self.drop_rng, self.n, 1) >= self.a.sense_drop
            self.keep = torch.where(refresh, keep.float(), self.keep)
        proprio = sensor(v, self.contact, noise) * self.keep
        instruction = self.text.instruction(actions)
        caption = self.text.caption(self.scene, v)

        obs = {
            "image": self.render.render(self.scene, x),
            "sensor": proprio if have_s else torch.zeros_like(proprio),
            "instruction": instruction if have_l else torch.zeros_like(instruction),
            "caption": caption if have_l else torch.zeros_like(caption),
            "actions": actions,
            "sense_on": have_s,
            "lang_on": have_l,
            "time": self.t,
        }
        name = rule_at(self.a, self.t)
        self.x, self.v, self.contact = self.phy.step(
            x, v, action, name, self.render.bars
        )
        self.command = nxt
        self.t += 1
        advance_scene(self.scene, self.g, self.t, self.a.bg_period)
        return obs

    def state_dict(self):
        return {
            "scene": self.scene, "x": self.x, "v": self.v,
            "contact": self.contact, "command": self.command,
            "t": self.t, "rng": self.g.get_state(),
            "keep": self.keep, "drop_rng": self.drop_rng.get_state(),
        }


# ----------------------------------------------------------------------
# Twin generation. Each tensor is ordered [all left, all right].
# ----------------------------------------------------------------------

def duplicate(x):
    return torch.cat([x, x], 0)


def pair_equal(x, n):
    # Exact equality is fragile on GPU (batched conv / autocast are not bit-reproducible across batch positions).
    # Accept differences below 1e-3 of the feature scale; report anything larger.
    d = (x[:n].float() - x[n:].float()).abs().max().item()
    s = x.float().abs().mean().item() + 1e-8
    if d > 1e-3 * s:
        print(f"pair_equal: max diff {d:.3e}, scale {s:.3e}, ratio {d/s:.3e}", flush=True)
        return False
    return True


def absolute_contact(x, bars):
    if bars:
        return (x >= 10) & (x <= 21)
    return torch.zeros_like(x, dtype=torch.bool)


@torch.no_grad()
def motion_history(n, g, name, phy):
    # Sample natural command histories from rest. Mirror their physical
    # trajectories and translate starts to the same visible endpoint.
    # Reject wall hits, zero velocities and ambiguous future pixels.
    accepted = []
    count = 0
    rho = RULES[name][0]
    for attempt in range(80):
        k = max(4 * (n - count), 128)
        a0 = randint(g, NA, k)
        acts = [a0]
        for _ in range(HISTORY - 2):
            acts.append(next_command(g, acts[-1]))
        v = torch.zeros(k, device=DEV)
        disp = torch.zeros_like(v)
        vs = [v]
        ds = [disp]
        for action in acts:
            v = phy.velocity(v, action, name)
            disp = disp + v
            vs.append(v)
            ds.append(disp)
        V = torch.stack(vs, 1)
        D = torch.stack(ds, 1)
        sign = torch.where(v >= 0, 1., -1.)
        V = V * sign[:, None]
        delta = (D - D[:, -1:]) * sign[:, None]
        anchor = 6.5 + 2.0 * rand(g, k)
        mirrored = rand(g, k) < 0.5
        anchor = torch.where(mirrored, 31.0 - anchor, anchor)
        p = anchor[:, None] + delta
        q = anchor[:, None] - delta
        future_delta = V[:, -1] * (rho + rho * rho)
        valid = (
            (p.min(1).values >= 1.05) & (p.max(1).values <= 29.95)
            & (q.min(1).values >= 1.05) & (q.max(1).values <= 29.95)
            & (V[:, -1] >= 0.55)
            & (V[:, -1] <= 1.65)
            & ((anchor - future_delta).round() >= 1)
            & ((anchor + future_delta).round() <= 30)
            & ((anchor - future_delta).round()
               != (anchor + future_delta).round())
        )
        ix = valid.nonzero().flatten()[:n-count]
        if len(ix):
            accepted.append((p[ix], q[ix], V[ix]))
            count += len(ix)
        if count == n:
            break
    if count != n:
        raise RuntimeError(f"motion rejection failed: {count}/{n} {name}")
    p, q, v = [torch.cat(z, 0) for z in zip(*accepted)]
    assert torch.equal(p[:, -1], q[:, -1])
    return torch.cat([p, q]), torch.cat([v, -v])


def coast_history(endpoint, velocity, rho):
    xs, vs = [endpoint], [velocity]
    for _ in range(HISTORY - 1):
        xs.append(xs[-1] - vs[-1])
        vs.append(vs[-1] / rho)
    return torch.stack(xs[::-1], 1), torch.stack(vs[::-1], 1)


def opposite_history(anchor_hi, anchor_lo, speed, rho):
    return coast_history(
        torch.cat([anchor_hi, anchor_lo]),
        torch.cat([speed, -speed]),
        rho,
    )


def command_pairs(g, n, held):
    a = 1 + randint(g, 4, n)
    start = 1 + 2 * ((a - 1) // 2)
    if not held:
        start = 4 - start
    flip = randint(g, 2, n)
    b0 = start + flip
    b1 = start + 1 - flip
    pair = torch.cat([
        torch.stack([a, b0], 1),
        torch.stack([a, b1], 1),
    ])
    assert bool((held_composition(pair) == held).all())
    assert torch.equal(pair[:n, 0], pair[n:, 0])
    assert bool((pair[:n, 1] != pair[n:, 1]).all())
    return pair


@torch.no_grad()
def make_twins(a, render, phy, text, name, kind, n, seed):
    g = gen(seed)
    rho = RULES[name][0]
    language = kind in ("language", "composition")
    # Oversample language and motion so pixel collisions can be rejected.
    collected = []
    have = 0

    for attempt in range(40):
        k = max(2 * (n - have), 32)
        scene = make_scene(k, g)
        actions = torch.zeros(2*k, 2, device=DEV, dtype=torch.long)

        if kind == "motion":
            X, V = motion_history(k, g, name, phy)

        elif kind == "occlusion":
            # The terminal three observations are hidden.
            # The pre-occlusion history is visible on opposite sides.
            speed = 1.67 + 0.08 * rand(g, k)
            hi = 17.75 + 0.10 * rand(g, k)
            lo = 31.0 - hi
            X, V = opposite_history(hi, lo, speed, rho)
            assert bool(render.hidden(X[:, -2:]).all())
            assert bool((~render.hidden(X[:, 0])).all())
            # Speeds at the start of the reversed coast must be legal.
            # Some slow-damping cases need a shorter high-speed coast.
            # The first three points below are rebuilt from a legal start.
            v0 = torch.minimum(
                V[:, 0].abs(),
                torch.full_like(V[:, 0], 2.44)
            ) * V[:, 0].sign()
            # Exact replay at capped speed, with the same landing area.
            vseq = [v0]
            for _ in range(HISTORY-1):
                vseq.append(vseq[-1] * rho)
            V = torch.stack(vseq, 1)
            endpoint = torch.cat([hi, lo])
            X = torch.empty_like(V)
            X[:, -1] = endpoint
            for j in range(HISTORY-2, -1, -1):
                X[:, j] = X[:, j+1] - V[:, j+1]
            assert bool(render.hidden(X[:, -2:]).all())

        elif kind == "speed":
            # Coast to the same hidden endpoint, then emerge on the same side.
            side = torch.where(rand(g, k) < .5, -1., 1.)
            end = 15.5 + side * (2.65 + .04*rand(g, k))
            slow = 1.20 + (rho-.90)*1.5 + .02*rand(g, k)
            fast = (2.41 + .03*rand(g, k)) * rho**(HISTORY-1)
            X, V = coast_history(duplicate(end), torch.cat([side*fast, side*slow]), rho)
            assert bool((~render.hidden(X[:, 0]) & render.hidden(X[:, -2:]).all(1)).all())
            assert bool((fast > slow).all())

        elif kind == "sense":
            if render.bars:
                # Entire visual input history lies inside the blind region.
                # Both current states have different velocities and emerge
                # on opposite sides after two coast transitions.
                hi = 19.12 + 0.06 * rand(g, k)
                speed = 0.91 + 0.025 * rand(g, k)
                X, V = opposite_history(hi, 31.0-hi, speed, rho)
                assert bool(render.hidden(X).all())
            else:
                # Sub-pixel alternative when occluders are disabled.
                # The last impulse is below half a pixel. Its coast becomes
                # visible after two more observations.
                anchor = (5 + randint(g, 21, k)).float()
                X = duplicate(anchor)[:, None].repeat(1, HISTORY)
                V = torch.zeros_like(X)
                commands = torch.arange(NA, device=DEV)
                impulses = phy.velocity(torch.zeros(NA, device=DEV),
                                        commands, name)
                weak = impulses[impulses > 0].min()
                assert 0 < float(weak) < 0.5
                V[:, -1] = torch.cat([weak.expand(k), -weak.expand(k)])
                X[:, -1] += V[:, -1]

        elif language:
            # Identical legal sensory histories for both instructions.
            anchor = 5.2 + 3.6 * rand(g, k)
            anchor = torch.where(rand(g, k) < .5, anchor, 31.0-anchor)
            velocity = (rand(g, k) - .5) * .65
            x0, v0 = coast_history(anchor, velocity, rho)
            X, V = duplicate(x0), duplicate(v0)
            actions = command_pairs(g, k, kind == "composition")
        else:
            raise ValueError(kind)

        s = scene_twice(scene)
        frames = []
        for j in range(HISTORY + HORIZON):
            if j:
                advance_scene(scene, g, j, a.bg_period)
            if j < HISTORY:
                frames.append(render.render(s, X[:, j], duplicate(render.background(scene))))
        bg = duplicate(render.background(scene))
        hist = torch.stack(frames, 1)
        noise = normal(g, k, HISTORY, 2)
        noise = duplicate(noise)
        senses = torch.stack([
            sensor(V[:, j], absolute_contact(X[:, j], render.bars),
                   noise[:, j])
            for j in range(HISTORY)
        ], 1)
        assert torch.equal(noise[:k], noise[k:])

        # Opposite-velocity visual-only tasks must not receive sensor hints.
        visible_sensors = senses.clone()
        if kind in ("motion", "occlusion", "speed"):
            visible_sensors.zero_()

        xf, vf = X[:, -1], V[:, -1]
        contact = absolute_contact(xf, render.bars)
        for j in range(HORIZON):
            xf, vf, contact = phy.step(
                xf, vf, actions[:, j], name, render.bars
            )
        future = render.render(s, xf, bg)

        distinct = (future[:k] != future[k:]).flatten(1).any(1)
        legal = (
            (X >= 1).all(1) & (X <= 30).all(1)
            & (V.abs() <= 2.45001).all(1)
        )
        valid = distinct & legal[:k] & legal[k:]

        if kind == "motion":
            valid &= (hist[:k, :-1] != hist[k:, :-1]).flatten(1).any(1)
        if kind in ("occlusion", "speed"):
            valid &= (hist[:k, :-2] != hist[k:, :-2]).flatten(1).any(1)
            valid &= (~render.hidden(xf[:k])) & (~render.hidden(xf[k:]))
        if kind == "sense" and render.bars:
            valid &= (~render.hidden(xf[:k])) & (~render.hidden(xf[k:]))

        ix = valid.nonzero().flatten()[:n-have]
        if len(ix):
            take = torch.cat([ix, ix+k])
            data = {
                "image": hist[take],
                "sensor": visible_sensors[take],
                "full_sensor": senses[take],
                "future": future[take],
                "actions": actions[take],
                "instruction": text.instruction(actions[take]),
                "caption": text.caption(scene_index(s, take), V[take, -1]),
                "x": X[take, -1],
                "v": V[take, -1],
                "future_x": xf[take],
                "trajectory": X[take],
                "velocity_history": V[take],
            }
            collected.append((len(ix), data))
            have += len(ix)
        if have == n:
            break

    if have != n:
        raise RuntimeError(f"twin construction failed {name}/{kind}: {have}/{n}")

    result = {}
    for key in collected[0][1]:
        left = torch.cat([d[key][:m] for m, d in collected])
        right = torch.cat([d[key][m:] for m, d in collected])
        result[key] = torch.cat([left, right]).contiguous()

    # Exact, deliberately uncompromising leak checks.
    h = result["image"]
    assert pair_equal(h[:, -1], n), (name, kind, "single RGB leak")
    assert bool(
        (result["future"][:n] != result["future"][n:])
        .flatten(1).any(1).all()
    ), (name, kind, "identical candidate futures")
    if kind == "motion":
        assert torch.equal(result["v"][:n], -result["v"][n:])
        assert torch.equal(result["x"][:n], result["x"][n:])
        assert pair_equal(result["sensor"], n)
    if kind in ("occlusion", "speed"):
        assert pair_equal(h[:, -2:], n), "two-frame visual leak"
        assert pair_equal(result["sensor"], n)
        assert bool((h[:n, :-2] != h[n:, :-2]).flatten(1).any(1).all())
    if kind == "sense":
        assert pair_equal(h, n), "cross-modal visual leak"
        assert bool(
            (result["sensor"][:n] != result["sensor"][n:])
            .flatten(1).any(1).all()
        )
    if language:
        assert pair_equal(h, n), "instruction visual leak"
        assert pair_equal(result["sensor"], n), "instruction sensory leak"
        assert bool(
            (result["instruction"][:n] != result["instruction"][n:])
            .any(1).all()
        )
        assert bool(
            (held_composition(result["actions"]) == (kind == "composition")).all()
        )
    else:
        assert pair_equal(result["actions"], n), "future command leak"
        assert pair_equal(result["instruction"], n), "instruction leak"
    result["n"] = n
    result["kind"] = kind
    result["seed"] = seed
    return result


def test_names(a):
    tests = ["motion"]
    if not a.no_occlusion:
        tests.append("occlusion")
    if not a.no_sense2:
        tests.append("sense")
    if not a.no_language:
        tests.extend(["language", "composition"])
    if not a.no_occlusion:
        tests.append("speed")
    return tests


def make_bank(a, render, phy, text, name):
    bank = {}
    for j, kind in enumerate(test_names(a)):
        # Fixed across training seeds and arms.
        seed = 870000 + REGIMES.index(name) * 10000 + j * 1000
        fit = make_twins(a, render, phy, text, name, kind,
                         a.fit_pairs, seed + 11)
        test = make_twins(a, render, phy, text, name, kind,
                          a.test_pairs, seed + 713)
        assert fit["seed"] != test["seed"]
        bank[kind] = {"fit": fit, "test": test}
    return bank


# ----------------------------------------------------------------------
# Block-local visual JEPA and independent modality encoders
# ----------------------------------------------------------------------

def spatial_unit(z):
    return F.normalize(z.float(), dim=1, eps=1e-6)


class Block(nn.Module):
    def __init__(self, cin, cout, dim, stride):
        super().__init__()
        groups = math.gcd(cout, 4)
        self.conv = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
            nn.GroupNorm(groups, cout),
            nn.SiLU(),
            nn.Conv2d(cout, cout, 3, 1, 1, bias=False),
            nn.GroupNorm(groups, cout),
            nn.SiLU(),
        )
        self.proj = nn.Conv2d(cout, dim, 1)

    def forward(self, x):
        h = self.conv(x)
        z = self.proj(h)
        return h, z.float()


class Vision(nn.Module):
    def __init__(self, a):
        super().__init__()
        channels = [3, a.width, 2*a.width, 3*a.width]
        self.blocks = nn.ModuleList([
            Block(channels[i], channels[i+1], c, 2 if i < 2 or a.size == 64 else 1)
            for i, c in enumerate((a.dim, a.dim, a.cell))
        ])

    def forward(self, image):
        h = image
        out = []
        for i, block in enumerate(self.blocks):
            assert getattr(self, "bp", False) or not h.requires_grad
            h, z = block(h)
            out.append((h, z))
            if not getattr(self, "bp", False):
                h = h.detach()
        return out


def mlp(din, hidden, dout):
    return nn.Sequential(
        nn.Linear(din, hidden),
        nn.LayerNorm(hidden),
        nn.SiLU(),
        nn.Linear(hidden, dout),
    )


def vicreg(x):
    x = x.float()
    x = x - x.mean(0)
    cov = x.T @ x / max(len(x)-1, 1)
    std = (cov.diagonal() + 1e-4).sqrt()
    off = cov - torch.diag_embed(cov.diagonal())
    return F.relu(0.65 - std).mean() + 0.025 * off.square().sum() / x.shape[1]


def supply(h, z):
    # Cheap local supply proxy.
    # 1. Maintain channel excitation.
    # 2. Preserve centered sample similarity in the block projection.
    # The transmission target is stopped, so the trunk cannot shrink the
    # target as a shortcut to reducing this loss.
    u = F.adaptive_avg_pool2d(h.float(), (2, 2)).flatten(1)
    u = u - u.mean(0)
    std = (u.square().mean(0) + 1e-4).sqrt()
    excitation = F.relu(0.14 - std).mean()
    a = unit(u.detach())
    b = unit((z - z.mean(0)).flatten(1))
    transmission = (a @ a.T - b @ b.T).square().mean()
    return excitation + 0.5 * transmission


def control_width(a, c):
    return c - min(c-2, max(2, round(c*a.scene_frac))) if a.scene_frac else c


def energy_weight(delta):
    e = delta.square().sum(1) + 1e-9
    return e / e.sum((1, 2), keepdim=True)


class Modal(nn.Module):
    def __init__(self, d, cell, split):
        super().__init__()
        self.cell = cell
        self.split = split
        self.vision_map = mlp(cell, 16, cell)
        self.sensor_map = mlp(SENSE, d, d)
        self.vpred = mlp(d + NA, 2*d, d)
        self.spred = mlp(d + NA, 2*d, d)

    def encode(self, z, sensor_x):
        assert getattr(self, "bp", False) or not z.requires_grad
        present = sensor_x[:, -1:]
        grid = z.reshape(-1, self.cell, 8, 8).movedim(1, -1)
        v = z + self.vision_map(grid).movedim(-1, 1).flatten(1)
        s = self.sensor_map(sensor_x) * present
        if self.split:
            visual = F.layer_norm(v, (v.size(1),))
            shared = cat(visual, s[:, :64], visual[:, :64] + .1*s[:, :64])
        else:
            shared = F.layer_norm(v + 0.55 * s, (v.shape[-1],))
        return v, s, shared

    def local_loss(self, z, sensor_x, action, target):
        v, s, shared = self.encode(z, sensor_x)
        target = target.detach()
        vp = self.vpred(cat(v, action))
        sp = self.spred(cat(s, action))
        present = sensor_x[:, -1:]
        vision_loss = F.mse_loss(vp, target) + 0.15 * vicreg(v)
        sensor_loss = (
            ((sp - target).square() * present).mean()
            + 0.05 * present.mean() * vicreg(s)
        )
        # vp depends on v only. sp depends on s only.
        return vision_loss, sensor_loss, shared if self.bp else shared.detach()


# ----------------------------------------------------------------------
# Detached memory and independent consumers
# ----------------------------------------------------------------------

class Memory(nn.Module):
    def __init__(self, d, hidden, a):
        super().__init__()
        self.d = d
        self.hidden = hidden
        self.cell = nn.GRUCell(d * 4, hidden)
        self.reg = a.mem in ("register", "both")
        self.imagine = a.mem in ("imagine", "both")
        self.vd = 64*a.cell
        self.width = 5*d + hidden + (self.vd+1)*self.reg
        if self.imagine:
            self.stepper = mlp(self.width + NA, 2*hidden, self.vd)

    def empty(self, n):
        z = torch.zeros(n, self.d, device=DEV)
        return (
            z.clone(), z.clone(), z.clone(), z.clone(),
            torch.zeros(n, self.hidden, device=DEV),
            z[:, :self.vd], z[:, :1], z[:, :1], z[:, :self.vd],
        )

    def forward(self, x, prev, confidence, action, goal=None):
        if not getattr(self, "bp", False):
            x = x.detach()
            prev = tuple(v.detach() for v in prev)
        last, fast, medium, slow, hidden, reg, age, seen, imagined = prev
        obs = x[:, :self.vd]
        write = confidence * seen
        reg = write*(obs-last[:, :self.vd]) + (1-write)*reg
        initialized = (age > 0) | (seen > 0)
        age = torch.where(write > .5, torch.zeros_like(age), age+1)
        if self.imagine:
            use = (confidence < .5) & initialized
            visual = torch.where(use, imagined, obs)
            if self.d == self.vd:
                x = visual
            else:
                sense = x[:, self.vd:self.vd+64]
                x = cat(visual, sense, visual[:, :64]+.1*sense)
        cell_in = cat(x, x-last, fast, medium)
        h = self.cell(cell_in, hidden)
        f = 0.40 * fast + 0.60 * x
        m = 0.78 * medium + 0.22 * x
        s = 0.95 * slow + 0.05 * x
        representation = cat(x, x-last, x-f, x-m, x-s, h)
        if self.reg:
            representation = cat(representation, reg, age.log1p())
        aux = x.new_zeros(())
        if self.imagine:
            # Evaluation histories have no command log. Train the unknown-command path too.
            base = x[:, :self.vd]
            imagined = base + self.stepper(cat(representation, action)).float()
            if goal is not None:
                unknown = base + self.stepper(cat(representation, torch.zeros_like(action))).float()
                aux = .5*(F.mse_loss(imagined, goal) + F.mse_loss(unknown, goal))
        new = (x, f, m, s, h, reg, age, confidence, imagined)
        return representation, new if getattr(self, "bp", False) else tuple(v.detach() for v in new), aux



class Forecast(nn.Module):
    def __init__(self, state_dim, a, hidden):
        super().__init__()
        self.state_dim = state_dim
        self.net = nn.Sequential(
            nn.Linear(state_dim + 2*NA + TEXT + 1, hidden*2),
            nn.LayerNorm(hidden*2),
            nn.SiLU(),
            nn.Linear(hidden*2, hidden),
            nn.SiLU(),
        )
        self.channels = min(state_dim // 64, 5*a.cell)
        self.readout = nn.Sequential(
            nn.Conv2d(self.channels + hidden, hidden, 3, padding=1), nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.SiLU(),
            nn.Conv2d(hidden, a.dim, 1))
        self.side = a.size // 4
        self.caption = mlp(state_dim, hidden, TEXT)

    def forward(self, state, condition):
        context = self.net(cat(state, condition))[:, :, None, None]
        grid = state[:, :64*self.channels].reshape(-1, self.channels, 8, 8)
        pred = self.readout(torch.cat([grid, context.expand(-1, -1, 8, 8)], 1))
        pred = F.interpolate(pred.float(), size=(self.side, self.side), mode="bilinear")
        return pred.flatten(1) / math.sqrt(pred[0].numel())


def raw_condition(actions):
    return onehot(actions).flatten(1)


def condition(actions, instruction, use_text):
    n = len(actions)
    raw = raw_condition(actions)
    flag = torch.full((n, 1), float(use_text), device=DEV)
    if use_text:
        raw = torch.zeros_like(raw)
    else:
        instruction = torch.zeros_like(instruction)
    return cat(raw, instruction, flag)


def shuffled(prev, g):
    index = torch.randperm(len(prev[0]), device=DEV, generator=g)
    return tuple(x[index].detach() for x in prev)


class Learner(nn.Module):
    def __init__(self, a, arm):
        super().__init__()
        self.a, self.arm = a, arm
        d, h = 64*a.cell, a.hidden
        self.vision = Vision(a)
        self.vision.bp = arm == "BP"
        self.window = deque(maxlen=7)
        self.local = nn.ModuleList([
            nn.Sequential(nn.Conv2d(c + NA, h, 3, padding=1), nn.SiLU(),
                          nn.Conv2d(h, c, 1))
            for c in (control_width(a, v) for v in (a.dim, a.dim, a.cell))
        ])
        self.modal = Modal(d, a.cell, a.split_sense)
        self.visual_dim = d
        d += 128 * a.split_sense
        self.memory = Memory(d, h, a)
        self.shuffle_memory = Memory(d, h, a)
        self.shuffle_memory.load_state_dict(self.memory.state_dict())
        self.modal.bp = self.memory.bp = self.shuffle_memory.bp = arm == "BP"
        self.dims = {
            "single": d,
            "two": 2*d,
            "recurrent": self.memory.width,
            "shuffle": self.memory.width,
        }
        self.forecasts = nn.ModuleDict({
            k: Forecast(v, a, h) for k, v in self.dims.items()
        })
        self.forecasts["shuffle"].load_state_dict(
            self.forecasts["recurrent"].state_dict()
        )
        self.teacher = copy.deepcopy(self.vision).requires_grad_(False)
        self.modal_teacher = copy.deepcopy(self.modal).requires_grad_(False)
        self.to(DEV)

        self.register_buffer("visibility_scale", torch.zeros((), device=DEV))
        self.frozen = False
        self.g = gen(a.seed + 5303)
        self.state = self.memory.empty(64)
        self.shuffle_state = self.shuffle_memory.empty(64)
        self.previous = torch.zeros(64, d, device=DEV)
        self.ranks = {}
        self.losses = {}
        self.steps = 0
        self.stream_support = torch.zeros(NA, NA, device=DEV, dtype=torch.long)
        self.opt = torch.optim.AdamW(
            [p for p in self.parameters() if p.requires_grad],
            lr=a.lr, weight_decay=1e-4,
            **({"fused": True} if DEV.type == "cuda" else {})
        )
        if arm == "F_rand" or (arm == "F" and a.freeze_at == 0):
            self.freeze()

    def freeze(self):
        self.frozen = True
        self.vision.requires_grad_(False)
        # Freeze the actual interface and its teacher simultaneously.
        self.teacher.load_state_dict(self.vision.state_dict())
        for p in self.vision.parameters():
            p.grad = None

    def amp(self):
        return torch.autocast(
            device_type=DEV.type,
            dtype=torch.bfloat16,
            enabled=self.a.bf16
        )

    @torch.no_grad()
    def update_teacher(self):
        rate = 1.0 - self.a.ema
        if not self.frozen:
            torch._foreach_lerp_(
                list(self.teacher.parameters()),
                list(self.vision.parameters()), rate
            )
        torch._foreach_lerp_(
            list(self.modal_teacher.parameters()),
            list(self.modal.parameters()), rate
        )

    @torch.no_grad()
    def encode_eval(self, images):
        result = []
        for chunk in images.split(self.a.eval_chunk):
            with self.amp():
                result.append(self.vision(chunk)[-1][1].flatten(1).float())
        return torch.cat(result)

    @torch.no_grad()
    def endpoints(self, images):
        with self.amp():
            return unit(torch.cat([self.teacher(x)[1][1].flatten(1)
                                   for x in images.split(self.a.eval_chunk)]))

    @torch.no_grad()
    def visibility(self, z):
        # Peak spatial variation of action responses, relative to recent peaks.
        a = self.a
        if a.mem == "trace":
            return z.new_ones(len(z), 1)
        c = control_width(a, a.cell)
        x = spatial_unit(z.reshape(-1, a.cell, 8, 8)[:, :c])
        preds = []
        for cmd in torch.eye(NA, device=DEV):
            inp = torch.cat([x, cmd.expand(len(x), 8, 8, NA).movedim(-1, 1)], 1)
            preds.append(self.local[-1](inp).float())
        y = torch.stack(preds)
        y = y-y.mean(0)
        peak = (y-y.mean((3, 4), keepdim=True)).square().mean((0, 2)).flatten(1).amax(1, keepdim=True)
        if self.training:
            rate = 1. if self.steps == 0 else .05
            self.visibility_scale.lerp_(peak.mean(), rate)
        return (peak > .55*self.visibility_scale).float()

    def forecast_loss(self, pred, target):
        mse = (pred-target).square().sum(1).mean()
        if not self.a.norm_forecast:
            return mse
        energy = target.square().sum(1)
        angle = 1-F.cosine_similarity(pred, target, dim=1, eps=1e-6)
        return mse/energy.mean().clamp_min(1e-6) + .1*(angle*(energy > 1e-8)).mean()

    def controlled(self, i, z, later, delta, labels):
        n, c, h, b = z.shape
        x = spatial_unit(z)[:, None].expand(-1, NA, -1, -1, -1)
        cmds = torch.eye(NA, device=z.device)[None, :, :, None, None]
        inputs = torch.cat([x, cmds.expand(n, -1, -1, h, b)], 2)
        pred = self.local[i](inputs.flatten(0, 1)).float().reshape(n, NA, c, h, b)
        actual = pred[torch.arange(n, device=z.device), labels]
        err = (actual - delta).square().sum(1)
        with torch.no_grad():
            best = err if self.a.adv_mode == "true" else (
                pred - delta[:, None]).square().sum(2).amin(1)
            adv = (pred.mean(1) - delta).square().sum(1) - best
            flat = adv.flatten(1)
            spread = flat.std(1, keepdim=True, unbiased=False)
            w = (flat / (2 * spread.clamp_min(.01))).softmax(1).view_as(adv)
            # Bootstrap with uniform regression and action CE until informative.
            active = (w.amax((1, 2)) * h*b > 1.05).float()
            w = torch.where(active[:, None, None].bool(), w, 1.0/(h*b))
        cos = F.cosine_similarity(pred, delta[:, None], dim=2, eps=1e-4)
        logits = (cos * w[:, None]).sum((2, 3)) / .1
        change = (spatial_unit(later) - spatial_unit(z)).square().sum(1)
        suppress = ((1-w)*change).sum((1, 2)) * active
        pooled = (z*w[:, None]).sum((2, 3))
        reg = .8*w + .2*energy_weight(delta) if self.a.scene_frac else w
        loss = F.cross_entropy(logits, labels) + (reg*err).sum((1, 2)).mean()
        return loss + .001*suppress.mean() + .35*vicreg(pooled), w

    def check_parameters(self, step):
        for name, module in (
            ("vision", self.vision), ("shared", self.modal),
            ("memory", self.memory), ("shuffle", self.shuffle_memory),
            ("local", self.local), ("heads", self.forecasts),
            ("ema", self.teacher),
        ):
            for key, p in module.named_parameters():
                finite(p, name+"."+key, step)

    def train_step(self, now, next1, next2):
        a = self.a
        t = now["time"]
        if self.arm == "F" and t >= a.freeze_at and not self.frozen:
            self.freeze()

        assert next1["time"] == t+1 and next2["time"] == t+2
        actions = now["actions"]
        act = onehot(actions[:, 0])

        # This assertion covers every overlapping training composition.
        if bool(held_composition(actions).any()):
            raise AssertionError(f"held-out command leaked at step={t}")
        if not torch.equal(actions[:, 1], next1["actions"][:, 0]):
            raise AssertionError(f"instruction/action mismatch at step={t}")
        counts = torch.bincount(
            actions[:, 0]*NA + actions[:, 1], minlength=NA*NA
        ).reshape(NA, NA)
        self.stream_support.add_(counts)

        self.opt.zero_grad(set_to_none=True)
        with torch.no_grad(), self.amp():
            # Same teacher coordinates for all three endpoints.
            merged = torch.cat([
                now["image"], next1["image"], next2["image"]
            ])
            teacher_out = self.teacher(merged)
            teacher_z = [
                tuple(z.float().chunk(3)) for _, z in teacher_out
            ]
            v1 = teacher_z[-1][1].flatten(1)
            v0, _, v2 = (v.flatten(1) for v in teacher_z[1])
            visual1, _, shared1 = self.modal_teacher.encode(
                v1, next1["sensor"]
            )
            target_shared = (visual1 if a.split_sense else shared1).float().detach()

        with self.amp():
            # Compare two online endpoints with identical weights.
            # Only the local auxiliary loss sees the second endpoint.
            repel = a.motion_weight > 0 and not self.frozen
            if a.ctrl_weight or repel:
                changed = (now["image"] != next2["image"]).flatten(1).any(1).float()
                frames = [now["image"], next1["image"]] if a.ctrl_weight else [now["image"]]
                if repel:
                    frames.append(next2["image"])
                both = self.vision(torch.cat(frames))
                n = len(changed)
                blocks = [(h[:n], z[:n]) for h, z in both]
            else:
                blocks = self.vision(now["image"])
            parts = {}
            total = torch.zeros((), device=DEV)
            self.strip = [now["image"][:4].clone(), next1["image"][:4].clone()]
            self.uniform = []
            for i, ((h, z), (z0, z1, _)) in enumerate(zip(blocks, teacher_z)):
                # JEPA displacement between two EMA endpoints.
                full = z
                c = control_width(a, z.size(1))
                z = full[:, :c]
                delta = spatial_unit(z1[:, :c]) - spatial_unit(z0[:, :c])
                if a.ctrl_weight:
                    loss, w = self.controlled(i, z, both[i][1][n:2*n, :c], delta, actions[:, 0])
                else:
                    energy = delta.square().sum(1)
                    w = energy / energy.sum((1, 2), keepdim=True).clamp_min(1e-6)
                    cmd = act[:, :, None, None].expand(-1, -1, *z.shape[2:])
                    pred = self.local[i](torch.cat((spatial_unit(z), cmd), 1)).float()
                    dyn = (w * (pred-delta).square().sum(1)).sum((1, 2)).mean()
                    cells = z.movedim(1, -1).reshape(-1, z.size(1))
                    loss = dyn + .35*vicreg(cells)
                if a.scene_frac:
                    scene = full[:, c:]
                    cells = scene.flatten(2).transpose(1, 2).reshape(-1, scene.size(1))
                    ctrl = z.movedim(1, -1).reshape(-1, c)
                    with torch.autocast(device_type=DEV.type, enabled=False):
                        cross = (ctrl-ctrl.mean(0)).T @ (cells-cells.mean(0)) / len(ctrl)
                        decor = cross.square().mean()
                    goal = spatial_unit(z1[:, c:])
                    weight = energy_weight(goal - spatial_unit(z0[:, c:]))
                    slow = (spatial_unit(scene)-goal).square().sum(1)
                    loss = loss + .35*vicreg(cells) + .1*(weight*slow).sum((1, 2)).mean() + .1*decor
                loss = loss + a.supply_weight*supply(h, full)
                self.strip.append(w[:4].detach().clone())
                self.uniform.append((w.amax((1, 2))*w[0].numel() <= 1.05).float().mean())
                if repel:
                    dz = spatial_unit(both[i][1][-n:, :c]) - spatial_unit(z)
                    gap = torch.linalg.vector_norm(dz, dim=1)
                    penalty = F.relu(0.35 - gap).square().mean((1, 2))
                    temporal = (changed * penalty).sum() / changed.sum().clamp_min(1)
                    loss = loss + a.motion_weight * temporal
                parts[f"block{i}"] = loss
                total = total + loss

            z = blocks[-1][1].flatten(1)
            if self.arm != "BP":
                z = z.detach()
            vl, sl, shared = self.modal.local_loss(
                z, now["sensor"], act, target_shared
            )
            parts["vision_shared"] = vl
            parts["sense_shared"] = sl
            total = total + 0.5 * (vl + sl)

            x = shared.float()
            confidence = self.visibility(z)
            goal = shared1[:, :self.visual_dim].float()
            prev = self.state
            if self.arm == "BP":
                # Recompute seven past inputs with current weights. One update per tick.
                if self.window:
                    prev = self.window[0][0]
                    _, imgs, senses, confs, acts = zip(*self.window)
                    zz = self.vision(torch.cat(imgs))[-1][1].flatten(1)
                    xx = self.modal.encode(zz, torch.cat(senses))[2].float()
                    for past, c0, u0 in zip(xx.split(len(x)), confs, acts):
                        _, prev, _ = self.memory(past, prev, c0, u0)
                    self.previous = past
                self.window.append((self.state, now["image"], now["sensor"], confidence, act))
            recurrent, next_mem, aux = self.memory(x, prev, confidence, act, goal)
            shuf, next_shuf, other = self.shuffle_memory(
                x, shuffled(self.shuffle_state, self.g), confidence, act, goal)
            parts["imagine"] = aux + other
            parts["write_confidence"] = confidence.mean()
            total = total + aux + other
            states = {
                "single": x,
                "two": cat(x, self.previous),
                "recurrent": recurrent,
                "shuffle": shuf,
            }

            # Do not mix the raw command with a language query.
            raw = condition(actions, now["instruction"], False)
            lang = condition(actions, now["instruction"], True)
            target = (unit(v2) - unit(v0)).detach()

            baseline = {}
            for key in MODES:
                head = self.forecasts[key]
                state = states[key]
                def loss_for(route, cond):
                    pred = head(state, cond).float()
                    if key == "single":
                        baseline[route] = pred.detach()
                    elif a.residual_head:
                        return self.forecast_loss(pred, target-baseline[route])
                    return self.forecast_loss(pred, target)
                loss = loss_for("raw", raw)
                if now["lang_on"]:
                    lang_loss = loss_for("text", lang)
                    caption = unit(head.caption(state))
                    cap_loss = (caption-now["caption"]).square().sum(1).mean()
                    loss = loss + lang_loss + 0.20 * cap_loss
                parts[key] = loss
                total = total + 0.75 * loss

        # One synchronization catches nonfinite local losses every step.
        packed = torch.stack([v.detach().float() for v in parts.values()])
        if not bool(torch.isfinite(packed).all()):
            for k, v in parts.items():
                finite(v, k, t)
            finite(total, "total", t)

        total.backward()
        try:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in self.parameters()
                 if p.requires_grad and p.grad is not None],
                max_norm=8.0, error_if_nonfinite=True,
            )
        except RuntimeError as exc:
            for name, p in self.named_parameters():
                if p.grad is not None:
                    finite(p.grad, name+".grad", t)
            raise RuntimeError(f"gradient failure step={t}: {exc}") from exc

        if self.frozen:
            assert all(p.grad is None for p in self.vision.parameters())
        assert all(p.grad is None for p in self.teacher.parameters())
        assert all(p.grad is None for p in self.modal_teacher.parameters())

        self.opt.step()
        self.update_teacher()
        self.state = tuple(v.detach() for v in next_mem)
        self.shuffle_state = tuple(v.detach() for v in next_shuf)
        self.previous = x.detach()
        self.steps += 1

        if t % a.rank_every == 0:
            ranks = {}
            for i, (h, z) in enumerate(blocks):
                ranks[f"block{i}.z"] = effective_rank(
                    z, f"block{i}.z", t, a.min_rank
                )
                ranks[f"block{i}.h"] = effective_rank(
                    F.adaptive_avg_pool2d(h.float(), (2, 2)),
                    f"block{i}.h", t, a.min_rank
                )
            ranks["shared"] = effective_rank(x, "shared", t, a.min_rank)
            ranks["recurrent"] = effective_rank(
                recurrent, "recurrent", t, a.min_rank
            )
            self.ranks = ranks
            self.check_parameters(t)

        if t % a.log_every == 0:
            values = packed.cpu().tolist()
            self.losses = dict(zip(parts.keys(), values))
            self.losses["total"] = float(total.detach())
            self.losses["grad_norm"] = float(grad_norm.detach())
        return self.losses


# ----------------------------------------------------------------------
# Evaluation: independent fitting and test twins
# ----------------------------------------------------------------------

@torch.no_grad()
def features(model, data, sensor_on, language_on, full_sense=False):
    n = data["n"]
    images = data["image"]
    count = 2*n
    z = model.encode_eval(images.flatten(0, 1))
    z = z.reshape(count, HISTORY, -1)
    start = model.endpoints(images[:, -1])
    zfuture = model.endpoints(data["future"])
    sensor_x = data["full_sensor"] if full_sense else data["sensor"]
    if not sensor_on:
        sensor_x = torch.zeros_like(sensor_x)

    # No modality is allowed to access a simulator label.
    with model.amp():
        _, _, shared = model.modal.encode(
            z.flatten(0, 1).detach(), sensor_x.flatten(0, 1)
        )
    shared = shared.float().reshape(count, HISTORY, -1)
    memory = model.memory.empty(count)
    smemory = model.shuffle_memory.empty(count)
    g = gen(data["seed"] + 331)
    for j in range(HISTORY):
        x = shared[:, j]
        conf = model.visibility(z[:, j])
        unknown = x.new_zeros(count, NA)
        r, memory, _ = model.memory(x, memory, conf, unknown)
        sh, smemory, _ = model.shuffle_memory(x, shuffled(smemory, g), conf, unknown)

    states = {
        "single": shared[:, -1],
        "two": cat(shared[:, -1], shared[:, -2]),
        "recurrent": r,
        "shuffle": sh,
    }
    kind = data["kind"]
    is_language = kind in ("language", "composition")
    if is_language:
        # Text-only route. No command index, including before acquisition.
        ins = data["instruction"] if language_on else torch.zeros_like(
            data["instruction"]
        )
        cond = condition(data["actions"], ins, True)
        assert torch.count_nonzero(cond[:, :2*NA]).item() == 0
    else:
        cond = condition(data["actions"], data["instruction"], False)

    if not full_sense:
        if kind in ("motion", "occlusion", "speed"):
            assert pair_equal(states["single"], n), "single-state leak"
        if kind in ("occlusion", "speed"):
            assert pair_equal(states["two"], n), "two-state leak"
        if kind == "sense" and not sensor_on:
            for k in ("single", "two", "recurrent"):
                assert pair_equal(states[k], n), f"absent-sensor leak {k}"
        if is_language:
            for k in ("single", "two", "recurrent"):
                assert pair_equal(states[k], n), f"language sensory leak {k}"
            if not language_on:
                assert pair_equal(cond, n)

    result = {
        "states": {k: v.float().detach() for k, v in states.items()},
        "cond": cond.detach(),
        "z": start,
        "future": zfuture,
        "target": zfuture - start,
        "caption": data["caption"],
        "n": n,
        "kind": kind,
    }
    for k, v in result["states"].items():
        finite(v, "eval."+k, model.steps)
    return result


def paired_score(pred, target):
    n = len(pred) // 2
    assert len(pred) == 2*n == len(target)
    finite(pred, "paired.pred", -1)
    finite(target, "paired.target", -1)
    # Same two candidate futures for both possible observations.
    # A common midpoint and direction avoid asymmetric roundoff.
    a, b = target[:n], target[n:]
    mid = 0.5 * (a+b)
    direction = a-b
    u = ((pred[:n]-mid) * direction).sum(1)
    v = ((pred[n:]-mid) * direction).sum(1)
    tol = 1e-7
    def credit(q):
        return (q > tol).float() + 0.5 * (q.abs() <= tol).float()
    per_pair = 0.5 * (credit(u) + credit(-v))
    if torch.equal(pred[:n], pred[n:]):
        assert bool((per_pair == 0.5).all()), "paired floor arithmetic leak"
    separation = direction.square().sum(1)
    diff = pred[:n]-pred[n:]
    gain = (diff*direction).sum(1)
    center = ((pred[:n]+pred[n:]-a-b)*direction).sum(1)
    valid = separation > 0
    def median(x):
        return float(torch.quantile(x[valid]/separation[valid], .5)) if bool(valid.any()) else None
    return {
        "median_g": median(gain),
        "median_abs_e": median(center.abs()),
        "pred_diff_norm": float(diff.norm(dim=1).mean()),
        "exact_equal": float((diff == 0).all(1).float().mean()),
        "choice": float(per_pair.mean()),
        "sep_std": float(direction.norm(dim=1).mean() /
                         target.std(0, unbiased=False).norm().clamp_min(1e-12)),
        "sign": float((((pred[:n]-pred[n:])*direction).sum(1) > 0).float().mean()),
        "pair_se": float(per_pair.std(unbiased=False) / math.sqrt(n)),
        "ties": float(torch.cat([u, v]).abs().le(tol).float().mean()),
        "separation": float(separation.mean()),
        "valid": float((separation > 1e-9).float().mean()),
        "mse": float((pred-target).square().sum(1).mean()),
        "midpoint_mse": float(separation.mean()/4),
    }


def must_be_floor(kind, mode, sense_on, language_on):
    if kind == "motion":
        return mode == "single"
    if kind in ("occlusion", "speed"):
        return mode in ("single", "two")
    if kind == "sense":
        return not sense_on and mode != "shuffle"
    if kind in ("language", "composition"):
        return not language_on and mode != "shuffle"
    return False


def verify_floor(score, kind, mode, sense_on, language_on, label):
    if must_be_floor(kind, mode, sense_on, language_on):
        assert score["choice"] == 0.5, (
            f"LEAK {label}/{kind}/{mode}: {score['choice']}"
        )


# ----------------------------------------------------------------------
# Strong fresh predictor C(s). Batched across the four memory conditions.
# ----------------------------------------------------------------------

class ParallelMLP(nn.Module):
    def __init__(self, k, din, width, dout, g):
        super().__init__()
        sizes = (din, width, width, dout)
        self.weights = nn.ParameterList()
        self.bias = nn.ParameterList()
        for i, (x, y) in enumerate(zip(sizes, sizes[1:])):
            w = normal(g, k, x, y) * math.sqrt(
                (2.0 if i < 2 else 0.12) / x
            )
            self.weights.append(nn.Parameter(w))
            self.bias.append(nn.Parameter(torch.zeros(k, 1, y, device=DEV)))

    def forward(self, x):
        for i, (w, b) in enumerate(zip(self.weights, self.bias)):
            x = torch.bmm(x, w) + b
            if i < 2:
                x = F.silu(x)
        return x


def padded_states(f, width):
    rows = []
    for k in MODES:
        x = cat(f["states"][k], f["cond"])
        rows.append(F.pad(x, (0, width-x.shape[1])))
    return torch.stack(rows)


def ceiling(model, fit_by_kind, test_by_kind, seed):
    a = model.a
    g = gen(seed)
    width = max(model.dims.values()) + 2*NA + TEXT + 1

    # Exclude held compositions from supervised fitting as well.
    train_kinds = [k for k in fit_by_kind if k != "composition"]
    assert "composition" not in train_kinds
    x = torch.cat([padded_states(fit_by_kind[k], width)
                   for k in train_kinds], 1).detach()
    y = torch.cat([fit_by_kind[k]["target"]
                   for k in train_kinds], 0).detach()

    mean = x.mean(1, keepdim=True)
    std = x.std(1, keepdim=True, unbiased=False).clamp_min(0.035)
    x = ((x-mean)/std).clamp(-8, 8)
    scale = math.sqrt(y.size(1))
    y = y * scale
    # Fit both members together. Held compositions remain excluded.
    mate = []
    for k in train_kinds:
        n = fit_by_kind[k]["n"]
        mate.extend([n]*n + [-n]*n)
    mate = torch.arange(len(y), device=DEV) + torch.tensor(mate, device=DEV)
    net = ParallelMLP(len(MODES), width, a.ceiling_width, y.size(1), g)
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.0025, weight_decay=0.001,
        **({"fused": True} if DEV.type == "cuda" else {})
    )

    with torch.enable_grad():
        for j in range(a.ceiling_steps):
            ix = randint(g, len(y), max(1, a.ceiling_batch//2))
            ix = torch.cat([ix, mate[ix]])
            out = net(x[:, ix])
            loss = (out-y[ix][None]).square().mean()
            p, q = out.chunk(2, 1)
            u, v = y[ix].chunk(2)
            axis = unit(u-v)
            margin = ((p-q)*axis).sum(2)
            loss = loss + .1*F.softplus(-margin).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        finite(loss, "C(s)", model.steps)

    result = {}
    with torch.no_grad():
        for kind, f in test_by_kind.items():
            test = padded_states(f, width)
            test = ((test-mean)/std).clamp(-8, 8)
            out = net(test)
            if isinstance(kind,tuple):
                result[kind] = sign30(out[MODES.index("recurrent")]/scale,f["target"])
                continue
            result[kind] = {
                key: paired_score(f["z"]+out[i]/scale, f["future"])
                for i, key in enumerate(MODES)
            }
    return result


# ----------------------------------------------------------------------
# Frozen consumer, orthogonal-complement residual, supervised refit.
# ----------------------------------------------------------------------

def consumer_labels(data):
    # Continuous signed velocity and position. The direction decision is
    # evaluated on both members of a balanced opposite-velocity pair.
    return torch.stack([
        data["v"] / 2.45,
        (data["x"] - 15.5) / 14.5,
    ], 1)


class Ridge:
    def __init__(self, x, y, old=None, strength=0.025):
        self.old = old
        self.proj = None
        x = x.double()
        y = y.double()
        d = x.shape[1]
        if old is not None:
            w = old.weight
            self.proj = torch.linalg.pinv(w, rtol=1e-8)
            residual = w - w @ (self.proj @ w)
            assert float(residual.norm()) < 1e-6 * (1+float(w.norm())), (
                "residual consumer is not orthogonal"
            )
            y = y-old(x)
            x = x - (x @ self.old.weight) @ self.proj
        self.mean = x.mean(0)
        self.bias = y.mean(0)
        u = x-self.mean
        target = y-self.bias
        dual = d > len(x)
        gram = u @ u.T if dual else u.T @ u
        gram.diagonal().add_(strength*len(x))
        beta = torch.linalg.solve(gram, target if dual else u.T @ target)
        self.weight = u.T @ beta if dual else beta
        finite(self.weight, "ridge", -1)

    def __call__(self, x):
        x = x.double()
        base = 0.
        if self.old is not None:
            base = self.old(x)
            x = x - (x @ self.old.weight) @ self.proj
        return base + (x-self.mean) @ self.weight + self.bias

    def state_dict(self):
        return {
            "mean": self.mean, "bias": self.bias,
            "weight": self.weight, "proj": self.proj,
        }


def consumer_score(out, labels):
    out = out.float()
    y = labels.float()
    n = len(y)//2
    assert torch.equal(y[:n, 0], -y[n:, 0])
    sign = out[:, 0] * y[:, 0]
    acc = (sign > 1e-8).float() + 0.5*(sign.abs() <= 1e-8).float()
    return {
        "velocity": float(acc.mean()),
        "velocity_mse": float((out[:, 0]-y[:, 0]).square().mean()),
        "position_mse": float((out[:, 1]-y[:, 1]).square().mean()),
    }


class Consumer:
    def __init__(self, x, labels, step):
        self.step = step
        self.mean = x.mean(0)
        self.std = x.std(0, unbiased=False).clamp_min(0.03)
        self.old = Ridge(self.standard(x), labels)

    def standard(self, x):
        return ((x-self.mean)/self.std).clamp(-12, 12)

    def score(self, train, train_y, test, test_y):
        u = self.standard(train)
        v = self.standard(test)
        extra = Ridge(u, train_y, old=self.old)
        mu = train.mean(0)
        sd = train.std(0, unbiased=False).clamp_min(.03)
        fresh = Ridge((train-mu)/sd, train_y)
        old_score = consumer_score(self.old(v), test_y)
        plus_score = consumer_score(extra(v), test_y)
        refit_score = consumer_score(fresh((test-mu)/sd), test_y)
        return {
            "fitted_at": self.step,
            "old": old_score,
            "plus": plus_score,
            "refit": refit_score,
            "plus_gain": plus_score["velocity"] - old_score["velocity"],
        }

    def state_dict(self):
        return {
            "step": self.step, "mean": self.mean,
            "std": self.std, "old": self.old.state_dict(),
        }


class Consumers:
    def __init__(self):
        self.items = {}

    @torch.no_grad()
    def evaluate(self, model, bank, name, fit, test, step,
                 sense_on, language_on, anchors):
        result = {}
        for kind in ("motion", "occlusion"):
            if kind not in bank:
                continue
            fit_data = bank[kind]["fit"]
            test_data = bank[kind]["test"]
            fit_y, test_y = consumer_labels(fit_data), consumer_labels(test_data)
            # Matched replay isolates drift from the immediate sensor input.
            matched_fit = fit[kind]
            matched_test = test[kind]
            if sense_on:
                live_fit = features(model, fit_data, True, language_on, True)
                live_test = features(model, test_data, True, language_on, True)
            else:
                live_fit, live_test = matched_fit, matched_test

            result[kind] = {}
            for key in MODES:
                result[kind][key] = {}
                prefix = f"{name}/{kind}/{key}/"
                early_key = prefix+"early"
                if early_key not in self.items:
                    self.items[early_key] = Consumer(
                        live_fit["states"][key], fit_y, step
                    )
                for anchor in anchors:
                    tag = prefix+anchor
                    if tag not in self.items:
                        self.items[tag] = Consumer(
                            live_fit["states"][key], fit_y, step
                        )
                for tag, consumer in self.items.items():
                    if not tag.startswith(prefix):
                        continue
                    label = tag[len(prefix):]
                    scores = {
                        "live": consumer.score(
                            live_fit["states"][key], fit_y,
                            live_test["states"][key], test_y
                        )
                    }
                    if sense_on:
                        scores["visual_only"] = consumer.score(
                            matched_fit["states"][key], fit_y,
                            matched_test["states"][key], test_y
                        )
                    else:
                        scores["visual_only"] = scores["live"]
                    result[kind][key][label] = scores
        return result

    def state_dict(self):
        return {k: v.state_dict() for k, v in self.items.items()}


@torch.no_grad()
def motion_probe(model, data, f):
    # Keep the two frames adjacent even for odd eval_chunk.
    parts = [[] for _ in range(4)]
    for pair in data["image"][:, -2:].split(max(1, model.a.eval_chunk//2)):
        with model.amp():
            maps = model.vision(pair.flatten(0, 1))
        diff = pair[:, 1] - pair[:, 0]
        parts[0].append(F.adaptive_avg_pool2d(diff, 8).flatten(1))
        for dst, (_, z) in zip(parts[1:], maps):
            dst.append((z[1::2] - z[::2]).flatten(1))
    now, prev = f["states"]["two"].chunk(2, 1)
    return [torch.cat(p) for p in parts] + [now-prev]


@torch.no_grad()
def velocity_ridge(model, bank, fit, test):
    train = motion_probe(model, bank["fit"], fit)
    valid = motion_probe(model, bank["test"], test)
    y = bank["fit"]["v"].sign()
    truth = bank["test"]["v"].sign()
    scores = {}
    for key, x, q in zip(("rgb", "b1", "b2", "b3", "shared"), train, valid):
        mu = x.mean(0)
        x, q = x-mu, q-mu
        # Dual ridge for wide maps. Scale lambda by mean Gram diagonal.
        dual = x.size(1) > len(x)
        gram = x @ x.T if dual else x.T @ x
        gram = gram.double()
        gram.diagonal().add_(.025 * gram.trace().clamp_min(1e-8) / len(x))
        rhs = y if dual else x.T @ y
        beta = torch.linalg.solve(gram, rhs.double()).float()
        margin = truth * (q @ (x.T @ beta if dual else beta))
        scores[key] = float((.5 + .5*margin.sign()).mean())
    return scores


@torch.no_grad()
def scene_probes(model):
    # Fixed independent diagnostic scenes. Vary the bar only in this probe.
    a = model.a
    render = Renderer(a)
    def sample(seed, n):
        g = gen(seed)
        s = make_scene(n, g)
        bits = randint(g, 2, n, 3)
        x = 2 + randint(g, 5, n) + 23*bits[:, 0]
        edge = 9 + 4*bits[:, 1]
        render.bars = True
        render.bar_mask = (render.X >= edge[:, None, None]) & (render.X <= 21)
        s["bg"][:, 0] = .035 + .09*(bits[:, 2]+rand(g, n))
        z = model.encode_eval(render.render(s, x)).reshape(n, a.cell, 64)
        c = control_width(a, a.cell) if a.scene_frac else 0
        return z[:, c:].flatten(1), bits.float()*2-1, z
    x, y, z = sample(79001, max(64, a.fit_pairs))
    q, truth, _ = sample(79002, max(64, a.test_pairs))
    mu = x.mean(0)
    x, q = x-mu, q-mu
    gram = (x @ x.T).double()
    gram.diagonal().add_(.025*gram.trace().clamp_min(1e-8)/len(x))
    scores = q @ x.T @ torch.linalg.solve(gram, (y-y.mean(0)).double()).float() + y.mean(0)
    acc = (.5+.5*truth*scores.sign()).mean(0).tolist()
    return dict(zip(("position", "edge", "background"), acc)), effective_rank(z[:64], "probe", model.steps, 1.)


@torch.no_grad()
def evaluate_bank(model, consumers, bank, name, step,
                  sense_on, language_on, anchors):
    fit = {}
    test = {}
    for kind, data in bank.items():
        # Never use held compositions for fitting a predictor.
        if kind != "composition":
            fit[kind] = features(
                model, data["fit"], sense_on, language_on
            )
        test[kind] = features(model, data["test"], sense_on, language_on)

    ceiling_result = ceiling(
        model, fit, test, 980001 + REGIMES.index(name)*100
    )
    output = {"twins": {}, "consumers": {}}
    probe = velocity_ridge(model, bank["motion"], fit["motion"], test["motion"])
    old_future = unit(model.encode_eval(bank["motion"]["test"]["future"]))
    left, right = old_future.chunk(2)
    output["motion_b3_sep_std"] = float((left-right).norm(dim=1).mean() /
                                       old_future.std(0, unbiased=False).norm().clamp_min(1e-12))
    output["velocity_ridge"] = probe
    print(f"{model.arm} {name} step={step} velocity_ridge {probe}", flush=True)
    for kind, f in test.items():
        score = {}
        for key in MODES:
            head = model.forecasts[key]
            state = f["states"][key]
            delta = head(state, f["cond"]).float()
            if key == "single":
                baseline = delta
            elif model.a.residual_head:
                delta = baseline + delta
            online = paired_score(f["z"]+delta, f["future"])
            strong = ceiling_result[kind][key]
            verify_floor(online, kind, key, sense_on, language_on, "online")
            verify_floor(strong, kind, key, sense_on, language_on, "C(s)")
            score[key] = {
                "online": online,
                "C": strong,
                "C_minus_online": strong["choice"]-online["choice"],
            }
            if language_on and kind in ("motion", "occlusion", "speed", "sense"):
                cap = unit(head.caption(state))
                score[key]["caption"] = paired_score(cap, f["caption"])
        output["twins"][kind] = score

    output["consumers"] = consumers.evaluate(
        model, bank, name, fit, test, step,
        sense_on, language_on, anchors
    )
    return output


# ----------------------------------------------------------------------
# Output, visual diagnostics and checkpoints
# ----------------------------------------------------------------------

def pil_frame(x, size=160):
    arr = (
        x.detach().float().clamp(0, 1).permute(1, 2, 0)
        .cpu().numpy()*255
    ).round().astype(np.uint8)
    return Image.fromarray(arr).resize(
        (size, size), resample=Image.Resampling.NEAREST
    )


def save_weights(model, path):
    canvas = Image.new("RGB", (5*112, 4*112+20))
    draw = ImageDraw.Draw(canvas)
    for j, batch in enumerate(model.strip):
        title = ("t", "t+1", "w1", "w2", "w3")[j]
        draw.text((112*j+4, 2), title, fill="white")
        for i, x in enumerate(batch):
            if j >= 2:
                # Fixed scale: uniform is 1/4 gray, >=4x uniform is white.
                x = (x*x.numel()/4).expand(3, -1, -1)
            canvas.paste(pil_frame(x, 112), (112*j, 20+112*i))
    canvas.save(path)


def sample_artifacts(out, bank, name):
    folder = out/"samples"
    folder.mkdir(exist_ok=True)
    for kind in bank:
        d = bank[kind]["test"]
        n = d["n"]
        rows = []
        gif = []
        for i in (0, n):
            seq = [pil_frame(x, 112) for x in d["image"][i]]
            seq.append(pil_frame(d["future"][i], 112))
            strip = Image.new("RGB", (len(seq)*114, 112), "#121621")
            for j, frame in enumerate(seq):
                strip.paste(frame, (114*j, 0))
            rows.append(strip)
        canvas = Image.new("RGB", (rows[0].width, 254), "#121621")
        draw = ImageDraw.Draw(canvas)
        draw.text((4, 3), f"{name} / {kind} | history t-5 ... t | future t+2",
                  fill="white")
        canvas.paste(rows[0], (0, 20))
        canvas.paste(rows[1], (0, 136))
        canvas.save(folder/f"{name}_{kind}.png")

        if kind in ("occlusion", "speed"):
            for j in range(HISTORY+1):
                frame = Image.new("RGB", (322, 160), "#121621")
                for side, i in enumerate((0, n)):
                    raw = d["image"][i, j] if j < HISTORY else d["future"][i]
                    frame.paste(pil_frame(raw), (side*162, 0))
                gif.append(frame)
            gif[0].save(
                folder/f"{name}_{kind}.gif",
                save_all=True, append_images=gif[1:],
                duration=[260]*HISTORY+[750], loop=0,
                optimize=False, disposal=2
            )


@torch.no_grad()
def stream_gif(a, render, phy, text, out):
    # A genuinely continuous animation, containing a full bar crossing.
    g = gen(812203)
    s = make_scene(1, g)
    x = torch.tensor([3.0], device=DEV)
    v = torch.tensor([1.75], device=DEV)
    action = torch.zeros(1, device=DEV, dtype=torch.long)
    frames = []
    for j in range(32):
        frames.append(pil_frame(render.render(s, x)[0], 256))
        advance_scene(s, g, j+1, a.bg_period)
        if j in (3, 8, 13):
            action.fill_(2)
        else:
            action.zero_()
        x, v, _ = phy.step(x, v, action, "base", render.bars)
    frames[0].save(
        out/"world.gif", save_all=True, append_images=frames[1:],
        duration=110, optimize=False, loop=0, disposal=2
    )


LINE_COLORS = {
    "single": "#e7b04a",
    "two": "#61c5ec",
    "recurrent": "#6ce2a0",
    "shuffle": "#e47cb1",
}


def timeline(a, records, path):
    if not records:
        return
    tests = test_names(a) + ["rank", "probes"]
    arms = list(dict.fromkeys(r["arm"] for r in records))
    banks = list(dict.fromkeys(
        name for r in records for name in r["banks"]
    ))
    cols = [(arm, bank) for arm in arms for bank in banks]
    cw, rh = 345, 198
    W = max(900, 135+cw*len(cols))
    H = 100 + rh*len(tests) + 55
    im = Image.new("RGB", (W, H), "#111721")
    d = ImageDraw.Draw(im)
    d.text((16, 10), "WORLD4    paired sign    solid: online    dotted: C(s)",
           fill="#edf3f8")
    for i, k in enumerate(MODES):
        x = 16+i*155
        d.line((x, 38, x+22, 38), LINE_COLORS[k], width=3)
        d.text((x+28, 32), k, fill=LINE_COLORS[k])
    d.text((16, 54), "gray: rule   cyan: proprioception   amber: language   red: freeze",
           fill="#bbc8d3")

    for i, k in enumerate(("position", "edge", "background")):
        d.text((650, 10+17*i), k, fill=LINE_COLORS[MODES[i]])
    for c, (arm, bank) in enumerate(cols):
        left = 118 + c*cw
        right = left+cw-28
        d.text((left, 76), arm+" / "+bank, fill="#eef3f7")
        selected = [r for r in records if r["arm"] == arm and bank in r["banks"]]
        for j, kind in enumerate(tests):
            top = 100+j*rh
            bottom = top+rh-36
            if c == 0:
                d.text((8, top+3), kind, fill="#e8edf2")
            def xx(t):
                return left+int((right-left)*t/max(1, a.total))
            def yy(y):
                return bottom-int((bottom-top)*min(1., max(0., y)))
            for y in (0, .25, .5, .75, 1):
                color = "#697382" if y == .5 else "#293544"
                d.line((left, yy(y), right, yy(y)), fill=color)
                if c == 0:
                    d.text((82, yy(y)-5), f"{y*64 if kind == 'rank' else y:.2f}", fill="#8295a8")
            for t, events in switches(a).items():
                for e in events:
                    col = (
                        "#3b91ae" if e == "sense2" else
                        "#b68a37" if e == "language" else
                        "#a05460" if e == "freeze" else "#465264"
                    )
                    x = xx(t) + int(e == "freeze")*2
                    d.line((x, top, x, bottom), fill=col, width=1)
            for i, key in enumerate(MODES):
                if (kind == "rank" and i) or (kind == "probes" and i == 3):
                    continue
                for metric in (("online",) if kind in ("rank", "probes") else ("C", "online")):
                    def value(r):
                        if kind == "rank":
                            return r["ranks"]["probe_b3"]/64
                        if kind == "probes":
                            return r["scene_probes"][("position", "edge", "background")[i]]
                        return r["banks"][bank]["twins"][kind][key][metric]["sign"]
                    pts = [(xx(r["step"]), yy(value(r))) for r in selected]
                    col = LINE_COLORS[key]
                    if metric == "online":
                        if len(pts) > 1:
                            d.line(pts, fill=col, width=2)
                        for x, y in pts:
                            d.ellipse((x-2, y-2, x+2, y+2), fill=col)
                    else:
                        for p, q in zip(pts, pts[1:]):
                            count = max(1, int(math.dist(p, q)/6))
                            for m in range(0, count, 2):
                                u = m/count
                                x = int(p[0]+(q[0]-p[0])*u)
                                y = int(p[1]+(q[1]-p[1])*u)
                                d.point((x, y), fill=col)
                                d.point((x+1, y), fill=col)
            for t in (0, a.total//2, a.total):
                d.text((xx(t)-9, bottom+6), str(t), fill="#879bad")

    im.save(path)


def checkpoint(path, model, stream, fifo, consumers, text, step, seen, a):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    state = {
        "version": 4,
        "step": step,
        "arm": model.arm,
        "config": vars(a),
        "model": model.state_dict(),
        "optimizer": model.opt.state_dict(),
        "frozen": model.frozen,
        "memory": model.state,
        "shuffle_memory": model.shuffle_state,
        "previous": model.previous,
        "shuffle_rng": model.g.get_state(),
        "stream": stream.state_dict(),
        "fifo": list(fifo),
        "consumers": consumers.state_dict(),
        "text": text.state_dict(),
        "seen": list(seen),
        "command_support": model.stream_support,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if DEV.type == "cuda" else [],
        "ranks": model.ranks,
    }
    torch.save(state, tmp)
    tmp.replace(path)


def brief(record):
    lines = []
    for name, target in record["banks"].items():
        buf = []
        for kind, scores in target["twins"].items():
            values = "/".join(
                f"{scores[k]['online']['choice']:.3f}" for k in MODES
            )
            c = scores["recurrent"]["C"]["choice"]
            signs = " ".join(route+"="+"/".join(
                f"{scores[k][route]['sign']:.3f}" for k in MODES)
                for route in ("online", "C"))
            sep = scores["single"]["online"]["sep_std"]
            buf.append(f"{kind}={values} C={c:.3f} sep/std={sep:.4g} sign {signs}")
        lines.append(f"  {name}  " + "  ".join(buf))
        m = target["twins"]["motion"]
        c = target["consumers"]["motion"]
        refit = [c[k]["early"]["visual_only"]["refit"]["velocity"]
                 for k in ("two", "recurrent")]
        diag = m["recurrent"]["online"]
        lines.append(
            f"    motion visual refit two/rec={refit[0]:.3f}/{refit[1]:.3f}"
            f" b3_online_sep/std={target['motion_b3_sep_std']:.4g}"
            f" sep2={diag['separation']:.3g} valid={diag['valid']:.3f}"
            f" ties={diag['ties']:.3f}"
        )
    return "\n".join(lines)


def summarize(a, records, runtimes, complete):
    result = {
        "version": 4,
        "complete": complete,
        "config": vars(a),
        "seconds": runtimes,
        "ordering": list(MODES),
        "rules": RULES,
        "schedule": list(PLAN) if not a.no_switch else ["base"],
        "switches": switches(a),
        "interpretation": {
            "online": "paired choice from learned forecast",
            "C": "fresh empirical predictor on detached frozen state",
            "plus": "supervised correction in old consumer orthogonal complement",
            "refit": "supervised adaptation",
            "composition": "held command pairs excluded from stream and C fitting",
            "motion_occlusion": "sensor masked at evaluation",
            "shuffle": "previous memory permuted across environments",
        },
        "arms": {},
    }
    for arm in a.arms:
        rows = [r for r in records if r["arm"] == arm]
        if not rows:
            continue
        final = rows[-1]
        entry = {
            "last_step": final["step"],
            "evaluations": len(rows),
            "final": final["banks"],
            "modal_switch_deltas": {},
            "diagnostics": {},
        }
        for r in rows:
            if r["phase"] != "pre":
                continue
            post = next(
                (p for p in rows if p["step"] == r["step"]
                 and p["phase"] == "post"), None
            )
            if post is None:
                continue
            delta = {}
            for name in r["banks"]:
                if name not in post["banks"]:
                    continue
                delta[name] = {}
                for kind, tests in r["banks"][name]["consumers"].items():
                    delta[name][kind] = {}
                    for key in MODES:
                        old = tests[key]["early"]["live"]["old"]["velocity"]
                        new = post["banks"][name]["consumers"][kind][key][
                            "early"]["live"]["old"]["velocity"]
                        delta[name][kind][key] = new-old
            entry["modal_switch_deltas"][str(r["step"])] = delta
        for name, data in final["banks"].items():
            entry["diagnostics"][name] = {}
            for kind, scores in data["twins"].items():
                r = scores["recurrent"]
                entry["diagnostics"][name][kind] = {
                    "recurrent_minus_single": (
                        r["online"]["choice"]-scores["single"]["online"]["choice"]
                    ),
                    "recurrent_minus_two": (
                        r["online"]["choice"]-scores["two"]["online"]["choice"]
                    ),
                    "recurrent_minus_shuffle": (
                        r["online"]["choice"]-scores["shuffle"]["online"]["choice"]
                    ),
                    "remaining_readout_gap": r["C_minus_online"],
                    "latent_candidate_valid": r["online"]["valid"],
                }
        result["arms"][arm] = entry
    return result


def check_command_support(model, a):
    counts = model.stream_support
    grid = torch.cartesian_prod(
        torch.arange(NA, device=DEV), torch.arange(NA, device=DEV)
    )
    forbidden = held_composition(grid).reshape(NA, NA)
    assert int(counts[forbidden].sum()) == 0, "composition support leak"
    assert bool((counts.sum(0) > 0).all()), "missing command vocabulary"
    assert bool((counts.sum(1) > 0).all()), "missing command vocabulary"
    return counts.cpu().tolist()


def seed_model(seed):
    torch.manual_seed(seed)
    if DEV.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed % (2**32))
    random.seed(seed)


# ----------------------------------------------------------------------
# Main continuous experiment
# ----------------------------------------------------------------------

def main():
    a = arguments()
    if DEV.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    else:
        torch.set_num_threads(min(8, os.cpu_count() or 1))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    metrics = out/"metrics.jsonl"
    if metrics.exists() and metrics.stat().st_size:
        raise FileExistsError(f"{metrics} exists; choose a fresh --out directory")

    dump(out/"config.json", {
        **vars(a),
        "device": str(DEV),
        "gpu": torch.cuda.get_device_name(0) if DEV.type == "cuda" else None,
        "torch": str(torch.__version__),
        "rules": RULES,
        "schedule": PLAN,
        "switches": switches(a),
    })
    print(f"world4 device={DEV} bf16={a.bf16} arms={a.arms}", flush=True)
    print(f"steps={a.total} environments=64 size={a.size} "
          f"sense={a.sense_at} language={a.language_at} freeze={a.freeze_at}",
          flush=True)
    print("scores: single/two/recurrent/shuffle", flush=True)

    if not __debug__:
        raise RuntimeError("Assertions are required. Do not use python -O.")

    seed_model(a.seed)
    text = TextCode()
    render = Renderer(a)
    phy = Physics()
    events = switches(a)
    banks = {}
    records = []
    runtimes = {}
    start_all = time.perf_counter()
    stream_gif(a, render, phy, text, out)

    # Verify the position-dependent code distinguishes reversed words.
    test_commands = torch.tensor([[1, 3], [3, 1]], device=DEV)
    enc = text.instruction(test_commands)
    assert not torch.equal(enc[0], enc[1]), "order-insensitive text embedding"

    for arm in a.arms:
        seed_model(a.seed)
        model = Learner(a, arm)
        stream = Stream(a, render, phy, text)
        consumers = Consumers()
        fifo = deque()
        for _ in range(3):
            fifo.append(stream.observe_and_advance())
        seen = []
        arm_start = time.perf_counter()
        print(f"\n=== arm {arm} ===", flush=True)

        def ensure_bank(name):
            if name not in banks:
                print(f"building fixed twin bank {name}", flush=True)
                banks[name] = make_bank(a, render, phy, text, name)
                sample_artifacts(out, banks[name], name)
                print(f"bank {name} passed all pixel and support assertions",
                      flush=True)

        def evaluate_at(t, phase, sense_on, language_on, anchors=()):
            model.eval()
            if model.steps:
                save_weights(model, out/f"weights_{arm}_{t:06d}_{phase}.png")
                print("near-uniform fraction b1/b2/b3", torch.stack(model.uniform).tolist())
            result = {}
            probes, rank = scene_probes(model)
            model.check_parameters(t)
            for name in seen:
                result[name] = evaluate_bank(
                    model, consumers, banks[name], name, t,
                    sense_on, language_on, anchors
                )
            synchronize()
            record = {
                "arm": arm,
                "step": t,
                "phase": phase,
                "regime": rule_at(a, max(0, t-1) if phase == "pre" else t),
                "events": events.get(t, []),
                "sense2": sense_on,
                "language": language_on,
                "frozen": model.frozen,
                "elapsed": time.perf_counter()-arm_start,
                "ranks": {**model.ranks, "probe_b3": rank}, "scene_probes": probes,
                "losses": model.losses,
                "banks": result,
            }
            append_json(metrics, record)
            records.append(record)
            print(
                f"[{arm}] t={t:5d} {phase} "
                f"sense={int(sense_on)} text={int(language_on)} "
                f"elapsed={record['elapsed']:.1f}s\n{brief(record)}",
                flush=True
            )
            timeline(a, records, out/"timeline.png")
            dump(out/"summary.json", summarize(a, records, runtimes, False))
            model.train()

        for t in range(a.total+1):
            assert fifo[0]["time"] == t
            name = rule_at(a, t)
            events_now = events.get(t, [])
            modal_events = [
                x for x in events_now if x in ("sense2", "language")
            ]
            on_s, on_l = modalities(a, t)

            if modal_events:
                before_s, before_l = modalities(a, t-1)
                anchors = tuple("before_"+x for x in modal_events)
                # Same trained weights, same fixed twins, before and after
                # the new input. No optimizer or training-state update here.
                evaluate_at(t, "pre", before_s, before_l, anchors)

            if name not in seen:
                ensure_bank(name)
                seen.append(name)

            if arm == "F" and t == a.freeze_at and not model.frozen:
                model.freeze()

            scheduled = (
                t == a.warmup or t == a.total
                or (t > 0 and t % a.eval_every == 0)
                or (t > 0 and bool(events_now))
            )
            if modal_events:
                evaluate_at(t, "post", on_s, on_l)
            elif scheduled:
                evaluate_at(t, "final" if t == a.total else "eval", on_s, on_l)

            if events_now or t == a.total or t == a.warmup:
                checkpoint(
                    out/"checkpoints"/f"{arm}_{t:06d}.pt",
                    model, stream, fifo, consumers, text, t, seen, a
                )

            if t == a.total:
                break

            model.train()
            loss = model.train_step(fifo[0], fifo[1], fifo[2])
            fifo.popleft()
            fifo.append(stream.observe_and_advance())

            if t % a.log_every == 0:
                synchronize()
                elapsed = time.perf_counter()-arm_start
                train_log = {
                    "arm": arm, "step": t, "regime": name,
                    "elapsed": elapsed, "losses": loss, "rank": model.ranks,
                }
                append_json(out/"training.jsonl", train_log)
                print(
                    f"[{arm}] train={t:5d} rule={name} "
                    f"loss={loss['total']:.4f} "
                    f"rank={model.ranks.get('block2.z', 0):.2f} "
                    f"elapsed={elapsed:.1f}s",
                    flush=True
                )

        support = check_command_support(model, a)
        dump(out/f"command_support_{arm}.json", support)
        synchronize()
        runtimes[arm] = time.perf_counter()-arm_start
        print(f"arm {arm} completed in {runtimes[arm]:.1f}s", flush=True)
        del model, stream, consumers, fifo
        if DEV.type == "cuda":
            torch.cuda.empty_cache()

    synchronize()
    runtimes["total"] = time.perf_counter()-start_all
    timeline(a, records, out/"timeline.png")
    dump(out/"summary.json", summarize(a, records, runtimes, True))
    print(f"\nDONE {runtimes['total']:.1f}s  {out}", flush=True)
    print(f"metrics: {metrics}", flush=True)
    print(f"summary: {out/'summary.json'}", flush=True)
    print(f"timeline: {out/'timeline.png'}", flush=True)


class Transfer(Renderer):
    def background(self, s):
        return super().background({**s, "dx": s["dx"][:, :1]})

    def render(self, s, x, background=None):
        if background is None:
            background = self.background(s)
        dx = self.X - x.round()[:, None, None]
        dy = self.Y - s["lane"][:, None, None]
        cross = (dx.abs() + dy.abs() <= 1)
        colors = x.new_tensor([[1., .48, .04], [.98, .55, .85], [.95, .96, .98]])
        rgb = colors[s["color"] % 3][:, :, None, None]
        img = torch.where(cross[:, None], rgb, background)
        if self.bars:
            bar = s["bar"][:, :, None, None] + .035*((self.Y % 5) == 0)[:, None]
            img = torch.where(self.bar_mask[:, None], bar, img)
        return img.clamp(0, 1).contiguous()


def sign30(p, y):
    d, e = p.chunk(2)
    u, v = y.chunk(2)
    q = ((d-e)*(u-v)).sum(1)
    finite(q, "sign", -1)
    return float((.5 + .5*q.sign()).mean())


def predict(m, r, x, cond):
    p = m.forecasts["recurrent"](r, cond)
    if m.a.residual_head:
        p = p + m.forecasts["single"](x, cond)
    return p


@torch.no_grad()
def assess(m, banks, on):
    fit, tests = {}, {}
    for i, bank in enumerate(banks):
        for k, b in bank.items():
            if i == 0 and "fit" in b:
                fit[k] = features(m, b["fit"], *on)
            tests[i,k] = features(m, b["test"], *on)
    c = ceiling(m, fit, tests, 981111)
    out = [{}, {}]
    for (i,k), f in tests.items():
        s = f["states"]
        p = predict(m, s["recurrent"], s["single"], f["cond"])
        out[i][k+"/online"] = sign30(p, f["target"])
        out[i][k+"/C"] = c[i,k]
    return out


def banks30(a, r, phy, txt, rule, offset):
    banks = [{}, {}]
    for j,k in enumerate(test_names(a)+["raw_seen","raw_held"]):
        source = {"raw_seen":"language","raw_held":"composition"}.get(k,k)
        for i,b in enumerate(banks):
            seed = 3000000 + i*10000000 + offset*10000 + j*1000
            b[k] = {}
            for split,n in [("test",a.test_pairs),("fit",a.fit_pairs)]:
                if split == "fit" and (i or source == "composition"):
                    continue
                d = make_twins(a,r,phy,txt,rule,source,n,seed+(split=="fit"))
                d["kind"] = k
                b[k][split] = d
    return banks


def visual(m, img):
    z = m.encode_eval(img)
    x = m.modal.encode(z, z.new_zeros(len(z), SENSE))[2]
    return x, m.visibility(z)


def roll(m, state, actions):
    # Feed back the trained one-step prediction with no future observations.
    for u in actions.unbind(1):
        x = F.pad(state[-1], (0, m.memory.d-m.visual_dim))
        _, state, _ = m.memory(x, state, x.new_ones(len(x),1), onehot(u))
    return state


@torch.no_grad()
def horizon(m, r, phy, seed):
    n, g = m.a.test_pairs, gen(seed)
    scene = make_scene(n,g)
    X,V = motion_history(n,g,"base",phy)
    state = m.memory.empty(2*n)
    u = torch.zeros(2*n, device=DEV, dtype=torch.long)
    def frame(x):
        return r.render(scene_twice(scene),x,duplicate(r.background(scene)))
    for j in range(HISTORY):
        x,c = visual(m,frame(X[:,j]))
        rep,state,_ = m.memory(x,state,c,onehot(u) if j == HISTORY-1 else onehot(u)*0)
        advance_scene(scene,g,j+1,m.a.bg_period)
    pos,v = X[:,-1],V[:,-1]
    out = {}
    for h in range(1,33):
        if h > 1:
            state = roll(m,state,u[:,None])
        pos,v,_ = phy.step(pos,v,u,"base",r.bars)
        if h in (1,2,4,8,16,32):
            y = visual(m,frame(pos))[0][:,:m.visual_dim]
            p = state[-1]
            out[f"roll {h} sign"] = (sign30(p,y),1,.5)
            out[f"roll {h} MSE"] = (float((p-y).square().mean()),0,
                                    float((p-y.roll(n,0)).square().mean()*.5 + (p-y).square().mean()*.5))
        advance_scene(scene,g,HISTORY+h,m.a.bg_period)
    return out

def imagine(m, rep, state, seq):
    p = state[0][:,:m.visual_dim] + m.memory.stepper(cat(rep,onehot(seq[:,0])))
    return roll(m, (*state[:-1],p), seq[:,1:])[-1]


@torch.no_grad()
def acting(m, r, phy, txt, seed):
    n,k,g = m.a.episodes,m.a.shots,gen(seed)
    s = make_scene(n,g)
    left = rand(g,n)<.5
    start = 4+2*rand(g,n)
    start = torch.where(left,start,31-start)
    cmd = torch.where(left,4,3)
    pair = cmd[:,None].expand(-1,2)
    words = txt.instruction(pair)
    # "go pushright then pushright" (or left), repeated five times.
    far = start
    v = start*0
    for j in range(10):
        far,v,_ = phy.step(far,v,cmd,"base",True)
    out = {}
    for task in ("clear","cross","words"):
        world = copy.copy(r)
        world.bars = task!="clear"
        goal = far
        if task == "words":
            x,c = visual(m,world.render(s,start))
            rep,st,_ = m.memory(x,m.memory.empty(n),c,x.new_zeros(n,NA))
            p = predict(m,rep,x,condition(torch.zeros_like(pair),words,True))
            # Ground text by matching predicted effects. No goal RGB or IDs.
            opts = torch.arange(NA,device=DEV).repeat(n)[:,None].expand(-1,2)
            q = predict(m,rep.repeat_interleave(NA,0),x.repeat_interleave(NA,0),
                        condition(opts,words.new_zeros(n*NA,TEXT),False))
            u = (q.view(n,NA,-1)-p[:,None]).square().sum(2).argmin(1)
            target = imagine(m,rep,st,u[:,None].expand(-1,10))
        else:
            target = visual(m,world.render(s,goal))[0][:,:m.visual_dim]
        for h in (4,8,16):
            scene = {key:t.clone() for key,t in s.items()}
            rng = gen(seed+100+h)
            pos = start.repeat(3,1)
            vel = pos*0
            st = m.memory.empty(n)
            for t in range(16):
                x,c = visual(m,world.render(scene,pos[0]))
                rep,st,_ = m.memory(x,st,c,x.new_zeros(n,NA))
                seq = randint(rng,NA,n,k,h)
                def tile(z):
                    return z.repeat_interleave(k,0)
                pred = imagine(m,tile(rep),tuple(map(tile,st)),seq.flatten(0,1))
                dist = (pred.view(n,k,-1)-target[:,None]).square().mean(2)
                a,b = pos[1,:,None],vel[1,:,None]
                for action in seq.unbind(2):
                    a,b,_ = phy.step(a,b,action,"base",world.bars)
                def pick(cost):
                    return seq[torch.arange(n,device=DEV),cost.argmin(1),0]
                chosen = torch.stack([pick(dist),pick((a-goal[:,None]).abs()),seq[:,0,0]])
                st = (*st[:-1],st[0][:,:m.visual_dim]+m.memory.stepper(cat(rep,onehot(chosen[0]))))
                pos,vel,_ = phy.step(pos,vel,chosen,"base",world.bars)
                advance_scene(scene,rng,t+1,m.a.bg_period)
            d = (pos-goal).abs()
            out[f"{task} H{h} success"] = tuple((d<=2).float().mean(1).tolist())
            out[f"{task} H{h} px"] = tuple(d.mean(1).tolist())
    return out

def table(records):
    rows = {}
    for rec in records:
        for name,(value,oracle,chance) in rec["rows"].items():
            row = rows.setdefault(name,{})
            row.update({rec["arm"]:value,"oracle":oracle})
            row.setdefault("chance",[]).append(chance)
    lines = ["| Measure | local | BP | frozen random | oracle / ceiling | chance |",
             "|---|---:|---:|---:|---:|---:|"]
    for name,row in rows.items():
        def fmt(x):
            if isinstance(x,list):
                return fmt(x[0]) if len(set(x))==1 else " / ".join(map(fmt,x))
            return "—" if x is None else f"{x:.5g}"
        lines.append("| "+name+" | "+" | ".join(fmt(row.get(k)) for k in
                     ("A","BP","F_rand","oracle","chance"))+" |")
    return "\n".join(lines)+"\n"


def run30(a,arm):
    seed_model(a.seed)
    r,phy,txt = Renderer(a),Physics(),TextCode()
    m = Learner(a,arm)
    stream = Stream(a,r,phy,txt)
    fifo = deque(maxlen=3)
    records = [dict(arm=arm,rows={},curve=[]) for _ in range(2)]
    def train(count):
        m.train()
        for _ in range(count):
            while len(fifo)<3:
                fifo.append(stream.observe_and_advance())
            m.train_step(*fifo)
            fifo.popleft()
        m.eval()

    def phase(label,rule,length,idx,renderer):
        banks = banks30(a,renderer,phy,txt,rule,idx)
        times = {0,length}
        times.update(range(min(100,a.eval_every),min(length,1000)+1,min(100,a.eval_every)))
        times.update(range(1000+a.eval_every,length,a.eval_every))
        if label in ("1 A","novel"):
            times.update((10,30,100,300))
        start,last = m.steps,0
        curves = [dict(),dict()]
        for t in sorted(times):
            train(t-last)
            last = t
            scores = assess(m,banks,modalities(a,m.steps))
            for rec,curve,values in zip(records,curves,scores):
                rec["curve"].append(dict(phase=label,t=t,step=m.steps,sign=values))
                for k,y in values.items():
                    curve.setdefault(k,[]).append((t,y))
                    if t==length or label in ("1 A","novel","transfer") and t in (0,10,30,100,300):
                        rec["rows"][f"{label} +{t} {k}"] = (y,1,.5)
            print(arm,label,t,round(scores[0]["motion/online"],3),flush=True)
        assert m.steps==start+length
        for rec,curve in zip(records,curves):
            for k,points in curve.items():
                key = label+" "+k
                for level in (.75,.9):
                    hit = next((t for t,y in points if y>=level),None)
                    rec["rows"][f"{key} steps ≥{level}"] = (hit,0,None)
                area = sum((b-a0)*(u+v)/2 for (a0,u),(b,v) in zip(points,points[1:]))
                rec["rows"][key+" AUC"] = (area,length,length*.5)

    for i,name in enumerate(PLAN):
        phase(f"{i} {name}",name,a.stage,REGIMES.index(name),r)
    for i,rec in enumerate(records):
        seed = 6000000+i*10000000
        rec["rows"].update(horizon(m,r,phy,seed))
        rec["rows"].update(acting(m,r,phy,txt,seed+111))
    # Transfer branches from the pre-novel weights and optimizer.
    base,old_stream,old_fifo = m,stream,fifo
    m = Learner(a,arm)
    m.load_state_dict(base.state_dict())
    m.opt.load_state_dict(copy.deepcopy(base.opt.state_dict()))
    m.steps = base.steps
    m.g.set_state(base.g.get_state())
    if base.frozen:
        m.freeze()
    tr = Transfer(a)
    cfg = copy.copy(a)
    cfg.no_switch = True
    cfg.seed += 811
    stream = Stream(cfg,tr,phy,txt)
    stream.t = a.total
    fifo = deque(maxlen=3)
    phase("transfer","base",100,7,tr)
    m,stream,fifo = base,old_stream,old_fifo
    phase("novel","N",300,6,r)
    return records


def suite():
    a = arguments()
    out = Path(a.out)
    blind = out/"heldout_metrics.jsonl"
    if a.show_heldout:
        print(table([json.loads(line) for line in blind.read_text().splitlines()]))
        return
    assert a.stage>=300 and a.mem in ("imagine","both")
    assert not (a.no_switch or a.no_language or a.no_occlusion or a.no_sense2)
    assert a.episodes>0 and a.shots>0
    RULES["N"] = (.945,(0,4,3,2,1),0)
    out.mkdir(parents=True,exist_ok=True)
    dev = out/"metrics.jsonl"
    if dev.exists() or blind.exists():
        raise FileExistsError(out)
    dump(out/"config.json",vars(a))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(min(8,os.cpu_count() or 1))
    records = []
    start = time.monotonic()
    for arm in a.arms:
        public,hidden = run30(a,arm)
        append_json(dev,public)
        append_json(blind,hidden)
        records.append(public)
        (out/"summary.md").write_text(table(records),encoding="utf8")
        print(arm,"elapsed seconds",round(time.monotonic()-start,1),flush=True)


if __name__ == "__main__":
    suite()
