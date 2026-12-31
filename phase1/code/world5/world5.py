#!/usr/bin/env python3
"""World5: transactional continual predictive learning.

Run from the directory containing sim32/.

Text cache format:
    An .npz containing:
        sentences: Unicode array of shape [N]
        embeddings: float array of shape [N, D]

Use --print-vocabulary to obtain the required sentences.

Logged step units:
    step          parallel macro transitions consumed
    interactions  individual native environment steps
    updates       candidate gradient steps
    writes        accepted persistent transactions

All evaluation data are generated from separate RNG namespaces.
"""

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sim32.sim_env import SimEnv


DEVICE = torch.device("cuda")
NA = 9
GRID = 8
PIX = 3 * GRID * GRID
VD = 64
PD = 6
ZD = VD + PD
HD = 192

XWORDS = ("near", "middle", "far")
YWORDS = ("left", "center", "right")
SENTENCES = [
    f"move {x} and {y}"
    for x in XWORDS for y in YWORDS
]
HELD = 8
KINDS = (
    "motion", "occlusion", "sense",
    "language", "composition", "rule",
)
ARMS = ("local", "frozen", "trial", "bp", "bp_trial")
PHASES = ("base", "static", "junk", "new", "return")


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=ARMS, default="trial")
    p.add_argument("--vision",
                   choices=("scratch", "dinov2_vits14"),
                   default="scratch")
    p.add_argument("--text", default="hash")
    p.add_argument("--out", default="runs/world5")
    p.add_argument("--seed", type=int, default=2402)
    p.add_argument("--bank-seed", type=int)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--repeat", type=int, default=10)
    p.add_argument("--preflight", action="store_true",
                   help="Run measurement checks only, without creating a run")
    p.add_argument("--free-vision-ok", action="store_true",
                   help="Do not fail the pre-flight when an untrained encoder already solves a visual family; "
                        "it is reported as vision_free. Use for experiments about the write gate, not about vision.")
    p.add_argument("--bootstrap", type=float, default=.75)
    p.add_argument("--trial", type=int, default=12)
    p.add_argument("--validation", type=int, default=4)
    p.add_argument("--phases", default="400,100,100,100,40",
                   help="Transaction counts per phase")
    p.add_argument("--open-ended", action="store_true")
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--pairs", type=int, default=96)
    p.add_argument("--fit-pairs", type=int, default=192)
    p.add_argument("--probe-steps", type=int, default=60)
    p.add_argument("--goal-episodes", type=int, default=24)
    p.add_argument("--goal-steps", type=int, default=5)
    p.add_argument("--plan-horizon", type=int, default=2)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--vision-lr", type=float, default=1e-5)
    p.add_argument("--ema", type=float, default=.99)
    p.add_argument("--z", type=float, default=2.8)
    p.add_argument("--margin", type=float, default=.02)
    p.add_argument("--history-probes", action="store_true",
                   help="Intervene on the previous command at physical resets")
    p.add_argument("--joint-command", action="store_true",
                   help="Add a zero-initialized previous x current residual")
    p.add_argument("--sense-pairs", action="store_true",
                   help="Match servo speed support and train joint RGB/prop gaps")
    p.add_argument("--veto", action="store_true",
                   help="Reject significant regression versus the incumbent")
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--rank-ratio", type=float, default=.75)
    p.add_argument("--slot-every", type=int, default=32)
    p.add_argument("--slots", type=int, default=12)
    p.add_argument("--threshold", type=float, default=.80)
    p.add_argument("--max-seconds", type=float, default=0)
    p.add_argument("--checkpoint-every", type=int, default=40)
    p.add_argument("--audit", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--print-vocabulary", action="store_true")
    p.add_argument("--report", nargs="+")
    a = p.parse_args()

    if not 0.5 < a.bootstrap <= 1 or a.repeat < 1:
        p.error("Require .5 < bootstrap <= 1 and positive repeat")
    if a.smoke:
        a.batch = 12
        a.trial = 4
        a.validation = 2
        a.phases = "3,3,3,3,2"
        a.eval_every = 3
        a.pairs = 12
        a.fit_pairs = 24
        a.probe_steps = 8
        a.goal_episodes = 6
        a.goal_steps = 3
        a.checkpoint_every = 0
        a.audit = True

    a.phases = tuple(map(int, a.phases.split(",")))
    if len(a.phases) != 5 or min(a.phases) <= 0:
        p.error("--phases requires five positive integers")
    if a.plan_horizon not in (1, 2):
        p.error("This exhaustive planner supports horizons 1 or 2")
    if min(a.batch, a.trial, a.validation, a.pairs,
           a.fit_pairs, a.eval_every, a.slots,
           a.slot_every, a.goal_episodes, a.probe_steps) <= 0:
        p.error("Counts must be positive")
    if a.patience < 1 or (not a.smoke and a.batch < 12):
        p.error("Need positive patience and >=12 rows outside smoke")
    if a.history_probes and (a.batch < 12 or a.validation < 2):
        p.error("--history-probes needs >=12 rows and >=2 validation steps")
    if a.batch < 4:
        p.error("At least four parallel rows are required")
    if a.bank_seed is None and not (
        a.report or a.print_vocabulary
    ):
        if a.smoke:
            a.bank_seed = 937591
        else:
            p.error("Supply a separate --bank-seed")
    return a


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tensor(x, dtype=torch.float32):
    return torch.as_tensor(x, device=DEVICE, dtype=dtype)


def image_tensor(x):
    return tensor(x).permute(0, 3, 1, 2).contiguous() / 255.


def action_code(x):
    return F.one_hot(x.long(), NA).float()


def normalize_prop(p):
    offset = p.new_tensor([-.9, 1.8, .05, 0, 0, 0])
    scale = p.new_tensor([.6, .7, .08, 6, 9, .65])
    return ((p - offset) / scale).clamp(-5, 5)


def pixel(x):
    return F.adaptive_avg_pool2d(x.float(), GRID).flatten(1)


def finite(x, name):
    if not bool(torch.isfinite(x).all()):
        raise FloatingPointError(name)


def emit(path, record):
    line = json.dumps(record, ensure_ascii=False,
                      allow_nan=False, sort_keys=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def atomic_save(obj, path):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def digest(*objects):
    h = hashlib.sha256()

    def visit(x):
        if torch.is_tensor(x):
            y = x.detach().contiguous().cpu()
            h.update(str((y.shape, y.dtype)).encode())
            h.update(y.view(torch.uint8).numpy().tobytes()
                     if y.ndim else y.reshape(1).view(
                         torch.uint8).numpy().tobytes())
        elif isinstance(x, dict):
            for k in sorted(x, key=str):
                h.update(str(k).encode())
                visit(x[k])
        elif isinstance(x, (list, tuple)):
            for v in x:
                visit(v)
        else:
            h.update(repr(x).encode())

    for obj in objects:
        visit(obj)
    return h.hexdigest()


@torch.no_grad()
def effective_rank(x):
    x = x.float()
    x = x - x.mean(0)
    s = torch.linalg.svdvals(x)
    power = s.square()
    if float(power.sum()) < 1e-12:
        return 0.0
    p = power / power.sum()
    return float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()))


@torch.no_grad()
def displacement(model, baseline):
    delta = torch.zeros((), device=DEVICE)
    initial = torch.zeros_like(delta)
    for k, p in model.named_parameters():
        q = baseline[k]
        delta += (p.float() - q).square().sum()
        initial += q.square().sum()
    return {
        "l2": float(delta.sqrt()),
        "relative": float((delta / initial.clamp_min(1e-12)).sqrt())
    }


def snapshot_parameters(model):
    return {
        k: p.detach().float().clone()
        for k, p in model.named_parameters()
    }


class Text:
    def __init__(self, source):
        if source == "hash":
            rows = []
            for sentence in SENTENCES:
                v = np.zeros(96, np.float32)
                for j, word in enumerate(sentence.split()):
                    key = f"{j}/{word}".encode()
                    seed = int.from_bytes(
                        hashlib.sha256(key).digest()[:8], "little"
                    )
                    v += np.random.default_rng(seed).standard_normal(
                        96
                    ).astype(np.float32)
                rows.append(v)
            values = np.stack(rows)
        elif source.startswith("file:"):
            with np.load(source[5:], allow_pickle=False) as data:
                names = data["sentences"].tolist()
                values = np.asarray(data["embeddings"], np.float32)
            if values.ndim != 2 or len(names) != len(values):
                raise ValueError("Invalid sentence embedding cache")
            if len(set(names)) != len(names):
                raise ValueError("Duplicate sentence in cache")
            lookup = {str(s): i for i, s in enumerate(names)}
            missing = [s for s in SENTENCES if s not in lookup]
            if missing:
                raise ValueError(f"Missing sentences: {missing}")
            values = values[[lookup[s] for s in SENTENCES]]
        else:
            raise ValueError("--text must be hash or file:<path>")

        if not np.isfinite(values).all():
            raise ValueError("Nonfinite text embeddings")
        self.rows = F.normalize(tensor(values), dim=1)
        self.dim = self.rows.shape[1]

    def __call__(self, ids):
        return self.rows[ids.long()]


def command_xy(a):
    a = np.asarray(a, dtype=np.int64)
    x = np.asarray([-.13, -.035, .075])[a // 3]
    y = np.asarray([-.11, 0., .11])[a % 3]
    return np.stack((x, y), axis=-1)


def inverse_kinematics(xy, lift=.008):
    xy = np.asarray(xy)
    x = xy[:, 0] + .48
    y = xy[:, 1]
    b = np.arccos(np.clip(
        (x*x + y*y - 2*.32**2)/(2*.32**2),
        -.995, .995,
    ))
    a = np.arctan2(y, x) - b/2
    return np.stack((a, b, np.full_like(a, lift)), axis=1)


def wrist(prop):
    a, b = prop[:, 0], prop[:, 1]
    return np.stack((
        -.48 + .32*np.cos(a) + .32*np.cos(a+b),
        .32*np.sin(a) + .32*np.sin(a+b),
    ), axis=1)


def physical_action(intent, previous, rule):
    """Hidden one-step memory changes the physical interpretation.

    The agent receives raw intended actions and their history.
    It never receives rule, phase, or an effective-action label.
    """
    intent = np.asarray(intent, np.int64)
    previous = np.asarray(previous, np.int64)
    effective = intent.copy()

    if rule == 1:
        flip = (previous // 3) == 2
        effective[flip] = (
            3*(intent[flip] // 3) + 2 - intent[flip] % 3
        )
    return inverse_kinematics(command_xy(effective))


def hide_center(x):
    y = x.copy()
    y[:, 22:48, 21:54] = [82, 96, 105]
    return y


class Stream:
    """No phase labels are returned in learner batches.

    Trial and validation segments use independently reset episodes.
    Each segment is a contiguous trajectory for every parallel row.
    """

    def __init__(self, a, text):
        self.a = a
        self.text = text
        self.rng = np.random.default_rng(a.seed + 10007)
        self.env = None
        self.serial = 0
        self.interactions = 0
        self.static = None

    def new_env(self):
        if self.env is not None:
            self.env.close()

        self.serial += 1
        seed = int(self.rng.integers(1, 2**31))
        self.env = SimEnv(
            self.a.batch, 64, scene_seed=seed,
            complexity=min(1., .15 + self.serial / 500)
        )

    def start(self, phase, validation=False):
        n = self.a.batch
        self.phase = phase
        self.rule = int(phase == "new")
        self.t = 0
        self.previous = np.full(n, 4, np.int64)
        self.scripted = np.zeros(n, dtype=bool)
        self.scripted[self.rng.choice(n, n//2, replace=False)] = True
        self.task = self.rng.integers(0, 4, n)
        self.goal = self.rng.integers(0, NA, n)

        if phase == "static" and self.static is not None:
            self.rgb, self.prop = self.static
        elif phase == "junk":
            self.rgb, self.prop = self.noise()
        else:
            self.new_env()
            self.rgb, self.prop = self.env.reset(
                int(self.rng.integers(2**31)),
                moving=phase != "static"
            )
            if phase != "static":
                # Half the rows start within pushing distance at rest.
                state = self.env.get_state()
                v = self.env.cube_vx
                state[self.scripted, v:v+2] = 0.
                self.rgb, self.prop = self.env.set_state(state)
            if phase == "static":
                self.static = (self.rgb.copy(), self.prop.copy())

        # Matched training rows use the stream RNG and the usual physical
        # futures. No extra simulator transitions or evaluation-bank records.
        self.history_pair = None
        self.match = None
        self.probe_reset = (self.a.history_probes and validation
                            and phase not in ("junk", "static"))
        if phase not in ("junk", "static") and n >= 12 and not self.probe_reset:
            m = n//4
            left, right = np.flatnonzero(~self.scripted)[:2*m].reshape(2, m)
            v = self.env.cube_vx
            k = (m+1)//2
            slide, servo = left[:k], left[k:]
            state[slide, 4] += self.rng.uniform(.05, .12, k)
            state[slide, v:v+2] = velocities(self.rng, k)
            state[servo, v:v+2] = 0.
            state[servo, self.env.robot_v] = self.rng.uniform(-4., 4., m-k)
            if self.a.sense_pairs:
                state[servo, self.env.robot_v] = self.rng.uniform(2., 4., m-k)
            state[right] = state[left]
            state[right[:k], v:v+2] *= -1
            state[right[k:], self.env.robot_v] *= -1
            self.env.shift[right] = self.env.shift[left]
            self.previous[right] = self.previous[left] = self.rng.integers(0, NA, m)
            self.match = left, right, k
            if self.a.history_probes:
                # Disjoint from slide and servo. Intervene on reset memory
                # only, never relabel the previous action of a real trajectory.
                i, j = np.flatnonzero(self.scripted)[:2*m].reshape(2, m)
                state[j] = state[i]
                self.env.shift[j] = self.env.shift[i]
                self.previous[i] = self.rng.integers(0, 6, m)
                self.previous[j] = self.rng.integers(6, NA, m)
                self.history_pair = i, j
            self.rgb, self.prop = self.env.set_state(state)

        self.history = [
            self.rgb.copy(), self.rgb.copy(), self.rgb.copy()
        ]
        self.props = [
            self.prop.copy(), self.prop.copy(), self.prop.copy()
        ]

        if self.match is not None:
            rows = np.r_[left[:k], right[:k]]
            for j, lag in enumerate((2, 1)):
                past = rewind(state, self.env, lag)
                self.history[j][rows] = self.env.set_state(past)[0][rows]
            self.env.set_state(state)

    def noise(self):
        n = self.a.batch
        rgb = self.rng.integers(
            0, 256, (n, 64, 64, 3), dtype=np.uint8
        )
        # Independent random distractors. No predictable motion law.
        for i in range(n):
            for _ in range(3):
                x, y = self.rng.integers(0, 56, 2)
                rgb[i, y:y+8, x:x+8] = self.rng.integers(
                    0, 256, 3, dtype=np.uint8
                )
        prop = self.rng.normal(
            [-.9, 1.8, .05, 0, 0, 0],
            [.45, .6, .05, 3, 4, .25],
            (n, 6)
        )
        return rgb, prop

    def policy(self):
        n = self.a.batch
        r = self.rng
        if self.phase in ("static", "junk"):
            return r.integers(0, NA, n)

        cube = self.env.cube()[:, :2]
        vel = self.env.velocity()[:, :2]
        robot = wrist(self.prop)
        desired = command_xy(self.goal)

        # Four changing behavioral tasks.
        # 0 push through the object toward a goal
        # 1 intercept a moving object
        # 2 route around it
        # 3 follow a linguistic command
        direction = desired - cube
        direction /= np.maximum(
            np.linalg.norm(direction, axis=1, keepdims=True),
            1e-6
        )
        push = cube + (.055 if self.t % 6 >= 3 else -.06)*direction
        block = cube + .12*vel
        side = np.where(robot[:, 1] < cube[:, 1], -.105, .105)
        around = cube + np.stack(
            (np.full(n, -.045), side), axis=1
        )
        target = np.where(
            (self.task == 0)[:, None], push,
            np.where(
                (self.task == 1)[:, None], block,
                np.where((self.task == 2)[:, None], around, desired)
            )
        )
        choices = command_xy(np.arange(NA))
        action = ((target[:, None] - choices)**2).sum(2).argmin(1)
        explore = r.random(n) < .38
        action[explore] = r.integers(0, NA, explore.sum())
        # Sweep through the object, then pursue from the current side.
        # Use actual command IDs so learner and counterfactual agree.
        through = cube + .12*(cube-robot)/np.maximum(
            np.linalg.norm(cube-robot, axis=1, keepdims=True), 1e-6)
        sweep = ((through[:, None]-choices)**2).sum(2).argmin(1)
        action[self.scripted] = 7 if self.t < 2 else sweep[self.scripted]
        return action.astype(np.int64)

    def outcome(self, action, previous):
        if self.phase == "junk":
            return (*self.noise(), None)
        if self.phase == "static":
            return self.rgb, self.prop, None
        control = physical_action(action, previous, self.rule)
        im, p = self.env.step(control, self.a.repeat)
        self.interactions += len(action)*self.a.repeat
        return im, p, self.env.cube()[:, :2].copy()

    def next(self, paired=False):
        a = self.a
        n = a.batch
        action = self.policy()
        matched = self.match if not self.t else None
        if matched is not None:
            left, right, k = matched
            action[right] = action[left]
        previous = self.previous.copy()
        text_ids = action.copy()
        language = (self.task == 3) | (self.rng.random(n) < .35)
        language &= action != HELD

        if self.phase == "junk":
            text_ids = self.rng.integers(0, HELD, n)
            language[:] = True
        elif self.phase == "static":
            language[:] = False

        if matched is not None:
            language[right] = language[left]
        hp = self.history_pair if not self.t else None
        history_test = self.probe_reset and paired and not self.t
        if hp is not None:
            i, j = hp
            edge = self.rng.choice([0, 2, 3, 5, 6, 8], len(i))
            action[i] = action[j] = edge
            text_ids[i] = text_ids[j] = edge
            language[i] = language[j] = False
        if history_test:
            # Spend validation step zero on a previous-only intervention.
            # Randomize orientation, with one comparison per environment.
            action[:] = self.rng.choice([0, 2, 3, 5, 6, 8], n)
            lo = self.rng.integers(0, 6, n)
            hi = self.rng.integers(6, NA, n)
            swap = self.rng.random(n) < .5
            previous = np.where(swap, hi, lo)
            alt_prev = np.where(swap, lo, hi)
        if paired:
            # Policy vs random alternative, common exogenous draw.
            alt = (action + self.rng.integers(1, NA, n)) % NA
            text_ids = action
            language[:] = False
            physical = self.phase not in ("static", "junk")
            state = self.env.get_state().copy() if physical else None
            rng_state = copy.deepcopy(self.rng.bit_generator.state)
            if history_test:
                alt = action.copy()
                ai, ap, ac = self.outcome(alt, alt_prev)
            else:
                alt_prev = previous
                ai, ap, ac = self.outcome(alt, previous)
            ai, ap = ai.copy(), ap.copy()
            self.rng.bit_generator.state = rng_state
            if physical:
                self.env.set_state(state)
        future, p2, cube = self.outcome(action, previous)

        images = np.stack(self.history, axis=1)
        props = np.stack(self.props, axis=1)

        # Partial observation is independent of phase and target.
        if self.phase not in ("junk", "static"):
            draw = self.rng.random(n)
            if matched is not None:
                draw[left[:k]] = self.rng.choice([.01, .8], k)
                draw[right] = draw[left]
            if hp is not None and not paired:
                draw[j] = draw[i]
            images[draw < .14, 2] = hide_center(images[draw < .14, 2])
            images[draw < .07, 1] = hide_center(images[draw < .07, 1])

        batch = {
            "images": tensor(images, torch.uint8),
            "props": tensor(props),
            "action": tensor(action, torch.long),
            "previous": tensor(previous, torch.long),
            "text": self.text(tensor(text_ids, torch.long)),
            "language": tensor(language, torch.bool),
            "future": image_tensor(future),
            "future_p": normalize_prop(tensor(p2)),
            "interactive": True,
        }

        if matched is not None:
            batch["match"] = (tensor(left, torch.long), tensor(right, torch.long), k)
        if paired:
            batch["alt_previous"] = tensor(alt_prev, torch.long)
            batch["history_probe"] = history_test
            batch.update(alt=tensor(alt, torch.long), ai=image_tensor(ai),
                         ap=normalize_prop(tensor(ap)),
                         moved=tensor(np.zeros(n) if cube is None else
                                      np.linalg.norm(cube-ac, axis=1)))
        elif hp is not None:
            batch["hp"] = tensor(i, torch.long), tensor(j, torch.long)
        self.history = self.history[1:] + [future.copy()]
        self.props = self.props[1:] + [p2.copy()]
        self.previous = action
        self.rgb, self.prop = future, p2
        self.t += 1

        if self.t % 6 == 0:
            self.task = self.rng.integers(0, 4, n)
            self.goal = self.rng.integers(0, NA, n)
        return batch

    def close(self):
        if self.env is not None:
            self.env.close()


def passive_batch(images, future, text=None):
    """Entry point for passive footage and paired image/text records.

    images: CUDA uint8 [B,3,64,64,3]
    future: CUDA float [B,3,64,64] in [0,1]
    text: optional CUDA float [B,text_dim]

    Passive records have no fabricated action or proprioceptive target.
    They must pass the same transaction validator.
    """
    n = len(images)
    return {
        "images": images,
        "future": future,
        "props": torch.zeros(n, 3, PD, device=DEVICE),
        "future_p": torch.zeros(n, PD, device=DEVICE),
        "text": text,
        "interactive": False,
    }


class ScratchVision(nn.Module):
    def __init__(self):
        super().__init__()
        channels = (3, 32, 64, 96)
        self.blocks = nn.ModuleList()
        self.widths = list(channels[1:])
        for cin, cout in zip(channels[:-1], channels[1:]):
            self.blocks.append(nn.Sequential(
                nn.Conv2d(cin, cout, 3, 2, 1, bias=False),
                nn.GroupNorm(8, cout),
                nn.SiLU(),
                nn.Conv2d(cout, cout, 3, 1, 1, bias=False),
                nn.GroupNorm(8, cout),
                nn.SiLU(),
            ))

    def forward(self, x, local):
        outputs = []
        for block in self.blocks:
            x = block(x)
            outputs.append(F.adaptive_avg_pool2d(x, GRID))
            if local:
                x = x.detach()
        return outputs


class DinoVision(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.hub.load(
            "facebookresearch/dinov2", "dinov2_vits14",
            pretrained=True, trust_repo=True
        )
        self.widths = [384] * len(self.net.blocks)
        self.register_buffer(
            "mean", torch.tensor([.485, .456, .406])[None, :, None, None]
        )
        self.register_buffer(
            "std", torch.tensor([.229, .224, .225])[None, :, None, None]
        )

        # Disable stochastic depth and dropout for paired comparisons.
        # eval() does not disable gradients.
        self.net.eval()

    def train(self, mode=True):
        super().train(mode)
        self.net.eval()
        return self

    def forward(self, x, local):
        # 112 / 14 = 8 patches per axis.
        x = F.interpolate(
            x, (112, 112), mode="bilinear", align_corners=False
        )
        x = (x - self.mean) / self.std
        x = self.net.prepare_tokens_with_masks(x, None)
        outputs = []

        for i, block in enumerate(self.net.blocks):
            x = block(x)
            z = self.net.norm(x) if i == len(self.net.blocks)-1 else x
            z = z[:, 1 + self.net.num_register_tokens:]
            if z.shape[1] != GRID*GRID:
                raise RuntimeError(f"Unexpected DINO tokens: {z.shape}")
            outputs.append(
                z.transpose(1, 2).reshape(len(z), 384, GRID, GRID)
            )
            if local:
                x = x.detach()
        return outputs


def diversity_floor(features):
    # Participation ratio is a lower bound on entropy effective rank.
    # A rank-k isotropic representation has concentration 1/k.
    with torch.autocast("cuda", enabled=False):
        x = features.float()
        x = x - x.mean(0)
        gram = x @ x.T
        trace = gram.trace()
        concentration = gram.square().sum() / trace.clamp_min(1e-8).square()
        k = min(4, len(x)-1, x.shape[1])
        rms = (trace / x.numel() + 1e-8).sqrt()
        return (F.relu(concentration - 1./k).square()
                + F.relu(1. - rms/.06).square())


class LocalHead(nn.Module):
    """Control and scene channels have independent prediction paths."""

    def __init__(self, width):
        super().__init__()
        self.proj = nn.Conv2d(width, 24, 1)
        self.control = nn.Sequential(
            nn.Conv2d(14 + NA, 32, 1),
            nn.SiLU(),
            nn.Conv2d(32, 14, 1),
        )
        self.scene = nn.Sequential(
            nn.Conv2d(10, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 10, 1),
        )

    def project(self, x):
        return self.proj(x).float()

    def forward(self, now, target, action, interactive):
        z = self.project(now)
        control, scene = z[:, :14], z[:, 14:]
        tc, ts = target[:, :14], target[:, 14:]

        # Scene learns changes rather than reconstruction of a constant
        # background. Both target coordinates are detached.
        sd = ts - scene.detach()
        scene_pred = self.scene(scene).float()
        scene_loss = (scene_pred - sd).square().mean()

        if not interactive:
            return scene_loss

        n, _, h, w = control.shape

        def predict(code):
            a = code[:, :, None, None].expand(-1, -1, h, w)
            return self.control(torch.cat((control, a), 1)).float()

        true = predict(action)
        wrong = predict(action.roll(1, 0))
        delta = tc - control.detach()

        err = (true - delta).square().mean(1)
        shuffled = (wrong - delta).square().mean(1)

        with torch.no_grad():
            advantage = (shuffled - err).clamp_min(0)
            energy = delta.square().mean(1)
            strength = advantage / (energy + .01)
            mask = strength.clamp(0, 1)
            # No softmax and no compulsory allocation of unit mass.
            mask *= (energy / (energy + .005)).clamp(0, 1)

        controlled = (mask * err).mean()
        # A small predictive bootstrap is permitted inside the disposable
        # trial. It cannot force a permanent update.
        bootstrap = .08 * err.mean()
        return scene_loss + controlled + bootstrap


def mlp(din, hidden, dout):
    return nn.Sequential(
        nn.LayerNorm(din),
        nn.Linear(din, hidden),
        nn.SiLU(),
        nn.Linear(hidden, dout)
    )


class ResidualBank(nn.Module):
    """Sealed forecast paths are read-only.

    Allocation uses only accepted write count, never a phase boundary.
    All paths receive the same standardized hidden representation.
    """

    def __init__(self, slots, output):
        super().__init__()
        self.paths = nn.ModuleList([
            nn.Sequential(
                nn.Linear(HD, 32),
                nn.SiLU(),
                nn.Linear(32, output, bias=False)
            )
            for _ in range(slots)
        ])
        for path in self.paths:
            nn.init.zeros_(path[-1].weight)
        self.register_buffer("active", torch.zeros((), dtype=torch.long))
        self.index = 0
        self.configure(0)

    def configure(self, index):
        self.index = int(index)
        self.active.fill_(self.index)
        for i, path in enumerate(self.paths):
            path.requires_grad_(i == self.index)

    def forward(self, h):
        result = self.paths[0](h)
        for i in range(1, self.index + 1):
            result = result + self.paths[i](h)
        return result


class World(nn.Module):
    def __init__(self, a, text_dim):
        super().__init__()
        self.local = a.arm not in ("bp", "bp_trial")
        self.vision = (
            ScratchVision() if a.vision == "scratch" else DinoVision()
        )
        self.heads = nn.ModuleList([
            LocalHead(w) for w in self.vision.widths
        ])

        width = self.vision.widths[-1]
        self.visual = nn.Sequential(
            nn.Conv2d(width, 32, 1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(32*16, VD),
            nn.LayerNorm(VD)
        )

        self.language = mlp(text_dim, 128, NA)
        self.caption = mlp(text_dim, 96, 32)

        # Finite-window memory, recomputed without temporal gradients.
        self.memory = mlp(3*ZD + NA, 256, HD)

        self.transition = nn.Sequential(
            nn.LayerNorm(HD + NA),
            nn.Linear(HD + NA, HD),
            nn.SiLU(),
            nn.Linear(HD, HD),
            nn.LayerNorm(HD),
            nn.SiLU(),
        )

        self.bank = ResidualBank(a.slots, ZD + PIX)

        # The base predictor is an ordinary shared plastic pathway.
        self.base = nn.Linear(HD, ZD + PIX)
        self.joint = (nn.Parameter(torch.zeros(NA*NA, PD+PIX))
                      if a.joint_command else None)
        self.scene = mlp(VD + 32, HD, VD + PIX)

    def configure(self, index):
        self.bank.configure(index)

    def vision_features(self, images, local=None):
        if local is None:
            local = self.local
        maps = self.vision(images, local)
        z = self.visual(maps[-1]).float()
        return maps, z

    def encode_history(self, batch):
        im = batch["images"]
        n = len(im)
        x = im.reshape(-1, 64, 64, 3)
        x = x.permute(0, 3, 1, 2).float() / 255.
        maps, z = self.vision_features(x)
        maps = [
            m.reshape(n, 3, *m.shape[1:]) for m in maps
        ]
        z = z.reshape(n, 3, VD)
        prop = normalize_prop(batch["props"])
        return maps, torch.cat((z, prop), -1)

    def state(self, history, previous):
        x = history.detach() if self.local else history
        return self.memory(
            torch.cat((x.flatten(1), previous), 1)
        ).float()

    def predict(self, history, previous, command):
        s = self.state(history, previous)
        # In the local arm, memory has its own predictive loss below.
        h = self.transition(torch.cat((
            s.detach() if self.local else s, command
        ), 1))
        y = self.base(h) + self.bank(h)
        y = y.float()
        if self.joint is not None:
            pair = (previous[:, :, None] * command[:, None, :]).flatten(1)
            residual = (pair @ self.joint).float()
            y = torch.cat((y[:, :VD], y[:, VD:] + residual), 1)
        # Servo damping makes absolute velocity easier than learning to
        # cancel an identity skip. Keep the delta API for MPC and scoring.
        dz = torch.cat((y[:, :VD+3],
                        y[:, VD+3:ZD] - history[:, -1, VD+3:].detach()), 1)
        return dz, y[:, ZD:], s

    def command(self, batch):
        direct = action_code(batch["action"])
        logits = self.language(batch["text"]).float()
        language = logits.softmax(1)
        if self.local:
            language = language.detach()
        command = torch.where(
            batch["language"][:, None], language, direct
        )
        return command, logits

    def forecast(self, batch):
        maps, history = self.encode_history(batch)
        if not batch["interactive"]:
            caption = self.caption(batch["text"]) if (
                batch["text"] is not None
            ) else history.new_zeros(len(history), 32)
            z = history[:, -1, :VD]
            y = self.scene(torch.cat((
                z.detach() if self.local else z, caption
            ), 1)).float()
            return {
                "maps": maps, "history": history,
                "z": y[:, :VD], "pixels": y[:, VD:],
            }

        command, logits = self.command(batch)
        previous = action_code(batch["previous"])
        z, pixels, state = self.predict(history, previous, command)
        return {
            "maps": maps, "history": history, "z": z,
            "pixels": pixels, "state": state,
            "command": command, "logits": logits,
        }


class Learner(nn.Module):
    def __init__(self, a, text_dim):
        super().__init__()
        self.world = World(a, text_dim)
        self.memory_readout = mlp(HD + NA, 192, ZD)
        self.visual_readout = mlp(VD, 128, PIX)
        self.memory_pixels = mlp(HD + NA, 192, PIX)
        self.teacher = copy.deepcopy(self.world)
        self.teacher.requires_grad_(False)
        self.teacher.eval()
        self.a = a
        self.index = 0

    def configure(self, index):
        self.index = int(index)
        self.world.configure(index)
        self.teacher.configure(index)
        self.teacher.requires_grad_(False)
        self.teacher.eval()

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    @torch.no_grad()
    def update_teacher(self):
        rate = 1 - self.a.ema
        for p, q in zip(
            self.teacher.parameters(), self.world.parameters()
        ):
            p.lerp_(q, rate)

    def optimizer(self):
        vision = list(self.world.vision.parameters())
        vision_set = {id(p) for p in vision}
        teacher = {id(p) for p in self.teacher.parameters()}
        # Include currently dormant residuals so optimizer parameter
        # group structure remains identical after filling a new slot.
        other = [
            p for p in self.parameters()
            if id(p) not in vision_set and id(p) not in teacher
        ]
        vlr = (
            self.a.vision_lr
            if self.a.vision != "scratch" else self.a.lr
        )
        return torch.optim.AdamW([
            {"params": vision, "lr": vlr},
            {"params": other, "lr": self.a.lr},
        ], weight_decay=1e-4, foreach=True)

    def loss(self, batch):
        f = self.world.forecast(batch)
        interactive = batch["interactive"]
        now = batch["images"][:, -1].permute(
            0, 3, 1, 2
        ).float() / 255.
        pix_target = pixel(batch["future"]) - pixel(now)

        with torch.no_grad():
            later, zt = self.teacher.vision_features(
                batch["future"], local=True
            )
            targets = [
                head.project(x)
                for head, x in zip(self.teacher.heads, later)
            ]

        visual = f["history"][:, -1, :VD]
        current = f["history"][:, -1]
        if interactive:
            target = torch.cat((zt, batch["future_p"]), 1)
            dz = target - current.detach()
        else:
            dz = zt - visual.detach()

        loss = F.smooth_l1_loss(f["z"], dz)
        loss = loss + 12*F.mse_loss(f["pixels"], pix_target)

        if interactive:
            loss = loss + F.smooth_l1_loss(f["z"][:, VD:], dz[:, VD:])
            language = batch["language"]
            ce = F.cross_entropy(
                f["logits"], batch["action"], reduction="none"
            )
            loss = loss + .15 * (
                ce * language.float()
            ).sum() / language.sum().clamp_min(1)

            memory_cmd = f["command"].detach()
            memory_pred = self.memory_readout(torch.cat((
                f["state"], memory_cmd
            ), 1))
            loss = loss + .4*F.smooth_l1_loss(memory_pred, dz)
            if "hp" in batch or (self.a.sense_pairs and "match" in batch):
                # Same pose and RGB within each pair. Compare absolute futures
                # in fixed observation coordinates, including residual velocity.
                obs = torch.cat((pix_target, .3*batch["future_p"]), 1)
                def gap_loss(i, j, pixels, delta):
                    prop = current[:, VD:].detach() + delta
                    pred = torch.cat((pixels.float(), .3*prop), 1)
                    d = obs[i] - obs[j]
                    err = (pred[i] - pred[j] - d).square().sum(1)
                    energy = d.square().sum(1)
                    scale = torch.where(energy > 1e-6, energy.clamp_min(.02),
                                        torch.ones_like(energy))
                    return (err / scale).mean()
                if "hp" in batch:
                    loss = loss + .2*gap_loss(*batch["hp"], f["pixels"], f["z"][:, VD:])
                if self.a.sense_pairs and "match" in batch:
                    i, j, k = batch["match"]
                    loss = loss + .1*gap_loss(i[k:], j[k:], f["pixels"], f["z"][:, VD:])
            if "match" in batch:
                i, j, k = batch["match"]
                def contrast_loss(pix, prop):
                    # Equal current RGB. Compare absolute future proprioception.
                    def relative(p, y, rows, floor):
                        a, b = i[rows], j[rows]
                        d = y[a]-y[b]
                        err = (p[a]-p[b]-d).square().sum(1)
                        return (err / d.square().sum(1).clamp_min(floor)).mean()
                    return (relative(pix, pix_target, slice(k), .08)
                            + relative(prop + current[:, VD:].detach(),
                                       batch["future_p"], slice(k, None), .10))
                loss = loss + .2*contrast_loss(f["pixels"], f["z"][:, VD:])
                if self.world.local:
                    mp = self.memory_pixels(torch.cat((f["state"], memory_cmd), 1))
                    loss = loss + .1*contrast_loss(mp.float(), memory_pred.float()[:, VD:])

        # Direct predictive supervision keeps the last local visual
        # interface trainable even when downstream gradients stop.
        visual_prediction = self.visual_readout(visual)
        loss = loss + 2*F.mse_loss(visual_prediction, pix_target)

        local_losses = []
        for head, maps, target in zip(
            self.world.heads, f["maps"], targets
        ):
            raw = action_code(batch["action"]) if interactive else None
            local_losses.append(
                head(maps[:, -1], target, raw, interactive)
            )
        loss = loss + .3*torch.stack(local_losses).mean()

        # Feasible region. No penalty above the variance floor or below
        # the decorrelation tolerance. No batch statistics are stored.
        x = visual.float() - visual.float().mean(0)
        cov = x.T @ x / max(1, len(x)-1)
        std = (cov.diagonal() + 1e-5).sqrt()
        corr = cov / (std[:, None]*std[None, :] + 1e-5)
        off = corr - torch.diag_embed(corr.diagonal())
        dead = F.relu(.12 - std).square().mean()
        dead = dead + F.relu(off.abs() - .45).square().mean()
        activity = (pix_target.square().mean() > 1e-7).float()
        loss = loss + .15*activity*dead
        # Same block constraints and activity masks for local and BP.
        features = f["history"][..., :VD]
        penalties = [diversity_floor(features.reshape(-1, VD))]
        # Also constrain within-frame variation so time or masks
        # alone cannot satisfy the rank floor.
        diverse = (now.float().var(0, unbiased=False).mean() > 1e-6).float()
        loss = loss + activity*diverse*diversity_floor(visual)
        for maps in f["maps"]:
            pooled = F.adaptive_avg_pool2d(maps.flatten(0, 1), 4)
            penalties.append(diversity_floor(pooled.flatten(1)))
        loss = loss + activity*(penalties[0] + .3*torch.stack(penalties[1:]).mean())
        return loss


@torch.no_grad()
def fixed_prediction(model, batch):
    """Candidate and baseline always share the same scoring coordinates."""
    f = model.world.forecast(batch)
    now = batch["images"][:, -1].permute(
        0, 3, 1, 2
    ).float() / 255.
    pred = pixel(now) + f["pixels"]
    target = pixel(batch["future"])

    if batch["interactive"]:
        pred_p = normalize_prop(batch["props"][:, -1])
        pred_p = pred_p + f["z"][:, VD:]
        # Scale the two observation families independently of the model.
        pred = torch.cat((pred, .3*pred_p), 1)
        target = torch.cat((target, .3*batch["future_p"]), 1)

    return pred.float(), target.float()


@torch.no_grad()
def reference_rank(model, images):
    if images is None or len(images) < 4:
        return 0.
    result = []
    for chunk in images.split(64):
        x = chunk.permute(0, 3, 1, 2).float()/255.
        result.append(model.world.vision_features(x)[1])
    return effective_rank(torch.cat(result))


def mean_se(x):
    x = x.double()
    return float(x.mean()), float(
        x.std(unbiased=True) / math.sqrt(len(x))
    )


class Transaction:
    def __init__(self, a, text):
        self.a = a
        self.theta = Learner(a, text.dim).to(DEVICE)
        self.theta.configure(0)
        self.opt = self.theta.optimizer()
        self.phi = copy.deepcopy(self.theta)
        self.fast_opt = self.phi.optimizer()
        self.writes = 0
        self.updates = 0
        self.path_length = 0.
        self.age = 0
        self.references = deque(maxlen=8)
        self.index = 0

    def begin(self):
        # No parameter or optimizer tensor is shared by reference.
        self.phi.load_state_dict(self.theta.state_dict())
        self.phi.configure(self.index)
        self.fast_opt.load_state_dict(
            copy.deepcopy(self.opt.state_dict())
        )
        self.fast_opt.zero_grad(set_to_none=True)
        self.phi.train()
        self.theta.eval()

    def train_batch(self, batch):
        self.fast_opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = self.phi.loss(batch)
        finite(loss, "candidate loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.phi.parameters(), 2.0, error_if_nonfinite=True
        )
        self.fast_opt.step()
        self.phi.update_teacher()
        self.updates += 1
        return float(loss.detach())

    @torch.no_grad()
    def validate(self, batches):
        self.phi.eval()
        a = self.a
        rows = {"motor": [], "object": []}
        for b in batches:
            def contrast(model):
                w = model.world
                _, h = w.encode_history(b)
                def predict(k):
                    prev = action_code(b["alt_previous" if k == "alt" else "previous"])
                    z, pix, _ = w.predict(h, prev, action_code(b[k]))
                    return torch.cat((z[:, VD:], pix), 1)
                return predict("action") - predict("alt")

            old, new = contrast(self.theta), contrast(self.phi)
            finite(old, "old contrast")
            finite(new, "new contrast")
            dp = b["future_p"] - b["ap"]
            dx = pixel(b["future"]) - pixel(b["ai"])
            if b["history_probe"]:
                target = torch.cat((.3*dp, dx), 1)
                def error(p):
                    pred = torch.cat((.3*p[:, :PD], p[:, PD:]), 1)
                    return (pred-target).square().sum(1)
                energy = target.square().sum(1)
                rows["history"] = [torch.stack((
                    (energy > 1e-4).float(), energy, error(old), error(new)
                ), 1)]
                continue
            for name, y, sl, mask in (
                ("motor", dp, slice(None, PD), dp.square().mean(1) > 1e-4),
                ("object", dx, slice(PD, None), (b["moved"] > .002) &
                 (dx.square().mean(1) > 1e-6)),
            ):
                def err(p):
                    return (p[:, sl]-y).square().mean(1)
                rows[name].append(torch.stack((
                    mask.float(), y.square().mean(1), err(old), err(new)
                ), 1))

        ref = (torch.cat(tuple(self.references)) if self.references
               else batches[0]["images"][:, -1])
        r0 = reference_rank(self.theta, ref)
        r1 = reference_rank(self.phi, ref)
        floor = max(0., min(a.rank_ratio*r0, r0-1.5))
        out = dict(rank_old=r0, rank_candidate=r1, rank_min=floor,
                   rank_feasible=r1 >= floor, age=self.age)
        passed = active = False
        harms = []
        for name, values in rows.items():
            if not values:
                continue
            m, zero, old_e, new_e = torch.stack(values).unbind(2)
            keep = m.sum(0) > 0
            n = int(keep.sum())
            record = dict(events=int(m.sum()), environments=n)
            out[name] = record
            active |= n > 0
            if n < (4 if a.smoke else 12):
                continue
            def avg(x):
                return ((x*m).sum(0)/m.sum(0).clamp_min(1))[keep]
            base, before, after = map(avg, (zero, old_e, new_e))
            # A common persistence or marginal forecast has zero contrast.
            best = torch.minimum(base, before)
            d = (best-after)/base
            g, se = mean_se(d)
            t = g/max(se, 1e-8)
            record.update(gain=g, se=se, t=t, zero=float(base.mean()),
                          old=float(before.mean()), new=float(after.mean()))
            passed |= t > a.z and g > a.margin
            # Harm uses the incumbent alone, never min(zero, incumbent).
            # One paired sample per row, averaged across validation time.
            harm, hse = mean_se((after-before)/base)
            ht = harm/max(hse, 1e-8)
            record.update(harm=harm, harm_se=hse, harm_t=ht)
            if ht > a.z:
                harms.append(name)
        vetoed = a.veto and bool(harms)
        out.update(active=active, harms=harms, vetoed=vetoed,
                   gate=passed and r1 >= floor and not vetoed)
        return out

    @torch.no_grad()
    def commit(self):
        change = torch.zeros((), device=DEVICE)
        for p, q in zip(
            self.theta.world.parameters(),
            self.phi.world.parameters()
        ):
            change += (p.float()-q.float()).square().sum()

        size = float(change.sqrt())
        self.theta.load_state_dict(self.phi.state_dict())
        self.opt.load_state_dict(
            copy.deepcopy(self.fast_opt.state_dict())
        )
        self.writes += 1
        self.path_length += size

        if (
            self.writes % self.a.slot_every == 0
            and self.index+1 < self.a.slots
            and self.a.arm in ("trial", "bp_trial")
        ):
            self.index += 1
            self.theta.configure(self.index)

        return size

    def execute(self, stream, phase, frozen, monitor=None):
        before = None
        if self.a.audit:
            before = digest(
                self.theta.state_dict(), self.opt.state_dict()
            )

        gated = self.a.arm in ("trial", "bp_trial")
        if not self.age:
            self.begin()
        else:
            self.phi.train()
        self.age += 1
        stream.start(phase)
        losses = []
        trial_images = []
        triggers = 0

        for _ in range(self.a.trial):
            b = stream.next()
            # Diagnostic only. Count commands whose controls differ under
            # rules 0 and 1, irrespective of which rule is currently active.
            if phase not in ("static", "junk"):
                triggers += ((b["previous"] >= 6) & (b["action"] % 3 != 1)).sum()
            losses.append(self.train_batch(b))
            trial_images.append(b["images"][:, -1].detach().clone())

        # New world instances, new RNG draws, strictly later observations.
        # The candidate is never trained on these batches.
        stream.start(phase, validation=True)
        valid = [stream.next(paired=True) for _ in range(self.a.validation)]
        result = self.validate(valid)
        result["object_pairs_over_2mm"] = float(torch.cat([
            b["moved"] > .002 for b in valid
        ]).float().mean())
        accepted = not frozen and (result["gate"] if gated else True)
        if accepted and monitor is not None:
            result["before_write"] = monitor(self.theta)
        size = self.commit() if accepted else 0.
        if accepted and monitor is not None:
            result["after_write"] = monitor(self.theta)
        if (accepted or not gated or frozen or not result["active"]
                or self.age >= self.a.patience):
            self.age = 0

        if accepted:
            # Historical rank anchors are written only on acceptance.
            # Never use evaluation-bank data for the gate.
            self.references.append(
                torch.cat(trial_images)[::max(1, len(trial_images))]
                .detach().clone()
            )

        if not accepted and self.a.audit:
            after = digest(
                self.theta.state_dict(), self.opt.state_dict()
            )
            if before != after:
                raise AssertionError(
                    "Rejected transaction changed persistent state"
                )

        result.update(
            accepted=accepted,
            candidate_steps=result["age"]*self.a.trial,
            committed_steps=result["age"]*self.a.trial if accepted else 0,
            rule_sensitive_rows=int(triggers),
            trial_rows=self.a.trial*self.a.batch,
            rule_sensitive_fraction=int(triggers)/(self.a.trial*self.a.batch),
            trial_loss=float(np.mean(losses)),
            writes=self.writes,
            updates=self.updates,
            slot=self.index,
            write_l2=size,
            path_l2=self.path_length,
        )
        return result


def history_batch(rgb, prop, action, previous, text, language=False):
    n = len(action)
    return {
        "images": tensor(rgb, torch.uint8),
        "props": tensor(prop),
        "action": tensor(action, torch.long),
        "previous": tensor(previous, torch.long),
        "text": text(tensor(action, torch.long)),
        "language": torch.full(
            (n,), language, device=DEVICE, dtype=torch.bool
        ),
        "interactive": True,
    }


def concatenate_batches(a, b):
    return {
        k: torch.cat((v, b[k])) if torch.is_tensor(v) else v
        for k, v in a.items()
    }


def velocities(rng, n):
    angle = rng.uniform(-np.pi, np.pi, n)
    speed = rng.uniform(.72, .96, (n, 1))
    return speed * np.stack((np.cos(angle), np.sin(angle)), 1)


def rewind(state, env, lag):
    past = state.copy()
    for i in range(env.model["count"]):
        j, v = 4 + 7*i, env.cube_vx + 6*i
        past[:, j:j+2] -= lag * .040 * state[:, v:v+2]
    return past


def make_twins(a, text, n, seed, kind, rule, replay=False):
    """Paired interventions with shared nuisance variables.

    The motion histories are controlled kinematic counterfactuals ending
    at an identical physical configuration. The subsequent transition is
    genuine MuJoCo dynamics. Occlusion blanks the last two visual frames.
    """
    rng = np.random.default_rng(seed)
    with SimEnv(n, 64, scene_seed=seed, complexity=1., count=5) as env:
        env.reset(seed + 31)
        base = env.get_state()
        speed = velocities(rng, n)
        same = rng.integers(0, NA, n)
        previous = rng.integers(0, NA, n)

        if kind in ("motion", "occlusion"):
            # Keep both branches clear of the fingers during free slide.
            base[:, 4] += .090
            same[:] = 1
            v = env.cube_vx
            sa, sb = env.twins(base, speed[:, 0])
            sa[:, v+1], sb[:, v+1] = speed[:, 1], -speed[:, 1]
        else:
            sa, sb = base.copy(), base.copy()

        if kind == "sense":
            # Same rendered pose, different hidden robot velocity.
            sa[:, env.robot_v] = rng.uniform(2., 4., n)
            sb[:, env.robot_v] = -sa[:, env.robot_v]

        if kind == "rule":
            same = rng.choice([0, 2, 3, 5, 6, 8], n)
            previous = np.full(n, 1, np.int64)

        if kind in ("language", "composition"):
            if kind == "composition":
                ac = np.full(n, HELD, np.int64)
                bc = rng.choice([0, 1, 2, 3, 4, 5, 6, 7], n)
            else:
                ac = rng.integers(0, HELD, n)
                bc = (ac + rng.integers(1, HELD, n)) % HELD
        else:
            ac, bc = same.copy(), same.copy()

        def make_one(s, command, branch):
            images, props = [], []
            if kind == "rule":
                prev = np.full(n, 7 if branch else 1, np.int64)
            else:
                prev = previous.copy()

            for lag in (2, 1, 0):
                past = s.copy()
                if kind in ("motion", "occlusion"):
                    # Kinematic history at 40 ms intervals.
                    past = rewind(s, env, lag)
                im, pp = env.set_state(past)
                if kind == "occlusion" and lag < 2:
                    im = hide_center(im)
                images.append(im)
                props.append(pp)

            env.set_state(s)
            control = physical_action(command, prev, rule)
            future, fp = env.step(control, a.repeat)

            batch = history_batch(
                np.stack(images, 1), np.stack(props, 1),
                command, prev, text,
                kind in ("language", "composition")
            )
            batch["future"] = image_tensor(future)
            batch["future_p"] = normalize_prop(tensor(fp))
            if replay:
                # Oracle sees the full branch state and true rule.
                env.set_state(s)
                start = env.cube()
                oracle_control = physical_action(command, prev, rule)
                oi, op = env.step(oracle_control)
                first_step = env.cube() - start
                if a.repeat > 1:
                    oi, op = env.step(oracle_control, a.repeat-1)
                batch["motion_px"] = tensor(np.stack((
                    env.projected_length(first_step),
                    env.projected_length(env.cube()-start)), axis=1))
                if not (np.array_equal(oi, future) and np.array_equal(op, fp)):
                    raise AssertionError(f"Non-exact replay: {kind}")
                batch["oracle"] = observation_target(image_tensor(oi),
                                                     normalize_prop(tensor(op)), kind)
            return batch

        first = make_one(sa, ac, False)
        second = make_one(sb, bc, True)
        combined = concatenate_batches(first, second)

    # Construct the information-removed negative control explicitly.
    blind = {
        k: v.clone() if torch.is_tensor(v) else v
        for k, v in combined.items()
    }

    if kind in ("motion", "occlusion"):
        blind["images"][:, :2] = blind["images"][:, 2:3].expand(
            -1, 2, -1, -1, -1
        ).clone()
    elif kind == "sense":
        blind["props"][:, :, 3:] = 0.
    elif kind in ("language", "composition"):
        blind["text"][:] = 0.
        # Raw action must not leak to the linguistic predictor.
        blind["action"][:] = 4
    elif kind == "rule":
        blind["previous"][:] = 4

    for key in ("images", "props", "action", "previous", "text",
                "language"):
        if not torch.equal(blind[key][:n], blind[key][n:]):
            raise AssertionError(f"Twin floor input leak: {kind}/{key}")

    return combined, blind


def paired_score(pred, target):
    p, q = pred.float().chunk(2)
    a, b = target.float().chunk(2)
    d = a-b
    midpoint = .5*(a+b)
    gain = ((p-q)*d).sum(1)
    u = ((p-midpoint)*d).sum(1)
    v = ((q-midpoint)*d).sum(1)
    valid = d.square().sum(1) > 1e-12

    def credit(x):
        return .5 + .5*torch.sign(x)

    choice = .5*(credit(u) + credit(-v))
    sign = credit(gain)
    if torch.equal(p, q):
        if not bool((choice == .5).all() and (sign == .5).all()):
            raise AssertionError("Chance-floor arithmetic failed")

    def avg(x):
        return float(x[valid].mean()) if bool(valid.any()) else .5

    return {
        "identical": avg((p == q).all(1).float()),
        "tie": avg((gain == 0).float()),
        "anti": avg((gain < 0).float()),
        "pred_gap": avg((p-q).norm(dim=1)),
        "projection": avg(gain / d.square().sum(1).clamp_min(1e-12)),
        "choice": avg(choice),
        "sign": avg(sign),
        "valid": float(valid.float().mean()),
        "separation": float(d.square().sum(1).mean()),
        "mse": float((pred-target).square().mean()),
    }


def observation_target(image, prop, kind):
    rgb = pixel(image)
    if kind in ("motion", "occlusion"):
        return rgb
    return torch.cat((rgb, .3*prop), 1)


@torch.no_grad()
def probe_features(model, batch, kind):
    f = model.world.forecast(batch)
    current = batch["images"][:, -1].permute(
        0, 3, 1, 2
    ).float()/255.
    pixels = pixel(current)
    predicted = pixels + f["pixels"]
    target = observation_target(batch["future"], batch["future_p"], kind)

    # Motion and occlusion are scored on the visual future alone.
    # Proprioception would otherwise dominate these small objects.
    if kind not in ("motion", "occlusion"):
        p = normalize_prop(batch["props"][:, -1])
        predicted = torch.cat((
            predicted, .3*(p + f["z"][:, VD:])
        ), 1)

    features = torch.cat((
        f["state"], f["command"], pixels
    ), 1)
    return predicted.float(), target.float(), features.float()


def refit_probe(fit, test, steps, seed):
    """Independent nonlinear C probe. No persistent optimizer is reused."""
    x, y = fit
    tx, ty = test

    mean = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(.03)
    x = (x-mean)/scale
    tx = (tx-mean)/scale
    ym = y.mean(0)
    ys = y.std(0, unbiased=False).clamp_min(.015)
    target = (y-ym)/ys

    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(x.shape[1], 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Linear(384, 256),
            nn.SiLU(),
            nn.Linear(256, y.shape[1]),
        ).to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=.003)
        for _ in range(steps):
            pred = net(x)
            loss = F.mse_loss(pred, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        with torch.no_grad():
            return paired_score(net(tx)*ys + ym, ty)


class EvaluationBank:
    def __init__(self, a, text):
        self.a = a
        self.text = text
        self.data = {}
        for rule in (0, 1):
            for i, kind in enumerate(KINDS):
                # Under the original rule previous commands have no
                # causal effect. The rule twin is meaningful only in A.
                if kind == "rule" and rule == 0:
                    continue

                seed = a.bank_seed + rule*100000 + i*1000
                fit, _ = make_twins(
                    a, text, a.fit_pairs, seed+11, kind, rule
                )
                test, blind = make_twins(
                    a, text, a.pairs, seed+503, kind, rule
                )
                self.data[rule, kind] = fit, test, blind

    @torch.no_grad()
    def monitor(self, model):
        model.eval()
        out = {}
        for kind in KINDS[:-1]:
            test = self.data[0, kind][1]
            p, y, x = probe_features(model, test, kind)
            a, b = x[:, :HD].chunk(2)
            out[kind] = dict(paired_score(p, y),
                             state_gap=float((a-b).norm(dim=1).mean()))
        return out

    def evaluate(self, model, full=True):
        model.eval()
        result = {}
        for (rule, kind), (fit, test, blind) in self.data.items():
            label = ("base" if rule == 0 else "new") + "/" + kind

            pred, target, xf = probe_features(model, test, kind)
            online = paired_score(pred, target)
            a, b = xf[:, :HD].chunk(2)
            online["state_gap"] = float((a-b).norm(dim=1).mean())
            bp, by, _ = probe_features(model, blind, kind)
            floor = paired_score(bp, by)
            if floor["choice"] != .5 or floor["sign"] != .5:
                # Report how far the blind twins are apart before failing: rounding noise vs a real leak.
                dp = (bp[:len(bp)//2].float() - bp[len(bp)//2:].float()).abs().max().item()
                sc = bp.float().abs().mean().item() + 1e-12
                print(json.dumps({"event": "negative_control", "label": label, "choice": floor["choice"],
                                  "sign": floor["sign"], "max_pred_diff": dp, "pred_scale": sc}), flush=True)
                if dp > 1e-4 * sc:
                    raise AssertionError(f"Broken negative control: {label}")

            record = {"online": online, "blind": floor}

            if full:
                _, fy, fx = probe_features(model, fit, kind)
                record["C"] = refit_probe(
                    (fx, fy), (xf, target),
                    self.a.probe_steps,
                    self.a.bank_seed + 801
                )
            result[label] = record

        anchor = self.data[0, "motion"][1]["images"][:, 0]
        result["rank"] = reference_rank(model, anchor)
        return result


def enumerate_plans(horizon):
    if horizon == 1:
        return np.arange(NA, dtype=np.int64)[:, None]
    return np.asarray([
        (i, j) for i in range(NA) for j in range(NA)
    ], np.int64)


@torch.no_grad()
def imagined(model, history, previous, plans):
    """Open-loop latent rollout. No access to simulator state."""
    n, k = len(history), len(plans)
    h = history[:, None].expand(
        -1, k, -1, -1
    ).reshape(n*k, 3, ZD)
    prev = previous[:, None].expand(-1, k).reshape(-1)
    paths = tensor(plans, torch.long)[None].expand(
        n, -1, -1
    ).reshape(n*k, -1)

    for t in range(paths.shape[1]):
        cmd = action_code(paths[:, t])
        delta, _, _ = model.world.predict(
            h, action_code(prev), cmd
        )
        z = (h[:, -1] + delta).clamp(-8, 8)
        h = torch.cat((h[:, 1:], z[:, None]), 1)
        prev = paths[:, t]
    return h[:, -1].reshape(n, k, ZD)


@torch.no_grad()
def language_goal(model, history, previous, words, horizon):
    """Text specifies an intended command, not an effective joint target."""
    probs = model.world.language(words).float().softmax(1)
    h = history
    prev = action_code(previous)

    for _ in range(horizon):
        delta, _, _ = model.world.predict(h, prev, probs)
        z = (h[:, -1] + delta).clamp(-8, 8)
        h = torch.cat((h[:, 1:], z[:, None]), 1)
        prev = probs
    return h[:, -1]


def goal_cost(prop, cube, goal_prop, goal_cube):
    wrist_error = np.linalg.norm(wrist(prop)-wrist(goal_prop), axis=1)
    cube_error = np.linalg.norm(cube[:, :2]-goal_cube[:, :2], axis=1)
    return wrist_error + .75*cube_error


@torch.no_grad()
def goal_evaluation(model, a, text, rule):
    """Closed-loop MPC with exact-state oracle and random controls.

    Goals are reachable demonstrations from identical initial states.
    The planner has image or text input. Only the oracle and final
    success metric can inspect privileged physical state.
    """
    n = a.goal_episodes
    seed = a.bank_seed + 700000 + rule*20000
    rng = np.random.default_rng(seed)
    plans = enumerate_plans(a.plan_horizon)
    commands = rng.choice([0, 2, 3, 5, 6, 7, 8], n)
    prev0 = rng.integers(0, NA, n)
    results = {}

    with SimEnv(n, 64, scene_seed=seed, complexity=1.) as env:
        im, p = env.reset(seed+1)
        initial = env.get_state()
        initial_cube = env.cube(initial)

        prev = prev0.copy()
        for _ in range(a.goal_steps):
            goal_im, goal_p = env.step(
                physical_action(commands, prev, rule), a.repeat
            )
            prev = commands.copy()
        goal_cube = env.cube()
        _, goal_visual = model.world.vision_features(
            image_tensor(goal_im)
        )

        # Nontrivial episodes are reported separately. The fixed
        # command set is shared between all policies.
        initial_cost = goal_cost(p, initial_cube, goal_p, goal_cube)
        eligible = initial_cost > .035
        push_eligible = (
            np.linalg.norm(goal_cube[:, :2]-initial_cube[:, :2], axis=1)
            > .018
        )

        for policy in ("random", "oracle", "image", "instruction"):
            current_im, current_p = env.set_state(initial)
            images = [current_im.copy() for _ in range(3)]
            props = [current_p.copy() for _ in range(3)]
            prev = prev0.copy()
            fixed_language_goal = None

            for step in range(a.goal_steps):
                if policy == "random":
                    chosen = rng.integers(0, NA, n)

                elif policy == "oracle":
                    snapshot = env.get_state()
                    costs = []
                    for plan in plans:
                        env.set_state(snapshot)
                        future_prev = prev.copy()
                        for aid in plan:
                            acts = np.full(n, aid, np.int64)
                            _, qp = env.step(
                                physical_action(acts, future_prev, rule),
                                a.repeat
                            )
                            future_prev = acts
                        costs.append(goal_cost(
                            qp, env.cube(), goal_p, goal_cube
                        ))
                    env.set_state(snapshot)
                    chosen = plans[np.stack(costs, 1).argmin(1), 0]

                else:
                    batch = history_batch(
                        np.stack(images, 1), np.stack(props, 1),
                        np.zeros(n, np.int64), prev, text
                    )
                    _, history = model.world.encode_history(batch)
                    prev_t = tensor(prev, torch.long)
                    future = imagined(model, history, prev_t, plans)

                    if policy == "image":
                        # The image goal does not reveal goal proprioception.
                        cost = (
                            future[:, :, :VD]-goal_visual[:, None]
                        ).square().mean(2)
                    else:
                        if fixed_language_goal is None:
                            words = text(tensor(commands, torch.long))
                            fixed_language_goal = language_goal(
                                model, history, prev_t,
                                words, a.goal_steps
                            )
                        cost = (
                            future-fixed_language_goal[:, None]
                        ).square().mean(2)

                    chosen = plans[cost.argmin(1).cpu().numpy(), 0]

                current_im, current_p = env.step(
                    physical_action(chosen, prev, rule), a.repeat
                )
                images = images[1:] + [current_im.copy()]
                props = props[1:] + [current_p.copy()]
                prev = chosen.copy()

            final_cube = env.cube()
            final_cost = goal_cost(
                current_p, final_cube, goal_p, goal_cube
            )
            wp = np.linalg.norm(
                wrist(current_p)-wrist(goal_p), axis=1
            )
            cp = np.linalg.norm(
                final_cube[:, :2]-goal_cube[:, :2], axis=1
            )
            success = (wp < .035) & (cp < .025)

            def fraction(mask, value):
                return float(value[mask].mean()) if mask.any() else None

            results[policy] = {
                "success": fraction(eligible, success),
                "eligible": int(eligible.sum()),
                "all_success": float(success.mean()),
                "push_success": fraction(push_eligible, cp < .025),
                "push_eligible": int(push_eligible.sum()),
                "mean_cost": float(final_cost.mean()),
                "initial_cost": float(initial_cost.mean()),
            }

    return results


def save_checkpoint(path, tx, a, step, window, phase, stream):
    atomic_save({
        "args": vars(a),
        "model": tx.theta.state_dict(),
        "optimizer": tx.opt.state_dict(),
        "slot": tx.index,
        "references": list(tx.references),
        "writes": tx.writes,
        "updates": tx.updates,
        "path_length": tx.path_length,
        "step": step,
        "window": window,
        "phase": phase,
        "stream_rng": stream.rng.bit_generator.state,
        "stream_serial": stream.serial,
        "interactions": stream.interactions,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(),
    }, path)


def phase_iterator(a):
    cycle = 0
    while True:
        for name, length in zip(PHASES, a.phases):
            yield cycle, name, length
        if not a.open_ended:
            return
        cycle += 1


@torch.no_grad()
def random_features(batch, projection):
    # Independent fixed random features of observable inputs only.
    frames = batch["images"].flatten(0, 1)
    rgb = pixel(frames.permute(0, 3, 1, 2).float()/255.).reshape(-1, 3, PIX)
    command = torch.where(batch["language"][:, None],
                          torch.zeros_like(action_code(batch["action"])),
                          action_code(batch["action"]))
    words = batch["text"] * batch["language"][:, None]
    x = torch.cat((rgb[:, -1]-.5, (rgb[:, 1:]-rgb[:, :-1]).flatten(1),
                   normalize_prop(batch["props"]).flatten(1),
                   action_code(batch["previous"]), command, words), 1)
    return torch.tanh(x @ projection)


def check_framing(a, seed):
    samples = {}
    # All seven bodies, all nine commands, both lift extremes, and a
    # moving rollout. Use raw frames before any artificial occlusion.
    for j in range(4):
        with SimEnv(18, 64, scene_seed=seed+j, count=7) as env:
            def collect(im):
                for name, values in env.framing(im).items():
                    samples.setdefault(name, []).append(values)
            im, _ = env.reset(seed+100+j, moving=True)
            collect(im)
            state = env.get_state()
            pose = state.copy()
            ids = np.arange(18) % NA
            pose[:, 1:4] = inverse_kinematics(command_xy(ids))
            pose[9:, 3] = .13
            collect(env.set_state(pose)[0])
            env.set_state(state)
            for t in range(max(12, a.trial, a.validation)):
                ctrl = inverse_kinematics(command_xy((ids+5*t) % NA))
                collect(env.step(ctrl, a.repeat)[0])
    arm = np.concatenate(samples.pop("arm_pixels"))
    inside = {k: float(np.concatenate(v).mean()) for k, v in samples.items()}
    ok = min(inside.values()) >= .99 and float(arm.min()) >= .01
    print(json.dumps(dict(event="framing", frames=len(arm), inside=inside,
                          arm_pixels_mean=float(arm.mean()), arm_pixels_min=float(arm.min()),
                          inside_bar=.99, arm_bar=.01, passed=ok)), flush=True)
    return ok


def preflight(a, text):
    # Separate RNG namespace from the evaluation bank and readiness tests.
    seed = a.bank_seed + 900000
    model = Learner(a, text.dim).to(DEVICE).eval()
    model.configure(0)
    projection = torch.randn(3*PIX + 3*PD + 2*NA + text.dim, HD,
                             device=DEVICE) / 5.
    failed, excluded, baseline = [], [], []
    if not check_framing(a, seed+80000):
        failed.append("framing")
    for rule in (0, 1):
        for i, kind in enumerate(KINDS):
            if kind == "rule" and rule == 0:
                continue
            label = ("new/" if rule else "base/") + kind
            key = seed + rule*10000 + i*100
            visual = kind in ("motion", "occlusion")
            fit, _ = make_twins(a, text, a.fit_pairs if visual else 64,
                                key+1, kind, rule)
            test, _ = make_twins(a, text, a.pairs if visual else 32,
                                 key+2, kind, rule, replay=True)
            _, y, x = probe_features(model, fit, kind)
            pred, ty, tx = probe_features(model, test, kind)
            oracle = paired_score(test["oracle"], ty)
            steps = a.probe_steps if visual else min(30, a.probe_steps)
            untrained = refit_probe((x, y), (tx, ty), steps, key+3)
            random_c = refit_probe((random_features(fit, projection), y),
                                   (random_features(test, projection), ty),
                                   steps, key+3)
            # Sense tests residual joint velocity after servo damping.
            bar = .01 if kind == "sense" else .10
            ok = (oracle["separation"] >= bar and oracle["valid"] >= .95
                  and min(oracle["choice"], oracle["sign"]) >= .99)
            band = None
            if visual:
                px = float(test["motion_px"][:, 1].mean())
                first, second = test["images"][:, 0].chunk(2)
                changed = (first != second).any(-1).sum((1, 2))
                visible = float((changed >= 8).float().mean())
                band = dict(separation=[.10, 1.5], horizon_px=[2., 5.],
                            first_frame_pairs_with_8_changed_pixels=visible,
                            visible_min=.95,
                            max_C=.75, oracle=1.)
                ok = (ok and visible >= .95 and oracle["separation"] <= 1.5 and 2. <= px <= 5.
                      and oracle["choice"] == oracle["sign"] == 1.
                      and (a.free_vision_ok or max(c[m] for c in (untrained, random_c)
                                                   for m in ("sign", "choice")) <= .75))
                band["vision_free"] = max(c[m] for c in (untrained, random_c)
                                          for m in ("sign", "choice")) > .75
            if ok and not rule:
                baseline.append(paired_score(pred, ty)["sign"])
            if not ok:
                failed.append(label)
                if not rule:
                    excluded.append(kind)
            print(json.dumps(dict(event="preflight", family=label,
                                  separation=oracle["separation"], minimum=bar,
                                  mean_cube_px_10ms_horizon=test["motion_px"].mean(0).tolist(),
                                  oracle=oracle, C_untrained=untrained,
                                  C_random=random_c, band=band, measurable=ok),
                             allow_nan=False), flush=True)
    print(json.dumps(dict(event="preflight_summary", failed=failed,
                          old_mean=float(np.mean(baseline)) if baseline else None,
                          old_mean_excluded=excluded)), flush=True)
    if failed:
        raise SystemExit("Preflight failed before training: " + ", ".join(failed))
    return excluded


def run(a):
    if not torch.cuda.is_available():
        raise SystemExit("World5 requires a CUDA GPU. CPU training disabled.")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    seed_all(a.seed)

    text = Text(a.text)
    with SimEnv(4, 64, scene_seed=8459, count=5) as check:
        check.verify_replay()
        check.twins(check.get_state(), np.full(4, .25))
    excluded = preflight(a, text)
    if a.preflight:
        return
    seed_all(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "events.jsonl"
    if log.exists():
        raise FileExistsError(f"Refusing to mix runs in {out}")

    with open(out / "config.json", "w", encoding="utf-8") as f:
        json.dump(vars(a), f, indent=2)

    started = time.monotonic()

    stream = Stream(a, text)
    tx = Transaction(a, text)
    initial = snapshot_parameters(tx.theta.world)

    bank = EvaluationBank(a, text)

    @torch.no_grad()
    def ready(at):
        tx.theta.eval()
        signs = {}
        for i, kind in enumerate(KINDS[:-1]):
            dev, _ = make_twins(a, text, 192,
                                a.bank_seed + 300000 + at*10 + i, kind, 0)
            p, y, _ = probe_features(tx.theta, dev, kind)
            score = paired_score(p, y)
            signs[kind] = score["sign"] if score["valid"] >= .5 else 0.
        missed = [k for k, score in signs.items() if score < a.bootstrap]
        ok = not missed
        emit(log, dict(event="readiness", at=at, signs=signs, ready=ok,
                       minimum_per_family=a.bootstrap, missed=missed))
        return bool(ok)

    torch.cuda.synchronize()
    emit(log, {
        "event": "start",
        "arm": a.arm,
        "seed": a.seed,
        "gpu": torch.cuda.get_device_name(),
        "startup_seconds": time.monotonic()-started,
        "parameters": sum(p.numel() for p in tx.theta.world.parameters()),
    })

    step = 0
    window = 0
    complete = True
    frozen = False
    phase_anchor = initial
    threshold_hits = {}
    phase_summaries = []
    phase_writes = 0

    initial_c = {}
    def evaluation(phase, cycle, at, offset, full):
        nonlocal step
        scores = bank.evaluate(tx.theta, full=full)
        if full:
            for prefix in ("base", "new"):
                for kind in ("motion", "occlusion"):
                    label = prefix + "/" + kind
                    rec = scores[label]
                    c = rec["C"]["sign"]
                    start = initial_c.setdefault(label, c)
                    rec.update(C_initial=start, C_gain=c-start,
                               C_band_pass=start <= .75 and c >= .85 and c-start >= .10)
            scores["goals/base"] = goal_evaluation(
                tx.theta, a, text, 0
            )
            scores["goals/new"] = goal_evaluation(
                tx.theta, a, text, 1
            )

        rule_score = scores["new/rule"]["online"]["sign"]
        if phase == "new" and rule_score >= a.threshold:
            threshold_hits.setdefault(
                f"{cycle}/new", {"step": step, "phase_steps": offset}
            )

        old = [
            scores[f"base/{kind}"]["online"]["sign"]
            for kind in KINDS[:-1] if kind not in excluded
        ]
        emit(log, {
            "event": "evaluation",
            "phase": phase,
            "cycle": cycle,
            "at": at,
            "step": step,
            "phase_steps": offset,
            "window": window,
            "writes": tx.writes,
            "interactions": stream.interactions,
            "old_mean": float(np.mean(old)) if old else None,
            "old_mean_excluded": excluded,
            "new_rule": rule_score,
            "displacement": displacement(tx.theta.world, initial),
            "phase_displacement": displacement(
                tx.theta.world, phase_anchor
            ),
            "scores": scores,
            "seconds": time.monotonic()-started,
        })
        return scores

    try:
        evaluation("base", 0, "initial", 0, True)

        for cycle, phase, length in phase_iterator(a):
            phase_anchor = snapshot_parameters(tx.theta.world)
            phase_writes = tx.writes
            phase_start = step

            if phase == "base" and cycle == 0:
                frozen = False
            elif a.arm == "frozen":
                frozen = True

            # Evaluations never feed the learner or gate.
            if phase in ("new", "return"):
                evaluation(phase, cycle, "entry", 0, True)

            checks = []
            for j in range(length):
                record = tx.execute(stream, phase, frozen,
                                    bank.monitor if a.arm in ("trial", "bp_trial") else None)
                step += a.trial + a.validation
                window += 1
                elapsed = time.monotonic()-started
                emit(log, {
                    "event": "transaction",
                    "cycle": cycle,
                    "phase": phase,
                    "step": step,
                    "phase_steps": step-phase_start,
                    "window": window,
                    "interactions": stream.interactions,
                    "observations": (step+window*a.validation)*a.batch,
                    "seconds": elapsed,
                    "peak_gb": torch.cuda.max_memory_allocated()/1e9,
                    **record,
                })

                if (not a.smoke and phase == "base" and cycle == 0
                        and j+1 in (max(1, length-20), length)):
                    checks.append(ready(j+1))

                if (j+1) % a.eval_every == 0 and j+1 != length:
                    evaluation(
                        phase, cycle, "periodic",
                        step-phase_start, False
                    )

                if (
                    a.checkpoint_every
                    and window % a.checkpoint_every == 0
                ):
                    save_checkpoint(
                        out / "latest.pt", tx, a,
                        step, window, phase, stream
                    )

                if a.max_seconds and elapsed >= a.max_seconds:
                    complete = False
                    break

            end = evaluation(
                phase, cycle, "end", step-phase_start, True
            )
            if checks and (len(checks) != 2 or not all(checks)):
                emit(log, dict(event="bootstrap_failed", window=window))
                complete = False
            phase_summaries.append({
                "cycle": cycle,
                "phase": phase,
                "steps": step-phase_start,
                "writes": tx.writes-phase_writes,
                "rank": end["rank"],
                "displacement": displacement(
                    tx.theta.world, phase_anchor
                ),
            })

            save_checkpoint(
                out / "latest.pt", tx, a,
                step, window, phase, stream
            )
            if not complete:
                break

    finally:
        stream.close()

    torch.cuda.synchronize()
    summary = {
        "event": "finish",
        "complete": complete,
        "arm": a.arm,
        "seed": a.seed,
        "steps": step,
        "interactions": stream.interactions,
        "observations": (step+window*a.validation)*a.batch,
        "updates": tx.updates,
        "writes": tx.writes,
        "path_l2": tx.path_length,
        "threshold_hits": threshold_hits,
        "phases": phase_summaries,
        "seconds": time.monotonic()-started,
        "peak_gb": torch.cuda.max_memory_allocated()/1e9,
    }
    emit(log, summary)
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def load_run(directory):
    root = Path(directory)
    with open(root / "config.json", encoding="utf-8") as f:
        config = json.load(f)
    with open(root / "events.jsonl", encoding="utf-8") as f:
        events = [json.loads(line) for line in f if line.strip()]

    finish = [e for e in events if e["event"] == "finish"]
    if not finish or not finish[-1]["complete"]:
        if any(e["event"] == "bootstrap_failed" for e in events):
            return config, [], None
        raise ValueError(f"Incomplete experiment: {directory}")

    evals = [
        e for e in events
        if e["event"] == "evaluation" and e["cycle"] == 0
    ]
    return config, evals, finish[-1]


def report(paths):
    runs = {}
    for path in paths:
        if not Path(path).is_dir():
            continue
        config, evaluations, finish = load_run(path)
        if finish is None:
            print(f"Bootstrap failed: {path}", file=sys.stderr)
            continue
        key = (config["seed"], config["arm"])
        if key in runs:
            raise ValueError(f"Duplicate run: {key}")
        runs[key] = (config, evaluations, finish)

    seeds = sorted({k[0] for k in runs})
    for seed in seeds:
        missing = [arm for arm in ARMS if (seed, arm) not in runs]
        if missing:
            print(f"Seed {seed} lacks {missing}", file=sys.stderr)
            continue

        configs = [runs[seed, arm][0] for arm in ARMS]
        for k in (
            "batch", "repeat", "trial", "validation", "phases", "bootstrap",
            "z", "margin", "patience", "rank_ratio",
            "bank_seed", "vision", "text", "pairs", "fit_pairs",
            "goal_episodes", "plan_horizon", "goal_steps",
        ):
            if any(c[k] != configs[0][k] for c in configs):
                raise ValueError(f"Unmatched experimental budget: {k}")

        def at(arm, phase, position="end"):
            rows = runs[seed, arm][1]
            return next(
                e for e in rows
                if e["phase"] == phase and e["at"] == position
            )

        def skills(row):
            return np.array([
                row["scores"][f"base/{k}"]["online"]["sign"]
                for k in KINDS[:-1]
            ])

        def hit(arm):
            r = runs[seed, arm][2]["threshold_hits"].get("0/new")
            return r["phase_steps"] if r else None

        for arm in ARMS:
            _, _, summary = runs[seed, arm]
            base = at(arm, "base")
            static = at(arm, "static")
            junk = at(arm, "junk")
            new = at(arm, "new")
            returned = at(arm, "return", "entry")
            frozen_static = skills(at("frozen", "static"))
            frozen_junk = skills(at("frozen", "junk"))

            reference = "bp" if arm == "bp_trial" else "local"
            ht = hit(arm)
            hr = hit(reference)

            summary_by_phase = {
                p["phase"]: p for p in summary["phases"]
                if p["cycle"] == 0
            }
            protected = (
                summary_by_phase["static"]["writes"] == 0
                and summary_by_phase["junk"]["writes"] == 0
            )

            row = {
                "seed": seed,
                "arm": arm,
                "base": skills(base).tolist(),
                "static": skills(static).tolist(),
                "junk": skills(junk).tolist(),
                "static_vs_frozen_max_drop": float(
                    (frozen_static-skills(static)).max()
                ),
                "junk_vs_frozen_max_drop": float(
                    (frozen_junk-skills(junk)).max()
                ),
                "static_writes": summary_by_phase["static"]["writes"],
                "junk_writes": summary_by_phase["junk"]["writes"],
                "junk_relative_displacement":
                    summary_by_phase["junk"]["displacement"]["relative"],
                "new_rule": new["new_rule"],
                "new_threshold_steps": ht,
                "reference_threshold_steps": hr,
                "return_entry": skills(returned).tolist(),
                "return_max_drop_from_base": float(
                    (skills(base)-skills(returned)).max()
                ),
                "goal_image": returned["scores"][
                    "goals/base"
                ]["image"]["success"],
                "goal_instruction": returned["scores"][
                    "goals/base"
                ]["instruction"]["success"],
                "goal_random": returned["scores"][
                    "goals/base"
                ]["random"]["success"],
                "goal_oracle": returned["scores"][
                    "goals/base"
                ]["oracle"]["success"],
                "protected": protected,
                "junk_max_drop_from_base": float((skills(base)-skills(junk)).max()),
                "seconds": summary["seconds"],
            }
            if arm in ("trial", "bp_trial"):
                row["blocked_noise_and_missed_rule"] = (
                    protected and ht is None and hr is not None
                )
                row["adaptation_ratio"] = (
                    ht/hr if ht is not None and hr else None
                )
            print(json.dumps(row, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    args = parse()
    if args.print_vocabulary:
        print(json.dumps(SENTENCES, indent=2))
    elif args.report:
        report(args.report)
    else:
        run(args)
