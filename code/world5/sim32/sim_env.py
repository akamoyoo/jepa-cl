"""World5 SCARA environment.

The native ABI is unchanged. Generated models use box compounds, so the
existing C++ renderer and MuJoCo see the same collision geometry.

State snapshots are valid only within the same compiled model.
"""

import ctypes as C
import os
import tempfile
import weakref
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
LIB = C.CDLL(str(ROOT / "native.so"))
PTR = C.c_void_p

LIB.create.argtypes = [
    C.c_char_p, C.c_int, C.c_int, C.POINTER(C.c_int)
]
LIB.create.restype = PTR
LIB.destroy.argtypes = [PTR]
LIB.destroy.restype = None
LIB.run.argtypes = [PTR, C.c_int, PTR, PTR, PTR]
LIB.run.restype = None


def numbers(values):
    return " ".join(f"{float(x):.9g}" for x in values)


def generated_xml(seed, complexity=1.0, count=None):
    rng = np.random.default_rng(seed)
    root = ET.parse(ROOT / "arm.xml").getroot()
    world = root.find("worldbody")

    # native.cpp initializes qpos[4], qpos[11], qpos[18].
    # Keep at least three free bodies and park unused ones remotely.
    for body in list(world.findall("body")):
        if body.find("freejoint") is not None:
            world.remove(body)

    max_count = min(7, 3 + int(4 * min(1.0, complexity)))
    if count is None:
        count = int(rng.integers(3, max_count + 1))
    if not 1 <= count <= 7:
        raise ValueError("count must be in [1, 7]")

    nbody = max(3, count)
    locations = [
        (-.018, 0.0),
        (.205, .205),
        (.129, -.230),
        (-.18, .235),
        (-.17, -.235),
        (.277, .035),
        (.272, -.136),
    ]
    objects = []

    # Only moving robot geoms are green-dominant, even after native
    # face shading. Keep the pedestal, table and low rails blue-grey.
    for g in world.find("body").iter("geom"):
        g.set("rgba", ".25 .95 .62 1" if g.get("rgba") is None
              else ".10 .64 .42 1")

    for sign in (-1, 1):
        for pos, half in (
            ((sign*.389, 0, .066), (.009, .368, .066)),
            ((0, sign*.359, .066), (.38, .009, .066)),
        ):
            ET.SubElement(
                world, "geom",
                pos=numbers(pos),
                size=numbers(half),
                rgba=".34 .46 .55 1",
            )

    for i in range(nbody):
        active = i < count
        x, y = locations[i]

        if i:
            x += rng.uniform(-.013, .013)
            y += rng.uniform(-.012, .012)

        if not active:
            x, y = 4.0 + i, 4.0

        size = rng.uniform(.036, .048, 3)
        if i == 0:
            size = rng.uniform(
                [.057, .056, .044],
                [.063, .067, .050],
            )

        mass = float(rng.uniform(.075, .33))
        hue = rng.uniform([.86, .15, .08], [1., .32, .25])
        friction = float(rng.uniform(.16, .24))

        if i == 0:
            hue = np.array([
                rng.uniform(.90, 1.0),
                rng.uniform(.08, .22),
                rng.uniform(.05, .17),
            ])

        shapes = ("box", "bar", "cross", "L")
        shape = shapes[int(rng.integers(len(shapes)))]

        # Bound the rear extent at reset, including bars.
        if i == 0 and shape == "bar":
            size[0] /= 1.3

        sx, sy, sz = size

        if shape == "box":
            pieces = [
                ((0, 0, 0), (sx, sy, sz)),
            ]
        elif shape == "bar":
            pieces = [
                ((0, 0, 0), (1.3*sx, .62*sy, sz)),
            ]
        elif shape == "cross":
            pieces = [
                ((0, 0, 0), (sx, .42*sy, sz)),
                ((0, .71*sy, 0), (.42*sx, .29*sy, sz)),
                ((0, -.71*sy, 0), (.42*sx, .29*sy, sz)),
            ]
        else:
            pieces = [
                ((-.45*sx, 0, 0), (.55*sx, sy, sz)),
                ((.55*sx, -.55*sy, 0), (.45*sx, .45*sy, sz)),
            ]

        body = ET.SubElement(
            world, "body",
            name="cube" if i == 0 else f"object_{i}",
            pos=numbers((x, y, sz + .0003)),
        )
        ET.SubElement(body, "freejoint")

        volumes = np.asarray([
            np.prod(piece[1]) for piece in pieces
        ])
        volumes /= volumes.sum()

        for j, (position, half_size) in enumerate(pieces):
            attrs = dict(
                type="box",
                pos=numbers(position),
                size=numbers(half_size),
                mass=f"{mass * volumes[j]:.9g}",
                friction=numbers((friction, .005, .001)),
                rgba=numbers((*hue, 1.0)),
            )
            if not active:
                attrs.update(contype="0", conaffinity="0")
            ET.SubElement(body, "geom", **attrs)

        objects.append(dict(
            active=active,
            pieces=pieces,
            shape=shape,
            mass=mass,
            friction=friction,
            color=hue.tolist(),
            size=size.tolist(),
        ))

    return ET.tostring(root, encoding="utf-8"), {
        "seed": int(seed),
        "count": count,
        "nbody": nbody,
        "objects": objects,
    }


class SimEnv:
    cube_x = 4
    cube_vx = 28

    def __init__(
        self, n=16, size=64, scene_seed=None,
        complexity=1.0, count=None
    ):
        if n <= 0 or size <= 0:
            raise ValueError((n, size))

        self.n = n
        self.h = size
        self.render_size = size

        # Constant per model/row, including restores and twin branches.
        # Training can explicitly share shifts between matched rows.
        self.shift = np.zeros((n, 2), dtype=int)
        if scene_seed is not None:
            rng = np.random.default_rng([int(scene_seed), 831])
            self.shift = rng.integers(
                [-4, -3], [5, 4], (n, 2)
            )
            self.shift = np.rint(
                self.shift * size / 64
            ).astype(int)

        self.scene_seed = scene_seed
        self.model = None
        path = ROOT / "arm.xml"
        temporary = None

        if scene_seed is not None:
            xml, self.model = generated_xml(
                scene_seed, complexity, count
            )
            with tempfile.NamedTemporaryFile(
                suffix=".xml", delete=False
            ) as f:
                f.write(xml)
                temporary = f.name
            path = Path(temporary)

        length = C.c_int()
        try:
            self.handle = LIB.create(
                os.fsencode(path), n, self.render_size,
                C.byref(length),
            )
        finally:
            if temporary is not None:
                os.unlink(temporary)

        if not self.handle:
            raise RuntimeError("MuJoCo XML compilation failed")

        self.close = weakref.finalize(
            self, LIB.destroy, self.handle
        )
        self.width = length.value
        self.nbody = self.model["nbody"] if self.model else 3
        self.nq = 3 + 7*self.nbody
        self.nv = 3 + 6*self.nbody

        # mjSTATE_INTEGRATION begins with time, qpos, qvel.
        self.cube_vx = 1 + self.nq + 3
        self.robot_v = 1 + self.nq
        self.cube_x = 4

    def _run(self, mode, x):
        if not self.close.alive:
            raise RuntimeError("Environment is closed")

        x = np.ascontiguousarray(x, dtype=np.float64)
        expected = (self.n, self.width if mode >= 2 else 3)
        if x.shape != expected:
            raise ValueError((x.shape, expected))

        if mode == 2:
            LIB.run(
                self.handle, mode,
                x.ctypes.data, None, None,
            )
            return x

        if not np.isfinite(x).all():
            raise ValueError("Nonfinite simulator input")

        rgb = np.empty(
            (self.n, self.render_size, self.render_size, 3),
            np.uint8,
        )
        p = np.empty((self.n, 6), np.float64)
        LIB.run(
            self.handle, mode, x.ctypes.data,
            rgb.ctypes.data, p.ctypes.data,
        )

        if self.model is None:
            return rgb, p

        # Translate without wrapping. No object-dependent tracking.
        out = np.empty_like(rgb)
        out[:] = (26, 36, 52)
        h = self.h
        for i, (dx, dy) in enumerate(self.shift):
            out[
                i,
                max(0, dy):h+min(0, dy),
                max(0, dx):h+min(0, dx),
            ] = rgb[
                i,
                max(0, -dy):h-max(0, dy),
                max(0, -dx):h-max(0, dx),
            ]
        return out, p

    def reset(self, seed=0, moving=False):
        rng = np.random.default_rng(seed)
        obs = self._run(
            0,
            rng.uniform(-1, 1, (self.n, 3))
            * np.array([.006, .025, .025]),
        )
        if self.model is None and not moving:
            return obs

        s = self.get_state()
        s[:, 4] += rng.uniform(-.005, .005, self.n)
        s[:, 5] += rng.uniform(-.016, .016, self.n)

        # Independent distractor motion is shared across twins.
        if self.model:
            for i in range(1, self.model["count"]):
                v = self.cube_vx + 6*i
                s[:, v:v+2] = rng.uniform(
                    [-.85, -.32],
                    [.85, .32],
                    (self.n, 2),
                )

        if moving:
            s[:, self.cube_vx] = rng.uniform(-.85, .85, self.n)
            s[:, self.cube_vx+1] = rng.uniform(-.32, .32, self.n)

        return self.set_state(s)

    def step(self, action, repeat=1):
        action = np.asarray(action, np.float64)
        if repeat < 1:
            raise ValueError(repeat)
        for _ in range(repeat):
            obs = self._run(1, action)
        return obs

    def get_state(self):
        return self._run(
            2, np.empty((self.n, self.width))
        )

    def set_state(self, state):
        return self._run(3, state)

    def cube(self, state=None):
        s = self.get_state() if state is None else state
        return s[:, 4:7].copy()

    def framing(self, rgb):
        """Preflight-only continuous projected box coverage.

        Test every constituent box before and after camera translation.
        Boxes are transformed using their actual free-body orientations.
        Robot coverage follows the kinematic tree in arm.xml.

        arm_pixels is the fraction of final raster pixels occupied by
        moving robot geometry, including the gripper. Native depth
        testing has already removed occluded surfaces.
        """
        state = self.get_state()
        n = len(state)

        # Exact orthographic coefficients from native.cpp.
        proj = self.h * .798 * np.array([
            [.94, .341, 0],
            [.69*.341, -.69*.94, -.724],
        ])
        origin = self.h * np.array([.54, .57])

        def inside(center, rot, pieces):
            # For each box, the support radius along either image
            # axis is the absolute projected rotation times half-size.
            axes = proj @ rot
            ok = np.ones(n, bool)

            for offset, half in pieces:
                mid = (
                    center @ proj.T
                    + origin
                    + axes @ np.asarray(offset)
                )
                radius = np.abs(axes) @ np.asarray(half)

                # A translation cannot recover clipped native pixels.
                for xy in (mid, mid+self.shift):
                    ok &= (
                        (xy-radius >= 0)
                        & (xy+radius <= self.h)
                    ).all(1)
            return ok

        checks = {}

        for i, obj in enumerate(self.model["objects"]):
            if not obj["active"]:
                continue

            j = 4 + 7*i
            w, x, y, z = state[:, j+3:j+7].T

            # MuJoCo quaternion order is w, x, y, z.
            rot = np.stack([
                1-2*(y*y+z*z),
                2*(x*y-z*w),
                2*(x*z+y*w),

                2*(x*y+z*w),
                1-2*(x*x+z*z),
                2*(y*z-x*w),

                2*(x*z-y*w),
                2*(y*z+x*w),
                1-2*(x*x+y*y),
            ], 1).reshape(n, 3, 3)

            name = "cube" if not i else f"object_{i}"
            checks[name] = inside(
                state[:, j:j+3],
                rot,
                obj["pieces"],
            )

        # arm.xml has two +Z hinges and one +Z slide.
        # All robot geoms in the supplied XML are axis-aligned boxes
        # in their respective body frames.
        def vec(node, key):
            return np.fromstring(
                node.get(key, "0 0 0"), sep=" "
            )

        if not hasattr(self, "_robot"):
            self._robot = ET.parse(
                ROOT / "arm.xml"
            ).find("worldbody/body")

        node = self._robot
        center = np.zeros((n, 3))
        rot = np.broadcast_to(
            np.eye(3), (n, 3, 3)
        ).copy()

        checks["arm"] = np.ones(n, bool)
        checks["gripper"] = np.ones(n, bool)

        for k in range(3):
            center += rot @ vec(node, "pos")

            if k < 2:
                angle = state[:, 1:2+k].sum(1)
                c, t = np.cos(angle), np.sin(angle)
                rot[:, 0, 0], rot[:, 1, 1] = c, c
                rot[:, 0, 1], rot[:, 1, 0] = -t, t
            else:
                center[:, 2] += state[:, 3]

            pieces = [
                (vec(g, "pos"), vec(g, "size"))
                for g in node.findall("geom")
            ]
            key = "gripper" if k == 2 else "arm"
            checks[key] &= inside(center, rot, pieces)
            node = node.find("body")

        # The generated palette reserves green dominance for moving
        # robot geometry. The renderer applies a scalar to all RGB
        # channels, preserving this predicate.
        r, g, b = rgb.transpose(3, 0, 1, 2)
        checks["arm_pixels"] = (
            (g > r) & (g > b)
        ).mean((1, 2))

        return checks

    def projected_length(self, delta):
        # Camera translation cancels from displacement.
        x, y, z = delta.T
        return self.render_size * .798 * np.hypot(
            .94*x + .341*y,
            .69*(-.341*x + .94*y) + .724*z,
        )

    def velocity(self, state=None):
        s = self.get_state() if state is None else state
        return s[:, self.cube_vx:self.cube_vx+3].copy()

    def twins(self, state, vx):
        a = state.copy()
        b = state.copy()
        a[:, self.cube_vx] = vx
        b[:, self.cube_vx] = -np.asarray(vx)

        ia, pa = self.set_state(a)
        ib, pb = self.set_state(b)

        if not np.array_equal(ia, ib):
            raise AssertionError("Hidden velocity leaked into RGB")
        if not np.array_equal(pa, pb):
            raise AssertionError(
                "Hidden velocity leaked into proprioception"
            )
        return a, b

    def verify_replay(self):
        self.reset(137, moving=True)
        s = self.get_state()

        u = np.tile([-.82, 1.72, .01], (self.n, 1))
        ra, pa = self.step(u, 3)
        future = self.get_state()

        self.set_state(s)
        rb, pb = self.step(u, 3)

        if not (
            np.array_equal(ra, rb)
            and np.array_equal(pa, pb)
            and np.array_equal(future, self.get_state())
        ):
            raise AssertionError("Simulator replay is not exact")

        self.set_state(s)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
