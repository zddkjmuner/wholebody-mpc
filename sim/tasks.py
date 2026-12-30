"""World-frame trajectories, footholds and contact scenes, SI units."""

from xml.etree.ElementTree import SubElement

import numpy as np

from .model import PAD, vector

TASKS = ("eight", "hold", "wipe", "push")
WIPE_FORCE = 9.0
START = 1.0
SPAN = 4.8
END = START + SPAN
DURATION = END + 1.0


def smooth(u):
    u = max(0.0, min(1.0, u))
    return u**3 * (10 + u * (-15 + 6 * u))


class Task:
    def __init__(self, r, name):
        self.name = name
        self.base = r.q0[:3].copy()
        self.tip = r.data.oMf[r.arm_ee_frame].translation.copy()
        self.feet = np.array([r.data.oMf[i].translation for i in r.foot_frames])
        self.travel = np.array(
            {
                "eight": [0, 0, 0],
                "hold": [0.22, 0, 0],
                "wipe": [0, 0.44, 0],
                "push": [0.52, 0, 0],
            }[name]
        )
        self.wall = self.tip[0] + PAD + 0.025
        self.box = np.array([self.wall + 0.09, 0, self.tip[2]])
        self.goal = self.box + self.travel

    def scene(self, world):
        def box(name, p, size, color, body=world, **attrs):
            return SubElement(
                body,
                "geom",
                type="box",
                name=name,
                pos=vector(p),
                size=vector(size),
                rgba=color,
                **attrs,
            )

        steel = ".16 .25 .33 1"
        if self.name == "wipe":
            x, y, z = self.wall, 0.22, self.tip[2]
            box("board", [x + 0.012, y, z], [0.012, 0.40, 0.235], ".92 .96 .99 1")
            for sign in (-1, 1):
                box(
                    f"leg{sign}",
                    [x + 0.03, y + sign * 0.4, 0.58],
                    [0.018, 0.014, 0.58],
                    steel,
                )
                box(
                    f"rail{sign}",
                    [x + 0.012, y, z + sign * 0.24],
                    [0.018, 0.41, 0.009],
                    steel,
                )
        elif self.name == "push":
            x, _, z = self.box
            box(
                "table",
                [x + 0.32, 0, z - 0.112],
                [0.47, 0.38, 0.022],
                steel,
                friction=".45 .003 .001",
            )
            for i in (-1, 1):
                for j in (-1, 1):
                    box(
                        f"leg{i}_{j}",
                        [x + 0.32 + 0.42 * i, 0.35 * j, (z - 0.134) / 2],
                        [0.025, 0.025, (z - 0.134) / 2],
                        steel,
                    )
            box(
                "goal",
                self.goal - [0, 0, 0.0898],
                [0.13, 0.17, 0.0002],
                ".15 .83 .62 1",
                contype="0",
                conaffinity="0",
            )
            body = SubElement(world, "body", name="crate", pos=vector(self.box))
            SubElement(body, "freejoint", name="crate")
            SubElement(
                body,
                "inertial",
                pos="0 0 0",
                mass="1.2",
                diaginertia=".00648 .00648 .00648",
            )
            box(
                "crate",
                [0, 0, 0],
                [0.09] * 3,
                ".93 .55 .14 1",
                body,
                friction=".45 .003 .001",
                solref=".005 1",
            )

    def speed(self, t):
        u = np.clip(min(t - START, END - t) / 0.6, 0, 1)
        return (0.5 - 0.5 * np.cos(np.pi * u)) / (SPAN - 0.6)

    def progress(self, t):
        # Trapezoidal speed with half-cosine acceleration ramps.
        s = np.clip(t - START, 0, SPAN)
        ramp = 0.6
        u = min(s, SPAN - s)
        dist = (
            (u - ramp / np.pi * np.sin(np.pi * u / ramp)) / 2
            if u < ramp
            else u - ramp / 2
        )
        p = dist / (SPAN - ramp)
        return p if s < SPAN / 2 else 1 - p

    def reference(self, t):
        p = self.progress(t)
        base = self.base + self.travel * p
        feet = self.feet.copy()
        stance = np.ones(4)
        if self.name != "eight":
            # Alternating diagonals with 120 ms of four-foot support between swings.
            for diagonal, pair in enumerate(([0, 3], [1, 2])):
                first = START - 0.14 + 0.4 * diagonal
                step = int(np.floor((t - first + 1e-8) / 0.8))
                if step < 0:
                    continue
                if step >= 6:
                    feet[pair] += self.travel
                    continue
                lift = first + step * 0.8
                u = min(1.0, max(0.0, (t - lift) / 0.28))
                prev = 0.0 if step == 0 else self.progress(lift - 0.26)
                nxt = 1.0 if step == 5 else self.progress(lift + 0.54)
                feet[pair] += self.travel * (prev + (nxt - prev) * smooth(u))
                feet[pair, 2] += 0.045 * np.sin(np.pi * u) ** 2
                if u < 1.0 - 1.0e-7:
                    stance[pair] = 0
        tip = self.tip.copy()
        force = np.zeros(3)
        if self.name == "eight":
            tip += [0, 0.155 * np.sin(2 * np.pi * p), 0.085 * np.sin(4 * np.pi * p)]
        elif self.name in ("wipe", "push"):
            engage = smooth((t - 0.25) / 0.65) * (1 - smooth((t - END - 0.10) / 0.60))
            tip += self.travel * p
            tip[0] += 0.025 * engage
            load = smooth((t - 0.68) / 0.28) * (1 - smooth((t - END) / 0.22))
            if self.name == "wipe":
                tip[2] += 0.095 * np.sin(6 * np.pi * p)
                force[0] = -WIPE_FORCE * load
                # Coulomb sliding friction opposes the reference sweep in the board plane.
                tangent = self.speed(t) * np.array(
                    [self.travel[1], 0.095 * 6 * np.pi * np.cos(6 * np.pi * p)]
                )
                force[1:] = (
                    0.18 * force[0] * tangent / np.hypot(0.025, np.linalg.norm(tangent))
                )
            else:
                force[0] = -5.3 * load
        return np.vstack([base, feet, tip]), stance, force
