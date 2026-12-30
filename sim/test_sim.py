"""Run from the repository root with python -m unittest sim.test_sim."""

import unittest

import mujoco as mj
import numpy as np
import pinocchio as pin

from .model import build, robot_model, state
from .tasks import DURATION, TASKS, Task


class ModelTest(unittest.TestCase):
    def setUp(self):
        self.r = robot_model()

    def test_moving_base(self):
        r = self.r
        m, d = build(r, Task(r, "eight"), visuals=False)
        self.assertEqual(m.nu, 16)
        self.assertAlmostEqual(m.body_mass.sum(), pin.computeTotalMass(r.model))
        np.testing.assert_allclose(state(r, d)[: r.nq], r.q0)
        d.qpos[3:7] = [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
        d.qvel[:3] = [1, 0, 0]
        d.qvel[3:] = np.linspace(-0.5, 0.6, r.nv - 3)
        d.qpos[-4:] += [0.2, 0.1, 0.15, -0.1]
        mj.mj_forward(m, d)
        x = state(r, d)
        np.testing.assert_allclose(x[r.nq : r.nq + 3], [0, -1, 0], atol=1e-12)
        data = r.model.createData()
        pin.forwardKinematics(r.model, data, x[: r.nq], x[r.nq :])
        pin.updateFramePlacements(r.model, data)
        ids = [*r.foot_frames, r.arm_ee_frame]
        jac = np.empty((3, m.nv))
        for name, idx in zip([*r.gait_sequence.feet, "pad"], ids):
            np.testing.assert_allclose(
                d.geom(name).xpos, data.oMf[idx].translation, atol=1e-8
            )
            mj.mj_jacGeom(m, d, jac, None, m.geom(name).id)
            vel = pin.getFrameVelocity(r.model, data, idx, pin.LOCAL_WORLD_ALIGNED)
            np.testing.assert_allclose(jac @ d.qvel, vel.linear, atol=1e-8)

    def test_tasks(self):
        for name in TASKS:
            with self.subTest(task=name):
                task = Task(self.r, name)
                m, d = build(self.r, task, visuals=False)
                self.assertEqual(m.nq, self.r.nq + (7 if name == "push" else 0))
                if name == "push":
                    self.assertEqual(m.joint("crate").type[0], mj.mjtJoint.mjJNT_FREE)
                    self.assertAlmostEqual(m.body("crate").mass[0], 1.2)
                a, _, _ = task.reference(0)
                b, _, _ = task.reference(DURATION)
                np.testing.assert_allclose(
                    b[:5] - a[:5], np.tile(task.travel, (5, 1)), atol=1e-12
                )
                if name == "hold":
                    for t in np.linspace(0, DURATION, 51):
                        np.testing.assert_allclose(
                            task.reference(t)[0][-1], d.geom("pad").xpos
                        )


if __name__ == "__main__":
    unittest.main()
