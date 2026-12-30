"""Receding horizon controller extending the upstream inverse dynamics OCP."""

from time import perf_counter

import casadi as ca
import numpy as np

from args import SOLVER_ARGS
from optimization import OCPWholeBodyRNEA

from .tasks import END, START, WIPE_FORCE

PERIOD = 0.020


class TrackingMPC(OCPWholeBodyRNEA):
    def __init__(self, robot, nodes=6):
        super().__init__(robot, nodes, tau_nodes=nodes, warm_start=True)
        self.setup_variables()
        opt = self.opti
        self.x_init = opt.parameter(self.nx)
        self.dts = [PERIOD] * nodes
        self.ref = opt.parameter(18, nodes + 1)  # base, four feet, tool (world)
        self.vel = opt.parameter(18, nodes + 1)
        self.mask = opt.parameter(4, nodes)
        self.external = opt.parameter(3, nodes)
        self._formulate()
        opts = dict(SOLVER_ARGS["fatrop"]["opts"])
        opts.update({"debug": False, "print_time": False, "fatrop.max_iter": 15})
        opt.solver("fatrop", opts)
        self.params = [self.x_init, self.ref, self.vel, self.mask, self.external]
        self.solve_ocp = opt.to_function("tracking", self.params + [opt.x], [opt.x])
        self.check = ca.Function(
            "residual",
            self.params + [opt.x],
            [ca.mmax(ca.fmax(opt.lbg - opt.g, opt.g - opt.ubg))],
        )
        self.reset()

    def reset(self):
        self.force_trim = 0.0
        self.guess = np.zeros(self.opti.nx)
        self.stride = self.ndx_opt + self.nu_opt[0]
        for k in range(self.nodes):
            ofs = k * self.stride + self.ndx_opt + self.f_idx
            self.guess[ofs + 2 : ofs + 12 : 3] = self.mass * 9.81 / 4

    def get_forces(self, i):
        f = super().get_forces(i)
        return ca.vertcat(
            *[f[3 * j : 3 * j + 3] * self.mask[j, i] for j in range(4)], f[-3:]
        )

    def _formulate(self):
        opt = self.opti
        opt.subject_to(self.DX_opt[0] == 0)
        fks = [self.dyn.get_frame_position(f) for f in self.ee_frames]
        vels = [self.dyn.get_frame_velocity(f) for f in self.ee_frames]
        rotation = self.dyn.get_base_rotation()
        obj = 0
        for i in range(self.nodes + 1):
            q, v = self.get_q(i), self.get_v(i)
            if i < self.nodes:
                self.setup_dynamics_constraints(i)
                forces = super().get_forces(i)
                for j in range(4):
                    x, y, z = ca.vertsplit(forces[3 * j : 3 * j + 3])
                    # The swing leg is disconnected in get_forces; relax its pyramid.
                    opt.subject_to(opt.bounded(-650 * (1 - self.mask[j, i]), z, 650))
                    opt.subject_to(
                        ca.vertcat(x, -x, y, -y)
                        <= 0.62 * z + 650 * (1 - self.mask[j, i])
                    )
                opt.subject_to(forces[-3:] == self.external[:, i])
                obj += 0.0008 * ca.sumsqr(self.get_a(i)) + 0.0001 * ca.sumsqr(forces)
                obj += 0.00005 * ca.sumsqr(self.get_tau(i))
            if i == 0:
                continue
            opt.subject_to(
                opt.bounded(self.robot.joint_pos_min, q[7:], self.robot.joint_pos_max)
            )
            opt.subject_to(
                opt.bounded(-self.robot.joint_vel_max, v[6:], self.robot.joint_vel_max)
            )
            obj += 50000 * ca.sumsqr(q[:3] - self.ref[:3, i]) + 1200 * ca.sumsqr(
                rotation(q) @ v[:3] - self.vel[:3, i]
            )
            obj += 160000 * ca.sumsqr(q[3:6]) + 800 * ca.sumsqr(v[3:6])
            obj += 12 * ca.sumsqr(q[7:] - self.robot.q0[7:]) + 0.1 * ca.sumsqr(v[6:])
            for j in range(5):
                sl = slice(3 + 3 * j, 6 + 3 * j)
                dp = fks[j](q) - self.ref[sl, i]
                dv = vels[j](q, v)[:3] - self.vel[sl, i]
                if j < 4:
                    obj += 100000 * ca.sumsqr(dp) + 500 * ca.sumsqr(dv)
                else:
                    obj += 180000 * ca.sumsqr(dp) + 800 * ca.sumsqr(dv)
        opt.minimize(obj)

    def command(self, x, task, t, measured_force):
        # Bounded integral feedback on the board reaction, using only past samples.
        if task.name == "wipe" and START <= t < END:
            self.force_trim = np.clip(
                self.force_trim + 18 * PERIOD * (WIPE_FORCE - measured_force),
                -5.0,
                12.0,
            )
        times = t + PERIOD * np.arange(self.nodes + 1)
        refs, masks, forces = zip(*(task.reference(ti) for ti in times))
        vel = [
            (task.reference(ti + 0.001)[0] - task.reference(ti - 0.001)[0]) / 0.002
            for ti in times
        ]
        forces = np.array(forces[:-1]).T
        forces[0] *= 1 + self.force_trim / WIPE_FORCE
        params = [
            x,
            np.reshape(refs, (self.nodes + 1, -1)).T,
            np.reshape(vel, (self.nodes + 1, -1)).T,
            np.array(masks[:-1]).T,
            forces,
        ]
        start = perf_counter()
        sol = self.solve_ocp(*params, self.guess)
        ms = (perf_counter() - start) * 1000
        cv = float(self.check(*params, sol))
        self.guess = sol.full().ravel()
        u = self.guess[self.ndx_opt : self.stride]
        tau, acc = u[self.tau_idx :].copy(), u[6 : self.nv].copy()
        stages = self.guess[: -self.ndx_opt].reshape(self.nodes, -1)
        stages[:-1] = stages[1:]
        stages[:, : self.ndx_opt] -= stages[0, : self.ndx_opt].copy()
        return tau, acc, cv, ms
