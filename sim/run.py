"""Torque-only closed loop. The renderer never participates in the dynamics."""

import csv
import json
from time import perf_counter

import mujoco as mj
import numpy as np

from .model import DT, FOOT, state
from .mpc import PERIOD
from .tasks import DURATION, END, START, WIPE_FORCE

SUBSTEPS = round(PERIOD / DT)
KP = np.array(4 * [450, 550, 500] + [180, 210, 150, 60])
KD = np.array(4 * [15, 17, 9] + [8, 9, 5, 1.3])


def simulate(r, task, m, d, controller, viewer=None):
    controller.reset()
    n = round(DURATION / DT)
    assert n % SUBSTEPS == 0 and np.isclose(SUBSTEPS * DT, PERIOD)
    pos = np.empty((n, m.nq))
    vel = np.empty((n, m.nv))
    tip = np.empty((n, 3))
    foot_z = np.empty((n, 4))
    torques = np.empty((n, m.nu))
    force = np.zeros(n)
    unwanted = np.zeros(n, dtype=bool)
    clock = np.arange(n) * DT
    desired = np.stack([task.reference(t)[0][-1] for t in clock])
    checks = []
    feet = [m.geom(name).id for name in r.gait_sequence.feet]
    allowed = {frozenset((m.geom("floor").id, foot)) for foot in feet}
    tool_pair = None
    if task.name in ("wipe", "push"):
        tool_pair = frozenset(
            (m.geom("pad").id, m.geom("board" if task.name == "wipe" else "crate").id)
        )
        allowed.add(tool_pair)
    if task.name == "push":
        allowed.add(frozenset((m.geom("crate").id, m.geom("table").id)))
    wrench = np.empty(6)
    for k in range(0, n, SUBSTEPS):
        x = state(r, d)
        qj, vj = x[7 : r.nq], x[r.nq + 6 :]
        start = perf_counter()
        tau, a, cv, ms = controller.command(
            x, task, clock[k], force[k - SUBSTEPS : k].mean() if k else 0.0
        )
        elapsed = (perf_counter() - start) * 1000
        if (
            not np.isfinite(tau).all()
            or not np.isfinite(a).all()
            or not 0 <= cv <= 0.005
        ):
            raise RuntimeError(
                f"{task.name} at {clock[k]:.3f}s: invalid MPC solution (violation {cv})"
            )
        checks.append((ms, elapsed, cv))
        for i in range(k, k + SUBSTEPS):
            s = (i - k) * DT
            # Constant acceleration interpolant from the first MPC stage.
            d.ctrl[:] = (
                tau
                + KP * (qj + s * vj + 0.5 * s * s * a - d.qpos[7 : r.nq])
                + KD * (vj + s * a - d.qvel[6 : r.nv])
            )
            pos[i], vel[i] = d.qpos, d.qvel
            mj.mj_step(m, d)
            # With implicitfast these kinematics and contacts belong to the pre-step pose.
            tip[i] = d.geom("pad").xpos
            foot_z[i] = d.geom_xpos[feet, 2]
            torques[i] = d.actuator_force
            for j, contact in enumerate(d.contact):
                pair = frozenset(contact.geom)
                if pair == tool_pair:
                    mj.mj_contactForce(m, d, j, wrench)
                    force[i] += wrench[0]
                elif pair not in allowed:
                    unwanted[i] = True
        if not np.isfinite(d.qpos).all() or abs(d.time - (k + SUBSTEPS) * DT) > 1e-7:
            raise RuntimeError(f"Invalid MuJoCo integration at {clock[k]} s")
        if viewer is not None:
            if not viewer.is_running():
                raise KeyboardInterrupt
            from .render import overlays

            with viewer.lock():
                viewer.user_scn.ngeom = 0
                overlays(
                    viewer.user_scn,
                    task,
                    {"target": desired, "time": clock, "force": force, "tip": tip},
                    k + SUBSTEPS - 1,
                )
            viewer.sync()
    solve_ms, control_ms, violation = np.transpose(checks)
    return {
        "time": clock,
        "qpos": pos,
        "qvel": vel,
        "tip": tip,
        "target": desired,
        "force": force,
        "foot_z": foot_z,
        "torques": torques,
        "unwanted": unwanted,
        "solve_ms": solve_ms,
        "control_ms": control_ms,
        "violation": violation,
    }


def summarize(task, log):
    q = log["qpos"]
    t = log["time"]
    active = (t >= START) & (t < END)
    err = 1000 * np.linalg.norm(log["tip"] - log["target"], axis=1)
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 4] ** 2 + q[:, 5] ** 2), -1, 1)))
    base_err = np.linalg.norm(q[-1, :3] - task.base - task.travel)
    lifts = (np.diff((log["foot_z"] > FOOT + 0.02).astype(int), axis=0) > 0).sum(axis=0)
    metrics = {
        "task": task.name,
        "base_delta_m": (q[-1, :3] - q[0, :3]).tolist(),
        "base_final_error_mm": base_err * 1000,
        "max_tilt_deg": tilt.max(),
        "min_height_m": q[:, 2].min(),
        "foot_lifts": lifts.tolist(),
        "unplanned_contact_ms": log["unwanted"].sum() * DT * 1000,
        "tip_rmse_mm": np.sqrt(np.mean(err[active] ** 2)),
        "tip_peak_mm": err[active].max(),
        "solve_p95_ms": np.percentile(log["solve_ms"], 95),
        "control_p95_ms": np.percentile(log["control_ms"], 95),
        "max_constraint_violation": log["violation"].max(),
    }
    passed = (
        base_err < 0.02
        and tilt.max() < 8
        and q[:, 2].min() > 0.45
        and not log["unwanted"].any()
        and np.all(lifts == (0 if task.name == "eight" else 6))
    )
    if task.name == "eight":
        passed &= metrics["tip_rmse_mm"] < 5 and metrics["tip_peak_mm"] < 10
    elif task.name == "hold":
        drift = 1000 * np.linalg.norm(log["tip"] - task.tip, axis=1)
        metrics["max_drift_mm"] = drift.max()
        passed &= drift.max() < 5
    else:
        force = log["force"][active]
        metrics.update(
            contact_pct=100 * np.mean(force > 1.0),
            normal_mean_N=force.mean(),
            normal_peak_N=force.max(),
        )
        passed &= metrics["contact_pct"] >= 95 and metrics["tip_rmse_mm"] < 8
        if task.name == "wipe":
            metrics["force_rmse_N"] = np.sqrt(np.mean((force - WIPE_FORCE) ** 2))
            passed &= metrics["force_rmse_N"] < 3
        else:
            box = q[:, -7:-4]
            metrics.update(
                box_displacement_m=box[-1, 0] - box[0, 0],
                box_final_error_mm=np.linalg.norm(box[-1] - task.goal) * 1000,
                box_final_speed_m_s=np.linalg.norm(log["qvel"][-1, -6:-3]),
            )
            passed &= (
                metrics["box_final_error_mm"] < 25
                and metrics["box_final_speed_m_s"] < 0.02
            )
    metrics["passed"] = bool(passed)
    return metrics


def save(out, log, metrics):
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "trajectory.npz", **log)
    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )
    with (out / "log.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "time_s",
                "base_x",
                "base_y",
                "base_z",
                "tip_x",
                "tip_y",
                "tip_z",
                "ref_x",
                "ref_y",
                "ref_z",
                "normal_mean_N",
                "solve_ms",
                "control_ms",
                "violation",
            ]
        )
        for k, ms in enumerate(log["solve_ms"]):
            i = k * SUBSTEPS
            row = [
                log["time"][i],
                *log["qpos"][i, :3],
                *log["tip"][i],
                *log["target"][i],
                log["force"][i : i + SUBSTEPS].mean(),
                ms,
                log["control_ms"][k],
                log["violation"][k],
            ]
            writer.writerow([f"{v:.9g}" for v in row])
