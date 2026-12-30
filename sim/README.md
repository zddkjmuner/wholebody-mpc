# Closed-loop MuJoCo tasks for the Unitree B2 and Z1

The four tasks test how well a quadruped and arm can coordinate motion and contact. The first two measure tool position in the world frame. The other two require physical contact with a whiteboard or a freely moving box.

[Project overview](../README.md) · [Task definitions](tasks.py) · [Controller](mpc.py) · [Evaluation](run.py)

## Quick start

Run all commands from the **repository root**. For a new installation, create the Conda environment once with `conda env create -f sim/environment.yml`. If you already installed the original example with `environment.yaml`, use `conda env update -n wb-mpc -f sim/environment.yml` to add the simulation dependencies.

```bash
conda activate wb-mpc
python -m sim --task wipe --viewer
```

The viewer requires a desktop display and closes when the run ends. The first visual run converts the URDF's DAE meshes into STL files in `.sim_cache/`. Running without the viewer or video export skips mesh conversion.

```bash
# Run all tasks headlessly. A failed check produces a nonzero exit code.
python -m sim

# Save a separate experiment without overwriting the default run.
python -m sim --task push --out runs/experiment_02

# Check the model, coordinate transforms, kinematics, and task endpoints.
python -m unittest sim.test_sim
```

## Tasks and results

Each simulation lasts 6.8 seconds and starts from the same standing pose. The active interval runs from 1.0 s up to, but excluding, 5.8 s. It contains 4,800 physics samples. The remaining time allows the robot to approach the surface, withdraw the tool, or settle.

The following results come from one run of the default configuration. All four tasks passed.

| Task | Commanded motion | Measured result | Task-specific pass criteria |
| --- | --- | --- | --- |
| `eight` | Stand and trace a 31 cm wide, 17 cm tall figure eight in the world YZ plane | 0.47 mm tool position RMSE, 0.64 mm peak error | RMSE < 5 mm and peak error < 10 mm |
| `hold` | Walk forward 22 cm while holding the tool at its initial world position | 21.89 cm forward travel, 0.38 mm maximum drift | Maximum drift < 5 mm over the full run |
| `wipe` | Step sideways 44 cm and sweep the tool up and down three times with a 9 N normal force target | 100% contact, 8.95 N mean force, 0.77 N force RMSE, 2.39 mm tool position RMSE | Normal force RMSE < 3 N |
| `push` | Push a 1.2 kg box 52 cm into the green target area and withdraw the tool | 51.96 cm box travel, 2.02 mm final position error | Box center within 25 mm of the goal and final speed < 0.02 m/s |

### How the checks work

- **Balance and gait.** Every task requires a final base position error below 20 mm, a base height above 45 cm, a tilt below 8°, and no unexpected environmental contacts. Each foot must clear 2 cm six times in a walking task and stay below that threshold in `eight`.
- **Tool position.** The evaluator computes the root mean square of the 3D distance between the tool center and its reference during the active interval. The `hold` drift check also covers startup and settling.
- **Contact.** Both `wipe` and `push` require tool position RMSE below 8 mm and a normal force above 1 N for at least 95% of the active interval. The evaluator uses the raw 1 kHz MuJoCo contact samples. The video displays a trailing 40 ms mean.
- **Solver validity.** The run stops if the controller returns nonfinite torques or accelerations, the maximum constraint violation exceeds 0.005, or MuJoCo integration fails.

## Controller and simulation

[model.py](model.py) builds a floating-base MuJoCo model from the repository's URDF and the inertial parameters of the reduced Pinocchio model. The robot has 12 actuated leg joints and four active arm joints. Two wrist joints and the gripper are locked. A massless spherical pad of radius 39 mm sits 70 mm ahead of the gripper frame. The wiping task uses a softer contact model.

[tasks.py](tasks.py) generates world-frame references for the base, feet, and tool. Diagonal foot pairs alternate on a 0.8 s gait cycle. Each swing lasts 0.28 s, followed by 0.12 s of four-foot support.

[mpc.py](mpc.py) extends the original [OCPWholeBodyRNEA](../optimization/ocp_whole_body_rnea.py) formulation. It reuses the state increments, discrete dynamics, inverse dynamics equations, and torque limits. It adds world-frame position and velocity costs, friction pyramids for stance feet, and zero reaction forces for swing feet. Fatrop solves six 20 ms stages with torque limits at every stage. Each solve starts from the shifted previous solution.

[run.py](run.py) reads MuJoCo state every 20 ms of simulation time. Between solves, it updates joint PD feedback every 1 ms, adds the feedforward torque, and advances physics with `mj_step`.

- During **wiping**, the controller integrates the error between 9 N and the previous control period's mean normal force. It limits the correction and estimates tangential sliding friction.
- During **pushing**, the controller uses a 5.3 N reaction force reference. The box has a free joint and moves through contact with the pad and table.

### Interpretation and limits

The controller uses simulator ground truth, known targets, and a fixed footfall schedule. The simulation omits sensor noise, communication delays, online foothold selection, and robot self-collision. Environmental contacts use simplified collision shapes.

The **50 Hz MPC schedule and 1 kHz physics rate refer to simulation time**. In the recorded run, the 95th-percentile solver times ranged from 14.4 ms for `eight` to 24.7 ms for `wipe`. Some solves exceeded the 20 ms control period. These measurements do not establish hard real-time performance or hardware accuracy.

## Videos and logs

Video export requires FFmpeg with the `libx264` encoder. The commands below use EGL for offscreen rendering on Linux. On a desktop with a working OpenGL display, you can omit `MUJOCO_GL=egl`.

```bash
# Simulate all four tasks and export individual videos and a combined reel.
MUJOCO_GL=egl python -m sim --task all --video

# Render a saved trajectory without solving the control problem again.
MUJOCO_GL=egl python -m sim --task wipe --replay --video
```

[render.py](render.py) draws the measured figure-eight path in green and the remaining reference in white. The blue board markings disappear where the tool passes with a contact force above 1 N. This overlay visualizes contact coverage. The simulator does not model ink removal. Video labels use Chinese when the configured Noto Sans CJK font is available and English otherwise.

By default, each task writes to `runs/<task>/`. Repeating a run replaces its outputs. When replaying a custom experiment, pass the same `--out` directory used for the original run.

| File | Contents |
| --- | --- |
| `metrics.json` | Pass/fail verdict, tracking errors, contact statistics, and 95th-percentile solver and controller times |
| `log.csv` | One row per 20 ms control period, with positions in meters and mean normal force in newtons |
| `trajectory.npz` | 1 kHz positions, velocities, torques, tool and reference trajectories, foot heights, and contact forces, plus per-solve timing and constraint violations |
| `demo.mp4` and `preview.png` | Per-task video and preview generated by `--video` |

Running all tasks with `--video` also creates `runs/b2_z1_mujoco.mp4` in the output root.
