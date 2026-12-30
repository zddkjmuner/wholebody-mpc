# Whole-Body MPC for Loco-Manipulation


| Whiteboard wiping | Box pushing |
| --- | --- |
| ![B2 stepping sideways while the Z1 wipes a marked path on a whiteboard](sim/media/wipe.gif) | ![B2 walking forward while the Z1 pushes a box into a green target zone](sim/media/push.gif) |

## Run the MuJoCo tasks

Run these commands from the repository root. Skip the first command if you already have the simulation environment.

```bash
conda env create -f sim/environment.yml
conda activate wb-mpc
python -m sim --task wipe --viewer
```

Use `python -m sim` to run all four tasks without a window. Each run writes measurements and a pass/fail verdict to `runs/<task>/metrics.json`.

| Task | Objective | Measured in one default simulation run |
| --- | --- | --- |
| `eight` | Trace a figure eight while standing | 0.47 mm tool position RMSE |
| `hold` | Walk forward 22 cm while keeping the tool fixed in space | 0.38 mm maximum tool drift |
| `wipe` | Step sideways 44 cm while pressing against the board at 9 N | 8.95 N mean normal force and 100% contact during the sweep |
| `push` | Push a 1.2 kg box 52 cm across a table | 2.02 mm final box position error |

The controller replans every 20 ms of simulated time. Some solves took longer than 20 ms. See the [MuJoCo guide](sim/README.md) for task definitions, acceptance criteria, video export, and timing limits.


[main.py](main.py) advances the robot using the MPC prediction and visualizes the resulting trajectory. It uses a separate entry point from the MuJoCo tasks. The simulation environment above includes the dependencies for this example.

```bash
python main.py
```

For a standalone installation of the original example, use `conda env create -f environment.yaml` and activate `wb-mpc`. Both environment files use the same name, so choose one when setting up a fresh installation.

Edit [main.py](main.py) to choose the robot, dynamics model, base velocity, tool velocity and force, prediction horizon, gait, and solver. [args.py](args.py) contains the model and solver options.

## Optimal control problem

### Dynamics

The original example supports whole-body and centroidal dynamics. For models that expose `include_base` in [args.py](args.py), enabling it adds the base variable to the input and enforces the base dynamics as a constraint at each node. Disabling it propagates the base dynamics through the state transition.

![Whole-body and centroidal models with their states and control inputs](utils/media/dynamics_models.png)

### Parameters

| Parameters | Purpose |
| --- | --- |
| `x_init` | Initial robot state |
| `base_vel_des`, `arm_vel_des`, `arm_force_des` | Base velocity, tool velocity, and tool force targets |
| `contact_schedule`, `swing_schedule` | Binary foot contact flags and normalized swing phases |
| `Q_diag`, `R_diag` | Diagonal weights for state and input tracking |
| `swing_period`, `swing_height`, `swing_vel_limits` | Swing duration, height, and boundary velocities |
| `dt_min`, `dt_max` | First and last time steps in the geometric sequence |
| `n_contacts` | Number of stance feet |

### Solvers and code generation

The original example offers three solver options. The MuJoCo tasks use Fatrop.

- **Fatrop and Ipopt** solve the constrained nonlinear program using interior-point methods. Fatrop exploits the block-sparse structure of the stage constraints. The paper reports a speedup of more than 10× over Ipopt in its benchmarks.
- **OSQP** solves each quadratic subproblem in a sequential quadratic programming loop. An Armijo line search selects the step size.

The [code generation guide](codegen/README.md) explains how to compile the Fatrop solver into a shared library. A C++ application can load the library with `casadi::external` and update the solver parameters at runtime.

## Citation

If you use this code in your research, please cite the original paper.

```bibtex
@ARTICLE{11266934,
  author={Molnar, Lukas and Cheng, Jin and Fadini, Gabriele and Kang, Dongho and Zargarbashi, Fatemeh and Coros, Stelian},
  journal={IEEE Robotics and Automation Letters},
  title={Whole-Body Inverse Dynamics MPC for Legged Loco-Manipulation},
  year={2026},
  volume={11},
  number={1},
  pages={898-905},
  keywords={Dynamics;Robots;Robot kinematics;Manipulator dynamics;Legged locomotion;Force;Quadrupedal robots;Foot;Real-time systems;Planning;Legged Robots;Mobile Manipulation;Whole-Body Motion Planning and Control},
  doi={10.1109/LRA.2025.3636005}}
```
