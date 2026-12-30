"""Use the repository's reduced Pinocchio model for both MPC and MuJoCo."""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import pinocchio as pin

from utils.robot import B2_Z1

URDF = Path("robots/b2_z1_description/urdf/b2_z1.urdf")
DT = 0.001
FOOT = 0.032
PAD = 0.039


def robot_model():
    r = B2_Z1(arm_joints=4)
    r.set_gait_sequence("trot", 0.8)
    r.q0[-4:] = [0, 1.87, -1.14, -0.57]
    # Tool centre 70 mm ahead of the stock gripper frame, massless pad.
    tool = r.model.frames[r.arm_ee_frame].placement
    tool.translation += tool.rotation[:, 0] * 0.07
    pin.framesForwardKinematics(r.model, r.data, r.q0)
    r.q0[2] += FOOT - r.data.oMf[r.foot_frames[0]].translation[2]
    pin.computeAllTerms(r.model, r.data, r.q0, np.zeros(r.nv))
    pin.updateFramePlacements(r.model, r.data)
    return r


def vector(x):
    return " ".join(map(str, x))


def pose(se3):
    return {
        "pos": vector(se3.translation),
        "quat": vector(pin.Quaternion(se3.rotation).coeffs()[[3, 0, 1, 2]]),
    }


def mesh_path(path):
    import trimesh

    dest = Path(".sim_cache") / (path.stem + ".stl")
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists() or dest.stat().st_mtime < path.stat().st_mtime:
        dest.write_bytes(trimesh.load_scene(path).to_mesh().export(file_type="stl"))
    return str(dest.resolve())


def state(r, d):
    """MuJoCo free joint: wxyz, world linear + body angular. Pin: xyzw, both body."""
    q = d.qpos[: r.nq].copy()
    q[3:7] = d.qpos[[4, 5, 6, 3]]
    v = d.qvel[: r.nv].copy()
    v[:3] = pin.Quaternion(q[3:7]).matrix().T @ v[:3]
    return np.r_[q, v]


def build(r, task, visuals=True):
    root = ET.Element("mujoco", model="B2 + Z1")
    add = ET.SubElement
    add(root, "compiler", angle="radian", inertiafromgeom="false")
    add(
        root,
        "option",
        timestep=str(DT),
        integrator="implicitfast",
        cone="elliptic",
        impratio="5",
        iterations="40",
    )
    visual = add(root, "visual")
    add(visual, "global", offwidth="1280", offheight="720")
    add(visual, "quality", shadowsize="2048", offsamples="4")
    add(
        visual,
        "headlight",
        ambient=".42 .42 .44",
        diffuse=".52 .52 .52",
        specular=".15 .15 .15",
    )
    asset = add(root, "asset")
    add(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1=".56 .72 .84",
        rgb2=".91 .94 .97",
        width="256",
        height="256",
    )
    add(
        asset,
        "texture",
        name="tiles",
        type="2d",
        builtin="checker",
        rgb1=".34 .41 .48",
        rgb2=".38 .45 .52",
        width="512",
        height="512",
        mark="edge",
        markrgb=".48 .55 .62",
    )
    add(
        asset,
        "material",
        name="ground",
        texture="tiles",
        texrepeat="2 2",
        texuniform="true",
        reflectance="0.06",
    )
    world = add(root, "worldbody")
    add(
        world,
        "light",
        pos="-.6 -1 3",
        dir=".3 .5 -1",
        diffuse=".65 .64 .60",
        cutoff="60",
    )
    add(
        world,
        "geom",
        name="floor",
        type="plane",
        size="0 0 .1",
        material="ground",
        solref=".005 1",
        friction=".95 .005 .001",
    )
    motors = add(root, "actuator")
    urdf = ET.parse(URDF)
    bodies = {}
    for i in range(1, r.model.njoints):
        name = r.model.names[i]
        parent = world if i == 1 else bodies[r.model.parents[i]]
        body = add(parent, "body", name=name, **pose(r.model.jointPlacements[i]))
        bodies[i] = body
        inertia = r.model.inertias[i]
        mat = inertia.inertia
        add(
            body,
            "inertial",
            pos=vector(inertia.lever),
            mass=str(inertia.mass),
            fullinertia=vector(mat[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]),
        )
        if i == 1:
            add(body, "freejoint", name="base")
        else:
            axis = urdf.find(f"joint[@name='{name}']/axis").get("xyz")
            j = i - 2
            add(
                body,
                "joint",
                name=name,
                type="hinge",
                axis=axis,
                range=vector([r.joint_pos_min[j], r.joint_pos_max[j]]),
            )
            limit = r.joint_torque_max[j]
            add(
                motors,
                "motor",
                name=name,
                joint=name,
                ctrlrange=vector([-limit, limit]),
            )

    for link in urdf.findall("link"):
        name = link.get("name")
        frame = r.model.frames[r.model.getFrameId(name, pin.BODY)]
        body = bodies[frame.parentJoint]
        if visuals:
            for mesh in link.findall("visual/geometry/mesh"):
                path = URDF.parent / mesh.get("filename")
                add(asset, "mesh", name=name, file=mesh_path(path))
                color = (
                    ".16 .20 .25 1"
                    if "hip" in name or "calf" in name or "gripper" in name
                    else ".78 .83 .87 1"
                )
                if name in ("link01", "link03", "link05"):
                    color = ".10 .26 .34 1"
                add(
                    body,
                    "geom",
                    type="mesh",
                    mesh=name,
                    rgba=color,
                    **pose(frame.placement),
                    contype="0",
                    conaffinity="0",
                    group="2",
                )
        # Preserve primitive URDF collisions against the environment, no self-contact.
        for collision in link.findall("collision"):
            if "rotor" in name:
                continue
            origin = collision.find("origin")
            placement = frame.placement
            if origin is not None:
                xyz, rpy = [
                    np.fromstring(origin.get(key, "0 0 0"), sep=" ")
                    for key in ("xyz", "rpy")
                ]
                placement = placement * pin.SE3(pin.rpy.rpyToMatrix(rpy), xyz)
            geom = collision.find("geometry")[0]
            if geom.tag == "box":
                size = np.fromstring(geom.get("size"), sep=" ") / 2
            elif geom.tag == "sphere":
                size = [float(geom.get("radius"))]
            else:
                size = [float(geom.get("radius")), float(geom.get("length")) / 2]
            foot = name.endswith("_foot")
            add(
                body,
                "geom",
                type=geom.tag,
                size=vector(size),
                name=name if foot else "",
                **pose(placement),
                contype="2",
                conaffinity="1",
                solref=".005 1",
                rgba=".11 .13 .16 1" if foot else "0 0 0 0",
                group="3",
            )
    tip = r.model.frames[r.arm_ee_frame]
    add(
        bodies[tip.parentJoint],
        "geom",
        name="pad",
        type="sphere",
        size=str(PAD),
        **pose(tip.placement),
        rgba=".97 .38 .08 1",
        contype="2",
        conaffinity="1",
        priority="1",
        friction=".18 .001 .0001",
        solref=".017 1",
        solimp=".08 .8 .006" if task.name == "wipe" else ".75 .85 .01",
    )
    task.scene(world)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mj.MjData(model)
    data.qpos[: r.nq] = np.r_[r.q0[:3], r.q0[6], r.q0[3:6], r.q0[7:]]
    mj.mj_forward(model, data)
    return model, data
