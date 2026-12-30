"""Replay measured MuJoCo states. Additional markers are visual only."""

import subprocess
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .model import DT
from .tasks import DURATION, END, START, TASKS

W, H, FPS = 1280, 720, 25


def camera(cam, task):
    azimuth, elevation, distance, x, y = {
        "eight": (143, -14, 2.12, 0.23, 0),
        "hold": (104, -13, 2.10, 0.30, 0),
        "wipe": (42, -14, 2.64, 0.34, 0.21),
        "push": (66, -17, 2.77, 0.66, 0),
    }[task.name]
    cam.lookat[:] = [x, y, 0.43 if task.name == "wipe" else 0.48]
    cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, distance


def line(scene, a, b, radius, color):
    if np.linalg.norm(a - b) < 1.0e-6:
        return
    geom = scene.geoms[scene.ngeom]
    scene.ngeom += 1
    mj.mjv_initGeom(
        geom,
        mj.mjtGeom.mjGEOM_CAPSULE,
        np.zeros(3),
        a,
        np.eye(3).ravel(),
        np.array(color, dtype=np.float32),
    )
    mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_CAPSULE, radius, a, b)


def overlays(scene, task, log, k):
    teal = [0.05, 0.96, 0.8, 1.0]
    if task.name == "eight":
        for j in range(0, len(log["time"]) - 40, 40):
            measured = j + 40 <= k
            path = log["tip"] if measured else log["target"]
            line(
                scene,
                path[j],
                path[j + 40],
                0.005 if measured else 0.002,
                teal if measured else [0.8, 0.9, 1, 0.65],
            )
    elif task.name == "hold":
        for direction in np.eye(3):
            for sign in (-1, 1):
                line(
                    scene,
                    task.tip + sign * direction * 0.046,
                    task.tip + sign * direction * 0.098,
                    0.003,
                    teal,
                )
    elif task.name == "wipe":
        # Erase each marker only where the moving tool actually made contact.
        contact = log["tip"][:k:5, 1:][log["force"][:k:5] > 1]
        for j in range(round(START / DT), round(END / DT), 30):
            a, b = log["target"][[j, j + 30]].copy()
            if np.any(np.linalg.norm(contact - a[1:], axis=1) < 0.022):
                continue
            a[0] = b[0] = task.wall - 0.002
            line(scene, a, b, 0.006, [0.08, 0.28, 0.58, 1.0])


@lru_cache
def font(size):
    path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc")
    if path.exists():
        return ImageFont.truetype(str(path), size, index=2)
    return ImageFont.truetype("DejaVuSans.ttf", size)


def hud(image, task, log, k):
    draw = ImageDraw.Draw(image, "RGBA")
    num = TASKS.index(task.name) + 1
    cn = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc").exists()
    title = (
        ["站立画八字", "行走时保持末端定点", "横移擦白板", "行走推箱"]
        if cn
        else ["Figure eight", "World-frame hold", "Whiteboard wipe", "Box push"]
    )[num - 1]
    navy = (12, 31, 48, 242)
    mint = "#5de5c2"
    draw.rounded_rectangle((32, 30, 356, 117), 12, fill=navy)
    draw.text(
        (52, 40), f"0{num}    /    B2 + Z1    •    WB-MPC", font=font(17), fill=mint
    )
    draw.text((51, 66), title, font=font(28), fill="white")
    t = log["time"][k]
    delta = np.linalg.norm(log["qpos"][k, :2] - task.base[:2]) * 100
    error = np.linalg.norm(log["tip"][k] - log["target"][k]) * 1000
    force = log["force"][max(0, k - 39) : k + 1].mean()
    if num == 1:
        values = [
            ("横向位置", "Lateral", f"{log['tip'][k, 1] * 100:+.1f} cm"),
            ("垂直位置", "Height", f"{log['tip'][k, 2] * 100:.1f} cm"),
        ]
    else:
        values = [("机身位移", "Base travel", f"{delta:.1f} cm")]
        if num == 2:
            values.append(("目标位移", "Travel goal", "22 cm"))
        else:
            values.append(("法向力", "Normal force", f"{force:.1f} N"))
    if num == 4:
        values.append(
            (
                "箱体位移",
                "Box travel",
                f"{100 * (log['qpos'][k, -7] - task.box[0]):.1f} cm",
            )
        )
    else:
        values.append(("末端误差", "Tool error", f"{error:.2f} mm"))
    values.append(("仿真时间", "Simulation", f"{t:.2f} s"))
    draw.rounded_rectangle((32, 612, W - 32, 694), 13, fill=navy)
    for i, (zh, en, value) in enumerate(values):
        x = 60 + i * 304
        if i:
            draw.line((x - 28, 633, x - 28, 672), fill="#445969", width=1)
        draw.text(
            (x, 651), zh if cn else en, font=font(19), anchor="lm", fill="#bfcedb"
        )
        draw.text(
            (x + 243, 651),
            value,
            font=font(25),
            anchor="rm",
            fill=mint if i == 2 else "white",
        )
    draw.rectangle((0, H - 5, int(W * t / DURATION), H), fill=mint)


def frame(renderer, cam, m, d, task, log, k):
    d.qpos[:], d.qvel[:] = log["qpos"][k], log["qvel"][k]
    mj.mj_forward(m, d)
    renderer.update_scene(d, cam)
    overlays(renderer.scene, task, log, k)
    image = Image.fromarray(renderer.render())
    hud(image, task, log, k)
    return image


def video(m, d, task, log, out):
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    camera(cam, task)
    dest = out / "demo.mp4"
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{W}x{H}",
        "-framerate",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "16",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    with (
        mj.Renderer(m, height=H, width=W) as renderer,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder,
    ):
        for k in range(0, len(log["time"]), round(1 / (DT * FPS))):
            img = frame(renderer, cam, m, d, task, log, k)
            encoder.stdin.write(img.tobytes())
            if k == 4000:
                img.save(out / "preview.png")
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError(f"FFmpeg failed: {dest}")
    print(dest, flush=True)


def combine(out):
    manifest = out / "reel.txt"
    manifest.write_text("".join(f"file '{name}/demo.mp4'\n" for name in TASKS))
    dest = out / "b2_z1_mujoco.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "concat",
            "-i",
            str(manifest),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(dest),
        ],
        check=True,
    )
    print(dest)
