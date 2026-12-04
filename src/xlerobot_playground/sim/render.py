"""Record the juggle simulation: head camera, external view, both wrist cameras, in one mp4 through ffmpeg."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import mujoco
import numpy as np

from xlerobot_playground.sim.juggle import ARMS, CONTROL_HZ, JuggleSim

os.environ.setdefault("MUJOCO_GL", "egl")

HEAD = (640, 360)
WRIST = (640, 480)
TILE = (640, 360)
"""Every view is scaled to this tile; the mosaic is 2 x 2 tiles."""


def _resize_nn(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    w, h = size
    ys = (np.arange(h) * img.shape[0] / h).astype(int)
    xs = (np.arange(w) * img.shape[1] / w).astype(int)
    return img[ys][:, xs]


def _external_camera(model: mujoco.MjModel) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.25, 0.0, 1.0]
    cam.distance = 1.3
    cam.azimuth = 150
    cam.elevation = -12
    return cam


def mosaic(sim: JuggleSim, head: mujoco.Renderer, wrist: mujoco.Renderer, external: mujoco.MjvCamera) -> np.ndarray:
    """Top: head camera and the external view. Bottom: left and right wrist cameras."""
    d = sim.data
    head.update_scene(d, camera="head")
    top_left = _resize_nn(head.render(), TILE)
    wrist.update_scene(d, camera=external)
    top_right = _resize_nn(wrist.render(), TILE)
    tiles = []
    for arm in ARMS:
        wrist.update_scene(d, camera=f"{arm}_wrist")
        tiles.append(_resize_nn(wrist.render(), TILE))
    return np.vstack([np.hstack([top_left, top_right]), np.hstack(tiles)])


def record(sim: JuggleSim, path: str | Path, seconds: float, fps: float = CONTROL_HZ, crf: int = 28) -> dict:
    """Run `sim` for `seconds`, writing one mosaic frame per control tick; returns the run summary."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is needed to write the video")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    head = mujoco.Renderer(sim.model, HEAD[1], HEAD[0])
    wrist = mujoco.Renderer(sim.model, WRIST[1], WRIST[0])
    external = _external_camera(sim.model)
    w, h = 2 * TILE[0], 2 * TILE[1]
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "medium", str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        summary = sim.run(seconds, on_tick=lambda s: proc.stdin.write(mosaic(s, head, wrist, external).tobytes()))
    finally:
        proc.stdin.close()
        proc.wait()
        head.close()
        wrist.close()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed with {proc.returncode}")
    return summary


def snapshot(sim: JuggleSim, path: str | Path) -> None:
    """One mosaic frame as PNG (no extra dependency: a minimal encoder)."""
    import struct
    import zlib

    head = mujoco.Renderer(sim.model, HEAD[1], HEAD[0])
    wrist = mujoco.Renderer(sim.model, WRIST[1], WRIST[0])
    try:
        img = mosaic(sim, head, wrist, _external_camera(sim.model))
    finally:
        head.close()
        wrist.close()
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    Path(path).write_bytes(png)
