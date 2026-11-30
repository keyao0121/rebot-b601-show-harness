"""Kinematic MuJoCo stand-in for the reBot bench: table, a 2 cm blue cube, a red target
square, a wrist camera and a side camera. For dry-running the Show-Harness loop (VLM ->
token -> interpreter -> robot backend -> images) before the real arm.

Not a physics simulation. The arm follows its commands exactly (SimBackend), and the
cube is either resting on the table or rigidly attached to the grasp centre:

* it attaches when the jaw closes to the cube's width while the cube sits between the
  finger pads (a box around the grasp centre in the end_link frame); the jaw then stops
  at the cube's width, like the real 2 cm cube which halts the jaw near -52 deg;
* it detaches when the jaw opens past the cube's width again, and drops straight down
  onto the table top.

Camera placements copy the bench roughly: wrist camera about (-91, 2, 46) mm in the
end_link frame looking 28 deg down toward the fingertips (rough, failed hand-eye fit);
side camera on a stand about 0.45 m from the work area (the Astra moves between sessions
on the real bench, so its pose here is only typical).
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Optional

import mujoco
import numpy as np

from core.rebot.kinematics import MODEL_DIR, TCP_OFFSET_M, ReBotKinematics, jaw_motor_rad, jaw_width_m

TABLE_TOP_M = 0.0083
CUBE_M = 0.02


@dataclass
class SimWorldConfig:
    cube_xy: tuple = (0.34, 0.06)
    target_xy: tuple = (0.30, -0.10)
    target_size_m: float = 0.06
    wrist_fovy_deg: float = 27.0
    front_fovy_deg: float = 39.0
    front_pos: tuple = (0.30, -0.46, 0.36)
    front_lookat: tuple = (0.32, 0.0, 0.02)
    width: int = 640
    height: int = 360


def _look_axes(pos: np.ndarray, lookat: np.ndarray, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    f = np.asarray(lookat, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    x = np.cross(f, up)
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    return np.concatenate([x, y])


def _wrist_axes(down_deg: float = 28.0) -> np.ndarray:
    a = np.radians(down_deg)
    forward = np.array([np.cos(a), 0.0, -np.sin(a)])   # end_link frame
    up = np.array([np.sin(a), 0.0, np.cos(a)])
    x = np.cross(forward, up)
    return np.concatenate([x, up])


class SimWorld:
    def __init__(self, config: Optional[SimWorldConfig] = None) -> None:
        self.cfg = cfg = config or SimWorldConfig()
        spec = mujoco.MjSpec.from_file(str(MODEL_DIR / "scene.xml"))
        world = spec.worldbody
        table = world.add_geom()
        table.name, table.type = "table", mujoco.mjtGeom.mjGEOM_BOX
        table.size = [0.30, 0.40, 0.004]
        table.pos = [0.30, 0.0, TABLE_TOP_M - 0.004]
        table.rgba = [0.72, 0.62, 0.48, 1]
        target = world.add_geom()
        target.name, target.type = "target", mujoco.mjtGeom.mjGEOM_BOX
        half = cfg.target_size_m / 2
        target.size = [half, half, 0.0006]
        target.pos = [cfg.target_xy[0], cfg.target_xy[1], TABLE_TOP_M + 0.0006]
        target.rgba = [0.85, 0.12, 0.12, 1]
        target.contype = target.conaffinity = 0
        cube_body = world.add_body()
        cube_body.name, cube_body.mocap = "cube", True
        cube_body.pos = [cfg.cube_xy[0], cfg.cube_xy[1], TABLE_TOP_M + CUBE_M / 2]
        cube = cube_body.add_geom()
        cube.name, cube.type = "cube_geom", mujoco.mjtGeom.mjGEOM_BOX
        cube.size = [CUBE_M / 2] * 3
        cube.rgba = [0.10, 0.25, 0.85, 1]
        cube.contype = cube.conaffinity = 0
        front = world.add_camera()
        front.name = "front"
        front.pos = list(cfg.front_pos)
        front.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
        front.alt.xyaxes = _look_axes(np.array(cfg.front_pos), np.array(cfg.front_lookat)).tolist()
        front.fovy = cfg.front_fovy_deg
        end = spec.body("end_link")
        wrist = end.add_camera()
        wrist.name = "wrist"
        wrist.pos = [-0.091, 0.002, 0.046]
        wrist.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
        wrist.alt.xyaxes = _wrist_axes().tolist()
        wrist.fovy = cfg.wrist_fovy_deg
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.cube_mocap = self.model.body("cube").mocapid[0]
        self.kin = ReBotKinematics()          # used from the robot thread
        self._render_kin = ReBotKinematics()  # used from the caller's thread
        self._lock = threading.Lock()
        self.cube_pos = np.array([cfg.cube_xy[0], cfg.cube_xy[1], TABLE_TOP_M + CUBE_M / 2])
        self.attached_offset: Optional[np.ndarray] = None   # cube centre in end_link frame, from TCP
        self.jaw_stop = jaw_motor_rad(CUBE_M)
        self._renderer: Optional[mujoco.Renderer] = None

    # -- robot thread --------------------------------------------------------------
    def on_tick(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, float).copy()
        pos, rot = self.kin.fk(q[:6])
        width = jaw_width_m(q[6])
        with self._lock:
            if self.attached_offset is None:
                rel = rot.T @ (self.cube_pos - pos)
                between = abs(rel[0]) < 0.015 and abs(rel[1]) < 0.012 and abs(rel[2]) < 0.015
                if between and width <= CUBE_M + 1e-4:
                    self.attached_offset = rel
            if self.attached_offset is not None:
                if width > CUBE_M + 0.004:
                    drop = self.cube_pos.copy()
                    drop[2] = TABLE_TOP_M + CUBE_M / 2
                    self.cube_pos = drop
                    self.attached_offset = None
                else:
                    q[6] = min(q[6], self.jaw_stop)  # jaw blocked by the cube
                    self.cube_pos = pos + rot @ self.attached_offset
        return q

    # -- caller thread -------------------------------------------------------------
    def state(self) -> dict:
        with self._lock:
            return {"cube_pos": self.cube_pos.copy(), "held": self.attached_offset is not None}

    def cube_on_target(self) -> bool:
        s = self.state()
        half = self.cfg.target_size_m / 2
        dx, dy = s["cube_pos"][:2] - np.asarray(self.cfg.target_xy)
        return (not s["held"]) and abs(dx) < half and abs(dy) < half

    def render(self, q_motor7: np.ndarray, camera: str) -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, self.cfg.height, self.cfg.width)
        d = self.data
        d.qpos[:6] = self._render_kin.motor_to_model(q_motor7[:6])
        half = jaw_width_m(q_motor7[6]) / 2
        d.qpos[6], d.qpos[7] = half, -half
        d.mocap_pos[self.cube_mocap] = self.state()["cube_pos"]
        mujoco.mj_forward(self.model, d)
        self._renderer.update_scene(d, camera=camera)
        return self._renderer.render().copy()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


__all__ = ["SimWorld", "SimWorldConfig", "TABLE_TOP_M", "CUBE_M", "TCP_OFFSET_M"]
