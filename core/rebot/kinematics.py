"""reBot B601-DM kinematics on the official MuJoCo model.

Angles at this boundary are MOTOR angles (radians), the values the arm reports and
accepts. The model angle differs: ``model = motor + PRIOR + CORRECTION`` where PRIOR is
the J2 mounting offset (-30 deg) and CORRECTION the provisional zero-offset fit of
2026-11-26 (d2..d5, see third_party/rebot_b601_dm/FK_CORRECTION_PROVISIONAL_20261126.json).
The fit's J2 compliance term (deg per N*m of gravity torque) is NOT applied: it depends
on the load and is small at the speeds used here. Treat every pose as approximate (a few
millimetres) until the calibration is accepted.

The TCP is the grasp centre: 17 mm along the end_link +X (approach) axis, the same point
the project's keyboard teleop used for its height and reach checks.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "third_party" / "rebot_b601_dm"
ROBOT_XML = MODEL_DIR / "reBot_B601_DM.xml"
CORRECTION_JSON = MODEL_DIR / "FK_CORRECTION_PROVISIONAL_20261126.json"

PRIOR_OFFSET_DEG = np.array([0.0, -30.0, 0.0, 0.0, 0.0, 0.0])
TCP_OFFSET_M = 0.017              # grasp centre along end_link +X
FINGER_TRAVEL_M = 0.05            # per finger, model joint range
JAW_MOTOR_DEG_FULL = 270.0        # motor degrees for FINGER_TRAVEL_M (linear estimate)

# Motor-angle limits (deg) the teleop used for the A->B task. Conservative on purpose:
# J5/J6 are narrow, so large wrist re-orientations are refused rather than attempted.
DEFAULT_ARM_LIMITS_DEG = np.array([[-30.0, -90.0, -80.0, -60.0, -20.0, -25.0],
                                   [60.0, 0.0, 0.0, 50.0, 20.0, 25.0]])


def load_correction_deg(path: Path = CORRECTION_JSON) -> np.ndarray:
    """Zero offsets d1..d6 (deg) from the provisional fit; J1 and J6 are fixed at 0."""
    params = json.loads(Path(path).read_text())["params"]
    return np.array([0.0, params["d2"], params["d3"], params["d4"], params["d5"], 0.0])


def jaw_width_m(jaw_motor_rad: float) -> float:
    """Distance between the fingers from the jaw motor angle (0 = closed, negative = open)."""
    per_finger = -np.degrees(jaw_motor_rad) / JAW_MOTOR_DEG_FULL * FINGER_TRAVEL_M
    return float(2.0 * np.clip(per_finger, 0.0, FINGER_TRAVEL_M))


def jaw_motor_rad(width_m: float) -> float:
    per_finger = np.clip(width_m / 2.0, 0.0, FINGER_TRAVEL_M)
    return float(np.radians(-per_finger / FINGER_TRAVEL_M * JAW_MOTOR_DEG_FULL))


@dataclass
class IKResult:
    q: np.ndarray            # motor radians, 6
    pos_err_m: float
    ori_err_rad: float
    ok: bool
    reason: str = ""


class ReBotKinematics:
    """FK/IK for the six arm joints. Not thread-safe: give each thread its own instance."""

    def __init__(
        self,
        correction_deg: Optional[np.ndarray] = None,
        use_correction: bool = True,
        limits_deg: Optional[np.ndarray] = None,
        xml_path: Path = ROBOT_XML,
    ) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.end = self.model.body("end_link").id
        if correction_deg is None:
            correction_deg = load_correction_deg() if use_correction else np.zeros(6)
        self.offset_rad = np.radians(PRIOR_OFFSET_DEG + np.asarray(correction_deg, float))
        lim = DEFAULT_ARM_LIMITS_DEG if limits_deg is None else np.asarray(limits_deg, float)
        self.limits = np.radians(lim)
        self._jacp = np.zeros((3, self.model.nv))
        self._jacr = np.zeros((3, self.model.nv))

    # -- angle maps -------------------------------------------------------------
    def motor_to_model(self, q_motor: np.ndarray) -> np.ndarray:
        return np.asarray(q_motor, float)[:6] + self.offset_rad

    def model_to_motor(self, q_model: np.ndarray) -> np.ndarray:
        return np.asarray(q_model, float)[:6] - self.offset_rad

    # -- forward ------------------------------------------------------------------
    def _set(self, q_motor: np.ndarray, jaw_m: float = 0.0) -> None:
        d = self.data
        d.qpos[:] = 0.0
        d.qpos[:6] = self.motor_to_model(q_motor)
        d.qpos[6], d.qpos[7] = jaw_m / 2.0, -jaw_m / 2.0
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)

    def fk(self, q_motor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Grasp-centre position (m, base frame) and end_link rotation matrix."""
        self._set(q_motor)
        rot = self.data.xmat[self.end].reshape(3, 3).copy()
        pos = self.data.xpos[self.end] + TCP_OFFSET_M * rot[:, 0]
        return pos.copy(), rot

    def pose7(self, q_motor: np.ndarray) -> np.ndarray:
        pos, rot = self.fk(q_motor)
        return np.concatenate([pos, R.from_matrix(rot).as_quat()])

    def within_limits(self, q_motor: np.ndarray, tol_rad: float = 1e-6) -> bool:
        q = np.asarray(q_motor, float)[:6]
        return bool(np.all(q >= self.limits[0] - tol_rad) and np.all(q <= self.limits[1] + tol_rad))

    # -- inverse --------------------------------------------------------------------
    def ik(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        seed_motor: np.ndarray,
        ori_weight_m: float = 0.05,
        ori_flex_rad: float = np.radians(15.0),
        pos_tol_m: float = 0.002,
        max_iter: int = 200,
        damping: float = 1e-3,
    ) -> IKResult:
        """Damped least squares, joints clamped to the motor limits every iteration.

        Position is the hard goal; orientation is weighted by ``ori_weight_m`` (metres per
        radian) so it may bend when the exact orientation is out of reach. A solution is
        accepted only if the position error is within ``pos_tol_m`` and the orientation
        stays within ``ori_flex_rad`` of the target.
        """
        target_pos = np.asarray(target_pos, float)
        target_rot = np.asarray(target_rot, float)
        q = np.clip(np.asarray(seed_motor, float)[:6], self.limits[0], self.limits[1])
        w = np.array([1.0, 1.0, 1.0, ori_weight_m, ori_weight_m, ori_weight_m])
        pos_err = ori_err = np.inf
        for _ in range(max_iter):
            self._set(q)
            rot = self.data.xmat[self.end].reshape(3, 3)
            tcp = self.data.xpos[self.end] + TCP_OFFSET_M * rot[:, 0]
            e_pos = target_pos - tcp
            e_ori = R.from_matrix(target_rot @ rot.T).as_rotvec()
            pos_err, ori_err = float(np.linalg.norm(e_pos)), float(np.linalg.norm(e_ori))
            if pos_err < pos_tol_m * 0.25 and ori_err < np.radians(0.5):
                break
            mujoco.mj_jac(self.model, self.data, self._jacp, self._jacr, tcp, self.end)
            J = np.vstack([self._jacp[:, :6], self._jacr[:, :6]]) * w[:, None]
            e = np.concatenate([e_pos, e_ori]) * w
            # Active set: a joint pinned at a limit and pushed further out is dropped from
            # the solve, so the others take over instead of the solver stalling there.
            free = np.ones(6, dtype=bool)
            dq = np.zeros(6)
            for _ in range(6):
                Jf = J[:, free]
                dq = np.zeros(6)
                dq[free] = Jf.T @ np.linalg.solve(Jf @ Jf.T + damping * np.eye(6), e)
                out = free & (((q + dq) < self.limits[0]) | ((q + dq) > self.limits[1]))
                if not out.any() or out.sum() == free.sum():
                    break
                free &= ~out
            dq = np.clip(dq, -0.1, 0.1)
            q_new = np.clip(q + dq, self.limits[0], self.limits[1])
            if np.allclose(q_new, q, atol=1e-9):
                break
            q = q_new
        self._set(q)
        rot = self.data.xmat[self.end].reshape(3, 3)
        tcp = self.data.xpos[self.end] + TCP_OFFSET_M * rot[:, 0]
        pos_err = float(np.linalg.norm(target_pos - tcp))
        ori_err = float(R.from_matrix(target_rot @ rot.T).magnitude())
        if pos_err > pos_tol_m:
            return IKResult(q, pos_err, ori_err, False, f"unreachable: {pos_err * 1000:.1f} mm short")
        if ori_err > ori_flex_rad:
            return IKResult(q, pos_err, ori_err, False,
                            f"needs {np.degrees(ori_err):.0f} deg of wrist tilt (budget "
                            f"{np.degrees(ori_flex_rad):.0f})")
        return IKResult(q, pos_err, ori_err, True)
