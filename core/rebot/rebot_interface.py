"""reBot robot object for Show-Harness (the duck type of interpreters/README.md).

    get_ee_pose() -> [x, y, z, qx, qy, qz, qw]     grasp centre, base frame, metres
    get_gripper_position() -> [width_m]
    control_gripper(close: bool)
    update_desired_ee_pose(pose7)
    get_joint_positions() -> motor radians (6)

The reBot SDK only takes joint position targets and must be fed continuously, so this
class runs its own 100 Hz streaming thread (the project's keyboard teleop scheme):

* ``update_desired_ee_pose`` solves IK once and sets a joint GOAL; nothing moves yet.
* every tick the COMMAND walks toward the goal at ``arm_deg_s`` (all arm joints arrive
  together), never more than ``lead_deg`` ahead of the MEASURED angle (bounds how hard
  the arm can push into the table or an object) and never outside the motor limits.
* an unreachable or out-of-bounds target is REFUSED: the goal stays where it was, the
  reason is kept in ``last_note`` and the call returns normally. The rollout goes on and
  the interpreter re-syncs its setpoint (see ReBotAtomicController).
* nothing here ever disables the motors. On a backend error the thread keeps holding the
  last command and raises ``fault``; disabling is the operator's decision, outside.

Gripper: motor angle 0 = closed, negative = open. Closing streams toward the close angle
with the jaw's own lead limit, so the squeeze stays below the SDK's 1 N*m protection
(teleop: 26 deg lead at Kp 2 = 0.91 N*m).

Two backends share this class: ``SimBackend`` (first-order follower driving a
:class:`core.rebot.sim_world.SimWorld`) and ``core.rebot.real_backend.RealBackend`` (the
reBot SDK over the USB-CAN adapter).

Gravity sag: the real arm sits several degrees below its command (J3 6.5 deg at the begin
pose on 2026-11-27, which left the fingers 6 cm low). Once the command has arrived, a
bounded integral bias (``sag_gain``, at most ``sag_max_deg`` per joint and never more than
``lead_deg`` ahead of the measurement) is added to what is SENT, so the measured angles
converge on the goal. "Settled" also accepts an arrived command whose arm has stopped
moving, for the residual that the bias limits leave.

A backend that has lost the motors (``backend.dead``, e.g. the SDK disabled them after a
feedback timeout) is no longer sent anything.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

import numpy as np
from scipy.spatial.transform import Rotation as R

from core.rebot.kinematics import ReBotKinematics, jaw_width_m


def _heading(rot: np.ndarray) -> float:
    """Yaw of the approach axis (end_link +X) projected on the table."""
    return float(np.arctan2(rot[1, 0], rot[0, 0]))


class Backend(Protocol):
    def read(self) -> np.ndarray: ...            # 7 measured motor angles (rad)
    def send(self, target: np.ndarray) -> None: ...  # 7 motor targets (rad)
    def close(self) -> None: ...


@dataclass
class ReBotMotionConfig:
    period_s: float = 0.01
    arm_deg_s: float = 10.0
    gripper_deg_s: float = 40.0
    lead_deg: tuple = (4.0, 8.0, 10.0, 8.0, 4.0, 4.0, 26.0)
    jaw_limits_deg: tuple = (-200.0, 0.0)
    open_jaw_deg: float = -200.0
    close_jaw_deg: float = 0.0
    # Workspace box for the grasp centre (base frame, metres). Targets outside are refused.
    workspace_min: tuple = (0.14, -0.26, 0.0)
    workspace_max: tuple = (0.50, 0.26, 0.25)
    # Minimum grasp-centre height above the base origin (table top is +8.3 mm).
    z_min_m: float = 0.012
    # Yaw follows the base rotation (J1): the wrist keeps its pitch/roll while the
    # heading turns toward the target. Without this, lateral moves need J5/J6 yaw, which
    # the narrow motor limits do not allow.
    yaw_follows_base: bool = True
    ori_flex_deg: float = 15.0
    # Settled = every arm joint within this of its command. 1.5 deg (about 6-8 mm at the
    # hand) reported steps before the arm got there on 2026-11-27; 0.3 deg is ~1.5 mm.
    settle_tol_deg: float = 0.3
    # Sag compensation: bias rate (1/s, per unit of goal - measured) and per-joint bound.
    sag_gain: float = 2.0
    sag_max_deg: tuple = (2.0, 8.0, 10.0, 8.0, 4.0, 4.0)
    # Settled also when the command has arrived and every measured joint has moved less
    # than still_eps_deg over still_s (gravity sag keeps the real arm off its command).
    still_s: float = 0.3
    still_eps_deg: float = 0.1


@dataclass
class _State:
    measured: np.ndarray
    command: np.ndarray
    goal: np.ndarray
    fault: Optional[str] = None
    sent: Optional[np.ndarray] = None
    note: str = ""
    refused: int = 0
    ticks: int = 0
    log: list = field(default_factory=list)


# A start pose may sit this far outside a motor limit (J3 resting on the table read +0.1 deg
# against its 0 deg limit, 2026-11-27); the first command brings it back inside.
START_SLACK_DEG = 0.5


class ReBotRobot:
    def __init__(self, backend: Backend, config: Optional[ReBotMotionConfig] = None,
                 kinematics: Optional[ReBotKinematics] = None, verbose: bool = True) -> None:
        self.backend = backend
        self.cfg = config or ReBotMotionConfig()
        self.kin = kinematics or ReBotKinematics()
        self._kin_ik = ReBotKinematics(limits_deg=np.degrees(self.kin.limits))
        self.verbose = verbose
        q = np.asarray(backend.read(), float)
        self._limits = np.vstack([
            np.concatenate([self.kin.limits[0], [np.radians(self.cfg.jaw_limits_deg[0])]]),
            np.concatenate([self.kin.limits[1], [np.radians(self.cfg.jaw_limits_deg[1])]]),
        ])
        slack = np.radians(START_SLACK_DEG)
        bad = [i + 1 for i in range(7) if not self._limits[0, i] - slack <= q[i] <= self._limits[1, i] + slack]
        if bad:
            raise RuntimeError(
                f"reBot start pose outside the motor limits on joint(s) {bad}: "
                f"{np.degrees(q).round(1).tolist()} deg. Nothing commanded.")
        self._s = _State(measured=q.copy(), command=q.copy(), goal=q.copy())
        start_pos, start_rot = self.kin.fk(q[:6])
        self._heading_offset = _heading(start_rot) - np.arctan2(start_pos[1], start_pos[0])
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="rebot-stream", daemon=True)
        self._thread.start()

    # -- streaming thread ------------------------------------------------------------
    def _run(self) -> None:
        cfg = self.cfg
        lead = np.radians(np.asarray(cfg.lead_deg, float))
        sag_max = np.radians(np.asarray(cfg.sag_max_deg, float))
        bias = np.zeros(7)
        arm_rate, jaw_rate = np.radians(cfg.arm_deg_s), np.radians(cfg.gripper_deg_s)
        last = time.monotonic()
        while not self._stop.is_set():
            began = time.monotonic()
            dt = min(began - last, 0.1)
            last = began
            try:
                measured = np.asarray(self.backend.read(), float)
                with self._lock:
                    s = self._s
                    s.measured = measured
                    cmd, goal = s.command.copy(), s.goal.copy()
                if s.fault is None:
                    delta = goal - cmd
                    step = np.zeros(7)
                    far = np.abs(delta[:6]).max()
                    if far > 1e-9:  # arm joints move together, the farthest at arm_rate
                        step[:6] = delta[:6] * min(1.0, arm_rate * dt / far)
                    step[6] = np.clip(delta[6], -jaw_rate * dt, jaw_rate * dt)
                    new = cmd + step
                    # a moving command may lead the measurement by at most `lead`;
                    # a command already beyond that may only come back
                    high = np.maximum(cmd, np.minimum(self._limits[1], measured + lead))
                    low = np.minimum(cmd, np.maximum(self._limits[0], measured - lead))
                    new = np.where(step > 0, np.minimum(new, high), np.where(step < 0, np.maximum(new, low), cmd))
                    cmd = new
                    if np.abs(goal[:6] - cmd[:6]).max() < 1e-4:   # arrived: integrate the sag
                        bias[:6] = np.clip(bias[:6] + cfg.sag_gain * dt * (goal[:6] - measured[:6]),
                                           -sag_max, sag_max)
                    sent = np.clip(cmd + bias, measured - lead, measured + lead)
                    sent = np.clip(sent, self._limits[0], self._limits[1])
                    sent[6] = cmd[6]
                else:
                    sent = cmd + bias
                if not getattr(self.backend, "dead", False):
                    self.backend.send(sent)
                with self._lock:
                    self._s.command = cmd
                    self._s.sent = sent
                    self._s.ticks += 1
            except Exception as exc:  # noqa: BLE001 -- hold, never disable
                with self._lock:
                    if self._s.fault is None:
                        self._s.fault = f"{type(exc).__name__}: {exc}"
                        if getattr(self.backend, "dead", False):
                            print(f"[rebot] FAULT, motors lost, nothing more is sent: {self._s.fault}")
                        else:
                            print(f"[rebot] FAULT, holding last command: {self._s.fault}")
            time.sleep(max(0.0, cfg.period_s - (time.monotonic() - began)))

    # -- duck type ------------------------------------------------------------------
    def _snapshot(self) -> _State:
        with self._lock:
            s = self._s
            return _State(s.measured.copy(), s.command.copy(), s.goal.copy(), s.fault,
                          None if s.sent is None else s.sent.copy(), s.note, s.refused, s.ticks)

    def get_joint_positions(self) -> np.ndarray:
        return self._snapshot().measured[:6]

    def get_ee_pose(self) -> np.ndarray:
        return self.kin.pose7(self._snapshot().measured[:6])

    def get_gripper_position(self) -> np.ndarray:
        return np.array([jaw_width_m(self._snapshot().measured[6])])

    def control_gripper(self, close: bool) -> None:
        self._check_fault()
        jaw = np.radians(self.cfg.close_jaw_deg if close else self.cfg.open_jaw_deg)
        with self._lock:
            self._s.goal[6] = jaw

    def update_desired_ee_pose(self, pose: np.ndarray) -> None:
        self._check_fault()
        pose = np.asarray(pose, float)
        pos, rot = pose[:3], R.from_quat(pose[3:7]).as_matrix()
        cfg = self.cfg
        reason = ""
        lo, hi = np.asarray(cfg.workspace_min), np.asarray(cfg.workspace_max)
        if np.any(pos < lo) or np.any(pos > hi):
            reason = f"target {np.round(pos * 1000).tolist()} mm outside the workspace box"
        elif pos[2] < cfg.z_min_m:
            reason = f"target height {pos[2] * 1000:.0f} mm below z_min {cfg.z_min_m * 1000:.0f} mm"
        snap = self._snapshot()
        if not reason:
            if cfg.yaw_follows_base:
                # Replace the requested heading by the bearing of the target (plus the
                # heading-vs-bearing offset the arm had at start); pitch/roll are kept.
                want = np.arctan2(pos[1], pos[0]) + self._heading_offset
                rot = R.from_euler("z", want - _heading(rot)).as_matrix() @ rot
            res = self._kin_ik.ik(pos, rot, snap.goal[:6], ori_flex_rad=np.radians(cfg.ori_flex_deg))
            if res.ok:
                with self._lock:
                    self._s.goal[:6] = res.q
                    self._s.note = ""
                return
            reason = res.reason
        with self._lock:
            self._s.note = reason
            self._s.refused += 1
        if self.verbose:
            print(f"[rebot] refused setpoint: {reason}; holding")

    # -- extras used by the reBot interpreter ----------------------------------------
    @property
    def last_note(self) -> str:
        return self._snapshot().note

    @property
    def fault(self) -> Optional[str]:
        return self._snapshot().fault

    def _check_fault(self) -> None:
        f = self.fault
        if f:
            raise RuntimeError(f"reBot backend fault ({f}); the arm is holding. Stop the rollout.")

    def goal_pose(self) -> np.ndarray:
        """FK of the joint goal (what the arm is heading to, after any yaw-follow)."""
        return self.kin.pose7(self._snapshot().goal[:6])

    def is_settled(self) -> bool:
        s = self._snapshot()
        tol = np.radians(self.cfg.settle_tol_deg)
        return bool(np.abs(s.goal[:6] - s.command[:6]).max() < 1e-4
                    and np.abs(s.command[:6] - s.measured[:6]).max() < tol)

    def wait_settled(self, timeout_s: float = 10.0) -> bool:
        """Block until the command has reached the goal and the arm is there or at rest."""
        cfg = self.cfg
        deadline = time.monotonic() + timeout_s
        ref, ref_t = None, None
        while time.monotonic() < deadline:
            if self.fault:
                return False
            if self.is_settled():
                return True
            s = self._snapshot()
            now = time.monotonic()
            if np.abs(s.goal[:6] - s.command[:6]).max() >= 1e-4:
                ref = None                      # still streaming toward the goal
            elif ref is None or np.abs(s.measured[:6] - ref).max() > np.radians(cfg.still_eps_deg):
                ref, ref_t = s.measured[:6].copy(), now
            elif now - ref_t >= cfg.still_s:
                return True                     # arrived command, arm at rest (sag)
            time.sleep(0.02)
        return False

    def move_joints(self, q7: np.ndarray) -> None:
        """Set a joint goal directly (no IK, no workspace box): session parking only.
        The goal must lie inside the motor limits; it streams like any other goal."""
        self._check_fault()
        q = np.asarray(q7, float)
        if q.shape != (7,) or not np.all(np.isfinite(q)):
            raise ValueError(f"move_joints needs 7 finite motor angles, got {q}")
        if np.any(q < self._limits[0] - 1e-6) or np.any(q > self._limits[1] + 1e-6):
            raise ValueError(f"move_joints target outside the motor limits: {np.degrees(q).round(1).tolist()} deg")
        with self._lock:
            self._s.goal = q.copy()

    def wait_jaw_still(self, timeout_s: float = 8.0, still_s: float = 0.3,
                       eps_deg: float = 0.5) -> bool:
        """Block until the jaw has reached its goal or stopped on an object (or its end stop).

        A still jaw only counts as stopped once its command has stopped too: arrived at the
        goal, or pinned ``lead`` ahead of the measurement. Right after a command the motor
        has not moved yet, and that early stillness once ended go_begin with the jaw still
        shut (2026-11-27)."""
        deadline = time.monotonic() + timeout_s
        last = self._snapshot().measured[6]
        still_since = None
        jaw_lead = np.radians(self.cfg.lead_deg[6])
        time.sleep(0.1)
        while time.monotonic() < deadline:
            s = self._snapshot()
            if s.fault:
                return False
            arrived = abs(s.goal[6] - s.command[6]) < 1e-4
            if arrived and abs(s.command[6] - s.measured[6]) < np.radians(eps_deg):
                return True
            pinned = abs(s.command[6] - s.measured[6]) >= jaw_lead - np.radians(1.0)
            now = time.monotonic()
            if (arrived or pinned) and abs(s.measured[6] - last) < np.radians(eps_deg) * 0.1:
                still_since = still_since or now
                if now - still_since >= still_s:
                    return True     # blocked (holding something)
            else:
                still_since = None
            last = s.measured[6]
            time.sleep(0.02)
        return False

    def hold_here(self) -> None:
        """Drop any pending goal: the arm stops where it is now."""
        with self._lock:
            self._s.goal = self._s.command.copy()

    def close(self) -> None:
        """Stop streaming. Does NOT disable the motors (the real backend decides)."""
        self._stop.set()
        self._thread.join(timeout=1.0)
        self.backend.close()


class SimBackend:
    """First-order follower. ``world`` (optional) may block the jaw on a held object."""

    def __init__(self, start_motor_rad: np.ndarray, world: Any = None, alpha: float = 0.35) -> None:
        self.q = np.asarray(start_motor_rad, float).copy()
        self.world = world
        self.alpha = alpha
        self._lock = threading.Lock()

    def read(self) -> np.ndarray:
        with self._lock:
            return self.q.copy()

    def send(self, target: np.ndarray) -> None:
        with self._lock:
            q = self.q + self.alpha * (np.asarray(target, float) - self.q)
            if self.world is not None:
                q = self.world.on_tick(q)
            self.q = q

    def close(self) -> None:
        pass
