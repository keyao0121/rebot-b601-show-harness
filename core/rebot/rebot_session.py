"""reBot session: the robot object plus the two camera views, same contract as
core.piper.piper_session.PiperSession (``connect`` / ``close`` / ``get_observation`` and a
``robot`` attribute the interpreter drives), plus ``go_begin`` for the runner.

Robot and cameras are chosen independently:

* ``use_mock_robot``: the simulated bench (:mod:`core.rebot.sim_world`), else the real arm
  through :mod:`core.rebot.real_backend`.
* ``use_mock_cameras``: MuJoCo renders of the bench, else the USB wrist camera and the
  Astra colour stream (:mod:`core.rebot.cameras`). Real cameras with the mock robot is a
  camera check: the images do not follow the simulated arm.

Real arm, in order (the cAP keyboard-teleop procedure):

1. read-only preflight: adapter identity, port free, motors disabled, inside the limits,
   resting on the table -- otherwise refuse with nothing enabled;
2. open the cameras (a failure here also leaves the arm disabled);
3. print the bench conditions and require the operator to type ENABLE;
4. enable, start the 100 Hz stream holding the measured pose.

``close`` parks first: up to the begin height, over the rest position, down onto the
table, then disables -- only if the measured pose is back on the table. If parking fails
the arm keeps holding and the operator chooses: RETRY, or DROP (disable; the arm falls).
"""
from __future__ import annotations

import os
import subprocess
import sys
import termios
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from scipy.spatial.transform import Rotation as R

from core.franka import camera_utils
from core.rebot.cameras import ReBotCameraConfig, ReBotCameras
from core.rebot.kinematics import ReBotKinematics
from core.rebot.real_backend import (ReBotRealConfig, RealBackend, disable_arm, enable_arm,
                                     preflight)
from core.rebot.rebot_interface import ReBotMotionConfig, ReBotRobot, SimBackend
from core.rebot.sim_world import SimWorld, SimWorldConfig

# Teleop rest pose on the table (motor deg), and the begin pose 8 cm above it that the
# sim starts from: same wrist pitch, fingers open.
REST_MOTOR_DEG = (1.7595, -8.9941, -0.1639, -0.2732, 0.0109, -0.6229, -3.3769)
BEGIN_LIFT_M = 0.08
OPEN_JAW_DEG = -200.0
# After go_begin opens the hand the fingers must be at least this far apart (bench open
# reads 68.5 mm). 2026-11-28: the jaw stuck at 21 mm, the run started anyway, the prompt
# said the gripper was closed and the model carried "the cube" without ever grasping.
BEGIN_MIN_JAW_OPEN_M = 0.06
WAYPOINT_M = 0.01          # Cartesian step between IK waypoints for begin / park moves
BEGIN_TOL_M = 0.015        # measured grasp centre must end this close to the begin pose
PARK_APPROACH_M = 0.03     # last IK waypoint above the rest pose; the rest is a joint move

BENCH_CONDITIONS = (
    "现场条件：手臂放在桌面的起始姿势上；手、线缆和杂物离开运动范围；"
    "电源开关在操作者手边（急停用电源开关，Ctrl-C 不会让手臂停住）；"
    "两台相机已固定，Astra 不在手臂运动范围内。\n"
    "使能后断电、掉线或 SDK 报错时手臂会失能下落。"
)


@dataclass
class ReBotSessionConfig:
    use_mock_robot: bool = True
    use_mock_cameras: bool = True
    observation_resolution: int = 256
    begin_lift_m: float = BEGIN_LIFT_M
    motion: ReBotMotionConfig = field(default_factory=ReBotMotionConfig)
    world: SimWorldConfig = field(default_factory=SimWorldConfig)
    real: ReBotRealConfig = field(default_factory=ReBotRealConfig)
    cameras: ReBotCameraConfig = field(default_factory=ReBotCameraConfig)
    move_timeout_s: float = 20.0
    verbose: bool = True


def begin_pose_motor(lift_m: float = BEGIN_LIFT_M) -> np.ndarray:
    kin = ReBotKinematics()
    rest = np.radians(REST_MOTOR_DEG[:6])
    pos, rot = kin.fk(rest)
    res = kin.ik(pos + [0.0, 0.0, lift_m], rot, rest)
    if not res.ok:
        raise RuntimeError(f"begin pose not reachable: {res.reason}")
    return np.concatenate([res.q, [np.radians(OPEN_JAW_DEG)]])


def ask_operator(prompt: str) -> str:
    """input() with any keystrokes typed earlier discarded, so a stray Enter pressed
    during the previous step cannot answer this question."""
    try:
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except (termios.error, OSError, ValueError):
        pass
    return input(prompt)


def _segment(a: np.ndarray, b: np.ndarray, step_m: float = WAYPOINT_M) -> list[np.ndarray]:
    n = max(1, int(np.ceil(np.linalg.norm(b - a) / step_m)))
    return [a + (b - a) * (i / n) for i in range(1, n + 1)]


class ReBotSession:
    def __init__(self, config: Optional[ReBotSessionConfig] = None, ask=ask_operator) -> None:
        self.config = config or ReBotSessionConfig()
        self.robot: Optional[ReBotRobot] = None
        self.world: Optional[SimWorld] = None
        self.cameras: Optional[ReBotCameras] = None
        self.arm: Any = None              # SDK object, real arm only
        self._ask = ask
        self._awake: Optional[subprocess.Popen] = None
        self._connected = False
        self._kin = ReBotKinematics()
        self._begin = begin_pose_motor(self.config.begin_lift_m)

    def _log(self, msg: str) -> None:
        if self.config.verbose:
            print(msg)

    # -- connect ---------------------------------------------------------------------
    def connect(self) -> "ReBotSession":
        cfg = self.config
        if cfg.use_mock_robot or cfg.use_mock_cameras:
            self.world = SimWorld(cfg.world)
        try:
            if cfg.use_mock_robot:
                if not cfg.use_mock_cameras:
                    self._open_cameras()
                self.robot = ReBotRobot(SimBackend(self._begin, world=self.world), cfg.motion,
                                        verbose=cfg.verbose)
                self._log(f"[session] reBot SIM arm: cube {cfg.world.cube_xy} -> target {cfg.world.target_xy}")
            else:
                self._connect_real()
        except Exception:
            self._release()
            raise
        self._connected = True
        return self

    def _open_cameras(self) -> None:
        self.cameras = ReBotCameras(self.config.cameras).open()
        self._log("[session] cameras open: " + ", ".join(
            f"{n} {c.width}x{c.height}" for n, c in self.cameras.specs.items()))

    def _connect_real(self) -> None:
        cfg = self.config
        if not sys.stdin.isatty():
            raise RuntimeError("reBot real arm: start from a terminal (the operator must type ENABLE).")
        jaw = tuple(np.radians(cfg.motion.jaw_limits_deg))
        pre = preflight(cfg.real, self._kin, jaw)
        self._log(f"[session] preflight motor deg: {np.degrees(pre.motor_rad).round(1).tolist()}")
        if pre.problem:
            raise RuntimeError(pre.problem)
        if not cfg.use_mock_cameras:
            self._open_cameras()           # before enabling: a camera failure enables nothing
        print(BENCH_CONDITIONS)
        if self._ask("输入 ENABLE 使能七路，其他任何输入取消：").strip() != "ENABLE":
            raise RuntimeError("operator cancelled; nothing enabled")
        self.arm = enable_arm(cfg.real)
        try:
            self.robot = ReBotRobot(RealBackend(self.arm, cfg.real.feedback_grace_s), cfg.motion, verbose=cfg.verbose)
        except Exception:
            disable_arm(self.arm)          # still resting on the table (preflight)
            self.arm = None
            raise
        try:                               # an idle-sleeping Mac would stop the stream
            self._awake = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
        except OSError:
            self._awake = None
        self._log("[session] reBot REAL arm enabled, holding the measured pose")

    # -- begin / park ------------------------------------------------------------------
    def _measured_q7(self) -> np.ndarray:
        return self.robot._snapshot().measured.copy()

    def _move_cartesian(self, path: list[np.ndarray], rot: np.ndarray) -> bool:
        """Stream through IK waypoints; False (and hold) at the first refusal."""
        for p in path:
            self.robot.update_desired_ee_pose(np.concatenate([p, R.from_matrix(rot).as_quat()]))
            if self.robot.last_note:
                self._log(f"[session] waypoint refused: {self.robot.last_note}")
                return False
            self.robot.wait_settled(self.config.move_timeout_s)
        return True

    def go_begin(self) -> None:
        """From wherever the arm is: rise to the begin height, move over, open the hand."""
        begin_pos, begin_rot = self._kin.fk(self._begin[:6])
        here = self._kin.fk(self._measured_q7()[:6])[0]
        high = np.array([here[0], here[1], max(here[2], begin_pos[2])])
        # A start on the table can sit below z_min (grasp centre at 2 mm, 2026-11-27), where
        # the first 1 cm waypoint was refused. Rise straight to the first point above z_min.
        z_min = self.robot.cfg.z_min_m
        rise = [p for p in _segment(here, high) if p[2] >= z_min] or [high]
        if not self._move_cartesian(rise + _segment(high, begin_pos), begin_rot):
            raise RuntimeError("go_begin: a waypoint was refused; the arm is holding")
        self.robot.move_joints(self._begin)
        self.robot.wait_settled(self.config.move_timeout_s)
        self.robot.wait_jaw_still(self.config.move_timeout_s)
        jaw = float(self.robot.get_gripper_position()[0])
        if jaw < BEGIN_MIN_JAW_OPEN_M:
            raise RuntimeError(f"go_begin: the gripper did not open (fingers {jaw * 1000:.0f} mm apart, "
                               f"need {BEGIN_MIN_JAW_OPEN_M * 1000:.0f} mm); check the jaw for a jam. "
                               "Not starting")
        reached = self._kin.fk(self._measured_q7()[:6])[0]
        off = float(np.linalg.norm(reached - begin_pos))
        if off > BEGIN_TOL_M:
            raise RuntimeError(f"go_begin: the arm stopped {off * 1000:.0f} mm from the begin pose "
                               f"(measured {np.round(reached * 1000).tolist()} mm); not starting")

    def park(self) -> bool:
        """Back onto the table at the rest pose. True if the measured pose is down there.
        An arm already resting on the table is left where it is (no lift-and-return)."""
        if self.parked():
            return True
        rest = np.radians(REST_MOTOR_DEG)
        rest_pos, rest_rot = self._kin.fk(rest[:6])
        begin_pos = self._kin.fk(self._begin[:6])[0]
        here = self._kin.fk(self._measured_q7()[:6])[0]
        high = np.array([here[0], here[1], max(here[2], begin_pos[2])])
        above = rest_pos + [0.0, 0.0, PARK_APPROACH_M]
        path = _segment(here, high) + _segment(high, begin_pos) + _segment(begin_pos, above)
        if self._move_cartesian(path, rest_rot):
            self.robot.move_joints(rest)
            self.robot.wait_settled(self.config.move_timeout_s)
        return self.parked()

    def parked(self) -> bool:
        q = self._measured_q7()
        near = np.abs(np.degrees(q - np.radians(REST_MOTOR_DEG)))[[1, 2]].max()
        z = float(self._kin.fk(q[:6])[0][2])
        return bool(near <= self.config.real.park_near_deg and z <= self.config.real.on_table_max_z_m)

    # -- close -----------------------------------------------------------------------
    def close(self) -> None:
        if self.arm is not None and self.robot is not None:
            self._close_real()
        elif self.robot is not None:
            self.robot.close()
        self._release()
        self._connected = False

    def _close_real(self) -> None:
        if getattr(self.robot.backend, "dead", False):
            # The SDK has already disabled the motors (it does so on a feedback timeout);
            # there is nothing to park with and nothing to ask.
            self.robot.close()
            try:
                disable_arm(self.arm)
            except Exception as exc:  # noqa: BLE001
                print(f"[session] disable after the SDK fault failed: {exc}")
            print(f"[session] SDK 已自行失能（{self.robot.fault}），手臂失去力矩，可能已落下。"
                  "请检查手臂，并把它放回桌面起始姿势后再使用。")
            self.arm = None
            return
        while True:
            ok = False
            try:
                ok = self.robot.fault is None and self.park()
            except Exception as exc:  # noqa: BLE001 -- decide below, never drop silently
                print(f"[session] parking failed: {exc}")
            if ok:
                self.robot.close()
                disable_arm(self.arm)
                print("[session] parked on the table; motors disabled.")
                self.arm = None
                return
            print("[session] 手臂没有回到桌面，仍在保持。")
            answer = self._ask("输入 RETRY 再回位一次；托住手臂后输入 DROP 失能（手臂会下落）：").strip().upper()
            if answer == "DROP":
                self.robot.close()
                disable_arm(self.arm)
                print("[session] DROP: motors disabled.")
                self.arm = None
                return

    def _release(self) -> None:
        if self.cameras is not None:
            self.cameras.close()
            self.cameras = None
        if self.world is not None:
            self.world.close()
            self.world = None
        if self._awake is not None:
            self._awake.terminate()
            self._awake.wait(timeout=2.0)
            self._awake = None

    def __enter__(self) -> "ReBotSession":
        return self.connect()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # -- observation -----------------------------------------------------------------
    def _fit(self, frame: np.ndarray) -> np.ndarray:
        res = self.config.observation_resolution
        if res:
            frame = camera_utils.resize_with_pad(frame, res, res)
        return np.ascontiguousarray(frame)

    def get_observation(self) -> dict[str, Any]:
        if not self._connected:
            raise RuntimeError("ReBotSession.get_observation called before connect()")
        q = self._measured_q7()
        if self.cameras is not None:
            frames = self.cameras.observe()
        else:
            frames = {"agentview": self.world.render(q, "front"), "wrist": self.world.render(q, "wrist")}
        return {
            "agentview": self._fit(frames["agentview"]),
            "wrist": self._fit(frames["wrist"]),
            "ee_pose": np.asarray(self.robot.get_ee_pose(), float),
            "gripper_width": float(self.robot.get_gripper_position()[0]),
        }
