"""Real reBot B601-DM backend: the Box2AI SDK (Mac copy from the cAP teleop) behind the
``Backend`` protocol of :mod:`core.rebot.rebot_interface`.

Two stages, the same as the project's keyboard teleop:

* :func:`preflight` opens the serial port read-only (status queries, no control frames),
  checks the adapter's identity and that every motor is disabled, inside the limits and
  resting on the table. Nothing is enabled.
* :func:`enable_arm` constructs the SDK's ``ReBot``, which switches the seven motors to
  MIT mode and ENABLES them. Only call it after the operator has confirmed.

``RealBackend`` itself never disables. The SDK does disable on its own when motor
feedback times out or a value is not finite (arm drops); the backend only lengthens the
SDK's feedback wait (``feedback_grace_s``) so a short bus dropout is ridden through
with the motors holding their last target. Ordinary disabling is the session's job, after parking on the
table (:meth:`core.rebot.rebot_session.ReBotSession.close`).
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from core.rebot.kinematics import ReBotKinematics
from core.rebot.rebot_interface import START_SLACK_DEG

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class ReBotRealConfig:
    port: str = "/dev/CONFIGURE_REBOT_PORT"
    adapter_serial: str = "CONFIGURE_ADAPTER_SERIAL"
    # Folders holding ReBot_SDK.py / Motor_CAN.py and rebot_sdk.py (the read-only
    # feedback helper); put on sys.path before importing.
    sdk_dirs: tuple = ()
    sdk_log_dir: str = str(ROOT / "rollouts" / "rebot_sdk_logs")
    # Start/park checks: grasp centre at most this high above the base origin counts as
    # "on the table" (table top +8.3 mm; the teleop rest pose reads ~8.5 mm).
    on_table_max_z_m: float = 0.05
    # Parking is accepted when J2 and J3 are within this of the rest pose (teleop exit gate).
    park_near_deg: float = 20.0
    # How long ReBot_Control may wait for missing motor feedback (re-querying every 50 ms,
    # sending no new command, so the motors hold their last target) before the SDK gives
    # up and disables. The SDK default 0.2 s disabled -- and dropped -- the arm on bus
    # dropouts of unknown length (2026-11-27, five times).
    feedback_grace_s: float = 1.0


def _import_sdk(sdk_dirs: Sequence[str]) -> None:
    for folder in sdk_dirs:
        folder = str(Path(folder).expanduser())
        if not Path(folder).is_dir():
            raise FileNotFoundError(f"reBot SDK folder not found: {folder}")
        if folder not in sys.path:
            sys.path.append(folder)


def port_holders(port: str) -> list[str]:
    """PIDs that have the serial port open (both the cu. and tty. names)."""
    found: list[str] = []
    for name in (port, port.replace("/cu.", "/tty.")):
        out = subprocess.run(["lsof", "-t", name], capture_output=True, text=True, timeout=10)
        found += out.stdout.split()
    return found


@dataclass
class Preflight:
    motor_rad: np.ndarray       # 7 measured motor angles
    status: list                # per-motor status nibble (0 = disabled)
    problem: Optional[str]      # None when it is fine to enable


def start_problem(kin: ReBotKinematics, q: np.ndarray, status: Sequence[int],
                  jaw_limits_rad: tuple, on_table_max_z_m: float) -> Optional[str]:
    """Why the arm must NOT be enabled from this pose, or None."""
    if any(status):
        return ("有电机不是失能状态（可能有别的程序在控制），未使能。"
                "若手臂悬空，先托住再断电。")
    q = np.asarray(q, float)
    lo = np.concatenate([kin.limits[0], [jaw_limits_rad[0]]])
    hi = np.concatenate([kin.limits[1], [jaw_limits_rad[1]]])
    slack = np.radians(START_SLACK_DEG)
    bad = [i + 1 for i in range(7) if not lo[i] - slack <= q[i] <= hi[i] + slack]
    if bad:
        return f"第 {bad} 轴不在本次范围内：{np.degrees(q).round(1).tolist()} deg，未使能。"
    z = float(kin.fk(q[:6])[0][2])
    if z > on_table_max_z_m:
        return (f"手臂不在桌面上（夹爪中心估算高 {z * 1000:.0f} mm，"
                f"上限 {on_table_max_z_m * 1000:.0f} mm），未使能。")
    return None


def preflight(cfg: ReBotRealConfig, kin: ReBotKinematics, jaw_limits_rad: tuple) -> Preflight:
    """Read the seven motors without enabling them."""
    _import_sdk(cfg.sdk_dirs)
    if not Path(cfg.port).exists():
        raise FileNotFoundError(f"reBot serial port {cfg.port} not found: is the USB-CAN adapter plugged in?")
    holders = port_holders(cfg.port)
    if holders:
        raise RuntimeError(f"reBot serial port busy (PID {', '.join(holders)}); nothing enabled.")
    from rebot_sdk import open_feedback  # noqa: PLC0415 -- lives in the cAP SDK folder

    with open_feedback(cfg.port, serial_number=cfg.adapter_serial) as reader:
        frames = reader.read_all()
    q = np.radians([f.motor_deg for f in frames])
    status = [f.status_nibble for f in frames]
    return Preflight(q, status, start_problem(kin, q, status, jaw_limits_rad, cfg.on_table_max_z_m))


def enable_arm(cfg: ReBotRealConfig) -> Any:
    """Construct the SDK arm. THIS ENABLES THE MOTORS."""
    _import_sdk(cfg.sdk_dirs)
    Path(cfg.sdk_log_dir).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("REBOT_LOG_DIR", cfg.sdk_log_dir)
    from ReBot_SDK import ReBot  # noqa: PLC0415

    return ReBot(driver_port=cfg.port, arm_type="rebot_b601_dm", side="right")


class RealBackend:
    """``read``/``send`` for the streaming thread (one thread only).

    ``ReBot_Control`` reads the feedback itself before sending, so ``read`` returns the
    angles from the previous tick's exchange (10 ms old), as the teleop loop does.
    """

    def __init__(self, arm: Any, feedback_grace_s: float = 0.2) -> None:
        self.arm = arm
        # True once ReBot_Control has raised: the SDK disables the motors itself on a
        # feedback timeout or a non-finite value, so nothing must be sent after that.
        self.dead = False
        # Feedback waits longer than the SDK's own 0.2 s: (monotonic time, seconds).
        self.slow_feedback: list[tuple[float, float]] = []
        sdk_update = arm.update_motors_status

        def update_motors_status(wait_timeout_s: float = feedback_grace_s) -> None:
            t = time.monotonic()
            try:
                sdk_update(wait_timeout_s=wait_timeout_s)
            finally:
                waited = time.monotonic() - t
                if waited > 0.2:
                    self.slow_feedback.append((t, waited))
                    print(f"[rebot] motor feedback late: waited {waited * 1000:.0f} ms")

        arm.update_motors_status = update_motors_status   # ReBot_Control calls it per tick
        arm.update_motors_status()
        self._q = np.asarray(arm.motors_pose, float).copy()

    def read(self) -> np.ndarray:
        return self._q.copy()

    def send(self, target: np.ndarray) -> None:
        target = np.asarray(target, float)
        if target.shape != (7,) or not np.all(np.isfinite(target)):
            raise ValueError(f"reBot target must be 7 finite angles, got {target}")
        if self.dead:
            return
        try:
            self.arm.ReBot_Control([float(v) for v in target])
        except Exception:
            self.dead = True
            raise
        self._q = np.asarray(self.arm.motors_pose, float).copy()

    def close(self) -> None:
        pass  # no disable here: the session parks first, then disables


def disable_arm(arm: Any) -> None:
    try:
        arm.ReBot_Disable()
    finally:
        arm.MotorController.serial_.close()


__all__ = ["ReBotRealConfig", "Preflight", "RealBackend", "preflight", "enable_arm",
           "disable_arm", "start_problem", "port_holders"]
