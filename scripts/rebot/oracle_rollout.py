#!/usr/bin/env python3
"""Scripted (no-VLM) pick-and-place on the simulated reBot bench.

Drives the SAME session + interpreter the VLM rollout uses (core.launch.make_session /
make_controller with configs/robot_rebot_ft.yaml), but picks each token with a geometric
oracle that knows where the cube and the target are. It checks the plumbing -- tokens,
heading frame, IK, refusals, gripper, cube attach/detach -- before any model is involved.

    .venv/bin/python scripts/rebot/oracle_rollout.py [--save-frames DIR]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.config import load_yaml  # noqa: E402
from core.launch import make_controller, make_session, resolve_z_floor_name  # noqa: E402
from core.rebot.sim_world import CUBE_M, TABLE_TOP_M  # noqa: E402

TOL_M = 0.011


def heading_frame(pose: np.ndarray) -> np.ndarray:
    """Rows: forward, left, up -- the wrist motion frame of the interpreter."""
    from scipy.spatial.transform import Rotation as R

    x = R.from_quat(pose[3:]).as_matrix()[:, 0]
    fwd = np.array([x[0], x[1], 0.0])
    fwd /= np.linalg.norm(fwd)
    left = np.array([-fwd[1], fwd[0], 0.0])
    return np.vstack([fwd, left, [0.0, 0.0, 1.0]])


def toward(pose: np.ndarray, goal: np.ndarray, axes: str = "xyz") -> str | None:
    err = heading_frame(pose) @ (goal - pose[:3])
    names = {0: ("MV_FWD", "MV_BACK"), 1: ("MV_LEFT", "MV_RIGHT"), 2: ("MV_UP", "MV_DOWN")}
    best = None
    for i, axis in enumerate("xyz"):
        if axis in axes and abs(err[i]) > TOL_M and (best is None or abs(err[i]) > abs(err[best])):
            best = i
    return None if best is None else names[best][0 if err[best] > 0 else 1]


class PickPlaceOracle:
    """One instance per episode; decide from the current measured pose and cube."""

    def __init__(self, target_xy):
        self.target = np.array([*target_xy, 0.0])
        self.phase = "approach"

    def decide(self, pose: np.ndarray, cube: np.ndarray) -> str:
        token = None
        if self.phase == "approach":
            token = toward(pose, cube + [0, 0, 0.05], "xy") or toward(pose, cube + [0, 0, 0.05], "z")
            self.phase = "descend" if token is None else self.phase
        if self.phase == "descend":
            token = toward(pose, cube + [0, 0, 0.002], "z") or "GRASP"
            if token == "GRASP":
                self.phase, self.lift_to = "lift", cube + [0, 0, 0.06]
        elif self.phase == "lift":
            token = toward(pose, self.lift_to, "z")
            self.phase = "carry" if token is None else self.phase
        if self.phase == "carry":
            token = toward(pose, self.target + [0, 0, 0.075], "xy")
            self.phase = "lower" if token is None else self.phase
        if self.phase == "lower":
            token = toward(pose, self.target + [0, 0, TABLE_TOP_M + CUBE_M + 0.012], "z") or "RELEASE"
            if token == "RELEASE":
                self.phase = "done"
        elif self.phase == "done":
            token = "DONE"
        return token


def main() -> int:
    cli = argparse.ArgumentParser()
    cli.add_argument("--robot-config", default=str(ROOT / "configs/robot_rebot_ft.yaml"))
    cli.add_argument("--save-frames", default=None)
    cli.add_argument("--max-steps", type=int, default=80)
    a = cli.parse_args()
    cfg = load_yaml(a.robot_config)
    primitives = load_yaml(str(ROOT / cfg["primitives_config"]))
    args = argparse.Namespace(mock_robot=True, mock_cameras=True, no_z_floor=False, z_floor_m=None,
                              z_floor=False, z_floor_name=None, robot_config=a.robot_config)
    resolve_z_floor_name(cfg, args)
    session = make_session(cfg, args, "rebot").connect()
    out = Path(a.save_frames) if a.save_frames else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    try:
        ctl = make_controller(cfg, primitives, session, args, "rebot")
        ctl.sync_from_robot()
        world = session.world
        oracle = PickPlaceOracle(world.cfg.target_xy)
        t0 = time.monotonic()
        for step in range(a.max_steps):
            pose = np.asarray(session.robot.get_ee_pose(), float)
            cube = world.state()["cube_pos"]
            token = oracle.decide(pose, cube)
            r = ctl.step(token)
            s = world.state()
            print(f"{step:02d} {oracle.phase:8s} {token:8s} tcp={np.round(np.asarray(session.robot.get_ee_pose())[:3] * 1000).astype(int).tolist()} "
                  f"cube={np.round(s['cube_pos'] * 1000).astype(int).tolist()} held={s['held']}"
                  + (f"  note: {r.note}" if r.note else ""))
            if out:
                import cv2
                obs = session.get_observation()
                cv2.imwrite(str(out / f"{step:02d}_front.png"), obs["agentview"][:, :, ::-1])
                cv2.imwrite(str(out / f"{step:02d}_wrist.png"), obs["wrist"][:, :, ::-1])
            if token == "DONE":
                break
        ok = world.cube_on_target()
        print(f"\nresult: cube on target = {ok}  ({step + 1} steps, {time.monotonic() - t0:.0f} s)")
        return 0 if ok else 1
    finally:
        session.close()


if __name__ == "__main__":
    sys.exit(main())
