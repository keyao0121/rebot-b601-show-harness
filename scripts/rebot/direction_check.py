#!/usr/bin/env python3
"""One step of each token, measured: do MV_* move the grasp centre the way the prompt says?

Drives the interpreter directly (tokens as EXECUTED, i.e. after any execution_token_swap of
the VLM backend). From the begin pose it runs MV_UP, MV_DOWN, MV_LEFT, MV_RIGHT, MV_FWD,
MV_BACK, GRASP, RELEASE and reports the measured displacement in the wrist heading frame
(forward = approach axis on the table, left, up). Each move is PASS when its own axis
carries at least half the step with the right sign. Frames of both cameras before and after
every token are saved, to check the image orientation by eye.

    .venv/bin/python scripts/rebot/direction_check.py                  # sim arm + sim cameras
    .venv/bin/python scripts/rebot/direction_check.py --real           # real arm + real cameras

With --real the session does its read-only preflight and asks for ENABLE; before every
token the operator presses Enter (q + Enter stops, the arm then parks and disables).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.config import load_yaml  # noqa: E402
from core.launch import make_controller, make_session, resolve_z_floor_name  # noqa: E402
from core.rebot.rebot_session import ask_operator  # noqa: E402
from scripts.rebot.oracle_rollout import heading_frame  # noqa: E402

EXPECT = {"MV_FWD": (0, 1), "MV_BACK": (0, -1), "MV_LEFT": (1, 1), "MV_RIGHT": (1, -1),
          "MV_UP": (2, 1), "MV_DOWN": (2, -1)}
SEQUENCE = ("MV_UP", "MV_DOWN", "MV_LEFT", "MV_RIGHT", "MV_FWD", "MV_BACK", "GRASP", "RELEASE")


def main() -> int:
    cli = argparse.ArgumentParser()
    cli.add_argument("--robot-config", default=str(ROOT / "configs/robot_rebot_ft.yaml"))
    cli.add_argument("--real", action="store_true", help="real arm and cameras (asks for ENABLE)")
    cli.add_argument("--out", default=None, help="output dir (default rollouts/rebot_direction_check/<time>)")
    a = cli.parse_args()
    cfg = load_yaml(a.robot_config)
    primitives = load_yaml(str(ROOT / cfg["primitives_config"]))
    args = argparse.Namespace(mock_robot=not a.real, mock_cameras=not a.real, no_z_floor=False,
                              z_floor_m=None, z_floor=False, z_floor_name=None,
                              robot_config=a.robot_config)
    resolve_z_floor_name(cfg, args)
    out = Path(a.out) if a.out else ROOT / "rollouts" / "rebot_direction_check" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    import cv2  # noqa: PLC0415

    session = make_session(cfg, args, "rebot").connect()
    records, failed = [], 0
    try:
        session.go_begin()
        ctl = make_controller(cfg, primitives, session, args, "rebot")
        ctl.sync_from_robot()
        step_m = float(cfg.get("fine_step_m", 0.02))

        def save(tag: str) -> None:
            obs = session.get_observation()
            for view in ("agentview", "wrist"):
                cv2.imwrite(str(out / f"{tag}_{view}.png"), obs[view][:, :, ::-1])

        save("00_begin")
        for i, token in enumerate(SEQUENCE, start=1):
            if a.real and ask_operator(f"[{token}] Enter = run, q = stop: ").strip().lower() == "q":
                break
            before = np.asarray(session.robot.get_ee_pose(), float)
            jaw_before = float(session.robot.get_gripper_position()[0])
            r = ctl.step(token)
            after = np.asarray(session.robot.get_ee_pose(), float)
            d = heading_frame(before) @ (after[:3] - before[:3])
            rec = {"token": token, "delta_fwd_left_up_mm": (d * 1000).round(1).tolist(),
                   "jaw_mm": [round(jaw_before * 1000, 1),
                              round(float(session.robot.get_gripper_position()[0]) * 1000, 1)],
                   "note": r.note or ""}
            if token in EXPECT:
                axis, sign = EXPECT[token]
                rec["pass"] = bool(sign * d[axis] >= 0.5 * step_m)
                failed += not rec["pass"]
            records.append(rec)
            print(f"{token:8s} fwd/left/up mm = {rec['delta_fwd_left_up_mm']}  jaw mm = {rec['jaw_mm']}"
                  + (f"  {'PASS' if rec['pass'] else 'FAIL'}" if "pass" in rec else "")
                  + (f"  note: {rec['note']}" if rec["note"] else ""))
            save(f"{i:02d}_{token}")
            if session.robot.fault:
                print(f"stopping: {session.robot.fault}")
                break
    finally:
        session.close()
        (out / "direction_check.json").write_text(json.dumps(
            {"real": a.real, "config": a.robot_config, "records": records}, indent=2, ensure_ascii=False))
        print(f"saved {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
