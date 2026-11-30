#!/usr/bin/env python3
"""Close and open the jaw N times with the arm resting on the table: does the bus drop?

Both feedback timeouts of 2026-11-27 came within ~0.5 s of the jaw starting to open after
an empty close. Here the six arm joints only hold the rest pose on the table, so a fault
(the SDK disables everything) drops nothing. Writes jaw_cycle_check.json with each
cycle's jaw angles and the fault, if any, and (with cameras) the wrist frame at each
closed and open end, to see that the fingers actually follow the motor.

    .venv/bin/python scripts/rebot/jaw_cycle_check.py --real [--cycles 10] [--no-cameras]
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
from core.launch import make_session, resolve_z_floor_name  # noqa: E402
from core.rebot.rebot_session import ask_operator  # noqa: E402


def main() -> int:
    cli = argparse.ArgumentParser()
    cli.add_argument("--robot-config", default=str(ROOT / "configs/robot_rebot_ft.yaml"))
    cli.add_argument("--real", action="store_true", help="real arm (asks for ENABLE)")
    cli.add_argument("--cycles", type=int, default=10)
    cli.add_argument("--no-cameras", action="store_true", help="leave both cameras closed")
    cli.add_argument("--out", default=None)
    a = cli.parse_args()
    cfg = load_yaml(a.robot_config)
    args = argparse.Namespace(mock_robot=not a.real, mock_cameras=not a.real or a.no_cameras,
                              no_z_floor=False, z_floor_m=None, z_floor=False, z_floor_name=None,
                              robot_config=a.robot_config)
    resolve_z_floor_name(cfg, args)
    out = Path(a.out) if a.out else ROOT / "rollouts" / "rebot_jaw_cycle" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    session = make_session(cfg, args, "rebot").connect()
    robot, records = session.robot, []
    try:
        if not a.real:
            session.park()                         # the sim arm starts at the begin pose
        if not session.parked():
            raise RuntimeError("the arm is not resting on the table; not moving the jaw")
        if a.real and ask_operator(f"{a.cycles} 次夹爪开合，手臂保持在桌面。Enter 开始，q 退出：").strip().lower() == "q":
            return 0
        for i in range(1, a.cycles + 1):
            rec = {"cycle": i}
            for name, close in (("close", True), ("open", False)):
                t = time.monotonic()
                robot.control_gripper(close)
                robot.wait_jaw_still(10.0)
                time.sleep(0.5)                    # dwell: the faults came just after a reversal
                rec[f"{name}_jaw_deg"] = round(float(np.degrees(robot._snapshot().measured[6])), 1)
                rec[f"{name}_s"] = round(time.monotonic() - t, 2)
                if not args.mock_cameras:
                    # The motor angle alone missed fingers that no longer followed it
                    # (2026-11-28: read 68 mm open while the wrist view showed ~2 cm).
                    import cv2  # noqa: PLC0415
                    cv2.imwrite(str(out / f"{i:02d}_{name}_wrist.png"), session.get_observation()["wrist"][:, :, ::-1])
                if robot.fault:
                    rec["fault"] = f"during {name}: {robot.fault}"
                    break
            records.append(rec)
            print(rec)
            if robot.fault:
                break
    finally:
        session.close()
        summary = {"real": a.real, "cameras": not args.mock_cameras, "cycles_done": len(records),
                   "fault": next((r["fault"] for r in records if "fault" in r), None), "records": records}
        (out / "jaw_cycle_check.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"saved {out}  fault: {summary['fault']}")
    return 1 if summary["fault"] else 0


if __name__ == "__main__":
    sys.exit(main())
