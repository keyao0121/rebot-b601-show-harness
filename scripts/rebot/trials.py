#!/usr/bin/env python3
"""Repeated real-robot trials of the agent mode, judged by the operator.

Each trial: the script draws a placement (seeded, so the series is reproducible), the
operator lays the object and the receptacle out, then ``scripts/run_real.py`` runs one
rollout (it does its own preflight and asks for ENABLE every time). Afterwards the
operator judges the outcome on site -- the model's own DONE is not the verdict -- and
names the failure type. Every trial is appended to ``trials.jsonl`` with the rollout's
summary and token usage; the running tally is printed after each one.

    .venv/bin/python scripts/rebot/trials.py --name block_plate \\
        --task "Pick up the blue cube and place it on the white plate" --trials 10
    .venv/bin/python scripts/rebot/trials.py --name block_plate --disable recovery ...

``--disable`` writes a copy of the robot config with that plugin off into the series
directory (plugin ablation); the series directory is rollouts/trials/<name>[-no_<p>...].
Re-running the same series continues it: trial numbers and placements carry on.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.config import load_yaml  # noqa: E402

# Placement grid for the operator, base frame of the arm (x forward from the base centre,
# y to the arm's own left), inside the region the sim demos sampled (x 0.24-0.40,
# |y| <= 0.16). Object and receptacle go to different cells at least MIN_GAP_M apart.
GRID_X_M = (0.26, 0.32, 0.38)
GRID_Y_M = (0.12, 0.0, -0.12)
MIN_GAP_M = 0.12

FAILURES = {
    "1": "hardware",       # motor dropout / SDK fault / camera error
    "2": "localisation",   # never got over the object, or the wrong way
    "3": "grasp",          # closed on nothing, or the object slipped out
    "4": "place",          # carried it but released off the receptacle
    "5": "timeout",        # step cap reached
    "6": "other",
}


def placement(seed: int, trial: int) -> dict:
    rng = np.random.default_rng([seed, trial])
    cells = [(x, y) for x in GRID_X_M for y in GRID_Y_M]
    while True:
        a, b = rng.choice(len(cells), size=2, replace=False)
        if np.hypot(*np.subtract(cells[a], cells[b])) >= MIN_GAP_M:
            return {"object_xy_m": list(cells[a]), "receptacle_xy_m": list(cells[b])}


def describe(xy: list) -> str:
    x, y = xy
    side = "正中" if y == 0 else f"偏手臂{'左' if y > 0 else '右'}侧 {abs(y) * 100:.0f} cm"
    return f"底座中心正前方 {x * 100:.0f} cm、{side}"


def ask(prompt: str, allowed: tuple[str, ...] | None = None) -> str:
    while True:
        answer = input(prompt).strip()
        if allowed is None or answer in allowed:
            return answer
        print(f"  请输入 {' / '.join(allowed)}")


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--name", required=True, help="series name, e.g. block_plate")
    cli.add_argument("--task", required=True, help="task sentence given to the model")
    cli.add_argument("--trials", type=int, default=10, help="trials to run in this sitting")
    cli.add_argument("--robot-config", default=str(ROOT / "configs/robot_rebot.yaml"))
    cli.add_argument("--disable", action="append", default=[], help="plugin to turn off (ablation)")
    cli.add_argument("--max-steps", type=int, default=None, help="default: the config's max_steps")
    cli.add_argument("--seed", type=int, default=20261128)
    cli.add_argument("--mock-robot", action="store_true", help="simulated arm, real cameras (rehearsal)")
    a = cli.parse_args()

    series = a.name + "".join(f"-no_{p}" for p in sorted(a.disable)) + ("-mock" if a.mock_robot else "")
    out = ROOT / "rollouts" / "trials" / series
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = Path(a.robot_config)
    if a.disable:
        cfg = load_yaml(str(cfg_path))
        for p in a.disable:
            if p not in cfg["plugins"]:
                cli.error(f"unknown plugin {p}; known: {sorted(cfg['plugins'])}")
            cfg["plugins"][p] = False
        cfg_path = out / "robot_config.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    log = out / "trials.jsonl"
    done = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    print(f"系列 {series}：已有 {len(done)} 次，本次最多再跑 {a.trials} 次。记录：{log}")

    target = len(done) + a.trials
    while len(done) < target:
        trial = len(done)
        place = placement(a.seed, trial)
        print(f"\n━━━ 第 {trial + 1} 次 ━━━")
        print(f"  物体放在：{describe(place['object_xy_m'])}")
        print(f"  容器放在：{describe(place['receptacle_xy_m'])}")
        if ask("摆好后按 Enter 开始，q + Enter 结束本轮：").lower() == "q":
            break
        cmd = [sys.executable, str(ROOT / "scripts/run_real.py"), "--robot-config", str(cfg_path),
               "--no-show", "--task", a.task, "--log-dir", str(out / "runs")]
        if a.max_steps:
            cmd += ["--max-steps", str(a.max_steps)]
        if a.mock_robot:
            cmd.append("--mock-robot")
        # Read per trial: the rollout subprocess runs the code on disk now, which can change
        # while this script waits (2026-11-28: a fix landed mid-series).
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip()
        if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "core", "interpreters", "plugins",
                           "scripts", "configs", "prompts"], cwd=ROOT).returncode:
            commit += "+uncommitted"
        started = time.time()
        code = subprocess.run(cmd, cwd=ROOT).returncode
        runs = [p.parent for p in (out / "runs").rglob("metadata.json") if p.stat().st_mtime >= started - 1]
        run_dir = max(runs, key=lambda p: p.stat().st_mtime) if runs else None

        def read(name: str) -> dict:
            f = run_dir / name if run_dir else None
            return json.loads(f.read_text()) if f and f.exists() else {}

        if run_dir is None and ask(
                "\n  这次没有进入试验（未使能，或使能/起始阶段就出错）。手臂动过吗？"
                "y = 计为一次硬件故障 / n = 不计入，同一摆放重来：", ("y", "n")) == "n":
            continue
        summary, usage = read("summary.json"), read("vlm_usage.json")
        print(f"\n  程序结果：{summary.get('end_reason', '无 summary（运行中途报错）')}，退出码 {code}")
        ok = run_dir is not None and ask("现场判定：物体是否已经在容器里/上，且夹爪已松开？y / n：", ("y", "n")) == "y"
        failure = None if ok else "hardware" if run_dir is None else None
        if not ok and failure is None:
            failure = FAILURES[ask("失败类型 1 硬件掉线/故障  2 没对准物体  3 没抓住/掉落  4 放偏  5 超步数  6 其他：",
                                   tuple(FAILURES))]
        rec = {"trial": trial, "time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(started)),
               "success": ok, "failure": failure, "note": ask("备注（可空）："),
               "model_end_reason": summary.get("end_reason"), "model_success": summary.get("success"),
               "steps": summary.get("steps"), "exit_code": code, "duration_s": round(time.time() - started),
               "usage": usage, "placement": place, "seed": a.seed, "task": a.task,
               "disabled_plugins": sorted(a.disable), "robot_config": str(cfg_path), "commit": commit,
               "run_dir": str(run_dir) if run_dir else None}
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        done.append(rec)
        wins = sum(r["success"] for r in done)
        hw = sum(r["failure"] == "hardware" for r in done)
        print(f"  累计 {wins}/{len(done)} 成功（其中硬件故障 {hw} 次）")
        if code not in (0, 2):
            print("  这次运行报错退出：先检查手臂和电源，把手臂放回桌面起始姿势再继续。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
