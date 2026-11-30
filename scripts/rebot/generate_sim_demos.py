#!/usr/bin/env python3
"""Collect scripted reBot demonstrations and package the successful training split."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import multiprocessing
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.config import load_yaml
from core.launch import make_controller, make_session, resolve_z_floor_name
from core.record.episode_logger import EpisodeLogger
from scripts.rebot.oracle_rollout import PickPlaceOracle

TASK = "Pick up the blue cube and place it on the red square"
CONFIG = ROOT / "configs/robot_rebot_ft.yaml"
CONVERTER = ROOT / "train/data_preparation/rollouts_to_alpaca.py"
TEMPLATE = ROOT / "prompts/v3/mvtoken_generator_lite.txt"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def configure_rendering():
    """Use Apple's offline software context when accelerated CGL is unavailable."""
    if sys.platform != "darwin":
        return "mujoco default"
    import ctypes
    from mujoco.cgl import GLContext, cgl
    from mujoco.rendering.classic import gl_context

    if gl_context.GLContext is not GLContext:
        return gl_context.GLContext.__name__
    try:
        GLContext(640, 360).free()
        return "CGL accelerated"
    except cgl.CGLError:
        pass

    class AppleSoftwareContext(GLContext):
        def __init__(self, width, height):
            # kCGLPFARendererID, kCGLRendererGenericFloatID; RGBA8/depth24/stencil8.
            attributes = (ctypes.c_int * 11)(70, 0x20400, 8, 24, 11, 8, 12, 24, 13, 8, 0)
            self._pix = cgl.CGLPixelFormatObj()
            self._context = cgl.CGLContextObj()
            cgl.CGLChoosePixelFormat(attributes, ctypes.byref(self._pix),
                                     ctypes.byref(cgl.GLint()))
            cgl.CGLCreateContext(self._pix, 0, ctypes.byref(self._context))

    gl_context.GLContext = AppleSoftwareContext
    return AppleSoftwareContext.__name__


def placement(seed, attempt, used):
    rng = np.random.default_rng([seed, attempt])
    while True:
        cube, target = map(tuple, rng.uniform([0.24, -0.16], [0.40, 0.16], size=(2, 2)))
        if math.dist(cube, target) >= 0.08 and cube not in used and target not in used:
            used.update((cube, target))
            return cube, target


def collect_episode(root, seed, attempt, cube, target, cfg, primitives):
    stage = root / "_collecting" / f"attempt_{attempt:04d}"
    logger = EpisodeLogger(stage, task_id=0)
    cfg["robot"]["sim_world"].update(cube_xy=cube, target_xy=target)
    args = argparse.Namespace(mock_robot=True, mock_cameras=True, no_z_floor=False,
                              z_floor_m=None, z_floor=False, z_floor_name=None,
                              robot_config=str(CONFIG))
    resolve_z_floor_name(cfg, args)
    logger.write_metadata(dict(task_text=TASK, source="scripted_rebot_sim", seed=seed,
                               attempt=attempt, rng_entropy=[seed, attempt], cube_xy=cube,
                               target_xy=target, renderer=configure_rendering(),
                               image_timing="pre_action", prompt_version="v3"))
    reason = "step_limit"
    nsteps = 0
    success = False
    try:
        with (logger.run_dir / "controller.log").open("w", buffering=1) as log, \
                contextlib.redirect_stdout(log), make_session(cfg, args, "rebot") as session, \
                (logger.run_dir / "actions.jsonl").open("w", buffering=1) as actions:
            ctl = make_controller(cfg, primitives, session, args, "rebot")
            ctl.sync_from_robot()
            world = session.world
            policy = PickPlaceOracle(world.cfg.target_xy)
            for i in range(cfg["max_steps"]):
                obs = session.get_observation()
                before = world.state()
                token = policy.decide(obs["ee_pose"], before["cube_pos"])
                result = ctl.step(token)
                if result.token != token:
                    raise ValueError(f"Token changed during execution: {token} -> {result.token}")
                after = world.state()
                width = float(session.robot.get_gripper_position()[0])
                opened = width >= ctl.gripper_close_threshold_m
                row = dict(i=i, token=result.token, agentview=f"images/agentview/{i:04d}.png",
                           wrist=f"images/wrist/{i:04d}.png",
                           gripper_closed=bool(obs["gripper_width"] < ctl.gripper_close_threshold_m))
                record = dict(**row, act=result.token, stage=policy.phase,
                              pose_before=obs["ee_pose"], pose_after=result.post_pose,
                              intended_delta_m=result.intended_delta_m, before=before, after=after,
                              w=obs["gripper_width"], width_after=width,
                              grip="OPEN" if opened else "CLOSED", note=result.note)
                logger.log_step(i, obs["agentview"], obs["wrist"], record)
                actions.write(json.dumps(row) + "\n")
                nsteps += 1
                if token == "GRASP" and not after["held"]:
                    reason = "grasp_missed"
                    break
                if session.robot.last_note:
                    reason = "setpoint_refused"
                    break
                if token == "DONE":
                    reason = ("gripper_closed" if not opened else
                              "off_target" if not world.cube_on_target() else None)
                    break
            on_target = bool(world.cube_on_target())
            success = reason is None and on_target and opened
            summary = dict(success=success, failure_reason=reason, steps=nsteps,
                           final_cube_pos=world.state()["cube_pos"], cube_on_target=on_target,
                           gripper_open=opened, final_gripper_width=width,
                           gripper_open_threshold=ctl.gripper_close_threshold_m,
                           final_held=world.state()["held"], last_note=result.note)
            logger.write_summary(summary)
    except Exception as exc:
        logger.write_summary(dict(success=False, failure_reason="execution_error",
                                  error=repr(exc), steps=nsteps))
        raise
    finally:
        logger.close(success, fps=2)
    return logger.run_dir, reason, nsteps


def package_training(root):
    """Use the stock converter; bind its synthetic DONE to the recorded terminal observation."""
    train = root / "train" / "pick_place"
    output = root / "rollouts.json"
    cmd = [sys.executable, str(CONVERTER), str(train), "--version", "v3",
           "--task", TASK, "--output", str(output)]
    converted = subprocess.run(cmd, check=True, capture_output=True, text=True)
    (root / "conversion.log").write_text(converted.stdout + converted.stderr)
    samples = json.loads(output.read_text())
    template = TEMPLATE.read_text()
    idx = 0
    for episode in sorted(train.glob("rollout_*")):
        rows = read_rows(episode / "actions.jsonl")
        if [row["token"] for row in rows[-2:]] != ["RELEASE", "DONE"]:
            raise ValueError(f"{episode}: expected release followed by recorded DONE")
        history = []
        for row in rows:
            sample = samples[idx]
            expected = "<image><image>" + template.format(
                task=TASK, recent_moves=", ".join(history[-5:][::-1]) or "none")
            token = row["token"]
            if (sample["output"], sample["instruction"], sample["input"]) != (token, expected, ""):
                raise ValueError(f"Converted text or token mismatch at {episode}/{row['i']}")
            source = rows[-2] if token == "DONE" else row
            if sample["images"] != [str(episode / source[k]) for k in ("agentview", "wrist")]:
                raise ValueError(f"Unexpected converter frame at sample {idx}")
            paths = [episode / row[k] for k in ("agentview", "wrist")]
            if not all(p.is_file() for p in paths):
                raise FileNotFoundError(paths)
            sample["images"] = [str(p.relative_to(root)) for p in paths]
            if token.startswith("MV_"):
                history.append(token)
            idx += 1
    if idx != len(samples):
        raise ValueError(f"Matched {idx} recorded steps to {len(samples)} samples")
    tmp = root / "rollouts.tmp"
    write_json(tmp, samples)
    tmp.replace(output)
    return idx


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=ROOT / "data/rebot_sim" / date.today().isoformat())
    cli.add_argument("--seed", type=int, default=20261126)
    cli.add_argument("--train", type=int, default=50)
    cli.add_argument("--eval", type=int, default=10)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    if min(args.train, args.workers) < 1 or min(args.seed, args.eval) < 0:
        cli.error("invalid count or seed")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    cfg = load_yaml(CONFIG)
    cfg.setdefault("vlm", {})["execution_token_swap"] = []
    primitives = load_yaml(ROOT / cfg["primitives_config"])
    sources = [CONFIG, ROOT / cfg["primitives_config"], CONVERTER, TEMPLATE, Path(__file__),
               ROOT / "scripts/rebot/oracle_rollout.py", ROOT / "core/launch.py",
               ROOT / "interpreters/rebot_atomic_controller.py", ROOT / "interpreters/real_atomic_controller.py",
               ROOT / "core/record/episode_logger.py", *sorted((ROOT / "core/rebot").glob("*.py")),
               *sorted((ROOT / "third_party/rebot_b601_dm").glob("*.xml")),
               ROOT / "third_party/rebot_b601_dm/FK_CORRECTION_PROVISIONAL_20261126.json"]
    write_json(root / "config.json", dict(seed=args.seed, train=args.train, eval=args.eval,
               workers=args.workers, config=cfg, primitives=primitives,
               mujoco=mujoco.__version__, numpy=np.__version__,
               head=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
               sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}))
    counts = Counter(train=0, eval=0, failed=0)
    reasons = Counter()
    used = set()
    attempt = 0
    # Process independent episodes concurrently, commit them in seed/attempt order.
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        with (root / "episodes.jsonl").open("x", buffering=1) as manifest:
            while (remaining := args.train + args.eval - counts["train"] - counts["eval"]) > 0:
                pending = []
                for _ in range(min(remaining, args.workers)):
                    cube, target = placement(args.seed, attempt, used)
                    job = pool.submit(collect_episode, root, args.seed, attempt, cube, target, cfg, primitives)
                    pending.append((attempt, job))
                    attempt += 1
                for number, job in pending:
                    src, reason, nsteps = job.result()
                    split = "failed" if reason else ("train" if counts["train"] < args.train else "eval")
                    dst = root / split / "pick_place" / f"rollout_{counts[split]:03d}"
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    src.rename(dst)
                    parent = src.parent
                    while parent != root / "_collecting":
                        parent.rmdir()  # only empty EpisodeLogger timestamp/attempt directories
                        parent = parent.parent
                    counts[split] += 1
                    if reason:
                        reasons[reason] += 1
                    item = dict(attempt=number, split=split, path=str(dst.relative_to(root)),
                                steps=nsteps, failure_reason=reason)
                    manifest.write(json.dumps(item) + "\n")
                    print(number, split, nsteps, reason or "success", dict(counts), flush=True)
    (root / "_collecting").rmdir()
    samples = package_training(root)
    stats = dict(attempts=attempt, **counts, success_rate=(args.train + args.eval) / attempt,
                 failure_reasons=dict(reasons), training_samples=samples)
    write_json(root / "stats.json", stats)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
