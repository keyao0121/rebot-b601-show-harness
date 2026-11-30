"""reBot port: kinematics, robot object and simulated bench (no hardware, no VLM)."""
import time
import unittest

import numpy as np

from core.rebot.kinematics import ReBotKinematics, jaw_motor_rad, jaw_width_m
from core.rebot.rebot_interface import ReBotMotionConfig, ReBotRobot, SimBackend
from core.rebot.rebot_session import begin_pose_motor
from core.rebot.sim_world import SimWorld

TABLE_TOP_M = 0.0083     # table top in the base frame


class KinematicsTest(unittest.TestCase):
    def setUp(self):
        self.k = ReBotKinematics()
        self.q0 = begin_pose_motor()[:6]

    def test_ik_round_trip(self):
        pos, rot = self.k.fk(self.q0)
        res = self.k.ik(pos + [0.04, 0.02, -0.03], rot, self.q0, ori_weight_m=0.05)
        self.assertTrue(res.ok, res.reason)
        self.assertLess(np.linalg.norm(self.k.fk(res.q)[0] - (pos + [0.04, 0.02, -0.03])), 0.002)
        self.assertTrue(self.k.within_limits(res.q))

    def test_unreachable_is_reported(self):
        pos, rot = self.k.fk(self.q0)
        res = self.k.ik(pos + [0.6, 0, 0], rot, self.q0)
        self.assertFalse(res.ok)

    def test_jaw_width_matches_measured_cube(self):
        # 2 cm cube stopped the real jaw near -52 deg (19 mm by this estimate)
        self.assertAlmostEqual(jaw_width_m(np.radians(-52)) * 1000, 19.3, delta=0.5)
        self.assertAlmostEqual(jaw_width_m(jaw_motor_rad(0.02)), 0.02, places=6)


class RobotTest(unittest.TestCase):
    def make(self, world=None):
        return ReBotRobot(SimBackend(begin_pose_motor(), world=world),
                          ReBotMotionConfig(arm_deg_s=40.0, gripper_deg_s=120.0), verbose=False)

    def test_refused_target_holds(self):
        robot = self.make()
        try:
            before = robot.goal_pose()
            pose = robot.get_ee_pose().copy()
            pose[2] = 0.30  # above the workspace box
            robot.update_desired_ee_pose(pose)
            self.assertIn("workspace", robot.last_note)
            np.testing.assert_allclose(robot.goal_pose(), before)
        finally:
            robot.close()

    def test_moves_and_settles(self):
        robot = self.make()
        try:
            pose = robot.get_ee_pose().copy()
            pose[:3] += [0.02, 0.0, -0.02]
            robot.update_desired_ee_pose(pose)
            self.assertTrue(robot.wait_settled(10))
            self.assertLess(np.linalg.norm(robot.get_ee_pose()[:3] - pose[:3]), 0.003)
        finally:
            robot.close()

    def test_jaw_stops_on_cube_and_never_faults(self):
        world = SimWorld()
        robot = self.make(world)
        try:
            pose = robot.get_ee_pose().copy()
            pose[:3] = [0.346, 0.059, 0.029]
            robot.update_desired_ee_pose(pose)
            self.assertTrue(robot.wait_settled(15))
            robot.control_gripper(True)
            self.assertTrue(robot.wait_jaw_still(10))
            time.sleep(0.2)
            self.assertTrue(world.state()["held"])
            self.assertAlmostEqual(robot.get_gripper_position()[0], 0.02, delta=0.001)
            self.assertIsNone(robot.fault)
        finally:
            robot.close()
            world.close()


if __name__ == "__main__":
    unittest.main()


# -- real-arm path, with a fake SDK arm (no serial port, nothing enabled) -------------------
from unittest import mock  # noqa: E402

from core.rebot import rebot_session as rs  # noqa: E402
from core.rebot.cameras import opencv_index  # noqa: E402
from core.rebot.real_backend import Preflight, RealBackend, start_problem  # noqa: E402

SAG_J3_RAD = np.radians(5.0)


class FakeArm:
    """SDK stand-in: the measured angles follow the target, J3 sags 5 deg below it."""

    def __init__(self, q, jaw_dead_ticks=0):
        self.motors_pose = list(np.asarray(q, float))
        self.target_pose = list(self.motors_pose)
        self.disabled = 0
        self.MotorController = mock.Mock()
        # the jaw ignores this many exchanges after its target first moves (real motor
        # start-up lag; it once made go_begin finish with the jaw still shut)
        self.jaw_dead_ticks = jaw_dead_ticks
        # a jammed jaw cannot open past this motor angle (2026-11-28: stuck at 21 mm)
        self.jaw_stuck_rad = None

    def update_motors_status(self, wait_timeout_s=0.2):
        # like the SDK: wait for missing feedback, then disable and raise
        left = getattr(self, "dropout_until", 0.0) - time.monotonic()
        if left > 0:
            if left > wait_timeout_s:
                time.sleep(wait_timeout_s)
                self.disabled += 1
                raise RuntimeError("电机 [2, 3] 反馈缺失或超时，已停止使能")
            time.sleep(left)

    def ReBot_Control(self, target):
        self.update_motors_status()
        FakeArm._follow(self, target)

    def _follow(self, target):
        self.target_pose = list(target)
        q = np.asarray(self.motors_pose) + 0.5 * (np.asarray(target) - np.asarray(self.motors_pose))
        q[2] = 0.5 * (self.motors_pose[2] + target[2] - SAG_J3_RAD)
        if self.jaw_dead_ticks and abs(target[6] - self.motors_pose[6]) > 1e-6:
            self.jaw_dead_ticks -= 1
            q[6] = self.motors_pose[6]
        if self.jaw_stuck_rad is not None:
            q[6] = max(q[6], self.jaw_stuck_rad)
        self.motors_pose = list(q)

    def ReBot_Disable(self):
        self.disabled += 1


def real_config(gripper_deg_s=300.0):
    return rs.ReBotSessionConfig(
        use_mock_robot=False, use_mock_cameras=True, verbose=False, move_timeout_s=10.0,
        motion=ReBotMotionConfig(arm_deg_s=60.0, gripper_deg_s=gripper_deg_s))


class RealPathTest(unittest.TestCase):
    def setUp(self):
        self.kin = ReBotKinematics()
        self.rest = np.radians(rs.REST_MOTOR_DEG)
        self.jaw = (np.radians(-200.0), 0.0)

    def connect(self, answers, arm, **cfg):
        session = rs.ReBotSession(real_config(**cfg), ask=mock.Mock(side_effect=answers))
        pre = Preflight(self.rest, [0] * 7, None)
        with mock.patch.object(rs, "preflight", return_value=pre), \
                mock.patch.object(rs, "enable_arm", return_value=arm) as enable, \
                mock.patch.object(rs.sys.stdin, "isatty", return_value=True):
            try:
                session.connect()
            finally:
                self.enable_calls = enable.call_count
        return session

    def test_start_checks(self):
        self.assertIsNone(start_problem(self.kin, self.rest, [0] * 7, self.jaw, 0.05))
        bench = np.radians([3.7, -8.6, 0.1, 0.0, -1.7, 2.4, -170.0])   # J3 +0.1 on the table
        self.assertIsNone(start_problem(self.kin, bench, [0] * 7, self.jaw, 0.05))
        wrapped = bench.copy(); wrapped[6] = np.radians(176.1)          # jaw read after power loss
        self.assertIn("[7]", start_problem(self.kin, wrapped, [0] * 7, self.jaw, 0.05))
        self.assertIn("失能", start_problem(self.kin, self.rest, [0, 1, 0, 0, 0, 0, 0], self.jaw, 0.05))
        lifted = rs.begin_pose_motor()
        self.assertIn("不在桌面", start_problem(self.kin, lifted, [0] * 7, self.jaw, 0.05))
        out = self.rest.copy()
        out[0] = np.radians(90)
        self.assertIn("范围", start_problem(self.kin, out, [0] * 7, self.jaw, 0.05))

    def test_no_enable_without_operator(self):
        with self.assertRaises(RuntimeError):
            self.connect(["yes"], FakeArm(self.rest))
        self.assertEqual(self.enable_calls, 0)

    def test_begin_then_park_then_disable(self):
        arm = FakeArm(self.rest)
        session = self.connect(["ENABLE"], arm)
        self.assertEqual(self.enable_calls, 1)
        session.go_begin()
        z = self.kin.fk(np.asarray(arm.motors_pose)[:6])[0][2]
        self.assertGreater(z, 0.06)                       # lifted despite the J3 sag
        self.assertEqual(arm.disabled, 0)
        session.close()
        self.assertEqual(arm.disabled, 1)
        self.assertTrue(np.abs(np.degrees(np.asarray(arm.motors_pose) - self.rest))[[1, 2]].max() < 20)

    def test_failed_park_never_disables_without_drop(self):
        arm = FakeArm(self.rest)
        session = self.connect(["ENABLE", "RETRY", "DROP"], arm)
        session.go_begin()
        with mock.patch.object(rs.ReBotSession, "park", return_value=False):
            session.close()
        self.assertEqual(arm.disabled, 1)                 # only after DROP
        self.assertEqual(session._ask.call_count, 3)

    def test_sag_is_compensated_so_up_means_up(self):
        # 2026-11-27 bench: J3 sagged 6.5 deg, the begin pose ended 6 cm low and MV_UP then
        # moved the hand DOWN (the setpoint came from the sagged pose).
        arm = FakeArm(self.rest)
        session = self.connect(["ENABLE"], arm)
        try:
            session.go_begin()                            # raises if > 15 mm off
            goal = session.robot._snapshot().goal
            self.assertLess(abs(np.degrees(arm.motors_pose[2] - goal[2])), 1.0)
            pose = np.asarray(session.robot.get_ee_pose(), float)
            before = pose[2]
            session.robot.update_desired_ee_pose(np.concatenate([pose[:3] + [0, 0, 0.02], pose[3:]]))
            session.robot.wait_settled(10.0)
            self.assertGreater(session.robot.get_ee_pose()[2] - before, 0.015)
        finally:
            session.close()

    def test_begin_opens_the_jaw_despite_start_lag_and_steps_arrive(self):
        # bench jaw speed (40 deg/s); the jaw starts 0.45 s late, longer than the 0.3 s
        # stillness window but before the command is pinned a full lead (26 deg) ahead
        arm = FakeArm(self.rest, jaw_dead_ticks=45)
        session = self.connect(["ENABLE"], arm, gripper_deg_s=40.0)
        try:
            session.go_begin()
            self.assertLess(np.degrees(arm.motors_pose[6]), -150.0)   # open, not shut
            pose = np.asarray(session.robot.get_ee_pose(), float)
            session.robot.update_desired_ee_pose(np.concatenate([pose[:3] + [0, 0.02, 0], pose[3:]]))
            session.robot.wait_settled(10.0)
            # 2026-11-27: 1.5 deg settle tolerance reported 11 of 20 mm
            self.assertGreater(session.robot.get_ee_pose()[1] - pose[1], 0.018)
        finally:
            session.close()

    def test_begin_refuses_a_jaw_that_did_not_open(self):
        arm = FakeArm(self.rest)
        arm.jaw_stuck_rad = np.radians(-57.4)          # 21 mm, the bench jam
        session = self.connect(["ENABLE"], arm)
        try:
            with self.assertRaisesRegex(RuntimeError, "did not open"):
                session.go_begin()
        finally:
            session.close()
        self.assertEqual(arm.disabled, 1)               # parked and disabled as usual

    def test_release_that_does_not_open_stops_the_rollout(self):
        import argparse
        from pathlib import Path
        from core.config import load_yaml
        from core.launch import make_controller
        from interpreters.rebot_atomic_controller import ReBotAtomicController

        root = Path(__file__).resolve().parents[1]
        cfg = load_yaml(str(root / "configs/robot_rebot.yaml"))
        primitives = load_yaml(str(root / cfg["primitives_config"]))
        args = argparse.Namespace(mock_robot=False, mock_cameras=True, no_z_floor=True, z_floor_m=None,
                                  z_floor=False, z_floor_name=None, robot_config="")
        arm = FakeArm(self.rest)
        session = self.connect(["ENABLE"], arm)
        try:
            session.go_begin()
            ctl = make_controller(cfg, primitives, session, args, "rebot")
            ctl.sync_from_robot()
            arm.jaw_stuck_rad = np.radians(-57.4)      # jams before the close: it cannot reopen
            ReBotAtomicController.step(ctl, "GRASP")
            with self.assertRaisesRegex(RuntimeError, "did not open on RELEASE"):
                ReBotAtomicController.step(ctl, "RELEASE")
        finally:
            session.close()

    def test_begin_from_below_z_min(self):
        # 2026-11-27 bench start: grasp centre ~2 mm, the first waypoint (11.9 mm) was refused
        # (bench read J3 +0.1, which the first command clips to its 0 deg limit; start
        # from J3 = 0 so the grasp centre stays at ~0.5 mm here)
        low = np.radians([0.8, -10.5, 0.0, 0.0, -4.9, -0.6, -149.3])
        self.assertLess(self.kin.fk(low[:6])[0][2], 0.002)
        arm = FakeArm(low)
        arm.ReBot_Control = lambda target: setattr(arm, "motors_pose", list(target))   # no sag:
        session = self.connect(["ENABLE"], arm)          # keep the start at 2 mm
        try:
            session.go_begin()                            # raises on a refusal or > 15 mm off
        finally:
            session.close()

    def test_short_feedback_dropout_is_ridden_through(self):
        # five SDK self-disables on 2026-11-27 at the 0.2 s default; a dropout within the
        # 1 s grace must hold the arm, a longer one still ends in the SDK's disable
        arm = FakeArm(self.rest)
        session = self.connect(["ENABLE"], arm)
        try:
            session.go_begin()
            arm.dropout_until = time.monotonic() + 0.5
            time.sleep(0.9)
            self.assertIsNone(session.robot.fault)
            self.assertEqual(arm.disabled, 0)
            self.assertTrue(any(w > 0.4 for _, w in session.robot.backend.slow_feedback))
            arm.dropout_until = time.monotonic() + 3.0
            time.sleep(1.5)
            self.assertIsNotNone(session.robot.fault)
        finally:
            session.close()

    def test_sdk_fault_stops_sending_and_skips_parking(self):
        arm = FakeArm(self.rest)
        session = self.connect(["ENABLE"], arm)
        session.go_begin()
        calls = {"n": 0}

        def dropped(target):
            calls["n"] += 1
            raise RuntimeError("电机 [2, 3] 反馈缺失或超时，已停止使能")

        arm.ReBot_Control = dropped
        time.sleep(0.3)
        self.assertEqual(calls["n"], 1)                   # one failed exchange, then silence
        self.assertTrue(session.robot.backend.dead)
        with self.assertRaises(RuntimeError):
            session.robot.update_desired_ee_pose(session.robot.get_ee_pose())
        session.close()
        self.assertEqual(session._ask.call_count, 1)      # only ENABLE: no RETRY/DROP prompt
        self.assertEqual(calls["n"], 1)

    def test_backend_reads_previous_exchange(self):
        arm = FakeArm(self.rest)
        b = RealBackend(arm)
        target = self.rest + np.radians([2, 0, 0, 0, 0, 0, 0])
        b.send(target)
        self.assertTrue(np.allclose(b.read(), arm.motors_pose))
        with self.assertRaises(ValueError):
            b.send(np.full(7, np.nan))


class CameraIndexTest(unittest.TestCase):
    def test_index_follows_unique_id_sort(self):
        present = sorted([("0x1400004c4a4a55", "USB Camera"), ("0x1310002bc50501", "Astra"),
                          ("6C707041", "MacBook Air Camera")])
        self.assertEqual(opencv_index("0x1310002bc50501", present), 0)
        self.assertEqual(opencv_index("0x1400004c4a4a55", present), 1)
        with self.assertRaisesRegex(RuntimeError, "Present: .*USB Camera"):
            opencv_index("0xdead", present)


class ReBotConfigTest(unittest.TestCase):
    def test_empty_grasp_width_sits_between_bench_readings(self):
        # bench 2026-11-27: empty close 11.5-11.8 mm, the cube held at 15.0 mm; a 15 mm
        # threshold (set from an unmeasured guess) reopened the gripper on a real grasp
        from pathlib import Path
        from core.config import load_yaml
        ROOT = Path(__file__).resolve().parents[1]
        for name in ("robot_rebot.yaml", "robot_rebot_ft.yaml"):
            w = float(load_yaml(str(ROOT / "configs" / name))["empty_width_m"])
            self.assertTrue(0.0120 <= w <= 0.0140, f"{name}: empty_width_m {w} must sit between "
                            "the measured empty close (11.8 mm) and the held cube (15.0 mm)")


class ZFloorTest(unittest.TestCase):
    def test_fingertips_stay_above_the_table_at_the_floor(self):
        # 2026-11-28: z_floor 20 mm (from a guessed 11 mm fingertip drop) pushed the
        # fingertips 2-3 mm into the table; the gripper scraped and was pushed off the cube
        import mujoco
        from pathlib import Path
        from core.config import load_yaml
        from scripts.rebot.trials import GRID_X_M, GRID_Y_M
        ROOT = Path(__file__).resolve().parents[1]
        k = ReBotKinematics()
        q = rs.begin_pose_motor()
        _, rot = k.fk(q[:6])
        fingers = [g for g in range(k.model.ngeom)
                   if "finger" in (mujoco.mj_id2name(k.model, mujoco.mjtObj.mjOBJ_BODY, k.model.geom_bodyid[g]) or "")
                   and k.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
        for name in ("robot_rebot.yaml", "robot_rebot_ft.yaml", "robot_rebot_sim_smoke.yaml"):
            z_floor = float(load_yaml(str(ROOT / "configs" / name))["z_floor_m"])
            for x in GRID_X_M:
                for y in GRID_Y_M:
                    res = k.ik(np.array([x, y, z_floor]), rot, q[:6])
                    if not res.ok:
                        continue
                    k._set(np.asarray(res.q), 0.068)
                    mujoco.mj_forward(k.model, k.data)
                    m, d = k.model, k.data
                    low = min(((m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]]:m.mesh_vertadr[m.geom_dataid[g]]
                                            + m.mesh_vertnum[m.geom_dataid[g]]]
                                @ d.geom_xmat[g].reshape(3, 3).T) + d.geom_xpos[g])[:, 2].min() for g in fingers)
                    self.assertGreater(low, TABLE_TOP_M + 0.004,
                                       f"{name}: z_floor_m {z_floor} puts a fingertip {(low - TABLE_TOP_M) * 1000:.1f} mm "
                                       f"above the table at ({x}, {y}); raise z_floor_m")
                    self.assertLess(low, TABLE_TOP_M + 0.010, f"{name}: fingertips too high to hold a 2 cm cube")


class OpenWidthTest(unittest.TestCase):
    def test_open_hand_is_not_a_hold(self):
        # bench open reads 68.5 mm; with open_width_m 0.074 recovery called it "holding" and
        # let a grasp DONE pass with the hand open (2026-11-28)
        from pathlib import Path
        from core.config import load_yaml
        from plugins.recovery.plugin import RecoveryPlugin
        ROOT = Path(__file__).resolve().parents[1]
        for name in ("robot_rebot.yaml", "robot_rebot_ft.yaml", "robot_rebot_sim_smoke.yaml"):
            cfg = load_yaml(str(ROOT / "configs" / name))
            rp = RecoveryPlugin(empty_width_m=cfg["empty_width_m"], open_width_m=cfg["open_width_m"])
            self.assertEqual(rp.phase_from_width(0.0685), "open", name)
            self.assertEqual(rp.phase_from_width(0.0160), "holding", name)


class AgentGraspTest(unittest.TestCase):
    """robot_rebot.yaml in sim: a GRASP from above the cube must land on the cube.

    2026-11-28 real baseline (gpt-6.2-sol, 2/10): 24 of 38 closes were issued 4-10 cm above
    a 2 cm cube and closed on nothing; 11 of 14 closes at the floor missed with a 2 cm
    horizontal step."""

    def run_grasp(self, descend: bool):
        import argparse
        from pathlib import Path
        from core.config import load_yaml
        from core.launch import make_controller, make_session, resolve_z_floor_name
        from interpreters.rebot_atomic_controller import ReBotAtomicController
        from scripts.rebot.oracle_rollout import toward

        root = Path(__file__).resolve().parents[1]
        path = str(root / "configs/robot_rebot.yaml")
        cfg = load_yaml(path)
        cfg["grasp_descend_to_floor"] = descend
        primitives = load_yaml(str(root / cfg["primitives_config"]))
        args = argparse.Namespace(mock_robot=True, mock_cameras=True, no_z_floor=False, z_floor_m=None,
                                  z_floor=False, z_floor_name=None, robot_config=path)
        resolve_z_floor_name(cfg, args)
        session = make_session(cfg, args, "rebot").connect()
        try:
            ctl = make_controller(cfg, primitives, session, args, "rebot")
            ctl.sync_from_robot()
            step = lambda t: ReBotAtomicController.step(ctl, t)  # noqa: E731 -- no token swap
            cube = session.world.state()["cube_pos"]
            moves = {}
            for _ in range(40):
                pose = np.asarray(session.robot.get_ee_pose(), float)
                token = toward(pose, cube + [0, 0, 0.06], "xy")
                if token is None:
                    break
                r = step(token)
                moves.setdefault(r.step_kind, set()).add(round(float(r.step_m), 3))
            r = step("MV_DOWN")
            moves.setdefault("down", set()).add(round(float(r.step_m), 3))
            z_before = float(session.robot.get_ee_pose()[2])
            r = step("GRASP")
            if ctl.grasp_lowered:                      # two-phase: lowered open, look, close
                self.assertFalse(r.gripper_closed)
                self.assertFalse(session.world.state()["held"])
                lowered_note = r.note
                r = step("GRASP")
                r.note = f"{lowered_note}; {r.note}"
            return session.world.state()["held"], z_before, float(session.robot.get_ee_pose()[2]), r, moves
        finally:
            session.close()

    def test_grasp_from_above_descends_to_the_floor_and_holds(self):
        held, z_before, z_after, r, moves = self.run_grasp(descend=True)
        self.assertGreater(z_before, 0.04)
        self.assertTrue(held, f"cube not held; note {r.note!r}")
        self.assertAlmostEqual(z_after, 0.030, delta=0.004)
        self.assertIn("descended", r.note)
        self.assertEqual(moves.get("fine"), {0.01})       # horizontal alignment in 1 cm
        self.assertEqual(moves.get("down"), {0.02})       # vertical keeps 2 cm

    def test_open_gripper_hovers_and_only_grasp_goes_lower(self):
        # 2026-11-28: aligning at the floor, a finger pushed the cube 13 cm sideways
        import argparse
        from pathlib import Path
        from core.config import load_yaml
        from core.launch import make_controller, make_session, resolve_z_floor_name
        from interpreters.rebot_atomic_controller import ReBotAtomicController

        root = Path(__file__).resolve().parents[1]
        path = str(root / "configs/robot_rebot.yaml")
        cfg = load_yaml(path)
        primitives = load_yaml(str(root / cfg["primitives_config"]))
        args = argparse.Namespace(mock_robot=True, mock_cameras=True, no_z_floor=False, z_floor_m=None,
                                  z_floor=False, z_floor_name=None, robot_config=path)
        resolve_z_floor_name(cfg, args)
        session = make_session(cfg, args, "rebot").connect()
        try:
            ctl = make_controller(cfg, primitives, session, args, "rebot")
            ctl.sync_from_robot()
            step = lambda t: ReBotAtomicController.step(ctl, t)  # noqa: E731 -- no token swap
            z = lambda: float(session.robot.get_ee_pose()[2])  # noqa: E731
            for _ in range(4):
                step("MV_DOWN")
            self.assertAlmostEqual(z(), 0.05, delta=0.004)
            step("MV_LEFT")
            self.assertGreater(z(), 0.046)
            step("GRASP")                                  # lowers, still open
            self.assertTrue(ctl.grasp_lowered)
            self.assertFalse(ctl.gripper_closed)
            self.assertAlmostEqual(z(), 0.030, delta=0.004)
            step("MV_FWD")                                 # fine-tuning at grasp height keeps the height
            self.assertLess(z(), 0.036)
            step("GRASP")                                  # nothing below: closes on nothing
            self.assertFalse(ctl.grasp_lowered)
            self.assertAlmostEqual(z(), 0.030, delta=0.004)
            self.assertEqual(ctl.z_floor_m, 0.030)         # the hover never sticks as the floor
            step("RELEASE")                                # what recovery does after an empty close
            step("MV_FWD")                                 # open again: the move rises to the hover
            self.assertGreater(z(), 0.046)
        finally:
            session.close()

    def test_hover_hint_in_the_prompt(self):
        from plugins.proprioception.plugin import ProprioceptionPlugin
        text = ProprioceptionPlugin(open_hover_z_m=0.05).render({"eef_pos": [0.3, 0.0, 0.05]}, 0.0083)
        self.assertIn("stays about 4 cm up", text)
        self.assertNotIn("stays", ProprioceptionPlugin().render({"eef_pos": [0.3, 0.0, 0.05]}, 0.0083))
        lowered = ProprioceptionPlugin(open_hover_z_m=0.05).render(
            {"eef_pos": [0.3, 0.0, 0.03], "grasp_lowered": True}, 0.0083)
        self.assertIn("has not closed", lowered)

    def test_grasp_from_above_without_descent_closes_on_nothing(self):
        held, z_before, _, _, _ = self.run_grasp(descend=False)
        self.assertGreater(z_before, 0.04)
        self.assertFalse(held)
