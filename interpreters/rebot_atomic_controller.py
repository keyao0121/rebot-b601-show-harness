"""reBot B601-DM atomic-action interpreter.

The token -> Cartesian-setpoint logic is inherited unchanged from
:class:`interpreters.real_atomic_controller.RealAtomicController`. The robot object
(core.rebot.rebot_interface.ReBotRobot) does the IK and the rate-limited joint streaming;
this subclass only adds what that robot needs:

* **wait for the arm** -- the reBot moves at a few degrees per second, far slower than the
  base's short re-command settle, so after every move/gripper token we block until the
  joint command has arrived and the measured angles are within tolerance (or a timeout),
  so the next camera frame shows where the arm actually is.
* **refusals and divergence** -- the robot refuses unreachable / out-of-box setpoints and
  holds. The base setpoint would still have advanced, so after each token the setpoint is
  re-synced to the arm's goal pose whenever they disagree by more than
  ``divergence_resync_m``; the refusal reason goes into the step note.
* **heading** -- end_link +X is the approach axis, so it is the TOOL_AXIS for the wrist
  motion frame.
* **descend before grasping** (``grasp_descend_to_floor``) -- a GRASP with the open
  gripper above the z floor first drops the grasp centre straight down to the floor, then
  closes. 2026-11-28 baseline (gpt-6.2-sol, 10 trials, 2/10): 24 of 38 closes were issued
  4-10 cm above the table, over a 2 cm cube, and closed on nothing.
* **a RELEASE must open the hand** -- if the fingers end closer than the close threshold
  the jaw is jammed (2026-11-28: stuck at 21 mm, which reads like a held cube); the
  rollout stops instead of carrying on with a gripper that cannot grasp.
* **open-gripper hover** (``open_hover_z_m``) -- while the gripper is open, MV_* moves
  keep the grasp centre at or above this height, so the fingertips pass over the object
  instead of shoving it; only the GRASP descent goes lower. 2026-11-28: aligning at the
  floor, the right finger pushed the cube 13 cm sideways and the model chased it to the
  edge of the workspace, twice.
* **lower, look, then close** (with the hover) -- a GRASP issued above the floor only
  lowers the open gripper to the floor (``grasp_lowered``); the model sees the wrist
  view at grasp height, may fine-tune there (MV_* keep that height until MV_UP), and the
  next GRASP closes. 2026-11-28: closing straight after the descent missed 4 of 4 in one
  rollout -- centred "between the fingertips" from 5 cm up, the cube sat ahead of the
  pads (the fingertips are 11 mm ahead of and 14 mm below the grasp centre).
* **vertical fine step** (``fine_vertical_step_m``) -- MV_UP/MV_DOWN keep their own fine
  step when the horizontal fine step is made smaller for alignment.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

from interpreters.real_atomic_controller import AtomicStepResult, RealAtomicController, quat_to_euler

REBOT_GRIPPER_CLOSE_THRESHOLD_M = 0.06   # bench full open reads 68.5 mm
REBOT_GRASP_OPEN_WIDTH_M = 0.065
DEFAULT_DIVERGENCE_RESYNC_M = 0.01


class ReBotAtomicController(RealAtomicController):
    LOG_TAG = "rebot-atomic"
    TOOL_AXIS = (1.0, 0.0, 0.0)

    def __init__(
        self,
        robot: Any,
        atomic_primitives: dict[str, Any],
        step_m: float,
        yaw_step_rad: float,
        motion_timeout_s: float = 15.0,
        divergence_resync_m: Optional[float] = DEFAULT_DIVERGENCE_RESYNC_M,
        gripper_close_threshold_m: float = REBOT_GRIPPER_CLOSE_THRESHOLD_M,
        grasp_open_width_m: float = REBOT_GRASP_OPEN_WIDTH_M,
        gripper_settle_s: float = 6.0,
        grasp_descend_to_floor: bool = False,
        fine_vertical_step_m: Optional[float] = None,
        open_hover_z_m: Optional[float] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            robot, atomic_primitives, step_m, yaw_step_rad,
            gripper_close_threshold_m=gripper_close_threshold_m,
            grasp_open_width_m=grasp_open_width_m,
            gripper_settle_s=gripper_settle_s,
            **kwargs,
        )
        self.motion_timeout_s = float(motion_timeout_s)
        self.divergence_resync_m = None if divergence_resync_m is None else float(divergence_resync_m)
        self.grasp_descend_to_floor = bool(grasp_descend_to_floor)
        self.fine_vertical_step_m = None if fine_vertical_step_m is None else float(fine_vertical_step_m)
        self.open_hover_z_m = None if open_hover_z_m is None else float(open_hover_z_m)
        # True after a GRASP lowered the open gripper without closing; cleared by MV_UP,
        # a close or a release.
        self.grasp_lowered = False

    def _effective_step_m(self, token, pre_pose, target_in_wrist=None):
        step, kind = super()._effective_step_m(token, pre_pose, target_in_wrist)
        if (self.fine_vertical_step_m is not None and kind in ("fine", "")
                and str(token).strip().upper() in ("MV_UP", "MV_DOWN")):
            return self.fine_vertical_step_m, kind
        return step, kind

    def _descend_to_floor(self) -> Optional[str]:
        """Drop the open gripper straight down to the z floor; the note, or None."""
        pre = np.asarray(self.robot.get_ee_pose(), float)
        dz = float(self.z_floor_m) - float(pre[2])
        if dz > -0.005:
            return None
        self._apply_motion(np.array([0.0, 0.0, dz]), 0.0, kind="move", pre_pose=pre, token="MV_DOWN")
        self.robot.wait_settled(self.motion_timeout_s)
        self._resync_if_diverged(AtomicStepResult(token="MV_DOWN", kind="move", pre_pose=pre,
                                                  target_pose=self.target_pose, post_pose=pre))
        z = float(self.robot.get_ee_pose()[2])
        return f"descended {(pre[2] - z) * 1000:.0f} mm to the grasp floor"

    def step(self, token: str, *args: Any, **kwargs: Any) -> AtomicStepResult:
        tok = token.strip().upper()
        descended = None
        if (self.grasp_descend_to_floor and self.z_floor_m is not None and not self.gripper_closed
                and tok == "GRASP"):
            pre = np.asarray(self.robot.get_ee_pose(), float)
            descended = self._descend_to_floor()
            if descended and self.open_hover_z_m is not None:
                # Two-phase grasp: stop open at grasp height so the next frame shows it.
                self.grasp_lowered = True
                note = f"{descended}; gripper still open -- GRASP again to close"
                return AtomicStepResult(token=token, kind="move", pre_pose=pre, target_pose=self.target_pose,
                                        post_pose=np.asarray(self.robot.get_ee_pose(), float),
                                        gripper_closed=False, note=note)
        hover = (self.open_hover_z_m is not None and not self.gripper_closed
                 and tok.startswith("MV_") and not self.grasp_lowered)
        floor = self.z_floor_m
        if hover:
            self.z_floor_m = max(self.open_hover_z_m, floor if floor is not None else self.open_hover_z_m)
        try:
            result = super().step(token, *args, **kwargs)
        finally:
            self.z_floor_m = floor
        if tok in ("MV_UP", "GRASP", "RELEASE"):
            self.grasp_lowered = False
        if descended:
            descended += " before closing"
            result.note = f"{descended}; {result.note}" if result.note else descended
        if result.kind == "gripper":
            # The base returns as soon as the width crosses the close threshold; the jaw
            # is still travelling then. Wait until it arrives or stops on the object.
            if not self.robot.wait_jaw_still(self.motion_timeout_s):
                note = "gripper did not come to rest"
                result.note = f"{result.note}; {note}" if result.note else note
            width = float(self.robot.get_gripper_position()[0])
            result.gripper_closed = width < self.gripper_close_threshold_m
            if token.strip().upper() == "RELEASE" and result.gripper_closed:
                raise RuntimeError(f"the gripper did not open on RELEASE (fingers {width * 1000:.0f} mm "
                                   "apart); check the jaw for a jam")
        if result.kind in ("move", "rotate", "gripper", "stop"):
            arrived = self.robot.wait_settled(self.motion_timeout_s)
            if not arrived:
                note = f"arm did not settle within {self.motion_timeout_s:.0f}s"
                print(f"[{self.LOG_TAG}] WARNING: {note}")
                result.note = f"{result.note}; {note}" if result.note else note
            result.post_pose = np.asarray(self.robot.get_ee_pose(), float)
        refused = self.robot.last_note
        if refused:
            result.note = f"{result.note}; refused: {refused}" if result.note else f"refused: {refused}"
        return self._resync_if_diverged(result)

    def _resync_if_diverged(self, result: AtomicStepResult) -> AtomicStepResult:
        if self.divergence_resync_m is None or self._target_pos is None:
            return result
        goal = np.asarray(self.robot.goal_pose(), float)
        gap = float(np.linalg.norm(goal[:3] - self._target_pos))
        if gap > self.divergence_resync_m:
            # Keep the captured pitch/roll; take position and the (yaw-followed) heading
            # from the arm's goal so the next token moves from where the arm really is.
            self._target_pos = goal[:3].copy()
            self._target_euler = quat_to_euler(goal[3:])
            result.target_pose = self.target_pose
            note = f"setpoint re-synced to the arm ({gap * 1000:.0f} mm apart)"
            if self.verbose:
                print(f"[{self.LOG_TAG}] {note}")
            result.note = f"{result.note}; {note}" if result.note else note
        return result
