"""Headless (DIRECT-mode) smoke test of the deterministic core — no LLM, no API.

Verifies Milestones 1 & 2: IK reach, gripper grasp via constraint, a full
pick-and-place, and trajectory preemption. Run:

    python -m tests.smoke_test
"""
import threading
import time
import sys

import pybullet as p

from api.robot_controller import RobotController
from api.simulation import (
    SimulationManager, Command, MOVE_TO, PICK_AND_PLACE, CLOSE_GRIPPER, OPEN_GRIPPER,
)

PASS, FAIL = "PASS ✅", "FAIL ❌"
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"  {PASS if ok else FAIL}  {name}  {detail}")


def main():
    robot = RobotController(use_gui=False)
    # Let the blocks settle on the table.
    for _ in range(120):
        p.stepSimulation()

    mgr = SimulationManager(robot, realtime=False)
    t = threading.Thread(target=mgr.run, daemon=True)
    t.start()

    # --- Test 1: reach a point above the red block -------------------------
    red = robot.get_scene_state()["objects"]["red_block"]
    target = [red[0], red[1], red[2] + 0.12]
    cmd = Command(MOVE_TO, {"target_xyz": target})
    mgr.submit(cmd)
    status, msg = cmd.wait(timeout=20)
    d = robot.ee_distance_to(target)
    check("move_to above red_block", status == "ok" and d < 0.05, f"({status}, {d:.3f}m)")

    # --- Test 2: out-of-reach target is rejected deterministically ---------
    cmd = Command(MOVE_TO, {"target_xyz": [1.5, 0.0, 0.5]})
    mgr.submit(cmd)
    status, msg = cmd.wait(timeout=20)
    check("out-of-reach rejected", status == "rejected", f"({status})")

    # --- Test 3: full pick-and-place of red_block to a new spot -----------
    dest = [0.45, -0.30, robot.table_top_z + 0.03]
    cmd = Command(PICK_AND_PLACE, {"target_object_id": "red_block", "destination_xyz": dest})
    mgr.submit(cmd)
    status, msg = cmd.wait(timeout=40)
    final = robot.get_scene_state()["objects"]["red_block"]
    placed_close = (abs(final[0] - dest[0]) < 0.08 and abs(final[1] - dest[1]) < 0.08)
    check("pick_and_place red_block", status == "ok" and placed_close,
          f"({status}, landed {robot._fmt(final)})")

    # --- Test 4: preemption — a new command interrupts an active move ------
    # Run in realtime so a trajectory is genuinely in flight to interrupt.
    mgr.realtime = True
    far = Command(MOVE_TO, {"target_xyz": [-0.25, 0.50, 0.70]})  # long cross-body sweep
    mgr.submit(far)
    time.sleep(0.1)  # far is now executing (and far from converged)
    newer = Command(MOVE_TO, {"target_xyz": [0.5, 0.0, 0.85]})
    mgr.submit(newer)
    s_old, _ = far.wait(timeout=20)
    s_new, _ = newer.wait(timeout=20)
    mgr.realtime = False
    check("active trajectory preempted", s_old == "preempted" and s_new == "ok",
          f"(old={s_old}, new={s_new})")

    mgr.stop()
    time.sleep(0.2)

    print("\n" + ("ALL PASSED ✅" if all(results) else "SOME FAILED ❌"))
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
