"""End-to-end test: natural language -> Gemini -> bridge -> arm motion.

Exercises the real LLM (free Gemini tier). Run:
    python -m tests.e2e_llm_test
"""
import threading
import numpy as np
import pybullet as p

from api.robot_controller import RobotController
from api.simulation import SimulationManager
from api.llm_agent import RobotBrain
from api.coordinator import Coordinator


def main():
    robot = RobotController(use_gui=False)
    for _ in range(120):
        p.stepSimulation()

    mgr = SimulationManager(robot, realtime=False)
    threading.Thread(target=mgr.run, daemon=True).start()
    coord = Coordinator(mgr, RobotBrain())

    blue_start = list(robot.get_scene_state()["objects"]["blue_block"])
    print(f"blue_block at {blue_start} (target drop zone)\n")

    print('>>> "pick up the red block and place it where the blue block is"')
    coord.handle("pick up the red block and place it where the blue block is")

    red_final = robot.get_scene_state()["objects"]["red_block"]
    dist = float(np.linalg.norm(np.array(red_final[:2]) - np.array(blue_start[:2])))
    print(f"\nred_block ended at {[round(c,3) for c in red_final]}; "
          f"{dist:.3f}m (xy) from the blue block's spot")

    ok = dist < 0.12
    print("\nE2E " + ("PASS ✅" if ok else "FAIL ❌"))
    mgr.stop()


if __name__ == "__main__":
    main()
