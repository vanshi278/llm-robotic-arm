"""Milestone 1 — Deterministic baseline (Kinematics & Control).

A thin, AI-free wrapper around a PyBullet Franka Panda arm. It knows how to:
  * reach an absolute (x, y, z) coordinate via inverse kinematics,
  * actuate its 2-finger gripper (open / close),
  * reliably grasp and release objects (finger motion + a fixed constraint),
  * report the world state, and
  * resolve object-relative reference frames into world coordinates.

This class does NOT run the simulation loop itself — `SimulationManager`
(Milestone 2) owns `stepSimulation()`. Everything here is deterministic and
completely independent of any LLM.
"""
import math
import pybullet as p
import pybullet_data
import numpy as np

from api import config


class RobotController:
    # A stable, natural "ready" pose for the Panda (7 arm joints).
    REST_POSE = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]
    FINGER_OPEN = 0.04   # metres per finger
    FINGER_CLOSED = 0.0
    # Mount the arm on a pedestal at roughly table height so it reaches DOWN onto
    # the table with clean vertical grasps (floor-mounting forces the elbow
    # through the table and makes top-down IK infeasible).
    PEDESTAL_HEIGHT = 0.62
    # Shoulder is ~0.33 m above the base; the reach envelope is a sphere centred
    # there (measuring from the floor under-counts reach).
    SHOULDER_OFFSET = 0.333

    def __init__(self, use_gui=True):
        self.client = p.connect(p.GUI if use_gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)

        self.floor_id = p.loadURDF("plane.urdf")
        self._spawn_pedestal()
        self.robot_id = p.loadURDF(
            "franka_panda/panda.urdf",
            [0, 0, self.PEDESTAL_HEIGHT],
            p.getQuaternionFromEuler([0, 0, 0]),
            useFixedBase=True,
        )
        self.shoulder = (0.0, 0.0, self.PEDESTAL_HEIGHT + self.SHOULDER_OFFSET)

        self._introspect_joints()
        self._reset_to_rest()

        # Grasp state
        self.grasp_constraint = None      # constraint id while holding
        self.held_object = None           # object name while holding

        self.objects = {}
        self.object_home = {}
        self.spawn_environment()
        self._draw_axes()

        print(
            f"Panda ready: arm joints {self.arm_joints}, fingers {self.finger_joints}, "
            f"EE link {self.ee_index}."
        )

    # ------------------------------------------------------------------ setup
    def _introspect_joints(self):
        """Discover arm joints, finger joints and the grasp-target link by name
        so we never hard-code indices."""
        self.arm_joints = []
        self.finger_joints = []
        self.ee_index = None
        n = p.getNumJoints(self.robot_id)
        for i in range(n):
            info = p.getJointInfo(self.robot_id, i)
            jname = info[1].decode()
            jtype = info[2]
            link_name = info[12].decode()
            if jtype == p.JOINT_REVOLUTE and jname.startswith("panda_joint"):
                self.arm_joints.append(i)
            elif jtype == p.JOINT_PRISMATIC and "finger" in jname:
                self.finger_joints.append(i)
            if link_name == "panda_grasptarget":
                self.ee_index = i
        # Fallbacks in case the URDF naming ever changes.
        if self.ee_index is None:
            self.ee_index = n - 1
        # Joint limits / ranges / rest poses for a well-conditioned IK solve.
        self.lower_limits, self.upper_limits, self.joint_ranges, self.rest_poses = [], [], [], []
        for i in self.arm_joints + self.finger_joints:
            info = p.getJointInfo(self.robot_id, i)
            lo, hi = info[8], info[9]
            self.lower_limits.append(lo)
            self.upper_limits.append(hi)
            self.joint_ranges.append(max(hi - lo, 0.1))
        self.rest_poses = list(self.REST_POSE) + [self.FINGER_OPEN] * len(self.finger_joints)

    def _reset_to_rest(self):
        for idx, j in enumerate(self.arm_joints):
            p.resetJointState(self.robot_id, j, self.REST_POSE[idx])
        for j in self.finger_joints:
            p.resetJointState(self.robot_id, j, self.FINGER_OPEN)
        self.set_arm_target(self.REST_POSE)
        self.open_gripper()

    def _spawn_pedestal(self):
        """A static box the arm is bolted to, lifting it to table height."""
        h = self.PEDESTAL_HEIGHT
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.12, 0.12, h / 2],
                                  rgbaColor=[0.25, 0.25, 0.28, 1])
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.12, 0.12, h / 2])
        self.pedestal_id = p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis,
            basePosition=[0, 0, h / 2],
        )

    def spawn_environment(self):
        """A table and two grabbable blocks resting on it."""
        self.table_id = p.loadURDF(
            "table/table.urdf", [0.5, 0, 0], p.getQuaternionFromEuler([0, 0, 1.57])
        )
        table_top_z = 0.625  # top surface of the pybullet table

        self._spawn_block("red_block", [0.45, 0.15, table_top_z + 0.03], [1, 0, 0, 1])
        self._spawn_block("blue_block", [0.45, -0.15, table_top_z + 0.03], [0, 0, 1, 1])
        self.table_top_z = table_top_z

    def _spawn_block(self, name, position, rgba, half=0.025):
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[half] * 3, rgbaColor=rgba)
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[half] * 3)
        body = p.createMultiBody(
            baseMass=0.05,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=position,
        )
        # A little friction so grasped/placed blocks don't slide everywhere.
        p.changeDynamics(body, -1, lateralFriction=1.0)
        self.objects[name] = body
        self.object_home[name] = list(position)

    def reset_scene(self):
        """Return blocks to their start positions and the arm to its ready pose."""
        self.release_object()
        for name, oid in self.objects.items():
            p.resetBasePositionAndOrientation(oid, self.object_home[name], [0, 0, 0, 1])
            p.resetBaseVelocity(oid, [0, 0, 0], [0, 0, 0])
        for idx, j in enumerate(self.arm_joints):
            p.resetJointState(self.robot_id, j, self.REST_POSE[idx])
        self.set_arm_target(self.REST_POSE)
        self.open_gripper()

    def _draw_axes(self):
        p.addUserDebugLine([0, 0, 0], [0.6, 0, 0], [1, 0, 0], lineWidth=3)
        p.addUserDebugText("X(+)", [0.65, 0, 0], textColorRGB=[1, 0, 0], textSize=1.2)
        p.addUserDebugLine([0, 0, 0], [0, 0.6, 0], [0, 1, 0], lineWidth=3)
        p.addUserDebugText("Y(+)", [0, 0.65, 0], textColorRGB=[0, 1, 0], textSize=1.2)
        p.addUserDebugLine([0, 0, 0], [0, 0, 0.6], [0, 0, 1], lineWidth=3)
        p.addUserDebugText("Z(+)", [0, 0, 0.65], textColorRGB=[0, 0, 1], textSize=1.2)

    # ------------------------------------------------------------ perception
    def get_current_pose(self):
        state = p.getLinkState(self.robot_id, self.ee_index, computeForwardKinematics=True)
        return list(state[4])

    def get_scene_state(self):
        """Lightweight world model (Milestone 2 feeds this to the LLM)."""
        ee = self.get_current_pose()
        joints = [round(p.getJointState(self.robot_id, j)[0], 3) for j in self.arm_joints]
        state = {
            "robot_end_effector": [round(c, 3) for c in ee],
            "robot_joint_angles": joints,
            "gripper": {
                "state": "closed" if self.is_gripper_closed() else "open",
                "holding": self.held_object,
            },
            "objects": {},
        }
        for name, oid in self.objects.items():
            pos, _ = p.getBasePositionAndOrientation(oid)
            state["objects"][name] = [round(c, 3) for c in pos]
        return state

    def resolve_reference_frame(self, relative_xyz, frame_name):
        """Translate frame-relative coordinates into absolute world coordinates."""
        if frame_name in (None, "world", "base_link"):
            return list(relative_xyz)
        if frame_name in self.objects:
            obj_pos, _ = p.getBasePositionAndOrientation(self.objects[frame_name])
            return [obj_pos[i] + relative_xyz[i] for i in range(3)]
        return None  # unknown frame -> caller treats as an error

    # ------------------------------------------------------------- kinematics
    def check_reach(self, target_xyz):
        """Deterministic kinematic-envelope check. Returns (ok, reason)."""
        if target_xyz is None:
            return False, "no target coordinate"
        dist = float(np.linalg.norm(np.array(target_xyz) - np.array(self.shoulder)))
        if target_xyz[2] < 0:
            return False, f"target z={target_xyz[2]:.3f} is below the floor"
        if dist > config.REACH_RADIUS:
            return (
                False,
                f"target {self._fmt(target_xyz)} is {dist:.2f}m from the shoulder, "
                f"beyond the {config.REACH_RADIUS:.2f}m reach envelope",
            )
        return True, "ok"

    def compute_ik(self, target_xyz):
        """Inverse kinematics for the arm joints only.

        Prefers a clean gripper-down grasp, but verifies the solution with
        forward kinematics and falls back to a free-orientation solve when the
        downward solve is infeasible (the IK can otherwise return a
        non-converged pose). Returns (arm_angles, predicted_error_metres).
        """
        down = p.getQuaternionFromEuler([math.pi, 0, 0])
        best_angles, best_err = None, float("inf")
        for orn in (down, None):  # try vertical grasp first, then any orientation
            sol = p.calculateInverseKinematics(
                self.robot_id, self.ee_index, target_xyz,
                targetOrientation=orn,
                lowerLimits=self.lower_limits, upperLimits=self.upper_limits,
                jointRanges=self.joint_ranges, restPoses=self.rest_poses,
                maxNumIterations=200, residualThreshold=1e-4,
            )
            angles = list(sol[: len(self.arm_joints)])
            err = self._fk_error(angles, target_xyz)
            if err < best_err:
                best_angles, best_err = angles, err
            if err < 0.02:   # good enough vertical grasp; stop early
                break
        return best_angles, best_err

    def _fk_error(self, arm_angles, target_xyz):
        """Distance the EE would have at `arm_angles`, without disturbing the
        live sim (joint states are saved and restored)."""
        saved = [p.getJointState(self.robot_id, j)[0] for j in self.arm_joints]
        for i, j in enumerate(self.arm_joints):
            p.resetJointState(self.robot_id, j, arm_angles[i])
        ee = p.getLinkState(self.robot_id, self.ee_index, computeForwardKinematics=True)[4]
        for i, j in enumerate(self.arm_joints):
            p.resetJointState(self.robot_id, j, saved[i])
        return float(np.linalg.norm(np.array(ee) - np.array(target_xyz)))

    def set_arm_target(self, arm_angles):
        for idx, j in enumerate(self.arm_joints):
            p.setJointMotorControl2(
                self.robot_id, j, p.POSITION_CONTROL,
                targetPosition=arm_angles[idx], force=240, maxVelocity=2.0,
            )

    def ee_distance_to(self, target_xyz):
        cur = np.array(self.get_current_pose())
        return float(np.linalg.norm(cur - np.array(target_xyz)))

    # --------------------------------------------------------------- gripper
    def is_gripper_closed(self):
        if not self.finger_joints:
            return False
        opening = sum(p.getJointState(self.robot_id, j)[0] for j in self.finger_joints)
        return opening < (self.FINGER_OPEN * len(self.finger_joints) * 0.5)

    def open_gripper(self):
        for j in self.finger_joints:
            p.setJointMotorControl2(
                self.robot_id, j, p.POSITION_CONTROL,
                targetPosition=self.FINGER_OPEN, force=50,
            )

    def close_gripper(self):
        for j in self.finger_joints:
            p.setJointMotorControl2(
                self.robot_id, j, p.POSITION_CONTROL,
                targetPosition=self.FINGER_CLOSED, force=60,
            )

    # ----------------------------------------------------------- grasp logic
    def nearest_graspable(self):
        """Closest free object within GRASP_DISTANCE of the end-effector."""
        ee = np.array(self.get_current_pose())
        best, best_d = None, config.GRASP_DISTANCE
        for name, oid in self.objects.items():
            pos, _ = p.getBasePositionAndOrientation(oid)
            d = float(np.linalg.norm(ee - np.array(pos)))
            if d < best_d:
                best, best_d = name, d
        return best

    def attach_object(self, name):
        """Create a fixed constraint so a grasped object follows the EE reliably."""
        if self.grasp_constraint is not None:
            return  # already holding something
        oid = self.objects[name]
        ee_state = p.getLinkState(self.robot_id, self.ee_index, computeForwardKinematics=True)
        ee_pos, ee_orn = ee_state[4], ee_state[5]
        obj_pos, obj_orn = p.getBasePositionAndOrientation(oid)
        inv_pos, inv_orn = p.invertTransform(ee_pos, ee_orn)
        rel_pos, rel_orn = p.multiplyTransforms(inv_pos, inv_orn, obj_pos, obj_orn)
        self.grasp_constraint = p.createConstraint(
            self.robot_id, self.ee_index, oid, -1, p.JOINT_FIXED,
            [0, 0, 0], rel_pos, [0, 0, 0],
            parentFrameOrientation=rel_orn, childFrameOrientation=[0, 0, 0, 1],
        )
        self.held_object = name

    def release_object(self):
        if self.grasp_constraint is not None:
            p.removeConstraint(self.grasp_constraint)
            self.grasp_constraint = None
        self.held_object = None

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _fmt(xyz):
        return "[" + ", ".join(f"{v:.3f}" for v in xyz) + "]"

    def disconnect(self):
        p.disconnect()
