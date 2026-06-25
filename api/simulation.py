"""Milestone 2 + 4 — Perception/state loop and interruptible execution.

`SimulationManager` owns the PyBullet world and its `stepSimulation()` loop.
It runs on the MAIN thread (required for a stable GUI window on macOS) and:

  * continuously steps physics so objects settle and state stays fresh,
  * keeps a thread-safe snapshot of the world model (Milestone 2),
  * executes high-level commands (move / gripper / pick-and-place) in small
    chunks, checking a preempt flag between chunks so a newly-submitted command
    instantly interrupts the active trajectory (Milestone 4 interruptibility).

Other threads (keyboard / voice input + the LLM coordinator) talk to it only
through `submit()` / `get_state()` / `request_preempt()` / `stop()`.
"""
import threading
import time

from api import config


# High-level action names (mirror the LLM function-calling schema).
MOVE_TO = "move_to"
HOVER = "hover"
OPEN_GRIPPER = "open_gripper"
CLOSE_GRIPPER = "close_gripper"
PICK_AND_PLACE = "pick_and_place"
HOME = "home"
RESET = "reset"


class Command:
    """A unit of work submitted to the SimulationManager.

    The submitting thread waits on `done` and then reads `status`/`message`.
    status is one of: 'ok', 'rejected', 'failed', 'preempted'.
    """

    def __init__(self, action, params=None):
        self.action = action
        self.params = params or {}
        self.done = threading.Event()
        self.status = None
        self.message = ""

    def _finish(self, status, message=""):
        self.status = status
        self.message = message
        self.done.set()

    def wait(self, timeout=None):
        self.done.wait(timeout)
        return self.status, self.message


class SimulationManager:
    def __init__(self, robot, realtime=True, render_size=None):
        self.robot = robot
        self.realtime = realtime
        self.dt = 1.0 / config.SIM_HZ

        self._lock = threading.Lock()
        self._incoming = None
        self._preempt = threading.Event()
        # Set in __init__ so an early stop() (e.g. an immediate "quit") can't be
        # clobbered by run() flipping a plain bool back on.
        self._stop = threading.Event()
        self._state = self.robot.get_scene_state()

        # Optional offscreen rendering (for the web frontend). render_size=(w,h).
        self.render_size = render_size
        self._frame = None            # latest JPEG bytes
        self._last_render = 0.0
        self._render_interval = 0.10  # render rate cap; leaves CPU for physics
        if render_size:
            self._setup_camera(*render_size)

    # ----------------------------------------------------- public (any thread)
    def submit(self, command):
        """Queue a command, preempting whatever is currently executing."""
        with self._lock:
            self._incoming = command
        self._preempt.set()
        return command

    def request_preempt(self):
        self._preempt.set()

    def get_state(self):
        with self._lock:
            return self._state

    def resolve_reference_frame(self, relative_xyz, frame_name):
        # Read-only kinematic query; safe from other threads.
        return self.robot.resolve_reference_frame(relative_xyz, frame_name)

    def stop(self):
        self._stop.set()
        self._preempt.set()

    def get_frame(self):
        with self._lock:
            return self._frame

    # ------------------------------------------------------------- rendering
    def _setup_camera(self, w, h):
        import pybullet as p
        self._cam_w, self._cam_h = w, h
        self._view = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=[0.45, 0.0, 0.62],
            distance=1.5, yaw=50, pitch=-35, roll=0, upAxisIndex=2,
        )
        self._proj = p.computeProjectionMatrixFOV(
            fov=60, aspect=w / h, nearVal=0.1, farVal=3.2,
        )

    def _render(self):
        """Render the scene to a small JPEG (runs in the sim thread only).

        JPEG at modest resolution is ~3x cheaper to encode than PNG and ~15x
        smaller on the wire — critical on a free CPU host so rendering doesn't
        starve the physics loop and stall the live view.
        """
        import pybullet as p
        import numpy as np
        from PIL import Image
        import io
        _, _, rgba, _, _ = p.getCameraImage(
            self._cam_w, self._cam_h, self._view, self._proj,
            renderer=p.ER_TINY_RENDERER,
            flags=p.ER_NO_SEGMENTATION_MASK,
        )
        arr = np.reshape(np.array(rgba, dtype=np.uint8), (self._cam_h, self._cam_w, 4))
        buf = io.BytesIO()
        Image.fromarray(arr[:, :, :3], "RGB").save(buf, format="JPEG", quality=60)
        with self._lock:
            self._frame = buf.getvalue()

    # ------------------------------------------------------- main-thread loop
    def run(self):
        """Blocking loop. Owns PyBullet — call it on the thread that created the
        RobotController (the main thread for the desktop GUI; a dedicated worker
        thread for the web backend)."""
        self._startup_settle()
        while not self._stop.is_set():
            with self._lock:
                cmd = self._incoming
                self._incoming = None
            if cmd is not None:
                self._preempt.clear()
                self._execute(cmd)
            else:
                self._idle()
        self.robot.disconnect()

    def _startup_settle(self):
        """Let the just-spawned blocks fall and settle onto the table."""
        import pybullet as p
        for _ in range(150):
            p.stepSimulation()
        with self._lock:
            self._state = self.robot.get_scene_state()
        if self.render_size:
            self._render()

    def _idle(self):
        """Nothing to execute — render occasionally and sleep cheaply (no need to
        keep stepping a settled scene; keeps idle CPU low on free hosts)."""
        if self.render_size:
            now = time.time()
            if now - self._last_render >= self._render_interval:
                self._render()
                self._last_render = now
            time.sleep(0.03)
        else:
            time.sleep(0.05)

    # ------------------------------------------------------------- internals
    def _tick(self):
        import pybullet as p
        p.stepSimulation()
        snapshot = self.robot.get_scene_state()
        with self._lock:
            self._state = snapshot
        if self.render_size:
            now = time.time()
            if now - self._last_render >= self._render_interval:
                self._render()
                self._last_render = now
        if self.realtime:
            time.sleep(self.dt)

    def _settle(self, steps):
        for _ in range(steps):
            if self._preempt.is_set():
                return False
            self._tick()
        return True

    def _move_to(self, target_xyz):
        """Drive the EE to an absolute coordinate. Returns (status, message)."""
        ok, reason = self.robot.check_reach(target_xyz)
        if not ok:
            return "rejected", reason
        angles, predicted_err = self.robot.compute_ik(target_xyz)
        if predicted_err > 0.06:
            return "rejected", (
                f"no inverse-kinematics solution reaches {self.robot._fmt(target_xyz)} "
                f"(best the arm can do is {predicted_err:.3f}m away)"
            )
        self.robot.set_arm_target(angles)
        reached = False
        for _ in range(config.MOVE_TIMEOUT_STEPS):
            if self._preempt.is_set():
                return "preempted", "interrupted by new command"
            self._tick()
            if self.robot.ee_distance_to(target_xyz) < config.POSITION_TOLERANCE:
                reached = True
                break
        # Settle onto the IK solution: the loop above exits the instant it first
        # touches tolerance (still mid-motion), and idle mode stops stepping — so
        # without this the arm would freeze part-way and look "stopped short".
        if not self._settle(config.SETTLE_STEPS):
            return "preempted", "interrupted by new command"
        d = self.robot.ee_distance_to(target_xyz)
        if reached or d < config.POSITION_TOLERANCE * 1.6:
            return "ok", f"arrived (within {d:.3f}m)"
        return "failed", (
            f"could not converge on {self.robot._fmt(target_xyz)} "
            f"(stalled {d:.3f}m away — likely an awkward joint configuration)"
        )

    def _execute(self, cmd):
        action = cmd.action
        pr = cmd.params
        try:
            if action in (MOVE_TO, HOVER):
                status, msg = self._move_to(pr["target_xyz"])
                cmd._finish(status, msg)

            elif action == HOME:
                self.robot.set_arm_target(self.robot.REST_POSE)
                ok = self._settle(180)
                cmd._finish("ok" if ok else "preempted", "homed" if ok else "interrupted")

            elif action == RESET:
                self.robot.reset_scene()
                self._settle(120)
                cmd._finish("ok", "scene reset")

            elif action == OPEN_GRIPPER:
                self.robot.release_object()
                self.robot.open_gripper()
                ok = self._settle(60)
                cmd._finish("ok" if ok else "preempted", "gripper open")

            elif action == CLOSE_GRIPPER:
                self.robot.close_gripper()
                ok = self._settle(60)
                grabbed = self.robot.nearest_graspable()
                if grabbed:
                    self.robot.attach_object(grabbed)
                    cmd._finish("ok", f"gripper closed, grasped {grabbed}")
                else:
                    cmd._finish("ok" if ok else "preempted",
                                "gripper closed (nothing in range)")

            elif action == PICK_AND_PLACE:
                self._pick_and_place(cmd)

            else:
                cmd._finish("rejected", f"unknown action '{action}'")
        except Exception as e:  # never let the sim loop die on a bad command
            cmd._finish("failed", f"execution error: {e}")

    def _pick_and_place(self, cmd):
        import pybullet as p
        pr = cmd.params
        obj_name = pr["target_object_id"]
        dest = pr["destination_xyz"]
        approach_h = 0.12   # hover height above pick/place points

        if obj_name not in self.robot.objects:
            cmd._finish("rejected", f"unknown object '{obj_name}'")
            return

        obj_pos, _ = p.getBasePositionAndOrientation(self.robot.objects[obj_name])
        pick = [obj_pos[0], obj_pos[1], obj_pos[2] + 0.005]
        above_pick = [pick[0], pick[1], pick[2] + approach_h]
        above_place = [dest[0], dest[1], dest[2] + approach_h]
        place = [dest[0], dest[1], dest[2] + 0.02]

        # Validate both endpoints up front so we fail fast & cleanly.
        for pt in (above_pick, pick, above_place, place):
            ok, reason = self.robot.check_reach(pt)
            if not ok:
                cmd._finish("rejected", reason)
                return

        steps = [
            ("open", None),
            ("move", above_pick),
            ("move", pick),
            ("grasp", obj_name),
            ("move", above_pick),
            ("move", above_place),
            ("move", place),
            ("release", None),
            ("move", above_place),
        ]
        for kind, arg in steps:
            if self._preempt.is_set():
                cmd._finish("preempted", "interrupted by new command")
                return
            if kind == "move":
                status, msg = self._move_to(arg)
                if status in ("rejected", "failed", "preempted"):
                    cmd._finish(status, f"during pick_and_place: {msg}")
                    return
            elif kind == "open":
                self.robot.release_object()
                self.robot.open_gripper()
                self._settle(40)
            elif kind == "grasp":
                self.robot.close_gripper()
                self._settle(50)
                grabbed = self.robot.nearest_graspable()
                if grabbed != obj_name:
                    cmd._finish("failed",
                                f"closed gripper but '{obj_name}' was not in grasp range")
                    return
                self.robot.attach_object(grabbed)
            elif kind == "release":
                self.robot.release_object()
                self.robot.open_gripper()
                self._settle(40)
        cmd._finish("ok", f"placed {obj_name} at {self.robot._fmt(dest)}")
