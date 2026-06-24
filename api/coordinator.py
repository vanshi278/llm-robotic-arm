"""Milestone 3 (part 2) — The Bridge / Middleware.

Turns the LLM's structured action into a deterministic SimulationManager command:
  1. validate the payload,
  2. resolve the reference frame into absolute world coordinates (the TF2 role
     in the plan — here done directly against PyBullet),
  3. submit to the simulator and wait for the deterministic result,
  4. on a kinematic/validation failure, feed the error BACK to the LLM and let it
     autonomously re-plan (the recovery feedback loop).

This runs off the main thread (the input/worker thread), so it never blocks the
physics loop.
"""
from api import config
from api import simulation as sim_actions
from api.simulation import Command


class Coordinator:
    def __init__(self, sim_manager, brain):
        self.sim = sim_manager
        self.brain = brain

    def handle(self, user_text):
        """Plan + execute one user command, with autonomous retry on failure.

        Returns (final_status, log_lines) — log_lines is also printed live, so
        this serves both the console app and the web backend.
        """
        log = []

        def out(line):
            print(line)
            log.append(line)

        if not config.GEMINI_API_KEY:
            out("[SYS] No Gemini API key configured (set GEMINI_API_KEY).")
            return "error", log

        error_context = None
        for attempt in range(config.MAX_LLM_RETRIES + 1):
            state = self.sim.get_state()
            out("[SYS] Sent world state to Gemini..."
                + ("  (retrying after error)" if error_context else ""))

            action = self.brain.process_command(user_text, state, error_context)
            if not action:
                reason = getattr(self.brain, "last_error", "") or "no valid plan — try rephrasing."
                out(f"[SYS] {reason}")
                return "error", log
            if action.get("reasoning"):
                out(f"[GEMINI] {action['reasoning'].strip()}")
            out(f"[GEMINI] action: {self._summarize(action)}")

            command, build_error = self._build_command(action)
            if build_error:
                out(f"[SYS] Rejected before execution: {build_error}")
                error_context = build_error
                continue

            self.sim.submit(command)
            status, msg = command.wait()

            if status == "ok":
                out(f"[SYS] ✅ {msg}")
                return "ok", log
            if status == "preempted":
                out("[SYS] ⏹ Superseded by a newer command.")
                return "preempted", log
            # rejected / failed -> feed the deterministic error back to the LLM.
            out(f"[SYS] ⚠ {status}: {msg}")
            error_context = msg

        out("[SYS] Gave up after re-planning; the goal seems unreachable.")
        return "failed", log

    # ---------------------------------------------------------------- helpers
    def _build_command(self, action):
        """Map an LLM action dict -> (Command, error_string)."""
        act = action.get("action_type")
        frame = action.get("reference_frame", "world") or "world"
        coords = action.get("destination_coords", {}) or {}
        offset = [coords.get("x", 0.0), coords.get("y", 0.0), coords.get("z", 0.0)]

        if act in ("move_to", "hover"):
            target = self.sim.resolve_reference_frame(offset, frame)
            if target is None:
                return None, f"unknown reference frame '{frame}'"
            return Command(sim_actions.MOVE_TO, {"target_xyz": target}), None

        if act == "pick_and_place":
            obj = action.get("target_object_id", "")
            if not obj:
                return None, "pick_and_place requires a target_object_id"
            dest = self.sim.resolve_reference_frame(offset, frame)
            if dest is None:
                return None, f"unknown reference frame '{frame}'"
            return Command(sim_actions.PICK_AND_PLACE,
                           {"target_object_id": obj, "destination_xyz": dest}), None

        if act == "open_gripper":
            return Command(sim_actions.OPEN_GRIPPER), None
        if act == "close_gripper":
            return Command(sim_actions.CLOSE_GRIPPER), None
        if act == "home":
            return Command(sim_actions.HOME), None

        return None, f"unsupported action_type '{act}'"

    @staticmethod
    def _summarize(action):
        act = action.get("action_type")
        if act == "pick_and_place":
            c = action.get("destination_coords", {})
            return (f"pick_and_place {action.get('target_object_id')} -> "
                    f"({c.get('x')},{c.get('y')},{c.get('z')}) in "
                    f"{action.get('reference_frame')}")
        if act in ("move_to", "hover"):
            c = action.get("destination_coords", {})
            return (f"{act} ({c.get('x')},{c.get('y')},{c.get('z')}) in "
                    f"{action.get('reference_frame')}")
        return act
