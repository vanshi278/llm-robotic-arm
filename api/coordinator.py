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
    MAX_OFFSET = 0.3   # plausible offset magnitude (m); larger == model dumped a coordinate

    def _build_command(self, action):
        """Map an LLM action dict -> (Command, error_string)."""
        act = action.get("action_type")

        if act == "open_gripper":
            return Command(sim_actions.OPEN_GRIPPER), None
        if act == "close_gripper":
            return Command(sim_actions.CLOSE_GRIPPER), None
        if act == "home":
            return Command(sim_actions.HOME), None

        objects = self.sim.get_state().get("objects", {})
        offset = self._offset(action)

        if act == "move_to":
            obj = (action.get("target_object") or "").strip()
            target, err = self._resolve_point(obj, offset, action, objects)
            if err:
                return None, err
            return Command(sim_actions.MOVE_TO, {"target_xyz": target}), None

        if act == "pick_and_place":
            obj = (action.get("target_object") or "").strip()
            if obj not in objects:
                return None, f"pick_and_place needs a valid target_object (got '{obj}')"
            place = (action.get("place_object") or "").strip()
            dest, err = self._resolve_point(place, offset, action, objects)
            if err:
                return None, err
            return Command(sim_actions.PICK_AND_PLACE,
                           {"target_object_id": obj, "destination_xyz": dest}), None

        return None, f"unsupported action_type '{act}'"

    def _resolve_point(self, obj_name, offset, action, objects):
        """Resolve a point either as object-position+offset or as a raw coordinate.
        Returns (xyz, error)."""
        if obj_name:
            if obj_name not in objects:
                return None, f"unknown object '{obj_name}'"
            base = objects[obj_name]
            return [base[i] + offset[i] for i in range(3)], None
        # No object named -> use raw coordinates (offset does not apply).
        abs_xyz = [action.get("abs_x", 0.0), action.get("abs_y", 0.0), action.get("abs_z", 0.0)]
        if all(abs(v) < 1e-6 for v in abs_xyz):
            return None, "no target specified (name an object or give coordinates)"
        return abs_xyz, None

    def _offset(self, action):
        """Read the offset, neutralising an implausibly large one (the model
        likely dumped an absolute coordinate where a small offset belongs)."""
        off = [action.get("offset_x", 0.0), action.get("offset_y", 0.0), action.get("offset_z", 0.0)]
        if max(abs(v) for v in off) > self.MAX_OFFSET:
            print(f"[SYS] Ignoring implausible offset {off} (treating as 0).")
            return [0.0, 0.0, 0.0]
        return off

    @staticmethod
    def _summarize(action):
        act = action.get("action_type")
        off = (action.get("offset_x", 0), action.get("offset_y", 0), action.get("offset_z", 0))
        if act == "pick_and_place":
            return (f"pick_and_place {action.get('target_object')} -> "
                    f"{action.get('place_object') or 'coords'} +{off}")
        if act == "move_to":
            tgt = action.get("target_object") or "coords"
            return f"move_to {tgt} +{off}"
        return act
