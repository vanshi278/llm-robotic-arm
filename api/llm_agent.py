"""Milestone 3 (part 1) — The LLM as a High-Level Task Planner.

Gemini receives the world model + the user's command and emits a single,
strictly-typed function call (NOT prose). The schema mirrors the plan-of-action:

    {
      "action_type": "pick_and_place",
      "target_object_id": "red_block",
      "destination_coords": {"x": 0.45, "y": -0.20, "z": 0.05},
      "reference_frame": "blue_block",
      "gripper_state": "closed"
    }

`reference_frame` lets the LLM speak in object-relative terms; the middleware
(coordinator) does the geometric transform into base_link/world coordinates.
"""
import json
import time
from typing import Optional, Literal

from google import genai
from pydantic import BaseModel, Field

from api import config


class Coords(BaseModel):
    x: float = Field(description="metres along +X (forward)")
    y: float = Field(description="metres along +Y (left)")
    z: float = Field(description="metres along +Z (up)")


ActionType = Literal[
    "move_to",         # move EE to destination_coords (in reference_frame)
    "hover",           # same as move_to; used when hovering above something
    "pick_and_place",  # grab target_object_id, place at destination_coords
    "open_gripper",
    "close_gripper",
    "home",            # return to the neutral ready pose
]


class RobotAction(BaseModel):
    action_type: ActionType
    target_object_id: str = Field(
        default="",
        description="Object to manipulate for pick_and_place (exact world-model key). "
                    "Empty string if not applicable.",
    )
    destination_coords: Coords = Field(
        description="Target/destination as an offset within reference_frame. "
                    "For 'touch'/'move to an object' use (0,0,0). For 'hover Ncm "
                    "above' use z=N/100. Ignored for gripper/home actions.",
    )
    reference_frame: str = Field(
        default="world",
        description="Exact object key from the world model, or 'world'/'base_link'. "
                    "destination_coords is interpreted relative to this frame.",
    )
    gripper_state: Literal["open", "closed", "unchanged"] = Field(
        default="unchanged",
        description="Desired gripper state after the action.",
    )
    reasoning: str = Field(
        default="",
        description="One short sentence explaining the chosen plan.",
    )


class RobotBrain:
    def __init__(self, api_key=None, model_name=None):
        self.client = genai.Client(api_key=api_key or config.GEMINI_API_KEY)
        self.model_name = model_name or config.GEMINI_MODEL
        self.last_error = ""  # human-readable reason the last call failed (if any)

    def _system_instruction(self, available_objects):
        return f"""
You are the high-precision spatial-reasoning planner for a 7-DoF Franka Panda arm
with a 2-finger gripper, operating in a simulated workspace.

You receive a WORLD MODEL (JSON) and a USER COMMAND, and you must reply with a
single structured action — never conversational text.

COORDINATE FRAME: +X is forward (away from base), +Y is left, +Z is up.
Units are METRES. The arm's reach envelope is ~{config.REACH_RADIUS:.2f} m from the base.

AVAILABLE OBJECTS (use these exact keys): {available_objects}

RULES:
1. reference_frame must be exactly one of: {available_objects + ['world', 'base_link']}.
   destination_coords is an OFFSET inside that frame.
2. "touch"/"go to"/"move to <object>"  -> action_type=move_to, reference_frame=<object>,
   destination_coords=(0,0,0).
3. "hover N cm above <object>" -> reference_frame=<object>, destination_coords z=N/100.
4. "pick up / grab / move <object> to <somewhere>" -> action_type=pick_and_place,
   target_object_id=<object>, reference_frame=<the destination's frame>,
   destination_coords=the placement offset, gripper_state=closed.
5. "open / close the gripper", "go home" map to those action_types.
6. Prefer object-relative frames over raw world coordinates whenever the user
   refers to an object.
7. If a previous attempt FAILED, an error note is included — reason about it and
   propose a corrected, reachable plan (e.g. choose a closer placement).
""".strip()

    def process_command(self, user_text, scene_state, error_context=None):
        """Return a parsed action dict, or None on failure."""
        available_objects = list(scene_state.get("objects", {}).keys())

        prompt = f"""CURRENT WORLD MODEL:
{json.dumps(scene_state, indent=2)}

USER COMMAND: "{user_text}"
"""
        if error_context:
            prompt += (
                f"\nPREVIOUS ATTEMPT FAILED: {error_context}\n"
                "Re-plan with a reachable, valid action."
            )

        cfg = {
            "system_instruction": self._system_instruction(available_objects),
            "response_mime_type": "application/json",
            "response_schema": RobotAction,
            "temperature": 0.1,
        }
        self.last_error = ""
        for attempt in range(3):
            try:
                response = self.client.models.generate_content(
                    model=self.model_name, contents=prompt, config=cfg,
                )
                return json.loads(response.text)
            except Exception as e:
                msg = str(e)
                daily_quota = "429" in msg and ("PerDay" in msg or "per day" in msg)
                busy = "503" in msg or "UNAVAILABLE" in msg
                rate = "429" in msg and not daily_quota  # per-minute rate limit
                if daily_quota:
                    # Retrying won't help for ~24h — fail fast with a clear reason.
                    self.last_error = (
                        f"Daily free-tier quota reached for '{self.model_name}'. "
                        "Set the GEMINI_MODEL secret to another model (e.g. "
                        "gemini-2.0-flash) or wait for the daily reset."
                    )
                    print(f"[SYS] {self.last_error}")
                    return None
                if (busy or rate) and attempt < 2:
                    wait = 2.0 * (attempt + 1)
                    print(f"[SYS] Gemini {'busy' if busy else 'rate-limited'}, "
                          f"retrying in {wait:.0f}s...")
                    time.sleep(wait)
                    continue
                self.last_error = (
                    "Gemini is busy (high demand) — please try again in a moment."
                    if busy else f"Gemini error: {msg[:140]}"
                )
                print(f"\n[Brain Error] {e}")
                return None
