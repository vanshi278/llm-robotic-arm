"""Milestone 3 (part 1) — The LLM as a High-Level Task Planner.

Gemini receives the world model + the user's command and emits a single,
strictly-typed action (NOT prose).

DESIGN NOTE (robustness): the LLM never emits an object's coordinates. It only
*names* objects and supplies a SMALL offset (e.g. z=0.10 for "10 cm above"). The
deterministic layer looks the coordinates up. This makes the classic
double-counting bug ("put the block's absolute position in the offset of the
block's own frame") impossible. Raw world coordinates are accepted only when no
object is named.
"""
import json
import time
from typing import Literal

from google import genai
from pydantic import BaseModel, Field

from api import config


ActionType = Literal[
    "move_to",          # move the end-effector to an object (or a raw coordinate)
    "pick_and_place",   # pick target_object, place it at place_object (or a coordinate)
    "open_gripper",
    "close_gripper",
    "home",
]


class RobotAction(BaseModel):
    action_type: ActionType

    target_object: str = Field(
        default="",
        description="Exact object key from the world model to move to / pick up. "
                    "Leave empty ONLY if the user gave raw coordinates.",
    )
    place_object: str = Field(
        default="",
        description="For pick_and_place: the object whose location to place the "
                    "picked object at (e.g. 'put red where blue is' -> blue_block). "
                    "Leave empty to use raw coordinates instead.",
    )

    # SMALL offset in METRES added to the referenced object. NEVER put an object's
    # absolute position here. Examples: '10 cm above' -> offset_z=0.10;
    # '15 cm to the left' -> offset_y=0.15; 'on top of' -> offset_z=0.05.
    offset_x: float = Field(default=0.0, description="forward(+)/back(-) offset, metres")
    offset_y: float = Field(default=0.0, description="left(+)/right(-) offset, metres")
    offset_z: float = Field(default=0.0, description="up(+)/down(-) offset, metres")

    # Raw world coordinate — used ONLY when the relevant object field is empty.
    abs_x: float = Field(default=0.0, description="raw world X (only if no object named)")
    abs_y: float = Field(default=0.0, description="raw world Y (only if no object named)")
    abs_z: float = Field(default=0.0, description="raw world Z (only if no object named)")

    reasoning: str = Field(default="", description="one short sentence explaining the plan")


class RobotBrain:
    def __init__(self, api_key=None, models=None):
        self.client = genai.Client(api_key=api_key or config.GEMINI_API_KEY)
        self.models = models or config.GEMINI_MODELS
        self.model_name = self.models[0]  # for messages
        self.last_error = ""

    def _system_instruction(self, objects):
        return f"""
You are the planner for a Franka Panda robot arm with a gripper in a simulated
workspace. You receive a WORLD MODEL (JSON) and a USER COMMAND, and reply with a
single structured action — never prose.

COORDINATE FRAME: +X forward, +Y left, +Z up. Units METRES. Reach ~{config.REACH_RADIUS:.2f} m.
AVAILABLE OBJECTS (use these exact keys): {objects}

CRITICAL RULE — NEVER write an object's coordinates anywhere. To act on an
object, put its KEY in target_object (and/or place_object). The robot already
knows where objects are; you only add a SMALL offset for words like "above" or
"to the left". offset_* values are tiny distances (0 to ~0.2 m), never positions.

HOW TO MAP COMMANDS:
- "touch / go to / move to the red block"
    -> action_type=move_to, target_object=red_block, all offsets 0.
- "hover 10 cm above the blue block"
    -> action_type=move_to, target_object=blue_block, offset_z=0.10.
- "pick up the red block and put it where the blue block is"
    -> action_type=pick_and_place, target_object=red_block, place_object=blue_block,
       offsets 0.
- "move the blue block 15 cm to the left"
    -> action_type=pick_and_place, target_object=blue_block, place_object=blue_block,
       offset_y=0.15.
- "open the gripper" / "close the gripper" / "go home"
    -> those action_types (no objects/offsets needed).
- Only if the user gives literal coordinates (e.g. "go to 0.4, 0.0, 0.8") leave
  the object fields empty and set abs_x/abs_y/abs_z.

Always prefer naming an object over raw coordinates.
""".strip()

    def process_command(self, user_text, scene_state, error_context=None):
        objects = list(scene_state.get("objects", {}).keys())
        prompt = f"""CURRENT WORLD MODEL:
{json.dumps(scene_state, indent=2)}

USER COMMAND: "{user_text}"
"""
        if error_context:
            prompt += (f"\nPREVIOUS ATTEMPT FAILED: {error_context}\n"
                       "Re-plan with a reachable, valid action.")

        cfg = {
            "system_instruction": self._system_instruction(objects),
            "response_mime_type": "application/json",
            "response_schema": RobotAction,
            "temperature": 0.1,
        }
        self.last_error = ""
        exhausted = []
        # Walk the model list; a model whose DAILY quota is gone is skipped and we
        # fall through to the next (separate buckets). Transient errors retry.
        for model in self.models:
            for attempt in range(3):
                try:
                    response = self.client.models.generate_content(
                        model=model, contents=prompt, config=cfg,
                    )
                    return json.loads(response.text)
                except Exception as e:
                    msg = str(e)
                    daily_quota = "429" in msg and ("PerDay" in msg or "per day" in msg)
                    busy = "503" in msg or "UNAVAILABLE" in msg
                    rate = "429" in msg and not daily_quota
                    if daily_quota:
                        exhausted.append(model)
                        print(f"[SYS] '{model}' daily quota exhausted — trying next model.")
                        break  # next model
                    if (busy or rate) and attempt < 2:
                        wait = 2.0 * (attempt + 1)
                        print(f"[SYS] '{model}' {'busy' if busy else 'rate-limited'}, "
                              f"retrying in {wait:.0f}s...")
                        time.sleep(wait)
                        continue
                    if busy:
                        break  # this model is overloaded; try the next one
                    # Unexpected error — report and stop.
                    self.last_error = f"Gemini error: {msg[:140]}"
                    print(f"\n[Brain Error] {e}")
                    return None

        if exhausted:
            self.last_error = (
                "Daily free-tier quota is exhausted on all fallback models "
                f"({', '.join(dict.fromkeys(exhausted))}). It resets ~24h after first "
                "use; or add a paid Gemini key."
            )
        else:
            self.last_error = "All Gemini models are busy right now — try again in a moment."
        print(f"[SYS] {self.last_error}")
        return None
