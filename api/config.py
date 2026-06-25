"""Central configuration for the LLM-controlled robotic arm.

Values can be overridden with environment variables so nothing sensitive has to
live in source. The only thing you *need* to set is GEMINI_API_KEY.
"""
import os

# ---------------------------------------------------------------------------
# LLM / API
# ---------------------------------------------------------------------------
# The key is loaded from (in order):
#   1. the GEMINI_API_KEY environment variable  (use this in deployment/secrets)
#   2. a local, git-ignored `api_key.txt` at the repo root (desktop convenience)
# It is intentionally NOT hard-coded, so this repo can be public without leaking
# the key.
def _load_gemini_key():
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    local = os.path.join(os.path.dirname(os.path.dirname(__file__)), "api_key.txt")
    if os.path.exists(local):
        with open(local) as f:
            return f.read().strip()
    return ""


GEMINI_API_KEY = _load_gemini_key()

# Free-tier daily quotas are low and per-model. The brain tries these in order
# and, when one model's DAILY quota is exhausted, automatically falls through to
# the next — each has its own bucket, so this multiplies the usable budget.
_DEFAULT_MODELS = [
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-2.5-flash",
    "gemini-flash-latest",
]
# Optional explicit primary via the GEMINI_MODEL secret (tried first).
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "").strip()
GEMINI_MODELS = ([GEMINI_MODEL] if GEMINI_MODEL else []) + \
    [m for m in _DEFAULT_MODELS if m != GEMINI_MODEL]

# ---------------------------------------------------------------------------
# Simulation / kinematics
# ---------------------------------------------------------------------------
USE_GUI = os.environ.get("ROBOT_GUI", "1") != "0"
SIM_HZ = 240.0                      # physics step frequency
REACH_RADIUS = 0.85                 # max distance (m) of EE target from base
POSITION_TOLERANCE = 0.025          # how close (m) counts as "arrived"
MOVE_TIMEOUT_STEPS = 1000           # max sim steps to reach a target before giving up
SETTLE_STEPS = 60                   # extra steps to let the arm converge tightly on target
GRASP_DISTANCE = 0.06              # how close the EE must be to grab an object (m)

# Number of times the LLM is allowed to re-plan after a deterministic failure.
MAX_LLM_RETRIES = 2

# ---------------------------------------------------------------------------
# Voice (optional)
# ---------------------------------------------------------------------------
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "base.en")  # tiny.en / base.en / small.en
