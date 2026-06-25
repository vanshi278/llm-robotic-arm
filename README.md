---
title: LLM Robotic Arm
emoji: 🦾
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# Voice/Text-Controlled Robotic Arm

A simulation-first robotic arm you command in natural language. Speech (or text)
is turned into a strict function call by an LLM, validated by a middleware
"bridge", and executed deterministically by a kinematics + control layer on a
PyBullet Franka Panda arm.

> **Live web demo:** a browser UI (`app.py`) renders the headless simulation and
> lets you type commands — deployable free on Hugging Face Spaces (see
> [Deploying](#deploying-hugging-face-spaces)).

```
speech/text ─▶ Gemini planner ─▶ middleware bridge ─▶ kinematics & control ─▶ PyBullet arm
   (ASR)        (function call)     (validate +          (IK, motion,            (7-DoF Panda
                                     frame transform)     gripper, grasp)          + gripper)
```

The LLM is **only** a high-level task planner — it decides *what* to achieve and
emits structured data; it never moves joints. All motion is deterministic.

## Milestones implemented

| # | Milestone | Where |
|---|-----------|-------|
| 1 | **Deterministic baseline** — IK reach, gripper actuation, reliable grasp, reach-envelope rejection (AI-free) | `api/robot_controller.py` |
| 2 | **Perception & state** — continuous physics loop, live world-model snapshot | `api/simulation.py` |
| 3 | **Neuro-symbolic bridge** — Gemini function-calling schema + middleware validation + **error-feedback re-planning** | `api/llm_agent.py`, `api/coordinator.py` |
| 4 | **Full loop & interactivity** — local Whisper speech input + **interruptible** motion (a new command preempts the active trajectory) | `api/voice.py`, `main.py` |

> The plan named ROS 2 / MoveIt 2 / TF2. This implementation keeps the same
> architecture (function-call → validate → frame transform → motion planner)
> but uses **PyBullet** end-to-end so it runs on macOS with no ROS install. The
> reference-frame transform plays the role of TF2; PyBullet IK + the stepped
> control loop play the role of MoveIt.

## Setup

Everything runs in the existing `robotics_env` conda environment.

```bash
conda activate robotics_env          # or: ~/miniforge3/envs/robotics_env/bin/python
pip install -r requirements.txt
```

Set your Gemini API key (free tier is fine):

```bash
export GEMINI_API_KEY="your-key-here"
```

> ⚠️ A fallback key is currently hard-coded in `api/config.py` so the project
> runs out of the box. **Rotate that key** in Google AI Studio and rely on the
> environment variable instead.

## Run

```bash
python main.py            # typed commands + 3D GUI
python main.py --voice    # spoken commands (local Whisper, offline & free)
python main.py --no-gui   # headless
```

Example commands:

- `hover 10 cm above the blue block`
- `touch the red block`
- `pick up the red block and place it where the blue block is`
- `open the gripper` · `go home`

**Interrupt at any time** by issuing a new command — the arm abandons its
current trajectory and switches to the new goal.

### Voice (Milestone 4)

Voice uses **local, offline Whisper** (`faster-whisper`) — no API, no usage cost.
The first run downloads a small model (cached afterwards). If the audio packages
aren't installed, the app automatically falls back to typed input.

```bash
pip install faster-whisper sounddevice
python main.py --voice
```

## Web frontend

A browser UI that renders the headless simulation and lets you issue commands:

```bash
pip install flask pillow            # already in requirements.txt
python app.py                       # then open http://localhost:7860
```

It serves a live render (`/frame.png`), a command box (`POST /command`), a reset
button, the planner/control log, and the live world state. PyBullet runs in
`DIRECT` mode and renders frames with the software TinyRenderer (no GPU needed).

## Deploying (Hugging Face Spaces)

The repo ships a `Dockerfile` and HF Space metadata (in this README's header), so
it deploys as a **Docker Space** on the free CPU tier. Final steps are yours
(account + secret):

1. Create a new Space at <https://huggingface.co/new-space> → **SDK: Docker**,
   visibility Public.
2. Push this code to the Space's git remote:
   ```bash
   git remote add space https://huggingface.co/spaces/<your-username>/<space-name>
   git push space main
   ```
   (Or, on the Space page, “Files → import from the GitHub repo”.)
3. In the Space → **Settings → Variables and secrets**, add a secret
   `GEMINI_API_KEY` = your key. The container reads it automatically.
4. The Space builds the Docker image and serves the UI on port 7860.

> The simulation is a single shared sandbox per running container, so it's a
> one-user-at-a-time demo (fine for the free tier). Voice input is desktop-only.

## Tests

```bash
python -m tests.smoke_test     # deterministic core: IK, grasp, pick&place, preemption (no API)
python -m tests.e2e_llm_test   # full NL → Gemini → bridge → motion (uses free Gemini tier)
```

## How it fits together

- **`api/robot_controller.py`** — Panda mounted on a pedestal at table height
  (so it grasps top-down). Detects arm/finger joints and the grasp link by name.
  `compute_ik` tries a vertical grasp and falls back to a free-orientation solve,
  verifying with forward kinematics. Grasping is finger actuation **plus** a fixed
  constraint, so held objects never slip.
- **`api/simulation.py`** — `SimulationManager` owns PyBullet on the main thread
  (mac-safe GUI), keeps a thread-safe state snapshot, and executes commands in
  small chunks that check a preempt flag (interruptibility).
- **`api/llm_agent.py`** — Gemini with a Pydantic `response_schema`. The LLM only
  *names* objects (`target_object` / `place_object`) and supplies a **small**
  `offset_*`; it never emits an object's coordinates (the server looks those up),
  which prevents position double-counting. Retries transient 503/429 and **falls
  through a list of models** when one model's daily free-tier quota is exhausted.
- **`api/coordinator.py`** — the bridge: validates the action, transforms the
  reference frame to world coordinates, submits to the simulator, and on a
  kinematic failure feeds the error back to the LLM to re-plan.
- **`main.py`** — wires speech/text input + the worker + the simulator together
  with interruption.
