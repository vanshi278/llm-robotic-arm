"""Web frontend backend — a browser UI for the voice/text robotic arm.

Runs the PyBullet world headless (offscreen rendering) and exposes:
    GET  /            -> the single-page UI
    GET  /frame.jpg   -> latest rendered view of the scene (small JPEG)
    POST /command     -> {text}  ->  plan + execute, returns log + world state
    POST /reset       -> return blocks/arm to start
    GET  /state       -> current world model (JSON)
    GET  /healthz     -> liveness + whether the LLM key is configured

All PyBullet access is confined to a single worker thread (PyBullet is not
thread-safe); Flask request threads only touch thread-safe manager methods.
"""
import threading

from flask import Flask, request, jsonify, send_file, render_template
import io

from api import config
from api.robot_controller import RobotController
from api.simulation import SimulationManager, Command, RESET
from api.llm_agent import RobotBrain
from api.coordinator import Coordinator

RENDER_SIZE = (480, 360)   # JPEG at this size renders fast even on free CPU

app = Flask(__name__)

# Shared sim, initialized by the worker thread.
_manager = None
_coordinator = None
_ready = threading.Event()
_command_lock = threading.Lock()  # serialize commands (single shared sandbox)


def _sim_worker():
    """Owns PyBullet for its whole lifetime."""
    global _manager, _coordinator
    robot = RobotController(use_gui=False)
    manager = SimulationManager(robot, realtime=True, render_size=RENDER_SIZE)
    coordinator = Coordinator(manager, RobotBrain() if config.GEMINI_API_KEY else None)
    _manager = manager
    _coordinator = coordinator
    _ready.set()
    manager.run()  # blocks (this thread)


threading.Thread(target=_sim_worker, daemon=True).start()
_ready.wait(timeout=30)


@app.route("/")
def index():
    return render_template("index.html", llm_ready=bool(config.GEMINI_API_KEY))


def _placeholder_jpeg():
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", RENDER_SIZE, (12, 15, 23)).save(buf, format="JPEG", quality=50)
    return buf.getvalue()


_PLACEHOLDER = _placeholder_jpeg()


@app.route("/frame.jpg")
def frame():
    jpg = (_manager.get_frame() if _manager else None) or _PLACEHOLDER
    resp = send_file(io.BytesIO(jpg), mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/command", methods=["POST"])
def command():
    text = (request.get_json(force=True) or {}).get("text", "").strip()
    if not text:
        return jsonify({"status": "error", "log": ["[SYS] Empty command."]}), 400
    if not config.GEMINI_API_KEY:
        return jsonify({
            "status": "error",
            "log": ["[SYS] LLM not configured on the server (set the GEMINI_API_KEY secret)."],
        }), 503
    # New web command preempts any in-flight motion, then runs.
    _manager.request_preempt()
    with _command_lock:
        status, log = _coordinator.handle(text)
    return jsonify({"status": status, "log": log, "state": _manager.get_state()})


@app.route("/reset", methods=["POST"])
def reset():
    _manager.request_preempt()
    with _command_lock:
        cmd = Command(RESET)
        _manager.submit(cmd)
        status, msg = cmd.wait(timeout=15)
    return jsonify({"status": status, "message": msg, "state": _manager.get_state()})


@app.route("/state")
def state():
    return jsonify(_manager.get_state() if _manager else {})


@app.route("/healthz")
def healthz():
    return jsonify({"ready": _ready.is_set(), "llm": bool(config.GEMINI_API_KEY)})


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port, threaded=True)
