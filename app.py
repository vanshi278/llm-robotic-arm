"""Web frontend backend — a browser UI for the voice/text robotic arm.

Runs the PyBullet world headless (offscreen rendering) and exposes:
    GET  /            -> the single-page UI
    GET  /frame.png   -> latest rendered view of the scene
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

RENDER_SIZE = (640, 480)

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


@app.route("/frame.png")
def frame():
    png = _manager.get_frame() if _manager else None
    if not png:
        # 1x1 transparent placeholder until the first frame is ready.
        png = bytes.fromhex(
            "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4"
            "890000000a49444154789c6360000002000154a24f9b0000000049454e44ae426082"
        )
    resp = send_file(io.BytesIO(png), mimetype="image/png")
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
