"""Voice/text-controlled robotic arm — full loop (Milestones 1-4).

Pipeline (per the plan of action):
    speech/text  ->  Gemini planner (function calling)  ->  middleware bridge
    ->  deterministic kinematics + control  ->  PyBullet arm

The PyBullet world runs on the MAIN thread (mac-safe GUI). Two background
threads provide interactivity:
    * input thread  — reads typed or spoken commands; each new command instantly
      preempts whatever the arm is currently doing (interruptibility), and
    * worker thread — plans + executes the latest command via the LLM bridge,
      with autonomous retry on deterministic failures.

Run:
    python main.py            # typed commands + GUI
    python main.py --voice    # spoken commands (needs faster-whisper + sounddevice)
    python main.py --no-gui   # headless
"""
import argparse
import threading

from api import config
from api.robot_controller import RobotController
from api.simulation import SimulationManager
from api.llm_agent import RobotBrain
from api.coordinator import Coordinator

QUIT_WORDS = {"quit", "exit", "q", "stop program", "shutdown"}

BANNER = """
=== ROBOTIC ARM ONLINE ===
Speak or type a command. Examples:
  - "hover 10 cm above the blue block"
  - "touch the red block"
  - "pick up the red block and place it where the blue block is"
  - "open the gripper"  /  "go home"
A new command instantly interrupts the current motion. Type 'quit' to exit.
"""


class App:
    def __init__(self, use_gui=True, use_voice=False):
        print("Initializing robot hardware...")
        robot = RobotController(use_gui=use_gui)
        self.sim = SimulationManager(robot, realtime=True)

        print("Initializing AI brain (Gemini)...")
        self.coordinator = Coordinator(self.sim, RobotBrain())

        self.use_voice = use_voice
        self.listener = None

        self._pending = None
        self._has_input = threading.Event()
        self._quit = threading.Event()

    # -------------------------------------------------- input (background)
    def _setup_voice(self):
        from api import voice
        if not voice.voice_available():
            print("[VOICE] faster-whisper / sounddevice not installed — "
                  "falling back to typed input.\n"
                  "        Enable voice with: pip install faster-whisper sounddevice")
            self.use_voice = False
            return
        self.listener = voice.VoiceListener()

    def _read_command(self):
        if self.use_voice and self.listener is not None:
            print("\n[USER] 🎙  Listening... (speak now)")
            text = self.listener.listen_once()
            if text:
                print(f"[USER] heard: \"{text}\"")
            return text
        return input("\n[USER] Command: ").strip()

    def input_loop(self):
        if self.use_voice:
            self._setup_voice()
        print(BANNER)
        while not self._quit.is_set():
            try:
                text = self._read_command()
            except (EOFError, KeyboardInterrupt):
                self.shutdown()
                return
            if not text:
                continue
            if text.lower() in QUIT_WORDS:
                self.shutdown()
                return
            # Interrupt whatever is running, then hand the new command to the worker.
            self.sim.request_preempt()
            self._pending = text
            self._has_input.set()

    # ------------------------------------------------- worker (background)
    def worker_loop(self):
        while not self._quit.is_set():
            if not self._has_input.wait(timeout=0.2):
                continue
            self._has_input.clear()
            text = self._pending
            self._pending = None
            if text:
                self.coordinator.handle(text)

    # ------------------------------------------------------------- lifecycle
    def shutdown(self):
        self._quit.set()
        self.sim.stop()

    def run(self):
        threading.Thread(target=self.input_loop, daemon=True).start()
        threading.Thread(target=self.worker_loop, daemon=True).start()
        try:
            self.sim.run()  # blocks on the main thread until shutdown()
        except KeyboardInterrupt:
            self.shutdown()
        print("System shutdown complete.")


def main():
    parser = argparse.ArgumentParser(description="Voice/text-controlled robotic arm")
    parser.add_argument("--voice", action="store_true", help="use local Whisper speech input")
    parser.add_argument("--no-gui", action="store_true", help="run headless (no PyBullet window)")
    args = parser.parse_args()

    if not config.GEMINI_API_KEY:
        print("[SECURITY] No Gemini API key found. Set GEMINI_API_KEY in your "
              "environment, or put it in a (git-ignored) api_key.txt at the repo root.\n")

    App(use_gui=not args.no_gui, use_voice=args.voice).run()


if __name__ == "__main__":
    main()
