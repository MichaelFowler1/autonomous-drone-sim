"""Natural-language command layer.

Reads plain English from stdin on a background thread and turns it into
structured commands. Uses the Anthropic API when ANTHROPIC_API_KEY is set,
and falls back to a keyword parser so the sim is fully usable offline.
"""
import base64
import io
import json
import os
import queue
import re
import sys
import threading

import numpy as np

import config as C

ACTIONS = {
    "takeoff", "land", "goto", "explore", "stop", "return_home",
    "orbit", "status", "look", "set_altitude",
}

SYSTEM_PROMPT = """You are the command interpreter for an autonomous quadrotor \
flying in a simulated 50m x 50m outdoor area containing scattered buildings. \
The origin (0,0) is the home/launch pad at the centre. x is east, y is north, \
both roughly -25..25 metres. The drone builds its own occupancy map as it flies.

Translate the operator's message into exactly one JSON command. Reply with ONLY \
the JSON object, no prose, no code fences.

Schema:
{"action": <one of takeoff|land|goto|explore|stop|return_home|orbit|status|look|set_altitude>,
 "args": {...},
 "say": "<one short sentence confirming what you're doing>"}

Args by action:
- goto:         {"x": float, "y": float, "z": float (optional)}
- orbit:        {"radius": float (optional, default 5), "x": float (optional), "y": float (optional)}
- set_altitude: {"z": float}
- all others:   {}

Guidance:
- "explore" / "look around" / "map the area" -> explore
- "come back" / "go home" -> return_home
- "what do you see" / "describe" -> look
- "how are you doing" / "where are you" -> status
- Relative directions ("go north 10m") should be resolved against the drone \
position given in the operator message context.
"""


class Command:
    def __init__(self, action, args=None, say=None, raw=""):
        self.action = action
        self.args = args or {}
        self.say = say
        self.raw = raw

    def __repr__(self):
        return f"Command({self.action}, {self.args})"


# --------------------------------------------------------------------- fallback
def keyword_parse(text):
    t = text.lower().strip()
    nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", t)]

    if re.search(r"\b(take ?off|launch|lift off|arm)\b", t):
        return Command("takeoff", say="Taking off.")
    if re.search(r"\b(land|touch down|set down)\b", t):
        return Command("land", say="Landing.")
    if re.search(r"\b(home|come back|return|rtl)\b", t):
        return Command("return_home", say="Returning home.")
    if re.search(r"\b(stop|hold|halt|hover|freeze|wait)\b", t):
        return Command("stop", say="Holding position.")
    if re.search(r"\b(explore|map|search|look around|wander|survey|scout)\b", t):
        return Command("explore", say="Exploring.")
    if re.search(r"\b(orbit|circle|loiter|around)\b", t):
        r = nums[0] if nums else 5.0
        return Command("orbit", {"radius": r}, say=f"Orbiting at {r:g} m.")
    if re.search(r"\b(see|describe|what.?s there|camera|view|look at)\b", t):
        return Command("look", say="Looking.")
    if re.search(r"\b(status|where|how are you|report|position)\b", t):
        return Command("status", say="Status:")
    if re.search(r"\b(altitude|height|climb|descend|higher|lower)\b", t) and nums:
        return Command("set_altitude", {"z": abs(nums[0])}, say=f"Altitude {abs(nums[0]):g} m.")
    if re.search(r"\b(go ?to|fly to|move to|head to|waypoint|navigate)\b", t) and len(nums) >= 2:
        args = {"x": nums[0], "y": nums[1]}
        if len(nums) >= 3:
            args["z"] = nums[2]
        return Command("goto", args, say=f"Flying to ({nums[0]:g}, {nums[1]:g}).")
    if len(nums) >= 2:
        return Command("goto", {"x": nums[0], "y": nums[1]},
                       say=f"Flying to ({nums[0]:g}, {nums[1]:g}).")
    return None


# ------------------------------------------------------------------------- LLM
class LLMBackend:
    def __init__(self):
        self.client = None
        self.enabled = False
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            return
        try:
            import anthropic
            self.client = anthropic.Anthropic(api_key=key)
            self.enabled = True
        except Exception as e:
            print(f"[commander] Anthropic SDK unavailable ({e}); using keyword parser.")

    def parse(self, text, context):
        if not self.enabled:
            return None
        try:
            msg = self.client.messages.create(
                model=C.LLM_MODEL,
                max_tokens=C.LLM_MAX_TOKENS,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user",
                           "content": f"Drone state: {context}\n\nOperator: {text}"}],
            )
            out = "".join(b.text for b in msg.content if b.type == "text").strip()
            out = re.sub(r"^```(?:json)?|```$", "", out, flags=re.M).strip()
            data = json.loads(out)
            action = data.get("action")
            if action in ACTIONS:
                return Command(action, data.get("args") or {}, data.get("say"), text)
        except Exception as e:
            print(f"[commander] LLM parse failed ({e}); falling back.")
        return None

    def describe_view(self, rgb, question="What do you see? Two sentences max."):
        """Send the onboard camera frame to a vision model."""
        if not self.enabled:
            return ("(No API key set -- vision description needs ANTHROPIC_API_KEY. "
                    f"Frame is {rgb.shape[1]}x{rgb.shape[0]} px.)")
        try:
            from PIL import Image
            buf = io.BytesIO()
            Image.fromarray(rgb).resize((640, 480), Image.NEAREST).save(buf, format="PNG")
            b64 = base64.standard_b64encode(buf.getvalue()).decode()
            msg = self.client.messages.create(
                model=C.LLM_MODEL,
                max_tokens=300,
                messages=[{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64",
                                                 "media_type": "image/png", "data": b64}},
                    {"type": "text", "text":
                        "This is the forward camera of a drone flying in a simulated "
                        "world of coloured box buildings on a grey ground plane. " + question},
                ]}],
            )
            return "".join(b.text for b in msg.content if b.type == "text").strip()
        except Exception as e:
            return f"(vision call failed: {e})"


# -------------------------------------------------------------------- frontend
class Commander:
    """Owns the stdin thread and the command queue."""

    def __init__(self):
        self.q = queue.Queue()
        self.llm = LLMBackend()
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.context_fn = lambda: ""

    def start(self, context_fn=None):
        if context_fn:
            self.context_fn = context_fn
        self.thread.start()
        mode = "LLM (Anthropic)" if self.llm.enabled else "keyword parser"
        print(f"[commander] ready -- {mode}. Type a command and press Enter.")

    def _reader(self):
        while not self._stop.is_set():
            try:
                line = sys.stdin.readline()
            except Exception:
                break
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            if line.lower() in {"quit", "exit"}:
                self.q.put(Command("quit", raw=line))
                continue
            cmd = self.llm.parse(line, self.context_fn()) or keyword_parse(line)
            if cmd is None:
                print(f"[commander] didn't understand: {line!r}")
                print("            try: takeoff / explore / goto 10 -5 / "
                      "orbit 6 / what do you see / status / home / land")
                continue
            self.q.put(cmd)

    def poll(self):
        try:
            return self.q.get_nowait()
        except queue.Empty:
            return None

    def stop(self):
        self._stop.set()
