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
import urllib.error
import urllib.request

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
# Deliberately says nothing about what is IN the shot. An earlier version
# listed the contents ("buildings, trees, lamp posts, parked cars") as helpful
# context; Claude used it as framing, but a 7B local vision model just echoed
# the list straight back instead of looking at the image. Give the viewpoint,
# never the answer.
SCENE_HINT = "This is the forward-facing camera of a small drone in flight. "
DEFAULT_LOOK = ("Describe what is actually visible in the image, in two "
                "sentences. Name the structures and objects you can see and "
                "roughly where they are.")


def _console_safe(text):
    """Strip anything the terminal's codepage can't encode.

    Models happily return em dashes and smart quotes; a Windows console
    running cp1252 raises UnicodeEncodeError on those, which would take down
    the print in main.py mid-flight. Losing a glyph beats losing the session.
    """
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        text.encode(enc)
        return text
    except (UnicodeEncodeError, LookupError):
        return text.encode(enc, "replace").decode(enc, "replace")


def _frame_to_png_b64(rgb, size=(640, 480)):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgb).resize(size, Image.NEAREST).save(buf, format="PNG")
    return base64.standard_b64encode(buf.getvalue()).decode()


def _extract_command(raw, text):
    """Pull a Command out of whatever the model replied with.

    Free-tier models wrap JSON in code fences and prose far more often than
    the paid ones, so grab the outermost object rather than trusting the
    whole reply to parse.
    """
    out = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    try:
        data = json.loads(out)
    except Exception:
        m = re.search(r"\{.*\}", out, re.S)
        if not m:
            return None
        try:
            data = json.loads(m.group(0))
        except Exception:
            return None
    action = data.get("action")
    if action in ACTIONS:
        return Command(action, data.get("args") or {}, data.get("say"), text)
    return None


class _Backend:
    """Common interface. The keyword parser is always the safety net."""

    enabled = False
    name = "none"
    vision = False

    def parse(self, text, context):
        return None

    def describe_view(self, rgb, question=""):
        return (f"(No vision model configured. Frame is "
                f"{rgb.shape[1]}x{rgb.shape[0]} px.)")


class AnthropicBackend(_Backend):
    vision = True

    def __init__(self, cfg):
        self.cfg = cfg
        self.model = cfg["model"]
        self.name = f"anthropic/{self.model}"
        key = os.environ.get(cfg["key_env"])
        if not key:
            return
        try:
            import anthropic
            self.client = anthropic.Anthropic(api_key=key)
            self.enabled = True
        except Exception as e:
            print(f"[commander] Anthropic SDK unavailable ({e}).")

    def parse(self, text, context):
        try:
            msg = self.client.messages.create(
                model=self.model,
                max_tokens=C.LLM_MAX_TOKENS,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user",
                           "content": f"Drone state: {context}\n\nOperator: {text}"}],
            )
            raw = "".join(b.text for b in msg.content if b.type == "text")
            return _extract_command(raw, text)
        except Exception as e:
            print(f"[commander] LLM parse failed ({e}); falling back.")
        return None

    def describe_view(self, rgb, question=None):
        try:
            question = question or DEFAULT_LOOK
            b64 = _frame_to_png_b64(rgb)
            msg = self.client.messages.create(
                model=self.model,
                max_tokens=300,
                messages=[{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64",
                                                 "media_type": "image/png", "data": b64}},
                    {"type": "text", "text": SCENE_HINT + question},
                ]}],
            )
            return _console_safe(
                "".join(b.text for b in msg.content if b.type == "text").strip())
        except Exception as e:
            return f"(vision call failed: {e})"


class OpenAICompatBackend(_Backend):
    """Any service speaking OpenAI chat-completions.

    Covers Ollama, Groq, Cerebras, Gemini, OpenRouter and Mistral from one
    implementation -- they differ only in base URL, model name and which env
    var holds the key. Uses urllib so this costs no extra dependency.
    """

    def __init__(self, cfg, provider):
        self.cfg = cfg
        self.base = cfg["base_url"].rstrip("/")
        self.model = cfg["model"]
        self.vision = bool(cfg.get("vision"))
        self.name = f"{provider}/{self.model}"
        self.vision_model = cfg.get("vision_model")
        self.vision = bool(cfg.get("vision")) or bool(self.vision_model)
        self.key = os.environ.get(cfg["key_env"]) if cfg.get("key_env") else None
        self._no_json_mode = False        # set if the server rejects it once
        self.detail = ""

        if cfg.get("key_env"):
            if not self.key:
                self.detail = f"{cfg['key_env']} not set"
                return
            self.enabled = True
            return

        # Local server: reachable AND actually holding the model. A running
        # Ollama with nothing pulled would otherwise report ready and then
        # 404 on the first command.
        up, models = self._local_models()
        if not up:
            self.detail = f"no server on {self.base}"
            return
        if not self._have(self.model, models):
            self.detail = (f"model {self.model!r} not pulled "
                           f"({len(models)} available)")
            return
        if self.vision_model and not self._have(self.vision_model, models):
            self.vision = False           # commands still work, vision won't
        self.enabled = True

    def _local_models(self):
        try:
            root = self.base[:-3] if self.base.endswith("/v1") else self.base
            with urllib.request.urlopen(root + "/api/tags", timeout=2.0) as r:
                data = json.loads(r.read().decode())
            return True, [m.get("name", "") for m in data.get("models", [])]
        except Exception:
            return False, []

    @staticmethod
    def _have(want, models):
        """Ollama reports 'qwen2.5:7b'; treat a bare name as ':latest'."""
        want = want if ":" in want else want + ":latest"
        return any(m == want or m.split(":")[0] == want.split(":")[0]
                   for m in models)

    def _post(self, payload, timeout=None):
        req = urllib.request.Request(
            self.base + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json",
                     **({"Authorization": f"Bearer {self.key}"} if self.key else {})},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout or C.LLM_TIMEOUT) as r:
            body = json.loads(r.read().decode())
        return body["choices"][0]["message"]["content"] or ""

    def _chat(self, messages, max_tokens, want_json, model=None, timeout=None):
        payload = {"model": model or self.model, "messages": messages,
                   "max_tokens": max_tokens}
        if want_json and not self._no_json_mode:
            payload["response_format"] = {"type": "json_object"}
        try:
            return self._post(payload, timeout)
        except urllib.error.HTTPError as e:
            # Not every free endpoint supports JSON mode. Drop it and retry
            # once rather than losing the command.
            if want_json and not self._no_json_mode and e.code in (400, 404, 422):
                self._no_json_mode = True
                payload.pop("response_format", None)
                return self._post(payload, timeout)
            raise

    def parse(self, text, context):
        try:
            raw = self._chat(
                [{"role": "system", "content": SYSTEM_PROMPT},
                 {"role": "user",
                  "content": f"Drone state: {context}\n\nOperator: {text}"}],
                C.LLM_MAX_TOKENS, want_json=True)
            return _extract_command(raw, text)
        except Exception as e:
            print(f"[commander] LLM parse failed ({e}); falling back.")
        return None

    def describe_view(self, rgb, question=None):
        if not self.vision:
            hint = (f" Pull one with: ollama pull {self.vision_model}"
                    if self.vision_model else
                    " Set LLM_PROVIDER to a vision model -- gemini is the free one.")
            return f"({self.name} has no vision model available.{hint})"
        try:
            question = question or DEFAULT_LOOK
            b64 = _frame_to_png_b64(rgb)
            raw = self._chat([{"role": "user", "content": [
                {"type": "text", "text": SCENE_HINT + question},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ]}], 300, want_json=False, model=self.vision_model or self.model,
                timeout=C.LLM_VISION_TIMEOUT)
            return _console_safe(raw.strip())
        except Exception as e:
            return f"(vision call failed: {e})"


def make_llm(provider=None):
    """Build the configured backend, or the first usable one under "auto"."""
    provider = (provider or C.LLM_PROVIDER).lower()

    def build(nm):
        cfg = C.LLM_PROVIDERS.get(nm)
        if cfg is None:
            print(f"[commander] unknown LLM_PROVIDER {nm!r}; using keyword parser.")
            return _Backend()
        if cfg["kind"] == "anthropic":
            return AnthropicBackend(cfg)
        return OpenAICompatBackend(cfg, nm)

    if provider != "auto":
        b = build(provider)
        if not b.enabled:
            why = getattr(b, "detail", "") or "not configured"
            print(f"[commander] {provider} unavailable: {why}. "
                  "Using the offline keyword parser.")
        return b

    for nm in C.LLM_AUTO_ORDER:
        b = build(nm)
        if b.enabled:
            return b
    return _Backend()


def status():
    """Which providers are usable right now, and why the others aren't."""
    rows = []
    for nm in C.LLM_AUTO_ORDER:
        cfg = C.LLM_PROVIDERS[nm]
        if cfg["kind"] == "anthropic":
            ok = bool(os.environ.get(cfg["key_env"]))
            why = "ready" if ok else f"{cfg['key_env']} not set"
        elif cfg.get("key_env"):
            ok = bool(os.environ.get(cfg["key_env"]))
            why = "ready" if ok else f"{cfg['key_env']} not set"
        else:
            b = OpenAICompatBackend(cfg, nm)
            ok = b.enabled
            why = "ready" if ok else b.detail
        rows.append((nm, cfg["model"],
                     bool(cfg.get("vision")) or bool(cfg.get("vision_model")),
                     ok, why, cfg.get("note", "")))
    return rows


if __name__ == "__main__":
    print(f"LLM_PROVIDER = {C.LLM_PROVIDER!r}\n")
    print(f"  {'provider':<11} {'vision':<7} {'status':<8} {'model':<38} why")
    for nm, model, vis, ok, why, note in status():
        print(f"  {nm:<11} {'yes' if vis else 'no':<7} "
              f"{'READY' if ok else '-':<8} {model:<38} {why}")
    print()
    active = make_llm()
    print(f"active: {active.name if active.enabled else 'keyword parser (offline)'}")
    for nm, model, vis, ok, why, note in status():
        if note:
            print(f"  {nm:<11} {note}")


# -------------------------------------------------------------------- frontend
class Commander:
    """Owns the stdin thread and the command queue."""

    def __init__(self):
        self.q = queue.Queue()
        self.llm = make_llm()
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.context_fn = lambda: ""

    def start(self, context_fn=None):
        if context_fn:
            self.context_fn = context_fn
        self.thread.start()
        mode = self.llm.name if self.llm.enabled else "keyword parser (offline)"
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
