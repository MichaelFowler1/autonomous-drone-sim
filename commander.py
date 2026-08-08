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
import vision as VIS

ACTIONS = {
    "takeoff", "land", "goto", "explore", "stop", "return_home",
    "orbit", "status", "look", "set_altitude", "seek",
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
- seek:         {"target": "<short description of the thing to fly to>"}
- orbit:        {"radius": float (optional, default 5), "x": float (optional), "y": float (optional)}
- set_altitude: {"z": float}
- all others:   {}

goto is for numeric coordinates the operator gives you. seek is for a thing \
described visually rather than by coordinates -- "go to the blue building", \
"fly over to that tree". Put the description in "target" and do NOT invent \
x/y for it; the drone locates it with its own camera.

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
    # Same verbs but no coordinates: the operator is pointing at something,
    # so let the camera find it rather than guessing a waypoint.
    m = re.search(r"\b(?:go ?to|fly (?:to|over to)|head (?:to|for|over to)|"
                  r"approach|find|locate)\b\s+(.+)", t)
    if m and not nums:
        target = re.sub(r"^(the|that|a|an)\s+", "", m.group(1).strip()).strip(" .!?")
        if target:
            return Command("seek", {"target": target},
                           say=f"Looking for {target}.", raw=text)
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


def _frame_to_png_b64(rgb, min_side=480):
    """Encode a frame for a vision model.

    Only upscales a frame that arrives smaller than `min_side`, and does it
    bilinearly rather than nearest. The old version hard-resized every frame
    to 640x480 with NEAREST, which turned a 160x120 mapping frame into a wall
    of hard-edged blocks -- a large part of why a 7B model called the
    buildings "stacked cardboard boxes". A frame already rendered at vision
    resolution is now sent through untouched.
    """
    from PIL import Image
    img = Image.fromarray(rgb)
    if min(img.size) < min_side:
        scale = min_side / float(min(img.size))
        img = img.resize((int(img.width * scale), int(img.height * scale)),
                         Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.standard_b64encode(buf.getvalue()).decode()


def _first_json_object(text):
    """Span of the first brace-balanced object, ignoring braces inside strings.

    A regex can't do this. `{.*}` spans everything from the first brace to the
    last, which silently concatenates two objects into invalid JSON -- and a
    grounding model asked to find "a building" in a street full of them really
    does reply with one object per building. `{.*?}` fails the other way, on
    the nested "args" object in a command.
    """
    start = text.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def _extract_json(raw):
    """Pull a JSON object out of a model reply.

    Small models wrap JSON in code fences and chat prose far more often than
    the large ones, so don't trust the whole reply to parse.
    """
    out = re.sub(r"^```(?:json)?|```$", "", str(raw).strip(), flags=re.M).strip()
    try:
        return json.loads(out)
    except Exception:
        pass
    span = _first_json_object(out)
    if span is None:
        return None
    try:
        return json.loads(span)
    except Exception:
        return None


def _extract_command(raw, text):
    data = _extract_json(raw)
    if not isinstance(data, dict):
        return None
    action = data.get("action")
    if action in ACTIONS:
        return Command(action, data.get("args") or {}, data.get("say"), text)
    return None


LOCATE_PROMPT = """Find this in the image: "{what}"

Reply with ONLY a JSON object, no prose and no code fences:
{{"found": true, "point": [x, y], "label": "<what you actually see there>"}}

x and y are the CENTRE of that thing in normalized image coordinates, where
0.0 0.0 is the top-left corner and 1.0 1.0 is the bottom-right.
If it is not visible in this image, reply {{"found": false}}.
Do not guess a location for something you cannot see."""


class _Backend:
    """Common interface. The keyword parser is always the safety net.

    `parse` and `_ask_image` are what a backend actually implements; the
    prompt wording and response handling for looking and locating live here
    so both providers behave identically.
    """

    enabled = False
    name = "none"
    vision = False
    vision_model = None

    def parse(self, text, context):
        return None

    def _ask_image(self, rgb, prompt, max_tokens=300):
        raise NotImplementedError

    def _no_vision(self, rgb):
        return (f"(No vision model configured. Frame is "
                f"{rgb.shape[1]}x{rgb.shape[0]} px.)")

    def describe_view(self, rgb, question=None):
        if not self.vision:
            return self._no_vision(rgb)
        try:
            return _console_safe(
                self._ask_image(rgb, SCENE_HINT + (question or DEFAULT_LOOK)))
        except Exception as e:
            return f"(vision call failed: {e})"

    def locate(self, rgb, what):
        """Find `what` in the frame. Returns (px, py, label) or (None, why).

        Deliberately allows the model to answer "not visible" -- a grounding
        model that always returns coordinates will happily aim the drone at
        something that isn't there.
        """
        if not self.vision:
            return None, "no vision model configured"
        try:
            raw = self._ask_image(rgb, SCENE_HINT + LOCATE_PROMPT.format(what=what),
                                  max_tokens=200)
        except Exception as e:
            return None, f"vision call failed: {e}"

        data = _extract_json(raw)
        if data is None:
            return None, f"could not read a location from: {raw.strip()[:90]!r}"
        if not data.get("found", True):
            return None, f"{self.vision_model or self.name} cannot see {what!r}"

        pt = data.get("point") or data.get("center") or data.get("centre")
        box = data.get("box") or data.get("bbox") or data.get("bounding_box")
        try:
            if pt is not None and len(pt) >= 2:
                px, py = VIS.normalized_to_pixel(pt[0], pt[1])
            elif box is not None and len(box) >= 4:
                px, py = VIS.box_centre(box[:4])
            else:
                return None, f"no usable coordinates in reply: {raw.strip()[:90]!r}"
        except (TypeError, ValueError) as e:
            return None, f"bad coordinates from the model ({e})"
        # Models sometimes copy the "<what you see>" placeholder shape from the
        # prompt back into the answer.
        label = str(data.get("label") or what).strip().strip("<>").strip()
        return (px, py, (label or what)[:60]), None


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

    def _ask_image(self, rgb, prompt, max_tokens=300):
        b64 = _frame_to_png_b64(rgb)
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64",
                                             "media_type": "image/png", "data": b64}},
                {"type": "text", "text": prompt},
            ]}],
        )
        return "".join(b.text for b in msg.content if b.type == "text").strip()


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

    def _no_vision(self, rgb):
        hint = (f" Pull one with: ollama pull {self.vision_model}"
                if self.vision_model else
                " Set LLM_PROVIDER to a vision model -- gemini is the free one.")
        return f"({self.name} has no vision model available.{hint})"

    def _ask_image(self, rgb, prompt, max_tokens=300):
        b64 = _frame_to_png_b64(rgb)
        return self._chat([{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url",
             "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]}], max_tokens, want_json=False,
            model=self.vision_model or self.model,
            timeout=C.LLM_VISION_TIMEOUT).strip()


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
