"""Central configuration for the autonomous drone simulation."""
import numpy as np

# ---------------------------------------------------------------- simulation
SIM_HZ = 240              # physics steps per second
CAMERA_HZ = 10            # camera render + mapping rate
PLANNER_HZ = 2            # replanning rate
GRAVITY = 9.81

# ---------------------------------------------------------------- airframe
MASS = 0.9                # kg
ARM_LENGTH = 0.15         # m, motor distance from center
INERTIA = np.array([0.008, 0.008, 0.015])   # kg m^2, diagonal
MAX_MOTOR_THRUST = 6.0    # N per motor -> thrust/weight ~2.7
TORQUE_TO_THRUST = 0.016  # km/kf, yaw torque per newton of thrust
LINEAR_DRAG = 0.15        # N per (m/s)
BODY_RADIUS = 0.35        # m, used for obstacle inflation

# ---------------------------------------------------------------- controller
# Cascaded: position -> velocity -> attitude (SO(3)) -> body rates -> motors
KP_POS = np.array([1.2, 1.2, 1.6])
KP_VEL = np.array([3.2, 3.2, 5.0])
KI_VEL = np.array([0.4, 0.4, 1.2])
KP_ATT = np.array([9.0, 9.0, 3.0])
KP_RATE = np.array([22.0, 22.0, 8.0])

MAX_SPEED_XY = 3.0        # m/s
MAX_SPEED_Z = 1.5         # m/s
MAX_TILT = np.deg2rad(30)
VEL_I_LIMIT = 3.0

# ---------------------------------------------------------------- camera
CAM_WIDTH = 160
CAM_HEIGHT = 120
CAM_FOV = 75.0            # vertical FOV, degrees
CAM_NEAR = 0.08
CAM_FAR = 18.0
CAM_PITCH = np.deg2rad(-8.0)   # slight downward tilt
CAM_MAX_RANGE = 14.0      # trusted sensing range for mapping

# TINY_RENDERER lighting. The stock defaults render the world dark enough that
# facades and foliage lose contrast, which costs the vision model detail and
# makes the depth view harder to read. Affects RGB only -- depth is geometric.
CAM_LIGHT_DIR = [0.6, 0.5, 1.0]
CAM_LIGHT_AMBIENT = 1.1
CAM_LIGHT_DIFFUSE = 0.7
CAM_LIGHT_SPECULAR = 0.05

# Frames sent to a vision model are rendered separately, at higher resolution.
# 160x120 is the right size for mapping -- it runs 10x a second and the ray
# tracer doesn't need more -- but upscaling it 4x for the model gave it a
# blocky mess to interpret, which is a large part of why a 7B model described
# buildings as "stacked cardboard boxes". This costs nothing in the flight
# loop: it renders only when you ask to look at something.
# Keep the same 4:3 aspect or the FOV no longer matches the mapping camera.
VISION_WIDTH = 480
VISION_HEIGHT = 360

# PyBullet's GUI window will use the whole GPU if you let it. Shadows are the
# expensive part; turning them off leaves headroom for a local model sharing
# the card. Set True if you want the prettier 3D view and aren't running one.
GUI_SHADOWS = False

# Which renderer produces the onboard frames. "pybullet" keeps the repo
# standalone (no Unreal install needed); "colosseum" pulls photorealistic
# frames from UE5 over RPC and falls back to pybullet if it can't connect.
CAMERA_BACKEND = "pybullet"     # "pybullet" | "colosseum"

# ---------------------------------------------------------------- colosseum
COLOSSEUM_IP = "127.0.0.1"
COLOSSEUM_PORT = 41451
COLOSSEUM_VEHICLE = "Drone1"
COLOSSEUM_CAMERA = "0"
COLOSSEUM_TIMEOUT = 30         # s, RPC timeout
# Metres to hold the airframe BEHIND the camera when mirroring the pose.
# Found by testing against a real Blocks build: mirroring the camera pose
# directly puts the vehicle origin exactly where the camera is, so every frame
# is filled with the drone's own mesh. Offsetting the body backwards along the
# view direction moves the mesh out of shot. Must match the Cameras."0".X
# value in settings.json, which the generator below keeps in step.
COLOSSEUM_CAM_OFFSET = 0.8
# Unreal measures NED from the PlayerStart. If the UE level's origin doesn't
# line up with this sim's origin, put the sim-frame offset here.
COLOSSEUM_ORIGIN_OFFSET = np.array([0.0, 0.0, 0.0])
# Cap the render thread so it can't monopolise the GPU. 0 = uncapped.
COLOSSEUM_MAX_FPS = 30

# ---------------------------------------------------------------- mapping
MAP_SIZE = 60.0           # metres, square, centred on origin
MAP_RES = 0.25            # metres per cell
LOGODDS_HIT = 0.85
LOGODDS_MISS = 0.35
LOGODDS_MIN = -4.0
LOGODDS_MAX = 6.0
OCC_THRESH = 0.7          # logodds above this -> occupied
FREE_THRESH = -0.7        # logodds below this -> free
# rays steeper than this are discarded (they hit ground, not walls)
MAX_RAY_ELEVATION = np.deg2rad(12.0)
MIN_OBSTACLE_HEIGHT = 0.40   # m, hits below this are the ground, not a wall
MIN_MAPPING_ALTITUDE = 0.60  # m, don't map while sitting on the pad

# ---------------------------------------------------------------- exploration
FRONTIER_MIN_CLUSTER = 4      # cells
FRONTIER_SIZE_WEIGHT = 1.2    # utility = size*w - distance
GOAL_REACHED_RADIUS = 1.2     # m
WAYPOINT_LOOKAHEAD = 1.5      # m
CRUISE_ALTITUDE = 2.0         # m

# ---------------------------------------------------------------- world
WORLD_HALF_EXTENT = 25.0   # metres from origin to boundary wall
N_BUILDINGS = 18
WORLD_SEED = 7
# "full" gives varied rooflines plus trees, lamp posts and parked cars.
# "lite" keeps the same building footprints but drops the props and roof
# detail, which roughly halves the number of bodies TINY_RENDERER has to
# rasterise -- worth it when you're iterating and want the sim back at full
# speed. Building positions are identical either way.
WORLD_DETAIL = "full"      # "full" | "lite"
HOME = np.array([0.0, 0.0, 0.0])

# ---------------------------------------------------------------- llm
LLM_MAX_TOKENS = 400
# Measured on an idle RTX 3080, qwen2.5vl:7b answers a command in ~330 ms
# (worst case ~900 ms). It climbs to 18-20 s when something else is using the
# GPU -- a game, or a heavy renderer. 12 s is set so contention degrades to
# the instant keyword parser instead of leaving the operator waiting.
LLM_TIMEOUT = 12          # s, per request

# Vision is a different workload: the image has to be encoded, the reply is
# longer, and locally the vision model usually has to be swapped into VRAM
# first because two 7B models don't fit on a 10 GB card together. Measured on
# an idle 3080: 25 s on the swap, 1.1 s once resident. `what do you see` is an
# occasional, operator-initiated request and the drone keeps flying while it
# runs, so it gets a much longer leash than command parsing.
LLM_VISION_TIMEOUT = 90   # s

# ------------------------------------------------------------ visual seeking
# Turning "go to the blue building" into a goal. The vision model only picks
# the goal; the planner, the safety guards and the controller are untouched,
# so a misidentified target is a wrong destination, never a collision.
VISUAL_STANDOFF = 4.0       # m, stop this far short of the thing you aimed at
VISUAL_MIN_RANGE = 1.5      # m, closer than this and you're already there
VISUAL_MIN_ALTITUDE = 1.0   # m, goal altitude clamp
VISUAL_MAX_ALTITUDE = 8.0   # m

# Which service interprets plain-English commands. "auto" takes the first one
# below that has a usable key (or, for ollama, a reachable server) and falls
# back to the offline keyword parser if none do -- so the sim always runs.
#
# Every provider except anthropic speaks the OpenAI chat-completions format,
# which is why one backend covers all of them. Model names on free tiers drift
# constantly; if a call 404s on the model, change `model` here, not the code.
LLM_PROVIDER = "ollama"

LLM_PROVIDERS = {
    "anthropic": dict(
        kind="anthropic", model="claude-sonnet-5",
        key_env="ANTHROPIC_API_KEY", vision=True,
        note="paid, best quality, vision"),
    # Local. One vision-language model does commands AND looking, so nothing
    # ever swaps in VRAM -- two 7B models don't fit in 10 GB together, and a
    # 25 s swap between every command and every look makes visual seeking
    # unusable. qwen2.5vl also returns coordinates, which plain chat models
    # can't do and which is what "go to that building" needs.
    "ollama": dict(
        kind="openai", base_url="http://localhost:11434/v1",
        model="qwen2.5vl:7b", vision_model="qwen2.5vl:7b", key_env=None,
        note="local, free forever, no key, commands + vision in one model"),
    "groq": dict(
        kind="openai", base_url="https://api.groq.com/openai/v1",
        model="llama-3.3-70b-versatile", key_env="GROQ_API_KEY", vision=False,
        note="free tier, very fast"),
    "cerebras": dict(
        kind="openai", base_url="https://api.cerebras.ai/v1",
        model="llama-3.3-70b", key_env="CEREBRAS_API_KEY", vision=False,
        note="free tier, generous daily tokens"),
    "gemini": dict(
        kind="openai",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        model="gemini-2.5-flash", key_env="GEMINI_API_KEY", vision=True,
        note="free tier, vision -- the only free option for 'what do you see'"),
    "openrouter": dict(
        kind="openai", base_url="https://openrouter.ai/api/v1",
        model="meta-llama/llama-3.3-70b-instruct:free",
        key_env="OPENROUTER_API_KEY", vision=False,
        note="free tier, many models behind one key"),
    "mistral": dict(
        kind="openai", base_url="https://api.mistral.ai/v1",
        model="mistral-small-latest", key_env="MISTRAL_API_KEY", vision=False,
        note="free tier"),
}

# Order "auto" tries them in: local first (no key, no quota), then the free
# hosted tiers, then the paid one.
LLM_AUTO_ORDER = ["ollama", "groq", "cerebras", "gemini", "openrouter",
                  "mistral", "anthropic"]

LLM_MODEL = LLM_PROVIDERS["anthropic"]["model"]   # kept for compatibility
