import os
import math
import numpy as np
import pandas as pd
import torch
import pybullet as p
import pybullet_data
import multiprocessing as mp

from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

# =================================================================
# CONFIG
# =================================================================
URDF_PATH  = "HexaDog_ZBD.urdf"
GAITS_CSV  = "merged_gaits.csv"

USE_GUI        = False
NUM_ENVS       = 14
ROBOTS_PER_ENV = 12
SPACING        = 4.5

PHYSICS_FREQ = 240
DT           = 1.0 / PHYSICS_FREQ
CONTROL_DECIMATION = 4
DT_CTRL = DT * CONTROL_DECIMATION   # 1/60 s, matches manual-control loop rate

MAX_EPISODE_STEPS = 1200  

# --- robot geometry (from manual_control.py) ---
L1, L2 = 0.1000, 0.1000
BODY_OFFSET = 0.0544
KNEE_ASSEMBLY_OFFSET = math.pi / 2.0
LEG_MAX_REACH = (L1 + L2) * 0.99

LEG_ORDER  = ["FL", "ML", "RL", "FR", "MR", "RR"]
LEG_PHASES = np.array([0.0, 0.5, 0.0, 0.5, 0.0, 0.5])
LEG_ROOTS_XY = {
    "FL": (0.12, 0.10), "ML": (0.00, 0.10), "RL": (-0.12, 0.10),
    "FR": (0.12, -0.10), "MR": (0.00, -0.10), "RR": (-0.12, -0.10),
}
LX_ROOT = np.array([LEG_ROOTS_XY[l][0] for l in LEG_ORDER])   # (6,)
LY_ROOT = np.array([LEG_ROOTS_XY[l][1] for l in LEG_ORDER])   # (6,)
IS_LEFT  = np.array([l.endswith("L") for l in LEG_ORDER])
IS_RIGHT = np.array([l.endswith("R") for l in LEG_ORDER])
KNEE_OFFSET_PER_LEG = np.where(IS_LEFT, -KNEE_ASSEMBLY_OFFSET, KNEE_ASSEMBLY_OFFSET)

DIRECTION_PARAMS = {
    "forward":  {"step_height": 0.0125, "urdf_x_offset": -0.025},
    "backward": {"step_height": 0.0125, "urdf_x_offset":  0.010},
    "sideways": {"step_height": 0.0150, "urdf_x_offset":  0.005},
    "diagonal": {"step_height": 0.0100, "urdf_x_offset": -0.015},
    "spin":     {"step_height": 0.0125, "urdf_x_offset":  0.020},
}
DIRT_STEP_H = 0.020

# --- height / pitch trim ---
MIN_HEIGHT, MAX_HEIGHT = 0.14, 0.23
DEFAULT_HEIGHT = 0.20
HEIGHT_SPEED = 0.06          # m/s slew toward commanded height
HEIGHT_TRIM_RATE = 0.01      # m per control step at full trim action
PITCH_TRIM_RATE  = 0.01      # rad per control step at full trim action
PITCH_TRIM_MAX   = math.radians(30.0)


LEVEL_MAX_DELTA_XY      = 0.03   # m, xy clamp for manual pitch tilt
LEVEL_CLIMB_MAX_DELTA_Z = 0.15   # m, z clamp for manual pitch tilt (deliberate maneuver, wider budget)

STOP_BLEND_SPEED = 0.08

# --- ramp-mount aids ---
RAMP_CLIMB_HEIGHT_BOOST_K   = 0.05
RAMP_CLIMB_HEIGHT_BOOST_MAX = 0.02
RAMP_DESCEND_DROP_K         = 0.05
RAMP_DESCEND_DROP_MAX       = 0.03
RAMP_WEIGHT_SHIFT_K   = 0.03
RAMP_WEIGHT_SHIFT_MAX = 0.02
RAMP_STEP_BOOST_MAX   = 1.5
RAMP_MOUNT_SPLIT_K   = 0.35
RAMP_MOUNT_SPLIT_MAX = 0.05
RAMP_PITCH_DEADZONE  = math.radians(2.0)


RAMP_ASSIST_PITCH_RATE = 0.01                    # rad per control step at full action
RAMP_ASSIST_PITCH_MAX  = math.radians(20.0)      # clamp on the accumulated value

# --- ramp geometry ---
RAMP_INCLINE_MIN_DEG = 5.0
RAMP_INCLINE_MAX_DEG = 20.0
RAMP_HALF_EXTENTS   = [1.0, 1.0, 0.001]
RAMP_START_X_LOCAL  = 0.25
RAMP_MOUNT_OFFSET   = 0.8   # no longer used for the success threshold (kept for reference)


FLAT_SECTION_LENGTH_M = 1.2

# --- success / fall thresholds ---
YAW_SUCCESS_TOL_RAD = math.radians(15.0)
FALL_ROLL_LIMIT  = math.radians(60)
FALL_PITCH_LIMIT = math.radians(70)
FALL_HEIGHT_MIN  = 0.08

# margin past the flat-section seam that ALL feet must clear before the
# robot is considered fully mounted (avoids counting a toe-touch as success)
MOUNT_FOOT_MARGIN = 0.02  # m

# --- motor limits ---
GLOBAL_MAX_TORQUE   = 1.8
GLOBAL_MAX_VELOCITY = 6.0

# --- reward weights ---
ALIVE_BONUS   = 0.1
W_PROGRESS    = 5.0
W_MILESTONE   = 10.0
W_HEIGHT      = 6.0
W_ROLL        = 3.0
W_YAW         = 2.0
W_LATERAL     = 2.0
W_ROLLRATE    = 0.5
W_PITCHRATE   = 0.3
W_EFFORT      = 0.05
W_ACTION_DELTA = 0.20
W_JOINT_VEL    = 0.001
W_JOINT_ACCEL  = 0.0001   
FALL_PENALTY  = 15.0
SUCCESS_BONUS = 20.0

ACT_DIM = 7
CKPT_DIR = "ramp_mount_joystick_ckpt"
os.makedirs(CKPT_DIR, exist_ok=True)



# Set the REAL number of environment timesteps you want between saves here;
# train() converts it to the correct save_freq using the actual total_envs
# count for your USE_GUI setting.
CHECKPOINT_SAVE_EVERY_TIMESTEPS = 5_000

# Set this to a checkpoint .zip path to continue training from it (e.g. to
# densify checkpoints over just the back half of a run without re-running
# the early steps). Leave as None for a normal fresh run.
RESUME_FROM_CHECKPOINT = None  # e.g. os.path.join(CKPT_DIR, "ppo_ramp_mount_5000000_steps.zip")

# =================================================================
# PPO STABILITY CONTROL (progress-aware, not a blind timestep schedule)
#   Constant LR/clip-range let PPO keep taking full-size steps even once
#   the policy is near-optimal (e.g. success rate > 80%). Near a good
#   solution, advantage estimates get noisier (most of the batch sits
#   right at the fall/succeed boundary), so a full step can knock the
#   policy off a good behavior -> oscillation, then slow decay as it
#   never quite recovers.
#
#   Rather than decaying LR/clip-range as a fixed function of elapsed
#   timesteps (which has no idea whether training is 100 steps from
#   collapsing or still improving fine), AdaptiveLRCallback below reads
#   two live signals after every rollout and only cuts LR/clip-range when
#   they say to:
#     - approx_kl: PPO's own measured policy-update size. A spike well
#       above target_kl means the last update was too aggressive -- cut
#       immediately, regardless of where we are in training.
#     - rolling mean episode reward (SB3's own ep_info_buffer): if it
#       stops improving for `patience` rollouts in a row, the policy has
#       plateaued (or is oscillating in place) -- cut to let it settle.
#   Each cut is multiplicative with a cooldown so we don't over-react to
#   a single noisy rollout, and both values floor out at *_FINAL so
#   training never fully stalls.
# =================================================================
LR_INITIAL   = 3e-4
LR_FINAL     = 3e-5     # raised from 5e-6 -- that floor was low enough to
                         # effectively freeze learning once reached
CLIP_INITIAL = 0.20
CLIP_FINAL   = 0.08     # raised from 0.05 for the same reason
TARGET_KL    = 0.02     # per-epoch early-stop guard inside a single PPO update
N_EPOCHS     = 5

# Schedule for lr / clip_range. Matches the Isaac trainer's SCHEDULE_MODE.
#   "linear"   -- decay LR_INITIAL -> LR_FINAL / CLIP_INITIAL -> CLIP_FINAL
#                 over the run (this is what the Isaac script defaults to)
#   "adaptive" -- the plateau/KL controller (this script's original behavior)
#   "constant" -- hold at *_INITIAL
SCHEDULE_MODE = "linear"

ADAPTIVE_KL_SPIKE_MULT     = 2.0   # cut if approx_kl > this * TARGET_KL
ADAPTIVE_PATIENCE_ROLLOUTS = 8     # rollouts with no reward improvement before cutting
ADAPTIVE_MIN_DELTA         = 0.5   # min mean-episode-reward gain to count as "improving"
ADAPTIVE_FACTOR            = 0.6   # multiplicative cut applied to both lr and clip_range
ADAPTIVE_COOLDOWN_ROLLOUTS = 5     # rollouts to wait after a cut before considering another

# --- recovery side of the controller ---
# Without this, any cut is permanent, and an early/over-cautious cut
# silently caps how far training can ever go -- exactly what produced the
# 82-83% plateau instead of the >90% the old (never-cutting) run reached
# before it eventually oscillated. Recovery lets LR/clip climb back up
# when it's demonstrably safe to: updates are small (well under
# target_kl) AND the policy is still improving, i.e. there's slack being
# left on the table. Recovery steps are smaller/slower than cuts
# (asymmetric) so the controller stays cautious by default.
ADAPTIVE_KL_LOW_MULT        = 0.5   # "safe to speed up" if approx_kl < this * TARGET_KL
ADAPTIVE_RECOVER_PATIENCE   = 6     # consecutive safe+improving rollouts needed before recovering
ADAPTIVE_RECOVER_FACTOR     = 1.25  # multiplicative increase applied on recovery
ADAPTIVE_RECOVER_COOLDOWN   = 3     # shorter cooldown after a recovery step than after a cut


class AdaptiveScheduleValue:
    """A mutable stand-in for SB3's Callable[[float], float] schedule
    interface. SB3 calls this with `progress_remaining` every time it
    updates the optimizer's LR / the PPO clip range, but the value
    returned here is driven externally by AdaptiveLRCallback rather than
    by progress_remaining -- so `learning_rate=adaptive_lr` still behaves
    like a normal SB3 schedule from PPO's point of view, but the number
    it returns reflects actual training signals instead of elapsed time.
    """
    def __init__(self, initial_value):
        self.value = float(initial_value)

    def __call__(self, progress_remaining: float) -> float:
        return self.value


class LinearScheduleValue:
    """Linear decay from initial to final over the run. SB3 passes
    progress_remaining going 1.0 -> 0.0, so value goes initial -> final.
    Mirrors the Isaac trainer's LinearScheduleValue."""
    def __init__(self, initial_value, final_value):
        self.initial = float(initial_value)
        self.final = float(final_value)
        self.value = float(initial_value)

    def __call__(self, progress_remaining: float) -> float:
        p = min(max(float(progress_remaining), 0.0), 1.0)
        self.value = self.final + (self.initial - self.final) * p
        return self.value


def _ramp_geometry(incline_deg, half_x=RAMP_HALF_EXTENTS[0], half_z=RAMP_HALF_EXTENTS[2],
                    start_x=RAMP_START_X_LOCAL):
    incline_rad = math.radians(incline_deg)
    cos_i, sin_i = math.cos(incline_rad), math.sin(incline_rad)
    center_x = start_x + half_x * cos_i - half_z * sin_i
    center_z = half_x * sin_i + half_z * cos_i
    return center_x, center_z


# =================================================================
# GAIT INTERPOLATION TABLES (precomputed once from the CSV, replaces
# the per-frame pandas nearest-row lookup in the manual script with a
# vectorizable np.interp; smooth interpolation instead of row-snapping)
# =================================================================
def _build_gait_tables(csv_path):
    df = pd.read_csv(csv_path, skipinitialspace=True)
    df.columns = df.columns.str.strip()
    df["direction"] = df["direction"].astype(str).str.strip().str.lower()

    tables = {}
    for direction in ["straight", "sideways", "diagonal", "spin"]:
        sub = df[df["direction"] == direction]
        if sub.empty:
            sub = df[df["direction"] == "straight"]
        sub = sub.groupby("speed", as_index=False).mean(numeric_only=True).sort_values("speed")
        tables[direction] = {
            "speed": sub["speed"].to_numpy(dtype=np.float64),
            "freq": sub["frequency"].to_numpy(dtype=np.float64),
            "amp":  sub["step_amplitude"].to_numpy(dtype=np.float64),
            "min":  float(sub["speed"].min()),
            "max":  float(sub["speed"].max()),
        }
    return tables


def _interp_table(tables, direction, norm_mag):
    t = tables[direction]
    target = t["min"] + norm_mag * (t["max"] - t["min"])
    freq = np.interp(target, t["speed"], t["freq"])
    amp = np.interp(target, t["speed"], t["amp"])
    return freq, amp


def get_blended_gait_params_batch(tables, joy_fwd, joy_side, joy_spin, norm_mag, dirt_val):
    """Vectorized version of manual_control.get_blended_gait_params."""
    f = np.abs(joy_fwd); s = np.abs(joy_side); r = np.abs(joy_spin)

    diag_w = np.minimum(f, s) * 2.0
    straight_w = np.maximum(0.0, f - diag_w / 2.0)
    sideways_w = np.maximum(0.0, s - diag_w / 2.0)
    spin_w = r
    total_w = straight_w + sideways_w + diag_w + spin_w
    total_w_safe = np.where(total_w > 1e-3, total_w, 1.0)

    freq_str, amp_str = _interp_table(tables, "straight", norm_mag)
    freq_sid, amp_sid = _interp_table(tables, "sideways", norm_mag)
    freq_dia, amp_dia = _interp_table(tables, "diagonal", norm_mag)
    freq_spi, amp_spi = _interp_table(tables, "spin", r)

    freq = (straight_w * freq_str + sideways_w * freq_sid + diag_w * freq_dia + spin_w * freq_spi) / total_w_safe
    amp  = (straight_w * amp_str + sideways_w * amp_sid + diag_w * amp_dia + spin_w * amp_spi) / total_w_safe

    fwd_key_h = np.where(joy_fwd >= 0.0, DIRECTION_PARAMS["forward"]["step_height"],
                          DIRECTION_PARAMS["backward"]["step_height"])
    fwd_key_x = np.where(joy_fwd >= 0.0, DIRECTION_PARAMS["forward"]["urdf_x_offset"],
                          DIRECTION_PARAMS["backward"]["urdf_x_offset"])

    step_h_normal = (straight_w * fwd_key_h
                      + sideways_w * DIRECTION_PARAMS["sideways"]["step_height"]
                      + diag_w * DIRECTION_PARAMS["diagonal"]["step_height"]
                      + spin_w * DIRECTION_PARAMS["spin"]["step_height"]) / total_w_safe
    urdf_x = (straight_w * fwd_key_x
              + sideways_w * DIRECTION_PARAMS["sideways"]["urdf_x_offset"]
              + diag_w * DIRECTION_PARAMS["diagonal"]["urdf_x_offset"]
              + spin_w * DIRECTION_PARAMS["spin"]["urdf_x_offset"]) / total_w_safe

    # fallback when total_w ~ 0 (robot idle): behave like "straight" preset
    freq = np.where(total_w > 1e-3, freq, freq_str)
    amp = np.where(total_w > 1e-3, amp, amp_str)
    step_h_normal = np.where(total_w > 1e-3, step_h_normal, fwd_key_h)
    urdf_x = np.where(total_w > 1e-3, urdf_x, fwd_key_x)

    # continuous dirt-mode blend (relaxed from the manual script's binary toggle)
    step_h = (1.0 - dirt_val) * step_h_normal + dirt_val * DIRT_STEP_H
    freq = freq * (1.0 - 0.25 * dirt_val)
    amp = amp * (1.0 - 0.25 * dirt_val)

    return freq, amp, step_h, urdf_x


# =================================================================
# VECTORIZED IK  (closed-form 3-DOF, reach-clamped instead of failing)
# =================================================================
def solve_leg_ik_batch(tx, ty, tz, urdf_x_offset):

    x = tx + urdf_x_offset[:, None]
    y = ty
    z_from_thigh = -(tz - BODY_OFFSET)

    hip = np.arctan2(y, -z_from_thigh)
    z_sag = -np.sqrt(y * y + z_from_thigh * z_from_thigh)

    dist = np.sqrt(x * x + z_sag * z_sag)
    max_reach = (L1 + L2) * 0.99
    min_reach = abs(L1 - L2) + 1e-6
    scale = np.ones_like(dist)
    over = dist > max_reach
    under = dist < min_reach
    scale = np.where(over, max_reach / np.maximum(dist, 1e-9), scale)
    scale = np.where(under, min_reach / np.maximum(dist, 1e-9), scale)
    x = x * scale
    z_sag = z_sag * scale
    dist = np.clip(dist * scale, min_reach, max_reach)
    dist_sq = dist * dist

    cos_phi = np.clip((L1 * L1 + L2 * L2 - dist_sq) / (2 * L1 * L2), -1.0, 1.0)
    knee = math.pi - np.arccos(cos_phi)

    alpha = np.arctan2(z_sag, x)
    cos_beta = np.clip((L1 * L1 + dist_sq - L2 * L2) / (2 * L1 * dist), -1.0, 1.0)
    beta = np.arccos(cos_beta)
    thigh = alpha - beta + math.pi / 2.0

    return hip, thigh, knee


# =================================================================
# RAMP-AID / MANUAL-TILT MATH  (vectorized ports of manual_control.py,
# with all IMU-driven automatic balance/leveling removed)
# =================================================================
def compute_ramp_aids_batch(ramp_assist_pitch, step_amplitude, step_h, reach_margin):

    active = np.abs(ramp_assist_pitch) >= RAMP_PITCH_DEADZONE
    sp = np.sin(ramp_assist_pitch)
    asp = np.abs(sp)

    requested_boost = RAMP_CLIMB_HEIGHT_BOOST_K * sp
    boost = np.minimum(np.minimum(requested_boost, reach_margin), RAMP_CLIMB_HEIGHT_BOOST_MAX)
    requested_drop = RAMP_DESCEND_DROP_K * asp
    drop = -np.minimum(np.minimum(requested_drop, reach_margin), RAMP_DESCEND_DROP_MAX)
    height_adjust = np.where(sp > 0.0, boost, drop)
    height_adjust = np.where(active, height_adjust, 0.0)

    weight_shift = np.clip(RAMP_WEIGHT_SHIFT_K * sp, -RAMP_WEIGHT_SHIFT_MAX, RAMP_WEIGHT_SHIFT_MAX)
    weight_shift = np.where(active, weight_shift, 0.0)

    terrain_rise = step_amplitude * np.tan(np.abs(ramp_assist_pitch))
    step_boost = 1.0 + np.minimum(terrain_rise / np.maximum(1e-4, step_h), RAMP_STEP_BOOST_MAX)
    step_boost = np.where(active, step_boost, 1.0)

    mount_bias_gain = np.where(active, RAMP_MOUNT_SPLIT_K * sp, 0.0)

    return height_adjust, weight_shift, step_boost, mount_bias_gain


def compute_manual_pitch_tilt_batch(trim, reach_margin):

    cp, sp = np.cos(trim), np.sin(trim)
    tx = LX_ROOT[None, :] * (cp[:, None] - 1.0)
    dz = LX_ROOT[None, :] * sp[:, None]

    xy_clamp = np.minimum(LEVEL_MAX_DELTA_XY, reach_margin)[:, None]
    z_clamp = np.minimum(LEVEL_CLIMB_MAX_DELTA_Z, reach_margin)[:, None]

    tx = np.clip(tx, -xy_clamp, xy_clamp)
    dz = np.clip(dz, -z_clamp, z_clamp)
    return tx, dz


# =================================================================
# OBSERVATION LAYOUT
#   pitch, roll, yaw (3) | pitch_rate, roll_rate (2) | height_error (1)
#   | body_height (1) | joy_fwd, joy_side, joy_spin (3) | dirt_val,
#   ramp_assist_pitch_norm (2) | manual_pitch_trim (1) | phase_sin,
#   phase_cos (2) | xpos, ypos (2) | dist_to_ramp (1) | prev_action (7)
#   | joint pos (18) | joint vel (18)  ->  61
# =================================================================
OBS_DIM = 3 + 2 + 1 + 1 + 3 + 2 + 1 + 2 + 2 + 1 + ACT_DIM + 18 + 18


def _find_foot_link_ids(body_id, joint_map, client_id):
    """Returns foot link indices in LEG_ORDER, found from the URDF's actual
    parent-link structure (the leaf of each leg's 3-joint chain) rather than
    assumed from naming, since we can't be sure whether "1" or "3" is the tip.
    Same logic the ghost-replay script uses, so training's real foot-contact
    check and replay's real foot-contact check agree with each other."""
    parent_of = {}
    for j in range(p.getNumJoints(body_id, physicsClientId=client_id)):
        info = p.getJointInfo(body_id, j, physicsClientId=client_id)
        parent_of[j] = info[16]  # parent link index

    foot_link_ids = []
    for leg in LEG_ORDER:
        ids = [joint_map[f"{leg}{suf}"] for suf in ["3", "2", "1"]]
        parents_in_leg = {parent_of[j] for j in ids}
        leaf_candidates = [i for i in ids if i not in parents_in_leg]
        foot_link_ids.append(leaf_candidates[0] if len(leaf_candidates) == 1 else ids[-1])
    return foot_link_ids


class VectorizedJoystickRampEnv:
    def __init__(self, num_robots, seed, gui=False, gaits_csv=GAITS_CSV, forced_incline_deg=None,
                 terminate_on_mount=True, row_spacing=None):
        self.n = num_robots
        self.rng = np.random.default_rng(seed)
        self.gait_tables = _build_gait_tables(gaits_csv)
        # When False (used only by ghost-trajectory recording), reaching
        # "mounted" no longer force-ends and auto-resets the episode -- the
        # rollout keeps running closed-loop for a bit longer so real,
        # physically-simulated settle-in motion actually gets recorded,
        # instead of the recording stopping the instant the CHEAP GEOMETRIC
        # mount approximation below fires (which can be a beat or two before
        # the real, physics-simulated foot has actually landed there).
        # Training itself always uses the default (True) and is unaffected.
        self.terminate_on_mount = terminate_on_mount

        self.client_id = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client_id)
        p.setGravity(0, 0, -9.81, physicsClientId=self.client_id)
        p.setTimeStep(DT, physicsClientId=self.client_id)
        p.loadURDF("plane.urdf", physicsClientId=self.client_id)

        if forced_incline_deg is None:
            self.ramp_incline_deg = self.rng.uniform(RAMP_INCLINE_MIN_DEG, RAMP_INCLINE_MAX_DEG, size=self.n)
        else:
            # Ghost-trajectory recording / live showcase pins robots to
            # specific inclines rather than the training-time random spread.
            # Accepts either a single scalar (every robot gets the same
            # incline) or a per-robot array (e.g. one lane per ramp rung in
            # a live multi-lane showcase, each pinned to its own incline).
            incline_arr = np.asarray(forced_incline_deg, dtype=np.float64)
            if incline_arr.ndim == 0:
                self.ramp_incline_deg = np.full(self.n, float(incline_arr))
            else:
                if incline_arr.shape[0] != self.n:
                    raise ValueError(
                        f"forced_incline_deg array length {incline_arr.shape[0]} != num_robots {self.n}")
                self.ramp_incline_deg = incline_arr.copy()
        # filled in per-robot below, once each robot's actual flat-section
        # start x is known (depends on that robot's randomized incline)
        self.ramp_target_x = np.zeros(self.n)

        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=RAMP_HALF_EXTENTS,
                                   rgbaColor=[0.5, 0.4, 0.3, 1], physicsClientId=self.client_id)
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=RAMP_HALF_EXTENTS, physicsClientId=self.client_id)

        # flat landing section: same width/thickness as the ramp, its own
        # length -- shape is incline-independent so it's built once and
        # reused (re-positioned per robot) just like the ramp shapes above
        hx, hy, hz = RAMP_HALF_EXTENTS
        flat_half_extents = [FLAT_SECTION_LENGTH_M / 2.0, hy, hz]
        flat_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=flat_half_extents,
                                        rgbaColor=[0.45, 0.35, 0.27, 1], physicsClientId=self.client_id)
        flat_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=flat_half_extents, physicsClientId=self.client_id)

        self.row_y = np.arange(self.n, dtype=np.float64) * (SPACING if row_spacing is None else row_spacing)
        self.robots = []
        self.ramp_ids = []
        self.flat_ids = []
        for i in range(self.n):
            r_id = p.loadURDF(URDF_PATH, [0.0, self.row_y[i], DEFAULT_HEIGHT],
                               flags=p.URDF_USE_INERTIA_FROM_FILE | p.URDF_ENABLE_CACHED_GRAPHICS_SHAPES,
                               physicsClientId=self.client_id)
            p.changeDynamics(r_id, -1, lateralFriction=1.0, physicsClientId=self.client_id)
            for j in range(p.getNumJoints(r_id, physicsClientId=self.client_id)):
                p.changeDynamics(r_id, j, lateralFriction=1.0, physicsClientId=self.client_id)
            self.robots.append(r_id)

            center_x, center_z = _ramp_geometry(self.ramp_incline_deg[i])
            ramp_position = [center_x, self.row_y[i], center_z]
            ramp_orientation = p.getQuaternionFromEuler([0, math.radians(-self.ramp_incline_deg[i]), 0])
            ramp_id = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis,
                                         basePosition=ramp_position,
                                         baseOrientation=ramp_orientation, physicsClientId=self.client_id)
            p.changeDynamics(ramp_id, -1, lateralFriction=1.0, physicsClientId=self.client_id)
            self.ramp_ids.append(ramp_id)


            top_far_world, _ = p.multiplyTransforms(ramp_position, ramp_orientation, [hx, 0, hz], [0, 0, 0, 1])
            flat_center = [top_far_world[0] + flat_half_extents[0], self.row_y[i], top_far_world[2] - hz]
            flat_id = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=flat_col, baseVisualShapeIndex=flat_vis,
                                         basePosition=flat_center, physicsClientId=self.client_id)
            p.changeDynamics(flat_id, -1, lateralFriction=1.0, physicsClientId=self.client_id)
            self.flat_ids.append(flat_id)

            # success threshold = this robot's actual flat-section start x
            # (varies per robot since incline, and therefore ramp length
            # in x, is randomized)
            self.ramp_target_x[i] = top_far_world[0]

        self.joint_map = {}
        self.joint_limits = {}
        for j in range(p.getNumJoints(self.robots[0], physicsClientId=self.client_id)):
            info = p.getJointInfo(self.robots[0], j, physicsClientId=self.client_id)
            name = info[1].decode()
            self.joint_map[name] = j
            lo, hi = info[8], info[9]
            if hi <= lo:
                lo, hi = -math.pi, math.pi
            self.joint_limits[name] = (lo, hi)

        # per-robot flat joint index list, ordered [leg]["3","2","1"] (hip, thigh, knee)
        self.joint_ids_flat = []
        for leg in LEG_ORDER:
            for suf in ["3", "2", "1"]:
                self.joint_ids_flat.append(self.joint_map[f"{leg}{suf}"])
        self.joint_lo = np.array([self.joint_limits[f"{leg}{suf}"][0]
                                   for leg in LEG_ORDER for suf in ["3", "2", "1"]])
        self.joint_hi = np.array([self.joint_limits[f"{leg}{suf}"][1]
                                   for leg in LEG_ORDER for suf in ["3", "2", "1"]])

        # real foot link ids (one per leg, LEG_ORDER) -- used for the actual
        # physically-simulated "mounted" check below, instead of the
        # commanded-gait-target approximation this used to rely on.
        self.foot_link_ids = _find_foot_link_ids(self.robots[0], self.joint_map, self.client_id)

        self._alloc_state()
        self._reset_all()

    # ----------------------------------------------------------------
    def _alloc_state(self):
        n = self.n
        self.height_cmd = np.full(n, DEFAULT_HEIGHT)
        self.manual_pitch_trim = np.zeros(n)
        self.ramp_assist_pitch = np.zeros(n)   # policy-accumulated, not IMU-derived
        self.phase_accumulator = np.zeros(n)
        self.motion_blend = np.zeros(n)
        self.urdf_x_filtered = np.zeros(n)
        self.current_body_height = np.full(n, DEFAULT_HEIGHT)
        self.prev_action = np.zeros((n, ACT_DIM), dtype=np.float32)
        self.prev_joint_vel = np.zeros((n, 18))   # NEW: for jerk/jitter penalty
        self.best_x = np.zeros(n)
        self.t = np.zeros(n, dtype=np.int64)
        self.ep_ret = np.zeros(n)
        self.ep_len = np.zeros(n, dtype=np.int64)
        # sticky per-foot "has this foot ever been on the flat section this
        # episode" flags -- NOT reset every step, only on episode reset, so
        # a foot that already crossed onto the flat section still counts
        # even while a later gait cycle briefly swings it back
        self.foot_ever_on_flat = np.zeros((n, 6), dtype=bool)
        self._terminal_snapshot = {}

    def _stand_pose(self, r_id):
        for name, j in self.joint_map.items():
            if name.endswith("1"):
                offset = -KNEE_ASSEMBLY_OFFSET if name.endswith("L1") else KNEE_ASSEMBLY_OFFSET
                p.resetJointState(r_id, j, offset, physicsClientId=self.client_id)
            else:
                p.resetJointState(r_id, j, 0.0, physicsClientId=self.client_id)

    def _reset_one(self, idx):
        r_id = self.robots[idx]
        p.resetBasePositionAndOrientation(
            r_id,
            [float(self.rng.uniform(-0.03, 0.03)), self.row_y[idx] + float(self.rng.uniform(-0.05, 0.05)),
             DEFAULT_HEIGHT],
            p.getQuaternionFromEuler([0, 0, float(self.rng.uniform(-0.05, 0.05))]),
            physicsClientId=self.client_id,
        )
        p.resetBaseVelocity(r_id, [0, 0, 0], [0, 0, 0], physicsClientId=self.client_id)
        self._stand_pose(r_id)

        self.height_cmd[idx] = DEFAULT_HEIGHT + float(self.rng.uniform(-0.01, 0.01))
        self.manual_pitch_trim[idx] = 0.0
        self.ramp_assist_pitch[idx] = 0.0
        self.phase_accumulator[idx] = 0.0
        self.motion_blend[idx] = 0.0
        self.urdf_x_filtered[idx] = 0.0
        self.current_body_height[idx] = DEFAULT_HEIGHT
        self.prev_action[idx] = 0.0
        self.prev_joint_vel[idx] = 0.0   # NEW: avoid a bogus accel spike right after reset
        self.best_x[idx] = 0.0
        self.t[idx] = 0
        self.ep_ret[idx] = 0.0
        self.ep_len[idx] = 0
        self.foot_ever_on_flat[idx] = False

    def _reset_all(self):
        for i in range(self.n):
            self._reset_one(i)

    def reset(self):
        self._reset_all()
        return self._build_obs()

    # ----------------------------------------------------------------
    def get_terminal_snapshot(self, idx):

        return self._terminal_snapshot.get(idx)

    # ----------------------------------------------------------------
    def configure_camera(self, target, distance, yaw, pitch, hide_gui_panels=True, hide_shadows=True):
        """Sets up the GUI camera and visual style. Only meaningful when
        this env was constructed with gui=True; a no-op otherwise since
        there's nothing to look at. Reachable from outside this env's
        subprocess via env_method('configure_camera', ...), since the
        actual PyBullet GUI connection only exists inside the worker
        process that owns self.client_id."""
        if hide_gui_panels:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=self.client_id)
        if hide_shadows:
            p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 0, physicsClientId=self.client_id)
        p.resetDebugVisualizerCamera(cameraDistance=distance, cameraYaw=yaw, cameraPitch=pitch,
                                      cameraTargetPosition=target, physicsClientId=self.client_id)

    # ----------------------------------------------------------------
    def build_extra_ramp(self, incline_deg, lane_y):
        """Builds one more static ramp + flat-landing-section pair at the
        given incline and y position -- purely scene decoration, no robot
        attached. Mirrors __init__'s own ramp-building geometry exactly, so
        a robot later moved onto this lane (see move_robot_to_lane-style
        get_attr/set_attr usage in showcase scripts) sees the identical
        surface a normally-constructed robot on that incline would.
        Returns the flat section's start x -- the exact success threshold
        (same quantity __init__ stores in ramp_target_x) for whichever
        robot ends up placed at this lane."""
        center_x, center_z = _ramp_geometry(incline_deg)
        hx, hy, hz = RAMP_HALF_EXTENTS
        ramp_pos = [center_x, lane_y, center_z]
        ramp_orn = p.getQuaternionFromEuler([0, math.radians(-incline_deg), 0])

        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=RAMP_HALF_EXTENTS,
                                   rgbaColor=[0.5, 0.4, 0.3, 1], physicsClientId=self.client_id)
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=RAMP_HALF_EXTENTS, physicsClientId=self.client_id)
        ramp_id = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis,
                                     basePosition=ramp_pos, baseOrientation=ramp_orn, physicsClientId=self.client_id)
        p.changeDynamics(ramp_id, -1, lateralFriction=1.0, physicsClientId=self.client_id)

        flat_half_extents = [FLAT_SECTION_LENGTH_M / 2.0, hy, hz]
        top_far_world, _ = p.multiplyTransforms(ramp_pos, ramp_orn, [hx, 0, hz], [0, 0, 0, 1])
        flat_center = [top_far_world[0] + flat_half_extents[0], lane_y, top_far_world[2] - hz]
        flat_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=flat_half_extents,
                                        rgbaColor=[0.45, 0.35, 0.27, 1], physicsClientId=self.client_id)
        flat_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=flat_half_extents, physicsClientId=self.client_id)
        flat_id = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=flat_col, baseVisualShapeIndex=flat_vis,
                                     basePosition=flat_center, physicsClientId=self.client_id)
        p.changeDynamics(flat_id, -1, lateralFriction=1.0, physicsClientId=self.client_id)

        return float(top_far_world[0])

    # ----------------------------------------------------------------
    # ----------------------------------------------------------------
    def _read_foot_world_x_batch(self):
        """Real, physically-simulated world x-position of each foot (via
        forward kinematics on the actual link, not the commanded gait
        target). Used for the "mounted" check so success reflects where the
        robot's feet actually are, not just where they were told to go."""
        foot_x = np.zeros((self.n, 6))
        for i, r_id in enumerate(self.robots):
            for k, link_idx in enumerate(self.foot_link_ids):
                link_state = p.getLinkState(r_id, link_idx, computeForwardKinematics=1,
                                             physicsClientId=self.client_id)
                foot_x[i, k] = link_state[0][0]
        return foot_x

    def _read_state_batch(self):
        rolls = np.zeros(self.n); pitches = np.zeros(self.n); yaws = np.zeros(self.n)
        roll_rates = np.zeros(self.n); pitch_rates = np.zeros(self.n)
        heights = np.zeros(self.n); xpos = np.zeros(self.n); ypos = np.zeros(self.n)
        lin_vx = np.zeros(self.n)
        joint_pos = np.zeros((self.n, 18))
        joint_vel = np.zeros((self.n, 18))
        for i, r_id in enumerate(self.robots):
            pos, quat = p.getBasePositionAndOrientation(r_id, physicsClientId=self.client_id)
            lin_v, ang_v_world = p.getBaseVelocity(r_id, physicsClientId=self.client_id)
            euler = p.getEulerFromQuaternion(quat)
            R = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
            gyro_body = R.T @ np.array(ang_v_world)
            rolls[i], pitches[i], yaws[i] = euler[0], euler[1], euler[2]
            roll_rates[i], pitch_rates[i] = float(gyro_body[0]), float(gyro_body[1])
            heights[i] = pos[2]; xpos[i] = pos[0]; ypos[i] = pos[1] - self.row_y[i]
            lin_vx[i] = lin_v[0]
            states = p.getJointStates(r_id, self.joint_ids_flat, physicsClientId=self.client_id)
            joint_pos[i] = [s[0] for s in states]
            joint_vel[i] = [s[1] for s in states]
        return (rolls, pitches, yaws, roll_rates, pitch_rates, heights, xpos, ypos, lin_vx,
                joint_pos, joint_vel)

    def _build_obs(self):
        (rolls, pitches, yaws, roll_rates, pitch_rates, heights, xpos, ypos, lin_vx,
         joint_pos, joint_vel) = self._read_state_batch()
        self._last_state = (rolls, pitches, yaws, roll_rates, pitch_rates, heights, xpos, ypos, lin_vx)

        height_error = self.current_body_height - heights
        dist_to_ramp = self.ramp_target_x - xpos
        phase_sin = np.sin(2 * math.pi * self.phase_accumulator)
        phase_cos = np.cos(2 * math.pi * self.phase_accumulator)

        # last commanded joystick state (echoed from the previous action)
        a = self.prev_action
        joy_fwd, joy_side, joy_spin = a[:, 0], a[:, 1], a[:, 2]
        dirt_val = (a[:, 5] + 1.0) / 2.0
        ramp_assist_pitch_norm = self.ramp_assist_pitch / RAMP_ASSIST_PITCH_MAX

        obs = np.concatenate([
            np.stack([pitches, rolls, yaws], axis=1),
            np.stack([pitch_rates, roll_rates], axis=1),
            height_error[:, None],
            self.current_body_height[:, None],
            np.stack([joy_fwd, joy_side, joy_spin], axis=1),
            np.stack([dirt_val, ramp_assist_pitch_norm], axis=1),
            self.manual_pitch_trim[:, None],
            np.stack([phase_sin, phase_cos], axis=1),
            np.stack([xpos, ypos], axis=1),
            dist_to_ramp[:, None],
            self.prev_action,
            joint_pos,
            joint_vel,
        ], axis=1).astype(np.float32)
        return obs

    # ----------------------------------------------------------------
    def step(self, actions):
        actions = np.clip(actions, -1.0, 1.0).astype(np.float64)
        action_delta = actions - self.prev_action
        self.prev_action = actions.copy()

        joy_fwd, joy_side, joy_spin = actions[:, 0], actions[:, 1], actions[:, 2]
        d_height, d_pitch = actions[:, 3], actions[:, 4]
        dirt_val = (actions[:, 5] + 1.0) / 2.0
        d_ramp_assist = actions[:, 6]

        self.height_cmd = np.clip(self.height_cmd + d_height * HEIGHT_TRIM_RATE, MIN_HEIGHT, MAX_HEIGHT)
        self.manual_pitch_trim = np.clip(self.manual_pitch_trim + d_pitch * PITCH_TRIM_RATE,
                                          -PITCH_TRIM_MAX, PITCH_TRIM_MAX)


        self.ramp_assist_pitch = np.clip(self.ramp_assist_pitch + d_ramp_assist * RAMP_ASSIST_PITCH_RATE,
                                          -RAMP_ASSIST_PITCH_MAX, RAMP_ASSIST_PITCH_MAX)

        norm_mag = np.clip(np.sqrt(joy_fwd ** 2 + joy_side ** 2), 0.0, 1.0)
        active = (norm_mag > 0.02) | (np.abs(joy_spin) > 0.02)

        freq, amp, step_h, urdf_x = get_blended_gait_params_batch(
            self.gait_tables, joy_fwd, joy_side, joy_spin, norm_mag, dirt_val)
        self.urdf_x_filtered = 0.96 * self.urdf_x_filtered + 0.04 * urdf_x

        reach_margin = np.maximum(0.0, LEG_MAX_REACH - np.abs(self.current_body_height - BODY_OFFSET))


        manual_tx, manual_dz = compute_manual_pitch_tilt_batch(self.manual_pitch_trim, reach_margin)

        height_adjust, weight_shift, step_boost, mount_bias_gain = compute_ramp_aids_batch(
            self.ramp_assist_pitch, amp, step_h, reach_margin)
        step_h_eff = step_h * step_boost

        target_height_eff = np.clip(self.height_cmd + height_adjust, MIN_HEIGHT, MAX_HEIGHT)
        h_err = target_height_eff - self.current_body_height
        h_step = HEIGHT_SPEED * DT_CTRL
        self.current_body_height = np.where(
            np.abs(h_err) > h_step,
            self.current_body_height + np.sign(h_err) * h_step,
            target_height_eff,
        )
        mount_split_clamp = np.minimum(RAMP_MOUNT_SPLIT_MAX, reach_margin)
        mount_bias = np.clip(mount_bias_gain[:, None] * LX_ROOT[None, :], -mount_split_clamp[:, None],
                              mount_split_clamp[:, None])

        # ---- gait cycloid ----
        self.phase_accumulator = np.where(active, (self.phase_accumulator + freq * DT_CTRL) % 1.0, 0.0)
        phase = (self.phase_accumulator[:, None] + LEG_PHASES[None, :]) % 1.0
        s_phase = np.where(phase < 0.5, phase * 2.0, (phase - 0.5) * 2.0)
        cycloid_factor = s_phase - np.sin(2 * math.pi * s_phase) / (2 * math.pi)
        phase_mult = np.where(phase < 0.5, 1.0 - 2.0 * cycloid_factor, -1.0 + 2.0 * cycloid_factor)
        gait_z_offset = np.where(phase < 0.5, step_h_eff[:, None] * 0.5 * (1.0 - np.cos(2 * math.pi * s_phase)), 0.0)

        self.motion_blend += (active.astype(np.float64) - self.motion_blend) * STOP_BLEND_SPEED

        direction_rad = np.arctan2(joy_side, joy_fwd)
        sign_x = np.where(np.cos(direction_rad) >= 0, 1.0, -1.0)
        sign_y = np.where(np.sin(direction_rad) >= 0, 1.0, -1.0)

        tx_trans = amp[:, None] * phase_mult * np.abs(np.cos(direction_rad))[:, None] * sign_x[:, None] * norm_mag[:, None]
        ty_trans = amp[:, None] * phase_mult * np.abs(np.sin(direction_rad))[:, None] * sign_y[:, None] * norm_mag[:, None]

        omega = -joy_spin * amp * 2.0
        tx_spin = -LY_ROOT[None, :] * omega[:, None] * phase_mult
        ty_spin = LX_ROOT[None, :] * omega[:, None] * phase_mult

        tx = (tx_trans + tx_spin) * self.motion_blend[:, None]
        ty = (ty_trans + ty_spin) * self.motion_blend[:, None]

        tx_total = tx + manual_tx - weight_shift[:, None]
        ty_total = ty
        tz_total = self.current_body_height[:, None] + mount_bias + gait_z_offset + manual_dz

        hip, thigh, knee = solve_leg_ik_batch(tx_total, ty_total, tz_total, self.urdf_x_filtered)

        actual_thigh = np.where(IS_LEFT[None, :], -thigh, thigh)
        actual_knee = np.where(IS_LEFT[None, :], -knee, knee)
        knee_final = KNEE_OFFSET_PER_LEG[None, :] + (actual_knee - KNEE_OFFSET_PER_LEG[None, :])

        # order per robot must match self.joint_ids_flat: [leg]["3"(hip), "2"(thigh), "1"(knee)]
        targets = np.empty((self.n, 18))
        targets[:, 0::3] = hip
        targets[:, 1::3] = actual_thigh
        targets[:, 2::3] = knee_final
        targets = np.clip(targets, self.joint_lo, self.joint_hi)

        for i, r_id in enumerate(self.robots):
            p.setJointMotorControlArray(
                r_id, self.joint_ids_flat, p.POSITION_CONTROL,
                targetPositions=targets[i].tolist(),
                forces=[GLOBAL_MAX_TORQUE] * 18,
                targetVelocities=[0.0] * 18,
                physicsClientId=self.client_id,
            )

        for _ in range(CONTROL_DECIMATION):
            p.stepSimulation(physicsClientId=self.client_id)

        (rolls, pitches, yaws, roll_rates, pitch_rates, heights, xpos, ypos, lin_vx,
         joint_pos, joint_vel) = self._read_state_batch()
        self._last_state = (rolls, pitches, yaws, roll_rates, pitch_rates, heights, xpos, ypos, lin_vx)

        # Real, physically-simulated foot positions (forward kinematics on
        # the actual link) -- NOT the commanded gait targets. The old
        # geometric approximation here could report a foot as "on the flat
        # section" a step or two before the real, physics-simulated foot
        # (subject to contact compliance, slip, momentum) actually got
        # there, which made "mounted" fire slightly early.
        foot_world_x = self._read_foot_world_x_batch()   # (n, 6)

        joint_accel = (joint_vel - self.prev_joint_vel) / DT_CTRL
        self.prev_joint_vel = joint_vel.copy()

        height_error = self.current_body_height - heights
        progress_delta = np.maximum(0.0, xpos - self.best_x)
        self.best_x = np.maximum(self.best_x, xpos)

        fell = (np.abs(rolls) > FALL_ROLL_LIMIT) | (np.abs(pitches) > FALL_PITCH_LIMIT) | (heights < FALL_HEIGHT_MIN)

        # "mounted" requires the robot to be FULLY standing on the flat
        # section: every foot must have been on the flat section at least
        # once this episode (sticky -- doesn't un-set if a later gait cycle
        # swings a foot back briefly, since it genuinely already got there),
        # using each foot's REAL simulated position, not a commanded target.
        foot_crossed_now = foot_world_x >= (self.ramp_target_x[:, None] + MOUNT_FOOT_MARGIN)
        self.foot_ever_on_flat |= foot_crossed_now
        all_feet_on_flat = np.all(self.foot_ever_on_flat, axis=1)
        mounted = all_feet_on_flat & (xpos >= self.ramp_target_x) & (np.abs(yaws) < YAW_SUCCESS_TOL_RAD)

        self.t += 1
        timed_out = self.t >= MAX_EPISODE_STEPS

        progress_term  = W_PROGRESS * lin_vx
        milestone_term = W_MILESTONE * progress_delta
        height_term    = -W_HEIGHT * (height_error ** 2)
        roll_term      = -W_ROLL * (rolls ** 2)
        yaw_term       = -W_YAW * (yaws ** 2)
        lateral_term   = -W_LATERAL * (ypos ** 2)
        rollrate_term  = -W_ROLLRATE * (roll_rates ** 2)
        pitchrate_term = -W_PITCHRATE * (pitch_rates ** 2)
        effort_term    = -W_EFFORT * np.mean(actions ** 2, axis=1)
        action_delta_term = -W_ACTION_DELTA * np.mean(action_delta ** 2, axis=1)
        joint_vel_term    = -W_JOINT_VEL * np.mean(joint_vel ** 2, axis=1)
        joint_accel_term  = -W_JOINT_ACCEL * np.mean(joint_accel ** 2, axis=1)   # NEW: jitter penalty
        fall_term      = -fell.astype(np.float64) * FALL_PENALTY
        success_term   = mounted.astype(np.float64) * SUCCESS_BONUS

        reward = (ALIVE_BONUS + progress_term + milestone_term + height_term + roll_term + yaw_term
                  + lateral_term + rollrate_term + pitchrate_term + effort_term + action_delta_term
                  + joint_vel_term + joint_accel_term + fall_term + success_term)
        # mounted still earns its reward bonus above either way -- only
        # whether it force-ends/auto-resets the episode is gated, so
        # training's own behavior (terminate_on_mount=True, the default)
        # is completely unchanged.
        done = fell | timed_out | (mounted if self.terminate_on_mount else np.zeros_like(mounted))

        self.ep_ret += reward
        self.ep_len += 1

        comp_means = {
            "alive": ALIVE_BONUS, "progress": float(np.mean(progress_term)),
            "milestone": float(np.mean(milestone_term)), "height": float(np.mean(height_term)),
            "roll": float(np.mean(roll_term)), "yaw": float(np.mean(yaw_term)),
            "lateral": float(np.mean(lateral_term)), "rollrate": float(np.mean(rollrate_term)),
            "pitchrate": float(np.mean(pitchrate_term)), "effort": float(np.mean(effort_term)),
            "act_delta": float(np.mean(action_delta_term)), "joint_vel": float(np.mean(joint_vel_term)),
            "joint_accel": float(np.mean(joint_accel_term)),   # NEW: logged for tensorboard
            "fall": float(np.mean(fall_term)), "success": float(np.mean(success_term)),
        }
        info = [{"reward_components": comp_means, "mounted_now": bool(mounted[i])} for i in range(self.n)]
        for idx in np.where(done)[0]:
            info[idx]["episode"] = {"r": float(self.ep_ret[idx]), "l": int(self.ep_len[idx])}
            info[idx]["fell"] = bool(fell[idx])
            info[idx]["mounted"] = bool(mounted[idx])
            # diagnostics: how far the robot actually got vs. how far it needed to
            # go, to distinguish an episode-length problem from a policy problem
            info[idx]["final_x"] = float(xpos[idx])
            info[idx]["dist_remaining"] = float(self.ramp_target_x[idx] - xpos[idx])
            info[idx]["reached_ramp_target"] = bool(xpos[idx] >= self.ramp_target_x[idx])

            self._terminal_snapshot[idx] = {
                "base_pos": [float(xpos[idx]), float(ypos[idx]), float(heights[idx])],
                "base_orn": [float(rolls[idx]), float(pitches[idx]), float(yaws[idx])],
                "joint_pos": joint_pos[idx].copy(),
            }
            self._reset_one(idx)

        obs = self._build_obs()
        return obs, reward.astype(np.float32), done, info

    def close(self):
        p.disconnect(physicsClientId=self.client_id)


# =================================================================
# WORKER & VECENV PROTOCOL (unchanged shape from the original script)
# =================================================================
def _worker(remote, robots_per_env, seed, gui, forced_incline_deg=None, terminate_on_mount=True, row_spacing=None):
    torch.set_num_threads(1)
    try:
        env = VectorizedJoystickRampEnv(robots_per_env, seed=seed, gui=gui, forced_incline_deg=forced_incline_deg,
                                         terminate_on_mount=terminate_on_mount, row_spacing=row_spacing)
    except Exception:
        import traceback
        traceback.print_exc()
        remote.send(("worker_init_error", traceback.format_exc()))
        remote.close()
        return

    remote.send(("ready", None))
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                remote.send(env.step(data))
            elif cmd == "reset":
                remote.send(env.reset())
            elif cmd == "get_attr":
                remote.send(getattr(env, data, None))
            elif cmd == "set_attr":
                attr_name, value = data
                setattr(env, attr_name, value)
                remote.send(None)
            elif cmd == "env_method":
                method_name, args, kwargs = data
                remote.send(getattr(env, method_name)(*args, **kwargs))
            elif cmd == "close":
                env.close()
                remote.close()
                break
            else:
                raise NotImplementedError(f"Unknown worker command: {cmd}")
    except (EOFError, KeyboardInterrupt):
        env.close()


class MultiRobotSubprocVecEnv(VecEnv):
    def __init__(self, num_workers, robots_per_env, gui=False, forced_incline_deg=None, terminate_on_mount=True,
                 row_spacing=None):
        self.robots_per_env = robots_per_env
        self.num_workers = num_workers
        self.waiting = False
        self.closed = False

        start_methods = mp.get_all_start_methods()
        start_method = "fork" if "fork" in start_methods else "spawn"
        ctx = mp.get_context(start_method)

        pipes = [ctx.Pipe() for _ in range(num_workers)]
        self.remotes = [p_[0] for p_ in pipes]
        work_remotes = [p_[1] for p_ in pipes]

        self.processes = []
        for wi in range(num_workers):
            args = (work_remotes[wi], robots_per_env, 1000 * wi, gui, forced_incline_deg, terminate_on_mount,
                    row_spacing)
            proc = ctx.Process(target=_worker, args=args, daemon=True)
            proc.start()
            self.processes.append(proc)
            work_remotes[wi].close()

        for wi, remote in enumerate(self.remotes):
            tag, payload = remote.recv()
            if tag == "worker_init_error":
                self.close()
                raise RuntimeError(f"Worker {wi} failed during startup:\n{payload}")

        observation_space = spaces.Box(low=-50.0, high=50.0, shape=(OBS_DIM,), dtype=np.float32)
        action_space = spaces.Box(low=-1.0, high=1.0, shape=(ACT_DIM,), dtype=np.float32)
        super().__init__(num_workers * robots_per_env, observation_space, action_space)

    def step_async(self, actions):
        actions = np.asarray(actions).reshape(self.num_workers, self.robots_per_env, -1)
        for remote, act in zip(self.remotes, actions):
            remote.send(("step", act))
        self.waiting = True

    def step_wait(self):
        results = [remote.recv() for remote in self.remotes]
        self.waiting = False
        obs = np.concatenate([r[0] for r in results], axis=0)
        rews = np.concatenate([r[1] for r in results], axis=0)
        dones = np.concatenate([r[2] for r in results], axis=0)
        infos = []
        for r in results:
            infos.extend(r[3])
        return obs, rews, dones, infos

    def reset(self):
        for remote in self.remotes:
            remote.send(("reset", None))
        return np.concatenate([remote.recv() for remote in self.remotes], axis=0)

    def close(self):
        if self.closed:
            return
        if self.waiting:
            for remote in self.remotes:
                remote.recv()
        for remote in self.remotes:
            remote.send(("close", None))
        for proc in self.processes:
            proc.join()
        self.closed = True

    def _worker_ids_for(self, indices):
        return sorted(set(idx // self.robots_per_env for idx in indices))

    def get_attr(self, attr_name, indices=None):
        indices = self._get_indices(indices)
        worker_ids = self._worker_ids_for(indices)
        for wi in worker_ids:
            self.remotes[wi].send(("get_attr", attr_name))
        values = {wi: self.remotes[wi].recv() for wi in worker_ids}
        return [values[idx // self.robots_per_env] for idx in indices]

    def set_attr(self, attr_name, value, indices=None):
        indices = self._get_indices(indices)
        worker_ids = self._worker_ids_for(indices)
        for wi in worker_ids:
            self.remotes[wi].send(("set_attr", (attr_name, value)))
        for wi in worker_ids:
            self.remotes[wi].recv()

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        indices = self._get_indices(indices)
        worker_ids = self._worker_ids_for(indices)
        for wi in worker_ids:
            self.remotes[wi].send(("env_method", (method_name, method_args, method_kwargs)))
        results = {wi: self.remotes[wi].recv() for wi in worker_ids}
        return [results[idx // self.robots_per_env] for idx in indices]

    def env_is_wrapped(self, wrapper_class, indices=None):
        indices = self._get_indices(indices)
        return [False for _ in indices]


# =================================================================
# METRICS CALLBACK
# =================================================================
class MountMetricsCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self._mounted = []
        self._fell = []
        self._final_x = []
        self._dist_remaining = []
        self._reached_ramp_target = []
        self._component_sums = {}
        self._component_count = 0

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self._mounted.append(1.0 if info.get("mounted") else 0.0)
                self._fell.append(1.0 if info.get("fell") else 0.0)
                if "final_x" in info:
                    self._final_x.append(info["final_x"])
                    self._dist_remaining.append(info["dist_remaining"])
                    self._reached_ramp_target.append(1.0 if info.get("reached_ramp_target") else 0.0)
            comps = info.get("reward_components")
            if comps:
                for k, v in comps.items():
                    self._component_sums[k] = self._component_sums.get(k, 0.0) + v
                self._component_count += 1
        return True

    def _on_rollout_end(self):
        if self._mounted:
            self.logger.record("mount/success_rate", float(np.mean(self._mounted[-200:])))
            self.logger.record("mount/fall_rate", float(np.mean(self._fell[-200:])))
        if self._final_x:
            # if this stays consistently near 0 (i.e. avg_final_x plateaus well short
            # of dist_remaining==0), episode length is not the bottleneck and the
            # gait/reward shaping is; if reached_ramp_target_frac climbs toward 1
            # while success_rate stays at 0, the episode is ending (falling/timing
            # out) just as robots arrive -- i.e. still not enough time to fully mount
            self.logger.record("mount/avg_final_x", float(np.mean(self._final_x[-200:])))
            self.logger.record("mount/avg_dist_remaining", float(np.mean(self._dist_remaining[-200:])))
            self.logger.record("mount/reached_ramp_target_frac", float(np.mean(self._reached_ramp_target[-200:])))
            self._final_x = self._final_x[-200:]
            self._dist_remaining = self._dist_remaining[-200:]
            self._reached_ramp_target = self._reached_ramp_target[-200:]
        if self._component_count:
            for k, total in self._component_sums.items():
                self.logger.record(f"reward_components/{k}", total / self._component_count)
        self._component_sums = {}
        self._component_count = 0


class AdaptiveLRCallback(BaseCallback):
    """Progress-aware, bidirectional replacement for a fixed LR/clip-range
    schedule.

    After every rollout (i.e. every PPO update), checks:
      1. approx_kl (SB3 logs this as "train/approx_kl" during .train()) --
         a spike means the update that just happened was too large; a
         value well under target_kl means there's unused headroom.
      2. rolling mean episode reward from model.ep_info_buffer -- SB3
         maintains this automatically (default: last 100 episodes) as
         part of any PPO run, so no extra bookkeeping is required.

    Cuts (lr/clip *= factor) trigger on a KL spike or a reward plateau.
    Recoveries (lr/clip *= recover_factor) trigger when approx_kl has
    stayed comfortably low AND reward is still improving for several
    rollouts in a row -- i.e. training is demonstrably leaving speed on
    the table. Recovery steps are smaller and have a shorter cooldown
    than cuts, so the controller defaults to caution but doesn't get
    permanently stuck at the floor from an early, overly conservative
    cut. Both values are still bounded by [*_min, *_INITIAL].
    """
    def __init__(self, adaptive_lr, adaptive_clip, lr_min=LR_FINAL, clip_min=CLIP_FINAL,
                 lr_max=LR_INITIAL, clip_max=CLIP_INITIAL,
                 patience=ADAPTIVE_PATIENCE_ROLLOUTS, factor=ADAPTIVE_FACTOR,
                 kl_spike_mult=ADAPTIVE_KL_SPIKE_MULT, min_delta=ADAPTIVE_MIN_DELTA,
                 cooldown_rollouts=ADAPTIVE_COOLDOWN_ROLLOUTS,
                 kl_low_mult=ADAPTIVE_KL_LOW_MULT, recover_patience=ADAPTIVE_RECOVER_PATIENCE,
                 recover_factor=ADAPTIVE_RECOVER_FACTOR, recover_cooldown=ADAPTIVE_RECOVER_COOLDOWN,
                 verbose=0):
        super().__init__(verbose)
        self.adaptive_lr = adaptive_lr
        self.adaptive_clip = adaptive_clip
        self.lr_min = lr_min
        self.clip_min = clip_min
        self.lr_max = lr_max
        self.clip_max = clip_max
        self.patience = patience
        self.factor = factor
        self.kl_spike_mult = kl_spike_mult
        self.min_delta = min_delta
        self.cooldown_rollouts = cooldown_rollouts
        self.kl_low_mult = kl_low_mult
        self.recover_patience = recover_patience
        self.recover_factor = recover_factor
        self.recover_cooldown = recover_cooldown

        self._best_reward = -np.inf
        self._bad_rollouts = 0
        self._good_rollouts = 0
        self._cooldown = 0

    def _on_step(self) -> bool:
        return True

    def _cut(self, reason):
        old_lr, old_clip = self.adaptive_lr.value, self.adaptive_clip.value
        self.adaptive_lr.value = max(self.lr_min, self.adaptive_lr.value * self.factor)
        self.adaptive_clip.value = max(self.clip_min, self.adaptive_clip.value * self.factor)
        self._bad_rollouts = 0
        self._good_rollouts = 0
        self._cooldown = self.cooldown_rollouts
        print(f"[AdaptiveLR] CUT: {reason} -> lr {old_lr:.2e} -> {self.adaptive_lr.value:.2e}, "
              f"clip_range {old_clip:.3f} -> {self.adaptive_clip.value:.3f}")

    def _recover(self, reason):
        old_lr, old_clip = self.adaptive_lr.value, self.adaptive_clip.value
        self.adaptive_lr.value = min(self.lr_max, self.adaptive_lr.value * self.recover_factor)
        self.adaptive_clip.value = min(self.clip_max, self.adaptive_clip.value * self.recover_factor)
        self._good_rollouts = 0
        self._cooldown = self.recover_cooldown
        print(f"[AdaptiveLR] RECOVER: {reason} -> lr {old_lr:.2e} -> {self.adaptive_lr.value:.2e}, "
              f"clip_range {old_clip:.3f} -> {self.adaptive_clip.value:.3f}")

    def _on_rollout_end(self):
        approx_kl = self.model.logger.name_to_value.get("train/approx_kl")

        ep_buf = self.model.ep_info_buffer
        mean_reward = None
        improved = False
        if ep_buf and len(ep_buf) >= 10:
            mean_reward = float(np.mean([e["r"] for e in ep_buf]))
            if mean_reward > self._best_reward + self.min_delta:
                self._best_reward = mean_reward
                self._bad_rollouts = 0
                improved = True
            else:
                self._bad_rollouts += 1

        if self._cooldown > 0:
            self._cooldown -= 1
        elif approx_kl is not None and approx_kl > self.kl_spike_mult * TARGET_KL:
            self._cut(f"approx_kl spike ({approx_kl:.4f} > {self.kl_spike_mult * TARGET_KL:.4f})")
        elif mean_reward is not None and self._bad_rollouts >= self.patience:
            self._cut(f"reward plateau ({self._bad_rollouts} rollouts w/o improvement, "
                      f"best mean reward={self._best_reward:.2f})")
        else:
            # Recovery path: only accrue "good" rollouts when nothing bad
            # happened above, updates are comfortably small, and reward
            # actually moved this rollout.
            kl_is_low = approx_kl is not None and approx_kl < self.kl_low_mult * TARGET_KL
            if kl_is_low and improved:
                self._good_rollouts += 1
                if self._good_rollouts >= self.recover_patience:
                    self._recover(f"{self._good_rollouts} rollouts of low KL "
                                  f"({approx_kl:.4f} < {self.kl_low_mult * TARGET_KL:.4f}) "
                                  f"with reward still improving")
            else:
                self._good_rollouts = 0

        self.logger.record("adaptive/learning_rate", self.adaptive_lr.value)
        self.logger.record("adaptive/clip_range", self.adaptive_clip.value)
        if mean_reward is not None:
            self.logger.record("adaptive/mean_ep_reward", mean_reward)
        self.logger.record("adaptive/bad_rollouts", self._bad_rollouts)
        self.logger.record("adaptive/good_rollouts", self._good_rollouts)


class ScheduleLogCallback(BaseCallback):
    """Logs lr/clip every rollout when the adaptive controller is NOT active
    (i.e. linear/constant schedule modes), so adaptive/learning_rate and
    adaptive/clip_range still populate in tensorboard for those modes. The
    schedule object updates its own .value when SB3 calls it each PPO update;
    this callback only reads it."""
    def __init__(self, lr_sched, clip_sched, verbose=0):
        super().__init__(verbose)
        self.lr_sched = lr_sched
        self.clip_sched = clip_sched

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self):
        self.logger.record("adaptive/learning_rate", float(self.lr_sched.value))
        self.logger.record("adaptive/clip_range", float(self.clip_sched.value))


# =================================================================
# MAIN
# =================================================================
def train():
    num_workers = 1 if USE_GUI else NUM_ENVS
    robots_per_env = ROBOTS_PER_ENV

    vec_env = MultiRobotSubprocVecEnv(num_workers, robots_per_env, gui=USE_GUI)
    vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=False, clip_obs=20.0)

    # The schedule objects handed to PPO as its learning_rate / clip_range.
    #   - SCHEDULE_MODE == "linear": LinearScheduleValue, decayed by SB3's
    #     progress_remaining each PPO update (matches the Isaac trainer default).
    #   - SCHEDULE_MODE == "adaptive" / "constant" (and on resume): the mutable
    #     AdaptiveScheduleValue, driven either by AdaptiveLRCallback (adaptive)
    #     or held constant. On resume the policy is already well-trained, so
    #     starting at LR_INITIAL risks an immediate KL spike -- start from a
    #     conservative geometric-mean midpoint instead and let the adaptive
    #     controller re-adapt from there.
    if RESUME_FROM_CHECKPOINT:
        resume_start_lr = math.sqrt(LR_INITIAL * LR_FINAL)
        resume_start_clip = math.sqrt(CLIP_INITIAL * CLIP_FINAL)
        adaptive_lr = AdaptiveScheduleValue(resume_start_lr)
        adaptive_clip = AdaptiveScheduleValue(resume_start_clip)
    elif SCHEDULE_MODE == "linear":
        adaptive_lr = LinearScheduleValue(LR_INITIAL, LR_FINAL)
        adaptive_clip = LinearScheduleValue(CLIP_INITIAL, CLIP_FINAL)
    else:
        adaptive_lr = AdaptiveScheduleValue(LR_INITIAL)
        adaptive_clip = AdaptiveScheduleValue(CLIP_INITIAL)

    if RESUME_FROM_CHECKPOINT:
        # NOTE: PPO.load restores the optimizer state and hyperparameters that
        # were saved with the checkpoint. custom_objects overrides learning_rate /
        # clip_range / target_kl / n_epochs on load so a resumed run picks up
        # the adaptive controller instead of continuing whatever schedule (or
        # constant value) was baked into the old checkpoint.
        custom_objects = {
            "learning_rate": adaptive_lr,
            "clip_range": adaptive_clip,
            "target_kl": TARGET_KL,
            "n_epochs": N_EPOCHS,
        }
        model = PPO.load(RESUME_FROM_CHECKPOINT, env=vec_env, custom_objects=custom_objects)
        vecnorm_resume_path = os.path.join(CKPT_DIR, "vecnormalize.pkl")
        if os.path.exists(vecnorm_resume_path):
            vec_env = VecNormalize.load(vecnorm_resume_path, vec_env)
            vec_env.training = True
            model.set_env(vec_env)
        print(f"Resumed training from {RESUME_FROM_CHECKPOINT} with adaptive LR/clip-range control "
              f"(start LR {LR_INITIAL:.1e}, start clip {CLIP_INITIAL}, target_kl={TARGET_KL}, "
              f"n_epochs={N_EPOCHS}).")
    else:
        model = PPO(
            "MlpPolicy", vec_env, verbose=1,
            learning_rate=adaptive_lr,
            clip_range=adaptive_clip,
            target_kl=TARGET_KL,
            n_epochs=N_EPOCHS,
            batch_size=256, n_steps=256,
            policy_kwargs=dict(net_arch=[128, 128]),
            tensorboard_log=os.path.join(CKPT_DIR, "tensorboard"),
        )

    total_envs = num_workers * robots_per_env

    checkpoint_save_freq = max(1, CHECKPOINT_SAVE_EVERY_TIMESTEPS // total_envs)
    checkpoint_cb = CheckpointCallback(save_freq=checkpoint_save_freq, save_path=CKPT_DIR,
                                        name_prefix="ppo_ramp_mount")
    metrics_cb = MountMetricsCallback()
    # In adaptive mode (or on resume), the controller both drives and logs
    # lr/clip. In linear/constant mode the schedule drives itself via SB3's
    # progress_remaining, and ScheduleLogCallback just logs the value.
    if RESUME_FROM_CHECKPOINT or SCHEDULE_MODE == "adaptive":
        schedule_cb = AdaptiveLRCallback(adaptive_lr, adaptive_clip)
    else:
        schedule_cb = ScheduleLogCallback(adaptive_lr, adaptive_clip)

    actual_save_interval = checkpoint_save_freq * total_envs
    expected_checkpoints = 30_000_000 // actual_save_interval
    print(f"Checkpoint save_freq={checkpoint_save_freq} calls -> saves every "
          f"~{actual_save_interval} real timesteps -> ~{expected_checkpoints} checkpoints over the run.")

    print(f"Training with {num_workers} subprocess(es) x {robots_per_env} robots each "
          f"= {total_envs} parallel robots. "
          f"tensorboard --logdir {os.path.join(CKPT_DIR, 'tensorboard')}")
    print(f"PPO schedule mode: {SCHEDULE_MODE}. "
          f"lr range [{LR_FINAL:.1e}, {LR_INITIAL:.1e}], clip_range [{CLIP_FINAL}, {CLIP_INITIAL}], "
          f"target_kl={TARGET_KL}, n_epochs={N_EPOCHS}. "
          f"(adaptive mode) Cuts on approx_kl > {ADAPTIVE_KL_SPIKE_MULT}x target_kl or "
          f"{ADAPTIVE_PATIENCE_ROLLOUTS} rollouts w/o reward improvement (factor={ADAPTIVE_FACTOR}, "
          f"cooldown={ADAPTIVE_COOLDOWN_ROLLOUTS}). Recovers after {ADAPTIVE_RECOVER_PATIENCE} rollouts of "
          f"approx_kl < {ADAPTIVE_KL_LOW_MULT}x target_kl with reward still improving "
          f"(factor={ADAPTIVE_RECOVER_FACTOR}, cooldown={ADAPTIVE_RECOVER_COOLDOWN}). "
          f"See adaptive/* in tensorboard.")

    model.learn(total_timesteps=30_000_000, progress_bar=True,
                callback=[checkpoint_cb, metrics_cb, schedule_cb],
                reset_num_timesteps=(RESUME_FROM_CHECKPOINT is None))

    model.save(os.path.join(CKPT_DIR, "ramp_mount_model"))
    vec_env.save(os.path.join(CKPT_DIR, "vecnormalize.pkl"))
    vec_env.close()
    print("Training complete. Deployment needs:")
    print(f"  {os.path.join(CKPT_DIR, 'ramp_mount_model.zip')}")
    print(f"  {os.path.join(CKPT_DIR, 'vecnormalize.pkl')}")


if __name__ == "__main__":
    train()
