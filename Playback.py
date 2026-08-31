import os
import glob
import time
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

TRAINER_MODULE = "Pybullet_RL"
_trainer = __import__(TRAINER_MODULE)
MultiRobotSubprocVecEnv = _trainer.MultiRobotSubprocVecEnv
CKPT_DIR = _trainer.CKPT_DIR
MAX_EPISODE_STEPS = _trainer.MAX_EPISODE_STEPS
DT_CTRL = _trainer.DT_CTRL
RAMP_INCLINE_MIN_DEG = _trainer.RAMP_INCLINE_MIN_DEG
RAMP_INCLINE_MAX_DEG = _trainer.RAMP_INCLINE_MAX_DEG
RAMP_HALF_EXTENTS = _trainer.RAMP_HALF_EXTENTS

# =================================================================
# CONFIG
# =================================================================
RAMP_INCLINES_DEG = [6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0]   # ramps, easiest to hardest

##  

MAX_CANDIDATE_CHECKPOINTS = 50

DETERMINISTIC = True          # policy mean, not sampled -- clean/reproducible
PLAYBACK_SPEED = 3.0          # wall-clock speed-up only; physics steps at real DT_CTRL underneath
WINDOW_W, WINDOW_H = 1920, 1080
START_DELAY_SECONDS = 3.0     # time to hit record and frame the camera before anything moves
PAUSE_BETWEEN_ATTEMPTS = 0.5  # seconds paused between two checkpoints on the same ramp
PAUSE_BETWEEN_RAMPS = 1.5     # seconds paused after clearing a ramp, before relocating

# Lane spacing
LANE_SPACING = RAMP_HALF_EXTENTS[1] * 2.0 + 0.6


def pick_checkpoints():
    """CheckpointCallback saves files like ppo_ramp_mount_<n>_steps.zip --
    sort by numeric step count, then take an evenly spaced subset (always
    including the first and last)."""
    files = glob.glob(os.path.join(CKPT_DIR, "ppo_ramp_mount_*_steps.zip"))
    if not files:
        raise RuntimeError(
            f"No checkpoint files found in {CKPT_DIR}/ (expected ppo_ramp_mount_*_steps.zip). "
            "Make sure training ran with CheckpointCallback and saved more than one checkpoint."
        )
    files = sorted(files, key=lambda f: int(os.path.basename(f).split("_")[-2]))
    idxs = sorted(set(np.linspace(0, len(files) - 1,
                                  min(MAX_CANDIDATE_CHECKPOINTS, len(files))).astype(int).tolist()))
    return [files[i] for i in idxs]


def relocate_robot(vec_env, lane_y, target_x, incline_deg):
    """Points the single robot (index 0) at a different, already-built lane."""
    row_y = vec_env.get_attr("row_y")[0].copy()
    row_y[0] = lane_y
    vec_env.set_attr("row_y", row_y)

    ramp_target_x = vec_env.get_attr("ramp_target_x")[0].copy()
    ramp_target_x[0] = target_x
    vec_env.set_attr("ramp_target_x", ramp_target_x)

    ramp_incline_deg = vec_env.get_attr("ramp_incline_deg")[0].copy()
    ramp_incline_deg[0] = incline_deg
    vec_env.set_attr("ramp_incline_deg", ramp_incline_deg)


def play():
    vecnorm_path = os.path.join(CKPT_DIR, "vecnormalize.pkl")
    if not os.path.exists(vecnorm_path):
        raise RuntimeError(f"Missing {vecnorm_path} -- needed to un-normalize obs for every checkpoint.")

    for incline_deg in RAMP_INCLINES_DEG:
        if not (RAMP_INCLINE_MIN_DEG <= incline_deg <= RAMP_INCLINE_MAX_DEG):
            print(f"  [!] {incline_deg:.1f}deg is outside the trained range "
                  f"({RAMP_INCLINE_MIN_DEG:.1f}-{RAMP_INCLINE_MAX_DEG:.1f}deg) -- "
                  f"expect lower live success rates here.")

    checkpoints = pick_checkpoints()
    n_ramps = len(RAMP_INCLINES_DEG)
    lane_ys = [i * LANE_SPACING for i in range(n_ramps)]
    print(f"{len(checkpoints)} candidate checkpoints available, {n_ramps} ramps to clear, one window.")

    vec_env = MultiRobotSubprocVecEnv(1, 1, gui=True, forced_incline_deg=RAMP_INCLINES_DEG[0])
    vec_env = VecNormalize.load(vecnorm_path, vec_env)
    vec_env.training = False
    vec_env.norm_reward = False

    target_x_by_lane = [vec_env.get_attr("ramp_target_x")[0][0]]
    for i in range(1, n_ramps):
        target_x = vec_env.env_method("build_extra_ramp", RAMP_INCLINES_DEG[i], lane_ys[i])[0]
        target_x_by_lane.append(target_x)

    print(f"Starting in {START_DELAY_SECONDS:.0f}s -- start your screen recording and frame the camera now.")
    time.sleep(START_DELAY_SECONDS)

    try:
        ckpt_idx = 0

        for lane_idx, incline_deg in enumerate(RAMP_INCLINES_DEG):
            if lane_idx > 0:
                relocate_robot(vec_env, lane_ys[lane_idx], target_x_by_lane[lane_idx], incline_deg)

            print(f"\n=== Ramp {lane_idx + 1}/{n_ramps}: {incline_deg:.1f}deg ===")
            cleared = False
            ramp_attempts = 0

            while ckpt_idx < len(checkpoints):
                ramp_attempts += 1
                ckpt_path = checkpoints[ckpt_idx]
                tag = os.path.basename(ckpt_path).replace(".zip", "")
                print(f"  [{ckpt_idx + 1}/{len(checkpoints)}] {tag} attempting live (Attempt #{ramp_attempts})... on {incline_deg:.1f}deg ramp")

                model = PPO.load(ckpt_path, env=vec_env)
                obs = vec_env.reset()

                success = False
                fell = False
                for _ in range(MAX_EPISODE_STEPS):
                    loop_start = time.time()

                    action, _ = model.predict(obs, deterministic=DETERMINISTIC)
                    obs, reward, done, infos = vec_env.step(action)

                    target_wall_dt = DT_CTRL / PLAYBACK_SPEED
                    elapsed = time.time() - loop_start
                    if elapsed < target_wall_dt:
                        time.sleep(target_wall_dt - elapsed)

                    if done[0]:
                        success = bool(infos[0].get("mounted"))
                        fell = bool(infos[0].get("fell"))
                        break

                status = "SUCCESS (fully mounted, live)" if success else ("fell" if fell else "timed out")
                print(f"      -> {status} (Attempts so far: {ramp_attempts})")

                if success:
                    cleared = True
                    print(f" >>> Ramp {lane_idx + 1} ({incline_deg:.1f}deg) CLEARED in {ramp_attempts} attempts! Moving to next ramp...")
                    time.sleep(PAUSE_BETWEEN_RAMPS)
                    break  # ckpt_idx stays put -- this checkpoint starts the NEXT ramp too

                ckpt_idx += 1
                time.sleep(PAUSE_BETWEEN_ATTEMPTS)

            if not cleared:
                print(f"\nRan out of checkpoints before clearing the {incline_deg:.1f}deg ramp.")
                break
        else:
            print("\nAll ramps cleared!")

        print("Playback finished. Stop your screen recording now.")
        time.sleep(2.0)
    finally:
        vec_env.close()


if __name__ == "__main__":
    play()
