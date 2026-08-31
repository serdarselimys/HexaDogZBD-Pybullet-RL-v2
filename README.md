![Screenshot](ScreenShot2.jpg)
# HexaDog ZBD — PyBullet Reinforcement Learning (v2)

Training and playback scripts for teaching a six-legged **HexaDog ZBD** robot to
mount and climb a ramp, using **PyBullet** and **PPO** (Stable-Baselines3). This
is the companion code for the PyBullet RL video tutorial.

The policy is trained headless across many parallel robots, then replayed in a
PyBullet GUI window that walks a single robot up a series of increasingly steep
ramps — swapping in successive training checkpoints so you can *watch* the robot
get better over the course of training.

---

## Repository contents

| Path | Purpose |
|------|---------|
| `Pybullet_RL.py` | **Trainer.** Vectorized ramp-mount environment + PPO training loop. |
| `Playback.py` | **Playback / demo.** Imports the trainer, then drives one robot up a ladder of ramps using saved checkpoints. |
| `HexaDog_ZBD.urdf` | Robot description (references the meshes below). |
| `meshes/*.stl` | Per-link collision/visual meshes used by the URDF. |
| `merged_gaits.csv` | Gait lookup table (frequency / amplitude per direction & speed). |
| `requirements.txt` | Python dependencies. |

> **Keep the folder layout intact.** The URDF loads meshes by relative path from
> `meshes/`, and `Playback.py` imports the trainer **by filename** (`Pybullet_RL`),
> so both scripts and all assets must live in the same directory and the trainer
> file must stay named exactly `Pybullet_RL.py`.

---

## 1. Clone the repository

```bash
git clone https://github.com/serdarselimys/HexaDogZBD-Pybullet-RL-v2.git
cd HexaDogZBD-Pybullet-RL-v2
```

> No `git` yet? Install it from https://git-scm.com/downloads, or on Linux
> `sudo apt install git`. Alternatively, download the repo as a ZIP from the
> GitHub page ("Code" → "Download ZIP") and extract it — but keep the `meshes/`
> folder next to the URDF.

Run every command in the rest of this guide from inside the cloned
`HexaDogZBD-Pybullet-RL-v2/` folder.

---

## 2. System requirements

- **OS:** Linux, Windows 10/11, or macOS.
- **GPU:** Optional. PyBullet steps physics on the **CPU**; a CUDA GPU only
  accelerates the PPO network update. Training the default ~168 parallel robots
  is **CPU-bound**, so more CPU cores = faster training.
- **RAM:** 8 GB is enough for the defaults; more helps with higher robot counts.
- **Display:** Needed only for `Playback.py` (it opens a PyBullet GUI window).
  Training is headless.

---

## 3. Install Python

PyBullet + Stable-Baselines3 work well on **Python 3.10** (recommended here for
broad wheel availability; 3.9–3.11 also work). Use an isolated environment.

**Option A — venv**

```bash
# Linux / macOS
python3.10 -m venv env_hexadog
source env_hexadog/bin/activate
python -m pip install --upgrade pip
```

```powershell
# Windows (PowerShell)
py -3.10 -m venv env_hexadog
env_hexadog\Scripts\activate
python -m pip install --upgrade pip
```

**Option B — conda**

```bash
conda create -n env_hexadog python=3.10 -y
conda activate env_hexadog
python -m pip install --upgrade pip
```

Do everything below **inside this activated environment**.

---

## 4. Install dependencies

From the repo folder:

```bash
pip install -r requirements.txt
```

This installs PyBullet, Stable-Baselines3, Gymnasium, PyTorch, numpy/pandas,
TensorBoard, and the progress-bar libraries.

**Want a CUDA (GPU) PyTorch build** for a faster policy update? Install torch
first, matching your CUDA version, then install the rest:

```bash
# example: CUDA 12.1 build
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Verify PyBullet is working:

```bash
python -c "import pybullet as p; print('PyBullet', p.__version__ if hasattr(p,'__version__') else 'OK')"
```

---

## 5. TensorBoard

TensorBoard is installed by `requirements.txt`. The trainer writes logs to
`ramp_mount_joystick_ckpt/tensorboard/`. Launch it in a second terminal (same
environment), during or after training:

```bash
tensorboard --logdir ramp_mount_joystick_ckpt/tensorboard
```

Open the printed URL (default http://localhost:6006). Logged scalars include
mount success/fall rates, per-component rewards, and the live learning-rate /
clip-range values (`adaptive/*`).

---

## 6. Training — `Pybullet_RL.py`

### Configuration
There are **no command-line flags** — all options are edited directly in the
`CONFIG` block near the top of `Pybullet_RL.py`, then you run the file. Key
settings:

| Constant | Meaning | Default |
|----------|---------|---------|
| `USE_GUI` | `True` opens a PyBullet window with 1 worker (for eyeballing); `False` = headless training | `False` |
| `NUM_ENVS` | subprocess workers (headless) | `14` |
| `ROBOTS_PER_ENV` | robots simulated per worker | `12` |
| `CHECKPOINT_SAVE_EVERY_TIMESTEPS` | real timesteps between checkpoint saves | `5000` |
| `RESUME_FROM_CHECKPOINT` | path to a `.zip` to continue from; `None` = fresh run | `None` |
| `SCHEDULE_MODE` | `"linear"`, `"adaptive"`, or `"constant"` LR/clip schedule | `"linear"` |
| `LR_INITIAL/LR_FINAL`, `CLIP_INITIAL/CLIP_FINAL`, `TARGET_KL`, reward weights `W_*` | PPO + reward tuning | see file |

With the defaults, headless training runs `NUM_ENVS × ROBOTS_PER_ENV = 14 × 12 =
168` parallel robots. The total training budget is **30,000,000** timesteps
(set in the `model.learn(...)` call).

### Run headless training (normal use)

```bash
python Pybullet_RL.py
```

> Because training uses Python multiprocessing, always launch it as a script
> (the `if __name__ == "__main__"` guard is required — don't call `train()`
> from an interactive shell). If you lower CPU load, reduce `NUM_ENVS` and/or
> `ROBOTS_PER_ENV`.

### Watch a single robot train (inspection)
Set `USE_GUI = True` in the file, then run `python Pybullet_RL.py`. This uses one
worker so you can see the gait; it is for inspection, not throughput.

### Stopping / resuming
Interrupt with `Ctrl-C`. To continue later, set `RESUME_FROM_CHECKPOINT` to a
checkpoint zip (e.g. `ramp_mount_joystick_ckpt/ppo_ramp_mount_5000000_steps.zip`)
and run again. On resume the script picks up the adaptive LR/clip controller
from a conservative midpoint to avoid a KL spike.

### Outputs (written to `ramp_mount_joystick_ckpt/`)

| File | What it is |
|------|-----------|
| `ramp_mount_model.zip` | Final policy. |
| `vecnormalize.pkl` | Observation-normalization stats — **required** for playback. |
| `ppo_ramp_mount_<steps>_steps.zip` | Periodic checkpoints (the ladder `Playback.py` walks). |
| `tensorboard/` | TensorBoard logs. |

> Playback needs **both** the checkpoints/model **and** `vecnormalize.pkl`.
> Without the normalization stats the policy sees unscaled observations and
> performs far worse than it should.

---

## 7. Playback — `Playback.py`

`Playback.py` opens a PyBullet GUI window and stages a demo: it builds a row of
ramps from gentle to steep, then sends **one** robot up them in order. For each
ramp it tries checkpoints from **weakest to strongest** until one clears the
ramp, then carries that checkpoint forward to the next, steeper ramp. The result
is a single continuous shot of the robot visibly improving — ideal for the
tutorial montage.

It reuses the trainer's environment and constants by importing `Pybullet_RL`, so
just run:

```bash
python Playback.py
```

Edit the `CONFIG` block at the top to taste:

| Constant | Meaning | Default |
|----------|---------|---------|
| `RAMP_INCLINES_DEG` | the ladder of ramp angles, easiest → hardest | `[6,8,10,12,14,16,18]` |
| `MAX_CANDIDATE_CHECKPOINTS` | evenly-spaced checkpoints sampled from the run | `50` |
| `DETERMINISTIC` | `True` = policy mean (clean, reproducible) | `True` |
| `PLAYBACK_SPEED` | wall-clock speed-up (physics still steps at real DT) | `3.0` |
| `WINDOW_W, WINDOW_H` | GUI window size | `1920×1080` |
| `START_DELAY_SECONDS` | pause before motion so you can hit record & frame the camera | `3.0` |

On start it prints a countdown so you can **start your screen recording and
frame the camera** before the robot moves. Ramp-by-ramp progress and the final
"All ramps cleared!" (or where it ran out of checkpoints) are printed to the
console.

**Requirements for playback:** you must have trained first, so that
`ramp_mount_joystick_ckpt/` contains `vecnormalize.pkl` and at least a couple of
`ppo_ramp_mount_*_steps.zip` checkpoints. If only one checkpoint exists, lower
`CHECKPOINT_SAVE_EVERY_TIMESTEPS` and train longer so the ladder has policies to
choose from.

---

## 8. Quick start (TL;DR)

```bash
# 1. clone
git clone https://github.com/serdarselimys/HexaDogZBD-Pybullet-RL-v2.git
cd HexaDogZBD-Pybullet-RL-v2

# 2. environment
python3.10 -m venv env_hexadog && source env_hexadog/bin/activate
python -m pip install --upgrade pip

# 3. dependencies
pip install -r requirements.txt

# 4. train (headless), watch curves in another terminal
python Pybullet_RL.py
tensorboard --logdir ramp_mount_joystick_ckpt/tensorboard

# 5. play the checkpoint ladder up the ramps (GUI window)
python Playback.py
```

---

## 9. Troubleshooting

- **`No checkpoint files found in ramp_mount_joystick_ckpt/`** — train first, and
  make sure the run saved more than one `ppo_ramp_mount_*_steps.zip` (lower
  `CHECKPOINT_SAVE_EVERY_TIMESTEPS` if needed).
- **`Missing .../vecnormalize.pkl`** — copy `vecnormalize.pkl` from the same
  checkpoint folder; it's required to un-normalize observations at playback.
- **`ModuleNotFoundError: Pybullet_RL`** — run `Playback.py` from the same folder
  as `Pybullet_RL.py`, and keep the trainer's filename unchanged (import is
  case-sensitive).
- **URDF / mesh load errors** — keep `HexaDog_ZBD.urdf` next to the `meshes/`
  folder; don't rename or move the meshes.
- **Training pegs all CPU cores / runs out of RAM** — reduce `NUM_ENVS` and/or
  `ROBOTS_PER_ENV`.
- **Multiprocessing error on Windows/macOS** — always start training via
  `python Pybullet_RL.py` (not from an interactive REPL); the `__main__` guard
  must run.
- **`incline outside the trained range`** — the policy was trained on ~5–20°;
  ramps outside that clear less reliably.

---

## Notes

This is a CPU-first project: PyBullet physics and the demo run comfortably on a
laptop. A CUDA GPU only shortens the PPO update time during training and is
entirely optional.
