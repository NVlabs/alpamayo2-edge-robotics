<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->

<!-- SPDX-License-Identifier: Apache-2.0 -->

<div align="center">

# Alpamayo 2 Edge for Robotics

[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Alpamayo2--Edge--Robotics-blue)](https://huggingface.co/nvidia/Alpamayo2-Edge-Robotics)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](./LICENSE)

</div>

NVIDIA Alpamayo 2 Edge for Robotics is a 2.6B-parameter vision-language-action model for
embodied navigation across indoor and outdoor environments. It builds on the Cosmos 3 Edge
backbone and action-expert architecture of
[Alpamayo 2 Edge](https://github.com/NVlabs/alpamayo2-edge) and is trained on real-world and
synthetic navigation data to extend its capabilities beyond passenger vehicles. The backbone
has 2.4 billion parameters and the action expert 0.2 billion. The model serves as a pretrained
checkpoint for embodiment-specific fine-tuning, which adapts waypoint prediction to a robot's
camera configuration, dynamics, and navigation tasks.

<p align="center">
  <img src="./fig/g1_zero_shot.webp" width="800"
       alt="A Unitree G1 walking through an office lounge, following language instructions with the released checkpoint">
  <br>
  <em>Zero-shot deployment of the released checkpoint on a Unitree G1: no fine-tuning, an unseen
  environment, one language instruction after another.</em>
</p>

This repository provides standalone PyTorch inference for the released checkpoint and its
closed-loop evaluation on R2R-CE and RxR-CE in Habitat. Given a history of camera frames and a
goal, which is an instruction in words or a position ahead, the model predicts eight waypoints
(x, y, yaw) in the robot's body frame for a compatible motion controller to execute. The
backbone can also answer questions about camera images in text. A small rendering library
renders camera frames from recorded poses with the cameras of the evaluation, for data that is
passed on without its frames.

[Fine-tuning for a humanoid](#fine-tuning-for-a-humanoid) is a sample of fine-tuning the
checkpoint for the Unitree G1.

## Table of Contents

- [Prerequisites](#prerequisites)
- [Setup](#setup)
- [Download the model](#download-the-model)
- [Closed-loop evaluation](#closed-loop-evaluation)
  - [The benchmark](#the-benchmark)
  - [Run the evaluation](#run-the-evaluation)
- [Fine-tuning for a humanoid](#fine-tuning-for-a-humanoid)
- [Python API](#python-api)
  - [Inputs and outputs](#inputs-and-outputs)
  - [Offroad embodiment](#offroad-embodiment)
  - [Questions about images](#questions-about-images)
- [Rendering library](#rendering-library)
- [Notebooks](#notebooks)
- [Tests](#tests)
- [Contributing](#contributing)
- [Support](#support)
- [License](#license)

## Prerequisites

- An x86_64 Linux host.
- An NVIDIA GPU with BF16 support and a compatible CUDA driver. The closed-loop evaluation
  needs it; [Setup](#setup) says what runs without one. We recommend **at least 8 GB** of GPU
  memory. The evaluation renders the simulator on a second GPU by default.
- Python 3.12.
- [`uv`](https://docs.astral.sh/uv/getting-started/installation/) for environment management.
- About 8 GB of disk space for the environment, and 5.3 GB for the model.
- For the evaluation: conda, the VLN-CE episodes and the Matterport3D scenes. See
  [evaluation/VLN-CE](evaluation/VLN-CE/README.md#setup).

## Setup

Run these commands from the repository root. Dependencies pin PyTorch 2.8.0,
torchvision 0.23.0, and Transformers 5.17.0, which provides the Cosmos3-Edge backbone.
The `flash` extra installs FlashAttention 2.8.3 from its prebuilt wheel for PyTorch 2.8 and
CUDA 12. uv downloads that wheel from the
[release page](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.8.3) of the
FlashAttention project on GitHub, and `uv.lock` pins its hash. The wheel and the locked CUDA
packages are for x86_64 Linux only; this setup does not cover other platforms, such as aarch64.

```bash
export UV_PROJECT_ENVIRONMENT=.venv
uv sync --locked --extra flash --dev
source .venv/bin/activate
```

`UV_PROJECT_ENVIRONMENT` names the environment that `uv sync` builds; uv does not take the
activated one in its place. Export it again in a new shell before every later `uv sync`.
Without it uv syncs `.venv`, but on a machine that has set the variable to another environment
uv syncs that one to this lock and removes every other package from it.

Check the CUDA environment before loading the model:

```bash
python - <<'PY'
import sys
import flash_attn
import torch

print("python:", sys.executable)
print("torch:", torch.__version__)
print("flash_attn:", flash_attn.__version__)
print("cuda_available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
    print("bf16_supported:", torch.cuda.is_bf16_supported())
PY
```

`cuda_available` and `bf16_supported` must be `True` for the closed-loop evaluation and for
the default `WaypointPolicy(...)` call. On CUDA the model runs in BF16 with FlashAttention,
and the evaluation requires it.

If `cuda_available` is `False`, these still run:

- the [tests](#tests), except the checkpoint tests;
- the notebooks [offroad_open_loop.ipynb](notebooks/offroad_open_loop.ipynb) and
  [embodied_vqa.ipynb](notebooks/embodied_vqa.ipynb);
- the notebook [closed_loop_episode.ipynb](notebooks/closed_loop_episode.ipynb) on a finished
  run of the evaluation; running an episode needs GPUs;
- the [Python API](#python-api) with `WaypointPolicy(..., device="cpu")`.

On a CPU the model runs in FP32 with PyTorch attention. It needs about 16 GB of memory, and a
prediction takes seconds.

Without the `flash` extra, pass `attn_implementation="sdpa"` to use PyTorch attention, and
leave the two `flash_attn` lines out of the check.

## Download the model

Download the immutable revision. The model page is not gated: the download needs no
access request, and authenticating with `hf auth login` or an existing `HF_TOKEN` is
optional. The repository contains both model shards, tokenizer and processor assets,
and the configuration. Allow approximately 5.3 GB of disk space.

```bash
python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="nvidia/Alpamayo2-Edge-Robotics",
    revision="633166207f038c0f2f986b98bb2237e081f07c0d",
    local_dir=".work/Alpamayo2-Edge-Robotics",
)
PY

export EDGE_ROBOTICS_MODEL="$PWD/.work/Alpamayo2-Edge-Robotics"
```

`$EDGE_ROBOTICS_MODEL` is the model directory itself. The loader resolves all tokenizer
and processor assets from that directory, without fetching a separate backbone.

## Closed-loop evaluation

### The benchmark

[VLN-CE](https://github.com/jacobkrantz/VLN-CE) (Vision-and-Language Navigation in Continuous
Environments) is a benchmark for following natural-language instructions to a goal in simulated
indoor environments. An episode places the agent in a Matterport3D building in the Habitat
simulator and gives it an instruction that describes a route. The agent sees only its camera,
moves through continuous space instead of along a predefined graph, and succeeds when it stops
within 3 m of the goal.

The benchmark has two tasks: R2R-CE, and RxR-CE with longer routes and more detailed
instructions. This repository evaluates on their `val_unseen` splits, whose buildings are held
out from the benchmark's training split: 1,839 episodes of R2R-CE and the 3,669 English
episodes of RxR-CE. The main scores are the success rate (SR), the success rate weighted by
path length (SPL) and the distance left to the goal (NE). RxR-CE adds nDTW, which measures how
closely the path follows the instructed route.

### Run the evaluation

[evaluation/VLN-CE](evaluation/VLN-CE/README.md) runs the model in closed loop. At every
decision the model gets the instruction and up to eight frames of the episode and predicts
eight waypoints. The first steps of that path are executed in the simulator, and the model
predicts again from the new view.

1. Set up the simulator environment and download the episodes and scenes as its
   [Setup](evaluation/VLN-CE/README.md#setup) describes.

2. Evaluate 20 episodes spread over the split. This quick check takes about five minutes on
   two GPUs:

   ```bash
   cd evaluation/VLN-CE
   export VLNCE_POLICY_CHECKPOINT="$EDGE_ROBOTICS_MODEL"
   scripts/launch_eval.sh --task r2r
   ```

3. Evaluate the whole split. A shard uses two GPUs, so four shards need eight:

   ```bash
   scripts/launch_eval.sh --task r2r --num-episodes all --shards 4
   scripts/launch_eval.sh --task rxr --num-episodes all --shards 4
   ```

The run directory, printed at the start, has the scores in `summary.md`. For every prediction,
`episodes/<id>/decisions.jsonl` records the frame indices, the seed, the eight waypoints and the
actions taken.

The default mode, `benchmark`, shares the agent, the action set, the success radius and the
measures with the official protocol. [Protocol](evaluation/VLN-CE/README.md#protocol) lists
where it departs from it.

By default the agent is the VLN-CE agent, which moves in discrete steps. `--mode g1`
replaces it with a Unitree G1 humanoid that walks the predicted path with the SONIC whole-body
controller, and `--physics` simulates that robot in MuJoCo. See
[Two evaluation modes](evaluation/VLN-CE/README.md#two-evaluation-modes).

`--measures` adds [extra measures](evaluation/VLN-CE/README.md#extra-measures) to the VLN-CE
ones; a new measure is one file. Every run records the poses of its body and camera at each
step, and `--save-frames` keeps the frames as well; see
[Poses and frames of a run](evaluation/VLN-CE/README.md#poses-and-frames-of-a-run).

## Fine-tuning for a humanoid

[data/g1](data/g1/README.md) is a sample of embodiment-specific fine-tuning. It fine-tunes the
released checkpoint on sample navigation data for the Unitree G1 humanoid and evaluates both
models on VLN-CE with a physically simulated G1:

| Model, 3,945 episodes | Collision-Free SR | Physical-Reach SR | Blocked rate |
| --------------------- | ----------------: | ----------------: | -----------: |
| Base                  |            11.94% |            66.89% |       67.40% |
| Fine-tuned            |            40.08% |            66.51% |       20.20% |

| Model, 100 episodes | Collision-Free SR | Physical-Reach SR | Blocked rate |
| ------------------- | ----------------: | ----------------: | -----------: |
| Base                |            13.00% |            68.00% |       64.00% |
| Fine-tuned          |            42.00% |            69.00% |       27.00% |

The 3,945 episodes are the full evaluation, `eval_g1.sh --full`. The 100 are the ones that
`eval_g1.sh` runs by default, 50 of R2R-CE and 50 of RxR-CE spread evenly over the list of
each: a check of a little over an hour on eight GPUs. A few of the 100 episodes end differently
from one GPU model to another.

The sample is deliberately small, a small subset of data and a short training run, and is meant
to show the effect of fine-tuning: the numbers do not represent final humanoid navigation
performance. [data/g1](data/g1/README.md) explains the metrics, how the episodes are chosen
and has the commands.

## Python API

`WaypointPolicy` predicts waypoints from front-camera frames and a goal. The checkpoint was
trained for two embodiments. An embodiment sets what the goal is, how the waypoints are spaced
and whether the model uses odometry, and every prediction names one:

| Embodiment | For                                                                                | Goal                                  | Waypoints                   | Odometry |
| ---------- | ---------------------------------------------------------------------------------- | ------------------------------------- | --------------------------- | -------- |
| `indoor`   | A robot that follows an instruction in words: a route to walk or an object to find | A natural-language instruction        | Eight poses, one step apart | Not used |
| `offroad`  | A ground vehicle that drives off-road along a path                                 | A point a short way ahead on the path | Eight poses, 0.5 s apart    | Required |

The closed-loop evaluation uses `indoor`, as does this example:

```python
import os

from alpamayo2_edge_robotics.policy import WaypointPolicy
from alpamayo2_edge_robotics.prompt import history_frame_indices

policy = WaypointPolicy(os.environ["EDGE_ROBOTICS_MODEL"])

# episode_frames: the front-camera frames of the episode so far, one per step of the robot.
indices = history_frame_indices(len(episode_frames) - 1)
waypoints = policy.predict(
    goal="Walk past the sofa and stop at the door.",
    frames=[episode_frames[index] for index in indices],
    frame_indices=indices,
    embodiment="indoor",
    seed=0,
)
```

`WaypointPolicy` rejects missing, unexpected, or mismatched checkpoint parameters. It also
rejects a model directory that holds `model.safetensors`, `chat_template.json`,
`special_tokens_map.json`, `added_tokens.json`, `adapter_config.json` or
`additional_chat_templates` next to the checkpoint's files: Transformers would load these in
place of or on top of them. Besides the model directory it takes:

| Argument              | Default                                       | Meaning                                                             |
| --------------------- | --------------------------------------------- | ------------------------------------------------------------------- |
| `device`              | `"cuda"`                                      | Where the model runs. Pass `"cpu"` on a machine without a CUDA GPU. |
| `dtype`               | BF16 on CUDA, FP32 elsewhere                  | Parameter dtype.                                                    |
| `attn_implementation` | `flash_attention_2` on CUDA, `sdpa` elsewhere | Attention backend. `sdpa` is PyTorch attention.                     |

[Setup](#setup) says what the model needs on a CPU.

### Inputs and outputs

| Argument        | Type                               | Meaning                                                             |
| --------------- | ---------------------------------- | ------------------------------------------------------------------- |
| `goal`          | `str`                              | The instruction, or the output of `point_goal` for `offroad`.       |
| `frames`        | List of `uint8` arrays `[H, W, 3]` | Front-camera RGB frames, oldest first, ending with the current one. |
| `frame_indices` | List of `int`                      | Index of each frame in its episode.                                 |
| `embodiment`    | `str`                              | `indoor` or `offroad`.                                              |
| `seed`          | `int`, optional                    | Reproduces one draw. Without it, each call draws new noise.         |

- A prompt shows the current frame and up to seven earlier ones, spread evenly over the episode.
  `history_frame_indices` picks them, and `predict` refuses any other selection.
- For `indoor`, an episode has one frame per step of the robot: the first view, then the
  view after every step, so `frame_indices` count steps, not camera frames or time. The
  closed-loop evaluation gives the model its frames this way.
- Consecutive `indoor` waypoints are one step apart, and waypoints that stay in place mean
  stop.
  [How a prediction is executed](evaluation/VLN-CE/README.md#how-a-prediction-is-executed)
  shows how the evaluation turns waypoints into steps.
- Frames may have any resolution. Each is resized, keeping its aspect ratio, to at most 256
  visual tokens of 32 × 32 pixels. With more than four frames, older ones get fewer.
- Give the model the frames of one front-facing camera. Every result we report was measured
  this way, and it is the input we recommend.
- `predict` returns a `float32` array of shape `[8, 3]`. Each row is
  `[forward_m, left_m, yaw_rad]` in the body frame of the current frame: x forward, y left,
  yaw positive to the left.
- The waypoints are sampled by ten flow-matching steps from Gaussian noise.

### Offroad embodiment

For `offroad`, the goal is a point instead of an instruction: a point a short way ahead on the
path the vehicle is to follow. It is not a destination: the predicted waypoints usually continue
past it, and how far ahead it lies changes how far they reach. The model also conditions on
where the vehicle was over the last 3.5 s, which it reads from odometry. The closed-loop
evaluation does not cover this embodiment;
[notebooks/offroad_open_loop.ipynb](notebooks/offroad_open_loop.ipynb) compares its predictions
with a recorded drive.

```python
from alpamayo2_edge_robotics.prompt import history_frame_indices, point_goal

# clip_frames: the kept frames since the index last restarted, ending with the current one.
# image_time_s: the time of the current frame on the clock of the odometry.
# world_odometry: the odometry rows of the last seconds, up to the current frame or later.
indices = history_frame_indices(len(clip_frames) - 1)
waypoints = policy.predict(
    goal=point_goal(forward_m=8.0, left_m=-1.0),
    frames=[clip_frames[index] for index in indices],
    frame_indices=indices,
    embodiment="offroad",
    image_time_s=image_time_s,
    world_odometry=world_odometry,
)
```

- The waypoints are the poses 0.5 s, 1.0 s, ..., 4.0 s after the current frame.
- The `offroad` embodiment expects frames that are spaced by the distance driven, not by
  time: a camera frame is kept once the vehicle has driven 0.25 m since the last kept frame.
  `frame_indices` count kept frames and restart at 0 every 120 kept frames and after an
  interruption of the drive, so `clip_frames` never holds more than 120 frames.
- The goal point is the position the vehicle is to reach 16 kept frames after the current
  one, or at the last kept frame of the drive when fewer remain. `point_goal` takes it in the
  body frame of the current frame. In live use, pass a point that far ahead on the path the
  vehicle is to follow: a nearer point gives a slower prediction, a farther one a faster one.
- These rules are the constants `OFFROAD_FRAME_SPACING_M`, `OFFROAD_CLIP_FRAMES` and
  `OFFROAD_GOAL_FRAMES_AHEAD` of `alpamayo2_edge_robotics.prompt`. `predict` does not check
  them.
- `world_odometry` has one row per measurement: `[time_s, x_m, y_m, yaw_rad]`, or
  `[time_s, x_m, y_m, qx, qy, qz, qw]` with a body-to-world quaternion (body: x forward, y left,
  z up; world: z up). Times increase from row to row on the clock of `image_time_s`, the time of
  the current frame, and the rows must cover it: the pose at that time is interpolated, so a
  row at or after it is needed. Poses from before the odometry starts, or before a gap of more
  than one second, are left out.

`future_poses` returns the poses a vehicle drove after a frame, from its odometry, in the form
of a prediction, to compare the two. The odometry must then reach 4 s past the frame without
a gap of more than one second:

```python
from alpamayo2_edge_robotics.future_poses import future_poses

driven = future_poses(
    image_time_s,
    world_odometry,
    horizon=policy.config.action_horizon,
    interval_s=policy.config.action_interval_s[policy.config.embodiment_id("offroad")],
)
```

### Questions about images

The checkpoint was also trained to answer questions about camera images. `answer` returns the
reply of the backbone as text. It does not use the action expert and needs no embodiment.

```python
answer = policy.answer(
    "Is there a door in the image? Answer yes or no.",
    images=[episode_frames[-1]],
)
```

| Argument         | Type                                            | Meaning                                                                                                                    |
| ---------------- | ----------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| `question`       | `str`                                           | The question. Say in it which form the answer should take.                                                                 |
| `images`         | List of one to eight `uint8` arrays `[H, W, 3]` | RGB images. The prompt shows them in this order.                                                                           |
| `system_prompt`  | `str` or `None`, optional                       | Replaces the default system message. `None` sends an empty system message.                                                 |
| `max_new_tokens` | `int`, optional                                 | Where generation stops. It counts every generated token, including reasoning the answer does not show. The default is 128. |

- Images may have any resolution. Each is resized, keeping its aspect ratio, to between 160
  and 192 visual tokens of 32 × 32 pixels.
- The answer is decoded greedily, without sampling or a seed.
- Ask short questions about one image and name the form of the answer, for example
  "Answer yes or no" or "Answer in a few words".
- With several images the checkpoint does not reliably tell them apart. A question about one
  of them is often answered about another.
- The checkpoint says what is in an image more reliably than it judges it. Do not use an
  answer as a safety check.
- A short answer can be wrong too.

[notebooks/embodied_vqa.ipynb](notebooks/embodied_vqa.ipynb) has examples: a question about
one image, one about several images and a multiple-choice question of the ERQA benchmark.

## Rendering library

[rendering](rendering/README.md) holds `a2e_robotics_rendering`, a small library for the camera
side of navigation data. Frames rendered with it show what the evaluation shows the policy,
because the evaluation places its own camera through it:

- the conventions for poses, and the cameras of the evaluation as files: `benchmark` for the
  VLN-CE agent of the default mode and `g1_d455` for the head camera of the Unitree G1;
- pose episodes: a file format, parquet or JSON lines, for episodes of body, camera and robot
  link poses with their goal and, optionally, waypoint labels and frames, with a validator;
- a renderer that puts these cameras into Habitat scenes, and a command that renders the
  frames of pose episodes from scene files you have;
- a command that renders a LeRobot dataset that holds camera poses in place of its camera,
  and writes the dataset with its frames.

```bash
python -m a2e_robotics_rendering render --episodes <pose episodes> \
    --scenes "$VLNCE_DATA_ROOT/scene_datasets" --out <rendered episodes>
```

Navigation data can so be passed on as poses and labels, without its frames, and rendered by
whoever has the scenes. The command runs in the simulator environment of the evaluation, with
the library's `io` extra, on a GPU. A run of the evaluation can be exported as pose episodes
and rendered again; [Poses and frames of a run](evaluation/VLN-CE/README.md#poses-and-frames-of-a-run)
shows how, and how closely the frames agree.

`python -m a2e_robotics_rendering render-lerobot` does the same for a LeRobot v3.0 dataset
whose rows hold a camera pose and no frame: it renders every row, on one GPU or several, and
writes the complete dataset, which the LeRobot library loads.
[Rendering a LeRobot dataset](rendering/README.md#rendering-a-lerobot-dataset) describes the
dataset it takes and the one it writes.

## Notebooks

| Notebook                                                                   | Shows                                                                                  |
| -------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| [notebooks/offroad_open_loop.ipynb](notebooks/offroad_open_loop.ipynb)     | `offroad` predictions against a recorded off-road drive.                               |
| [notebooks/embodied_vqa.ipynb](notebooks/embodied_vqa.ipynb)               | A question about one image, one about several images and one ERQA item, with `answer`. |
| [notebooks/closed_loop_episode.ipynb](notebooks/closed_loop_episode.ipynb) | One R2R-CE episode of the evaluation in closed loop, drawn from its run directory.     |

The notebooks need the `notebook` extra and `EDGE_ROBOTICS_MODEL` from
[Download the model](#download-the-model). A kernel gets its variables from the shell that
starts Jupyter, so export that variable there, before `jupyter lab` or `jupyter execute`, and
`EDGE_ROBOTICS_DATA` too if you use it:

```bash
export UV_PROJECT_ENVIRONMENT=.venv
uv sync --locked --extra flash --extra notebook --dev
source .venv/bin/activate
export EDGE_ROBOTICS_MODEL="$PWD/.work/Alpamayo2-Edge-Robotics"
jupyter lab
```

Open a notebook from `notebooks/` with the default kernel, which is the Python of `.venv`. The
notebooks are committed without outputs. To run one without opening it, execute a copy outside
`notebooks/`:

```bash
mkdir -p .work/notebooks
cp notebooks/offroad_open_loop.ipynb .work/notebooks/
jupyter execute --inplace .work/notebooks/offroad_open_loop.ipynb
```

`jupyter execute` prints nothing of the notebook while it runs. The first run of a notebook
that uses the recording named below takes long: it downloads its 2.6 GB. The outputs are
written into the copy when the last cell has finished. When a cell fails nothing is saved: the
error is in the terminal, and the copy keeps no outputs.

- A CUDA GPU is recommended. `offroad_open_loop.ipynb` and `embodied_vqa.ipynb` also
  run on a CPU, as [Setup](#setup) describes.
- `offroad_open_loop.ipynb` and `embodied_vqa.ipynb` use one recording of
  [TartanDrive 2](https://theairlab.org/TartanDrive2/), 2.6 GB, as a public example input.
  The first run downloads it from the dataset's own host into
  `~/.cache/alpamayo2-edge-robotics`, or into `$EDGE_ROBOTICS_DATA` when that is set. An
  interrupted download continues on the next run, and only one download of a file runs at a
  time. `embodied_vqa.ipynb` takes your own image files instead when you list them.
- The dataset is licensed by its authors under a
  [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/)
  and is not part of this repository.
- `closed_loop_episode.ipynb` starts the [evaluation](#closed-loop-evaluation) for one
  episode, first with the shortest-path oracle and then with the model, and draws the path
  from above with every prediction, the frames the policy was given, one prediction made
  again with `WaypointPolicy`, and the frames rendered again from the recorded poses. It
  needs what the evaluation needs, exported in the same shell before Jupyter starts: the
  simulator environment (`HABITAT_PYTHON`), the episodes and scenes (`VLNCE_DATA_ROOT`), the
  `flash` extra, and two GPUs, or one with `SHARE_GPU = True` in the notebook. The two
  episodes take a few minutes. Run directories go to `VLNCE_OUTPUT_ROOT`, or to
  `.work/closed_loop` without it.
- Without a simulator or a GPU, `closed_loop_episode.ipynb` shows a finished run: name a run
  directory made with `--save-frames` in the notebook's `MODEL_RUN_DIR`. Nothing is launched
  then, and without a GPU its one prediction is made on the CPU.
- Its frames are rendered from your copy of the Matterport3D scenes, and its instruction
  comes from your copy of the episodes. Neither is part of this repository, and both have
  terms of their own: read them before you pass an executed copy on.

## Tests

Run the tests from the repository root with the environment from Setup:

```bash
python -m pytest
```

Checkpoint tests run when `ALPAMAYO2_EDGE_ROBOTICS_CHECKPOINT` points to a local model
directory and a CUDA GPU is available. For example, use the model downloaded above:

```bash
ALPAMAYO2_EDGE_ROBOTICS_CHECKPOINT="$EDGE_ROBOTICS_MODEL" python -m pytest
```

The other tests run on the CPU with a small random model. For a closed-loop check, run the
[VLN-CE evaluation](#closed-loop-evaluation).

These are the tests of the model package, and one file for how the script of the
[G1 sample](data/g1/README.md) passes the embodiment of a checkpoint to its training and for
the episodes that the G1 evaluation selects. The evaluation has two test files of its own, for
the measures behind its scores and for the walking of the simulated G1. They run in the
simulator environment, not in the environment from Setup: see
[evaluation/VLN-CE](evaluation/VLN-CE/README.md#tests).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, checks, and pull request instructions.

## Support

📣 **Usage questions and discussion**: Please join us on the [Alpamayo NVIDIA Developer Forum](https://forums.developer.nvidia.com/c/autonomous-vehicles/alpamayo/766).

🐛 **Code-level bugs, documentation issues, and feature requests**: file a [GitHub issue](../../issues/new/choose) using the appropriate template (Bug report, Documentation request, or Feature request). The relevant NVIDIA responder is auto-assigned via the `assignees:` field on the template.

🚨 **Security vulnerabilities**: follow [SECURITY.md](SECURITY.md) to report them privately to NVIDIA. Do not report vulnerabilities in public issues, discussions, or pull requests.

## License

**Model weights:** The model weights on Hugging Face,
[nvidia/Alpamayo2-Edge-Robotics](https://huggingface.co/nvidia/Alpamayo2-Edge-Robotics), are
released under the [NVIDIA License](https://developer.download.nvidia.com/licenses/NVIDIA-OneWay-Noncommercial-License-22Mar2022.pdf)
for non-commercial academic research use only.

**Source code:** Apache License 2.0, see [LICENSE](LICENSE).

**Sample data:** The G1 sample data in [data/g1/dataset](data/g1/dataset) is released under
CC BY-NC-SA 4.0 together with the terms of its sources, see
[data/g1/dataset/LICENSE.txt](data/g1/dataset/LICENSE.txt).

**Third-party code and data:** The evaluation uses third-party code and weights listed in
[evaluation/VLN-CE/THIRD_PARTY_NOTICES.md](evaluation/VLN-CE/THIRD_PARTY_NOTICES.md). The
rendering library adapts routines of [LeRobot](https://github.com/huggingface/lerobot) (Apache
License 2.0); [Rendering a LeRobot dataset](rendering/README.md#rendering-a-lerobot-dataset)
names them. The Matterport3D scenes and the R2R-CE and RxR-CE episodes are not part of this
repository and come with their own terms.
