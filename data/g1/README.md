<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->

<!-- SPDX-License-Identifier: Apache-2.0 -->

# G1 navigation: SFT sample for humanoid

This sample fine-tunes (SFT) the released
[Alpamayo 2 Edge for Robotics](https://huggingface.co/nvidia/Alpamayo2-Edge-Robotics) checkpoint
for a humanoid, the Unitree G1, and measures the gain with a physically simulated G1 on
[VLN-CE](https://github.com/jacobkrantz/VLN-CE). It is deliberately small, a small subset of
data and a short training run, and is meant to show the effect of fine-tuning: the numbers
below do not represent final humanoid navigation performance.

On all 3,945 evaluation episodes:

| Model, 3,945 episodes              | Collision-Free SR | Physical-Reach SR |  Blocked rate |
| ---------------------------------- | ----------------: | ----------------: | ------------: |
| Base: Alpamayo 2 Edge for Robotics |            11.94% |            66.89% |        67.40% |
| Fine-tuned on the G1 sample data   |            40.08% |            66.51% |        20.20% |
| Improvement                        |     +28.14 points |      -0.38 points | -47.20 points |

On the 100 of them that the evaluation runs by default:

| Model, 100 episodes                | Collision-Free SR | Physical-Reach SR |  Blocked rate |
| ---------------------------------- | ----------------: | ----------------: | ------------: |
| Base: Alpamayo 2 Edge for Robotics |            13.00% |            68.00% |        64.00% |
| Fine-tuned on the G1 sample data   |            42.00% |            69.00% |        27.00% |
| Improvement                        |     +29.00 points |      +1.00 points | -37.00 points |

The gain of fine-tuning is in Collision-Free SR and Blocked rate; Physical-Reach SR is about
the same for both models. [Evaluation episodes](#evaluation-episodes) says how the two sets are
chosen, and [Run](#run) how to evaluate a checkpoint on either.

## Metrics

The VLN-CE agent is a cylinder of 0.1 m radius that is moved from pose to pose. A Unitree G1
has to walk the route: it has shoulders, arms and hands, it sways as it steps, and a contact
with a wall, a door frame or furniture can stop it or make it fall. A route the cylinder
completes is not yet a route the robot can walk. Every episode is therefore run with a
physically simulated G1, and the scores are about its body:

- **Collision-Free SR**: the robot completes the task without falling, stays on one level, and
  nothing but its feet touches the scene. This is the main score: on a real G1 any contact of
  the body with the scene risks a fall or damage, so a success counts only when the whole
  route was free of contact.
- **Physical-Reach SR**: the robot reaches the goal without falling when walls and furniture
  physically stop its body. Contact is allowed; the score asks whether the robot still gets
  there when obstacles cannot be passed through.
- **Blocked rate**: the scene held the walking robot in place for a second. It shows how often
  the scene stops the robot, which is where the two scores above part. Lower is better.

Each episode is run twice. In the first run the scene is not a physical obstacle: the robot
walks on, but any contact of its body with the scene is detected and the episode then does not
count as a success. This gives Collision-Free SR. In the second run walls and furniture are
solid, which gives Physical-Reach SR and Blocked rate.

## How the robot walks

- **Policy**: from the instruction and the camera frames the model predicts eight waypoints,
  and predicts again after the robot has walked the first part of that path.
- **Walking**: [SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl) is a whole-body
  controller for the G1. For each prediction its gait planner makes one walking motion along
  the path, at a commanded speed of 0.4 m/s, and its tracker turns that motion into joint
  targets 50 times a second. The robot follows the motion and is not steered back to its
  end; the next prediction is made when the motion is done and both feet are on the ground.
- **Physics**: MuJoCo simulates the robot. It can lose its balance, and a fall ends the
  episode.
- **Camera**: Habitat renders what the model sees from the RealSense D455 on the robot's head,
  at the pose of the simulated robot.

## Evaluation episodes

R2R-CE and RxR-CE, split `val_unseen`. Of the 5,508 episodes, 3,945 are in the full
evaluation: 1,326 of R2R-CE and 2,619 of RxR-CE. An episode is left out when its reference
route, independent of any model, cannot be judged for a G1:

- the route climbs or descends more than 0.50 m or ends on another storey (1,353 episodes):
  the simulated ground is flat, so stairs cannot be walked;
- the robot's body already touches the scene at the start pose (255 episodes, 45 of them also
  in the first group): no model could pass Collision-Free SR.

By default the evaluation runs 100 of the 3,945 episodes, 50 of R2R-CE and 50 of RxR-CE: the
episodes at 50 evenly spaced positions of each list in
[`configs/episodes/g1/`](../../evaluation/VLN-CE/vlnce_eval/configs/episodes/g1). No model and
no result enters the selection. The 100 episodes are a check of a little over an hour on eight
GPUs, where all 3,945 take one to two days. One episode is one percentage point of their
scores, and a few episodes end differently from one GPU model to another.

## The sample

1. **Sample data**: [`dataset/`](dataset/README.md), a small subset of the data we created for
   G1 navigation: 1,992 episodes in Matterport3D scenes, as a LeRobot dataset. Each has an
   instruction and, for every step, the pose of the robot and of its head camera. It has no
   images. Its scenes and instructions are from the training splits; none is in `val_unseen`.
2. **Render**: the [rendering library](../../rendering/README.md) places the G1 head camera at
   these poses in your copy of the scenes and writes the dataset again, now with the camera
   frames. The frames are Matterport3D data under its terms of use. The evaluation uses the
   same camera.
3. **Fine-tune**: the [alpamayo-recipes](https://github.com/NVlabs/alpamayo-recipes) SFT recipe
   trains the base checkpoint on the rendered dataset for 2,000 updates with seed 43.
4. **Evaluate**: `eval_g1.sh` with `--full` runs the evaluation above and prints the three
   metrics.

## Run

Before you start:

- Complete steps 1 to 3 of the [evaluation setup](../../evaluation/VLN-CE/README.md#setup):
  the environments, the VLN-CE episodes, the Matterport3D scenes and the base model. The G1
  step is done by `setup.sh` below. Keep the variables of that setup in this shell:
  `EDGE_ROBOTICS_MODEL`, `VLNCE_DATA_ROOT` and `HABITAT_PYTHON`.
- Set up the [training recipe](https://github.com/NVlabs/alpamayo-recipes) as its README
  describes.

Then, from this project directory:

```bash
export RECIPE=/path/to/alpamayo-recipes/recipes/alpamayo2edge_robotics_sft
export TRAIN_PYTHON=/path/to/recipe-environment/bin/python

bash data/g1/setup.sh          # install the rendering library and the robot assets
bash data/g1/e2e.sh --smoke    # all four steps on 20 episodes: about an hour on two GPUs, 85 GB
bash data/g1/e2e.sh            # all four steps: about a day and a half on eight GPUs
```

`e2e.sh` writes to `outputs/g1/full`, with `--smoke` to `outputs/g1/smoke`: the fine-tuned
checkpoint is in `export/` and the three metrics are in `eval/results.md`. `GPUS` sets the
number of GPUs of a full run (8 by default; `--smoke` uses two) and `G1_WORK_DIR` a folder in
place of `outputs/g1`. An interrupted run continues when the same command is run again: finished
steps are skipped, training resumes from its last checkpoint and the evaluation from its
finished episodes. A full run needs about 140 GB of disk, 30 GB for the rendered and prepared
data and up to 110 GB for the training checkpoints, and more than 70 GiB of memory on each GPU;
the times are for eight 80 GB GPUs, half a day of training and the rest evaluation. A full run
evaluates all 3,945 episodes.

To evaluate a checkpoint on its own, for example the base model, on either set:

```bash
# The default 100 episodes: a little over an hour on eight GPUs.
bash evaluation/VLN-CE/scripts/eval_g1.sh "$EDGE_ROBOTICS_MODEL"
# All 3,945 episodes: one to two days on eight GPUs.
bash evaluation/VLN-CE/scripts/eval_g1.sh "$EDGE_ROBOTICS_MODEL" --full --out outputs/g1-eval-full
```

The three metrics are written to `results.md` in the output folder: the folder `--out` names,
or `outputs/g1-eval` in the directory the command is run from. A run of another checkpoint or
with another selection of episodes needs its own `--out`, which is why the second command names
one.

## Video of one episode

One script draws an episode as a video of three views under the instruction: the head camera,
the route from above and a third-person view.

```bash
# An episode of the sample data, by its index: `ep-000504` of the dataset is index 501. The
# robot walks the route with the walking and the physics of the evaluation; no navigation
# policy is called.
"$HABITAT_PYTHON" data/g1/episode_video.py --episode-index 501 --out sample.mp4

# An episode of a finished G1 evaluation, by a name that `ls "$RUN_DIR/episodes"` lists. What
# the run recorded is drawn again; nothing is simulated.
"$HABITAT_PYTHON" data/g1/episode_video.py --run "$RUN_DIR" --episode "$EPISODE_ID" --out result.mp4
```

- `RUN_DIR` is a run directory, the folder with `protocol.json` and `episodes/`. In the output
  of `eval_g1.sh`, a run under `<out>/<task>-main/` keeps the body at 30 Hz and plays in real
  time; a run under `<out>/<task>-physical/` plays one frame per recorded step. For `e2e.sh`,
  `<out>` is `outputs/g1/full/eval`, or `outputs/g1/smoke/eval` with `--smoke`.
- `setup.sh` installs what the script needs. The scenes are read from
  `$VLNCE_DATA_ROOT/scene_datasets`, or from the folder `--scenes` names. Walking an episode
  of the sample data also needs the SONIC weights, in `$VLNCE_SONIC_WEIGHTS`,
  `$VLNCE_DATA_ROOT/sonic_weights` or the folder `--sonic-weights` names. A missing input
  ends the script with one sentence, and so does an `--out` that exists.
- On a machine where the evaluation needs `VLNCE_GL_SHIM`, source that script before the
  command: `source "$VLNCE_GL_SHIM"`.
- The video is 1280 pixels wide, H.264, at 15 frames a second for the sample data and 30 for a
  run in real time. An episode of half a minute is drawn in under a minute on one GPU.
- The video shows the scenes, so sharing it is subject to the Matterport3D Terms of Use.

## Where the code is

Paths are under [evaluation/VLN-CE/vlnce_eval](../../evaluation/VLN-CE/vlnce_eval).

| What                               | File                                      |
| ---------------------------------- | ----------------------------------------- |
| Walking a prediction               | `g1/executor.py`                          |
| SONIC gait planner and tracker     | `g1/planner.py`, `g1/tracker.py`          |
| The robot under physics            | `g1/physics.py`                           |
| Camera pose on the robot           | `g1/kinematics.py`                        |
| Contact of the body with the scene | `g1/collision.py`                         |
| Stairs and storeys                 | `g1/terrain.py`                           |
| Solid scene for the second run     | `g1/scene_collision.py`                   |
| Collision-Free SR                  | `runner/extra_measures/body_collision.py` |
| Blocked rate                       | `runner/extra_measures/scene_blocked.py`  |
| Evaluation episodes                | lists in `configs/episodes/g1/`           |

## Details

- Exact criteria of the metrics:
  [G1 evaluation](../../evaluation/VLN-CE/README.md#g1-evaluation).
- Data format and license: [dataset/README.md](dataset/README.md).
- Rendering on its own:
  [rendering](../../rendering/README.md#rendering-a-lerobot-dataset).
