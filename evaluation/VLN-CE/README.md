<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->

<!-- SPDX-License-Identifier: Apache-2.0 -->

# VLN-CE evaluation

Runs a waypoint navigation policy on R2R-CE and RxR-CE (`val_unseen`) in Habitat 0.2.4 and
reports the VLN-CE measures.

## Two evaluation modes

- `benchmark` (default) uses the agent, the action set, the success radius and the measures of
  the official VLN-CE protocol. The agent is a cylinder, 1.5 m tall and 0.1 m in radius, with
  a discrete action space: forward 0.25 m, turn left 15°, turn right 15° and stop. Its camera,
  its step caps and its rule for an episode that makes no progress are this evaluation's own,
  and RxR is run with the R2R-CE agent. [Protocol](#protocol) lists every departure from the
  official protocol.
- `g1` replaces the cylinder with a Unitree G1 humanoid. A whole-body planner (SONIC) produces
  the walking motion, and the policy sees through the camera on the robot's head. By default
  the robot follows that motion kinematically.

G1 mode integrates physics simulation: MuJoCo and the SONIC whole-body tracker. `--physics`
turns it on. The tracker then follows the planner's motion under physics, so the robot can lose
its balance, and a fall fails the episode.

|                  | `--mode benchmark`                               | `--mode g1`                                                                                         |
| ---------------- | ------------------------------------------------ | --------------------------------------------------------------------------------------------------- |
| Body             | The VLN-CE agent, a cylinder                     | A Unitree G1                                                                                        |
| Motion execution | Each action teleports the agent                  | A whole-body planner (SONIC) walks the robot                                                        |
| Physics          | None                                             | Off by default; `--physics` simulates the robot in MuJoCo with the SONIC tracker                    |
| Camera           | 720 × 720, 120°, 0.88 m high, level              | A RealSense D455 on the head, 1280 × 720 ([camera config](vlnce_eval/configs/cameras/g1_d455.yaml)) |
| Scores           | Benchmark-mode scores, see [Protocol](#protocol) | G1 kinematic scores; G1 physics scores with `--physics`                                             |

## How a prediction is executed

1. The policy gets the instruction and up to eight frames of the episode, and predicts eight
   waypoints.
2. The waypoints are converted into VLN-CE actions: each step from one waypoint to the next
   becomes forward 0.25 m, turn left 15° or turn right 15°, whichever it is closest to.
3. The first four actions are executed: `benchmark` applies them one at a time, `g1` walks the
   robot to where they end, and `g1 --physics` has the simulated robot follow one walking
   motion to that point, which it ends near (see [Protocol](#protocol)). Then the policy
   predicts again from where the body is.

## Setup

Run everything from this directory.

1. Habitat environment (x86_64 Linux only):

   ```bash
   conda env create -f environment.yml
   conda activate vlnce-eval
   pip install -e ".[habitat]"
   pip install -e ../../rendering
   export HABITAT_PYTHON="$(command -v python)"
   ```

   The last install is the [rendering library](../../rendering/README.md) of this repository,
   `a2e_robotics_rendering`. The evaluation places and reads its camera through it and records
   the poses of a run in its format. It is installed from its folder because it is not on
   PyPI; the launcher stops with this command when the environment lacks it.

   The simulator renders through EGL. The environment loads three system libraries of GLVND,
   which a headless server or a container often lacks: the simulator loads `libEGL.so.1` and
   `libOpenGL.so.0` when it is imported, and OpenCV, which habitat-lab imports, loads
   `libGL.so.1`. Check:

   ```bash
   python -c "import habitat_sim, cv2"
   ```

   If the first import fails with `ImportError: libEGL.so.1: cannot open shared object file`,
   or with the same error for `libOpenGL.so.0`, or the second with
   `ImportError: libGL.so.1: cannot open shared object file`, provide the libraries in one of
   two ways:

   - Install them on the machine. On Debian and Ubuntu:
     `sudo apt install libegl1 libopengl0 libgl1`.

   - Without administrator rights, put them into a folder of your own, for example with
     `conda create -p <folder> -c conda-forge libegl libopengl libgl`, and write a script that
     puts the folder on the loader's path:

     ```bash
     export LD_LIBRARY_PATH="<folder>/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
     ```

     Name that script in `VLNCE_GL_SHIM`. The launcher sources it before it starts the
     simulator, on a machine whose `ldconfig` does not list all three. Source it yourself
     before the commands you run by hand: the check above, `render`, the round-trip check and
     the tests. GLVND finds the EGL library of the NVIDIA driver through the file
     `/usr/share/glvnd/egl_vendor.d/10_nvidia.json`, and a GLVND in a folder of your own may
     not look there. If the simulator imports but cannot create its rendering context, add
     `export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json` to
     the script.

   A container can lack more than the three libraries:

   - OpenCV loads GLib as well. Without it the check fails with
     `ImportError: libgthread-2.0.so.0: cannot open shared object file`. On Debian and Ubuntu:
     `apt install libglib2.0-0`.

   - The EGL library of the NVIDIA driver, `libEGL_nvidia.so.0`, must be in the container:
     `ldconfig -p | grep libEGL_nvidia` lists it. The NVIDIA Container Toolkit provides it when
     the container is started with `NVIDIA_DRIVER_CAPABILITIES` set to `all` or to a list that
     includes `graphics`, such as `compute,utility,graphics`. The list replaces the default,
     `utility,compute`, which can leave the library out. The variable has no effect in a
     container that is already running.

   - GLVND finds that library through a JSON file in `/usr/share/glvnd/egl_vendor.d` or
     `/etc/glvnd/egl_vendor.d`; the file of the NVIDIA driver is `10_nvidia.json`. Where the
     container has no such file, create `/usr/share/glvnd/egl_vendor.d/10_nvidia.json` with
     this content:

     ```json
     {"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}
     ```

   Without the library or the file the check still passes, and a run fails when the simulator
   starts: `shard-<k>.out` has a line like
   `unable to find CUDA device 0 among 1 EGL devices in total` and then
   `Unable to create windowless context`.

   The launcher makes the same check and stops, before it writes anything, when either import
   fails.

2. Data: the R2R and RxR episodes and the Matterport3D scenes, downloaded as the
   [VLN-CE repository](https://github.com/jacobkrantz/VLN-CE#data) describes. They are not part
   of this repository and come with their own terms. Access to the scenes is requested from
   the Matterport3D project under its Terms of Use:
   [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md#data) has the links.

   ```text
   $VLNCE_DATA_ROOT/
     datasets/R2R_VLNCE_v1-3_preprocessed/val_unseen/
     datasets/RxR_VLNCE_v0/val_unseen/
     scene_datasets/mp3d/<scene>/<scene>.{glb,navmesh,house}
   ```

   ```bash
   export VLNCE_DATA_ROOT=/path/to/vlnce_data
   export VLNCE_OUTPUT_ROOT=/path/to/results
   ```

3. Model. The policy runs in its own process, in the environment of the
   [repository root](../../README.md#setup), which the launcher finds at `../../.venv`, on the
   [downloaded model](../../README.md#download-the-model):

   ```bash
   export VLNCE_POLICY_CHECKPOINT="$EDGE_ROBOTICS_MODEL"
   ```

   `VLNCE_SERVER_PYTHON` names another interpreter with `alpamayo2_edge_robotics` installed.

   The evaluation asks the checkpoint for the embodiment whose waypoints are spaced along the
   path, not in time: the one whose `action_interval_s` in `config.json` is 0. There must be
   exactly one. `protocol.json` of a run with the model records its name under
   `model.model.embodiment`.

4. G1 mode only: the SONIC source, the runtime of the walking body and the SONIC weights
   (870 MB). The source is a download of 0.4 GB and takes 0.9 GB on disk, most of it videos
   among the files of that repository. `--depth 1` fetches the pinned commit without the
   history before it. The robot meshes of that repository are Git LFS files: this step needs
   `git-lfs` and fetches them with `git lfs pull`.

   ```bash
   git init third_party/sonic
   git -C third_party/sonic remote add origin https://github.com/NVlabs/GR00T-WholeBodyControl.git
   git -C third_party/sonic fetch --depth 1 origin 124d74a1d2e0a9f55db211f69a2f691e55456c19
   GIT_LFS_SKIP_SMUDGE=1 git -C third_party/sonic checkout --detach FETCH_HEAD
   git -C third_party/sonic lfs pull --include="gear_sonic_deploy/g1/meshes/**" --exclude=""
   pip install -e ".[g1]"
   export VLNCE_SONIC_WEIGHTS=/path/to/sonic_weights
   mkdir -p "$VLNCE_SONIC_WEIGHTS"
   for f in planner_sonic.onnx model_encoder.onnx model_decoder.onnx; do
       curl -L -o "$VLNCE_SONIC_WEIGHTS/$f" \
           "https://huggingface.co/nvidia/GEAR-SONIC/resolve/6733128a3d8a523b1418b06bca3cdf61c8b0987f/$f"
   done
   (cd "$VLNCE_SONIC_WEIGHTS" && sha256sum -c -) < vlnce_eval/configs/sonic_weights.sha256
   ```

## Run

```bash
# Installation check with the shortest-path oracle, no model: expect 4/4 episodes and SR 100.
scripts/launch_eval.sh --task r2r --policy oracle --episodes '10 129 442 1022'

# Quick evaluation: 20 episodes spread over the split, on two GPUs. About 5 minutes.
scripts/launch_eval.sh --task r2r
scripts/launch_eval.sh --task rxr

# The same with the Unitree G1: kinematic (8 minutes), or simulated in MuJoCo (8 minutes).
scripts/launch_eval.sh --task r2r --mode g1
scripts/launch_eval.sh --task r2r --mode g1 --physics

# The whole split, which a score needs: 1,839 episodes of R2R and 3,669 of RxR.
scripts/launch_eval.sh --task r2r --num-episodes all --shards 4
scripts/launch_eval.sh --task rxr --num-episodes all --shards 4
```

- `--mode g1` and `--physics` work with every command above.
- `--episodes` names the episodes of a run. `--episodes-file <file>` reads their ids from a
  file, separated by white space or line breaks: the way to name more ids than one argument
  of a command line holds, which is 128 KiB on most Linux machines. The run keeps the ids
  in `episode_ids.txt` of its directory. Neither option goes with `--num-episodes` or with
  the other.
- A shard uses two GPUs, one for the simulator and one for the model, so four shards need eight.
  `--share-gpu` puts both on one. Check first that a few episodes score the same with it:
  sharing has corrupted the rendered frames on some machines.
- Scores are in `summary.md` and `summary.json` of the run directory, which is printed at the
  start and created under `$VLNCE_OUTPUT_ROOT`. [Run directory](#run-directory) describes its
  files. A score is a score of this evaluation's [protocol](#protocol): state its departures
  from the official one with it.
- `--resume <run directory>` continues an interrupted run. `--help` lists every option.
- `--save-frames` keeps the frame of every step, see
  [Poses and frames of a run](#poses-and-frames-of-a-run).

## If a run fails

- The launcher checks what it can before it writes anything: its options, the episode file of
  the split under `$VLNCE_DATA_ROOT`, that `HABITAT_PYTHON` imports the simulator, OpenCV and
  the rendering library, the names of the extra measures, that the ports of the policy
  servers are free, and the number of GPUs, which it counts with `nvidia-smi`. A check that
  fails prints one line that starts with `[vlnce] FATAL:`, and the launcher ends with
  status 2. On a machine without `nvidia-smi` the GPUs are not counted: the launcher prints
  a warning and goes on.
- After these checks the launcher creates the run directory and prints its line,
  `[vlnce] run_dir=...`: a launch that a check stopped has printed no such line. The launcher
  then ends with status 1 when the run is not complete. For every shard that failed it prints
  the path and the last lines of the file that holds the reason: `shard-<k>.out`, the output
  of the runner and the simulator, or `server-shard-<k>.out`, the output of the policy
  server, when the server did not come up. `run.log` holds what the launcher printed after
  the line with the run directory.
- The launcher starts the runner of a shard up to three times: a runner that ends with an
  error is started again and goes on after the episodes that are finished. An error that
  does not go away is therefore three times in `shard-<k>.out`.
- `Unable to create windowless context` in `shard-<k>.out` means that the simulator found no
  GPU to render on through EGL. Step 1 of [Setup](#setup) names two causes: a container that
  lacks the EGL library of the NVIDIA driver or the file through which GLVND finds it, and a
  GLVND in a folder of your own that does not read that file.
- An episode that raises an error gets an `error.json` with the traceback in its directory,
  and the run goes on with the next episode. After three such episodes in a row, or when the
  policy server is gone, the runner gives up and writes `shard-<k>.error.json`.
- The policy server of shard `k` listens on port 18000 + `k`. `VLNCE_PORT_BASE` names another
  first port, 1024 or above, for a machine on which these are in use, for example by a
  second model run.
- `--resume <run directory>` runs the episodes that have not finished. `summary.md` and
  `summary.json` are written in every case; `complete: False` says that episodes are missing.
  The run goes on only with its checkpoint: when `config.json` has other content, the
  launcher stops at once with a `[vlnce] FATAL:` line; when another file the model is loaded
  from has other content, the runner ends before its first episode and `shard-<k>.out` names
  the file.

## Protocol

`benchmark` mode shares with the official VLN-CE protocol, which is the R2R-CE task of the
[VLN-CE repository](https://github.com/jacobkrantz/VLN-CE):

- the agent and its actions: a cylinder, 1.5 m tall and 0.1 m in radius, that moves 0.25 m
  forward, turns 15° to the left or to the right, or stops, with collisions that follow the
  scene's navmesh and slide along obstacles;
- the success radius of 3 m;
- the measures TL, NE, OSR, SR, SPL, nDTW and SDTW, computed as the official evaluation
  computes them, nDTW with `fastdtw`;
- the episodes of `val_unseen`.

It departs from the official protocol in the points below. A score of this evaluation is
therefore not a score of the official VLN-CE benchmark: state these departures with it.

|                          | Official protocol                                                                                                          | This evaluation                                                            |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| Camera                   | 224 × 224, 90° wide, 1.25 m above the ground, with a depth camera beside it                                                | 720 × 720, 120° wide, 0.88 m above the ground, colour only                 |
| Step cap                 | 500 steps                                                                                                                  | 200 steps on R2R, 300 on RxR                                               |
| Episode without progress | Goes on to the step cap                                                                                                    | Ends early, as a failure, by the no-progress rule below                    |
| RxR                      | The RxR-CE agent: 0.88 m tall, 0.18 m in radius, turns of 30°, looks up and down, no sliding, a 640 × 480 camera, 79° wide | The R2R-CE agent and actions above, on the English guide episodes only     |
| Simulator                | Habitat 0.1.7                                                                                                              | Habitat 0.2.4, with the official measures ported to it, formulas unchanged |

Rules of both modes:

- A step between waypoints of less than 0.05 m and 0.05 rad is no action. A prediction with no
  action ends the episode with STOP: this is how the policy stops.
- An episode also ends at the step cap, without STOP.
- No-progress rule. Before a prediction is carried out, the evaluation reads the simulator's
  geodesic distance to the goal. When six predictions in a row have left it unchanged, within
  1 mm, the next prediction ends the episode. STOP is not sent, so the episode is a failure
  wherever the body stands, also inside the success radius. The rule spares the steps that a
  body which is stuck would spend until the step cap. It reads a distance that the policy is
  not given, and it can only cost a success: an episode that would have got free and
  succeeded later is a failure here. `summary.md` counts these episodes among its stop
  reasons as `no_progress`.
- Unreachable goals. With the R2R-CE agent, 99 of the 3,669 RxR goals, all in one building,
  have no path on the navmesh. Such an episode is rolled out like any other and is a failure:
  SR, OSR, SPL and SDTW count 0. Its distance to the goal is infinite, so NE is a mean over
  the other episodes, and `summary.md` says how many it left out as `unreachable goals`. SR
  on RxR cannot exceed 97.3 % here.

Rules of one mode:

- `benchmark`: every action is one step of the episode.
- `g1`: the robot walks at a commanded speed of 0.4 m/s to where the first four actions end,
  facing the way it travels. It turns on the spot only for a change of heading over 30° and
  when the last action is a turn. A step of the episode is recorded whenever the robot has
  moved 0.25 m or turned 15° since the last one, and once more when the prediction is done, for
  what is left over 1 cm or 1°. A prediction is done when the robot is where the actions end,
  after 10 s of simulated time, or when the scene has held the walking robot for 1 s, in which
  it came less than 0.06 m. So a prediction can add fewer or more steps than its four actions;
  every step counts toward the cap of 200 or 300 and is a frame of the policy's history. The
  policy receives the D455 frames unscaled.
- `g1 --physics`: the simulated robot walks the same actions. For each prediction one walking
  motion is planned from the robot's last poses, at a commanded speed of 0.4 m/s, to where the
  actions end. The robot follows it and is not steered to its end, so it ends near that point,
  not on it. The next prediction is made from where the robot is, when the motion is done and
  both feet are on the ground. The 10 s, the 1 s held by the scene and the rules on recorded
  steps are those of `g1`; the 1 s can end only a motion that walks that long. Physics steps
  every 5 ms and the tracker acts every 20 ms. The simulated ground is flat: the scene's
  navmesh still decides where the robot may go, and stairs only change its height. The robot
  has fallen when its pelvis is below 0.45 m or leans over 60°; the episode then ends without
  STOP.

## Extra measures

Every run reports the nine VLN-CE measures. `--measures` adds more numbers per episode, by
name; none is added by default.

```bash
scripts/launch_eval.sh --task r2r --mode g1 --measures blocked_frames
```

- `blocked_frames` counts the 1/30 s frames of an episode in which the scene's navmesh stopped
  the walking G1. It is 0 in `benchmark` mode.
- An episode's numbers are in its `metrics.json` under `extra_measures`. `summary.json` and
  `summary.md` combine them over the episodes by the rule the measure declares: `mean`, `sum`,
  `min` or `max`. `blocked_frames` declares `mean`.
- The selection belongs to the run: `protocol.json` records it, and `--resume` keeps it.
- A name that no measure has stops the launch before anything is written.

To add a measure, put one file into `vlnce_eval/runner/extra_measures/`, like
[blocked_frames.py](vlnce_eval/runner/extra_measures/blocked_frames.py). It holds a class that
extends `ExtraMeasure`, declares `name`, `unit` and `combine`, and is registered with
`@register`. This one counts the 1/30 s frames in which the G1 walked, and keeps where it
walked in a file of its own:

```python
import json

from vlnce_eval.runner.extra_measures import ExtraMeasure, register


@register
class WalkFrames(ExtraMeasure):
    """Frames in which the G1 walked; its ground points go to walk_frames.jsonl."""

    name = "walk_frames"
    unit = "frames"
    combine = "mean"

    def reset(self, step, episode):
        self._path = episode.out_dir / f"{self.name}.jsonl"
        self._points = []

    def gait_frame(self, frame):
        if frame.walking:
            self._points.append(frame.world_position.tolist())

    def result(self):
        self._path.write_text("".join(json.dumps(point) + "\n" for point in self._points))
        return float(len(self._points))
```

The episode loop calls `reset` when an episode starts, `step` after every recorded step,
`gait_frame` after every 1/30 s of the G1's walk and `result` when the episode is over;
[`__init__.py`](vlnce_eval/runner/extra_measures/__init__.py) of that folder says what each
call receives. The step rows a measure is given are read-only. In `episode.out_dir`,
the folder of the episode, a measure owns the files `<name>.<suffix>`, which are its
`name`, a dot and anything after it, and the folder `<name>/`, and nothing else. A
name has only letters, digits and `_`, so no two measures own the same path, and a
name that would own a file or folder the run keeps there, such as `steps` or `frames`,
is refused. Everything else there is the run's or another measure's, and a measure
must not change it; nothing checks what a measure writes. The file must import
without the simulator, because the launcher loads it to check the names before the run
starts; a measure that needs the simulator imports it inside its methods.

## Run directory

A launch creates the directory `<time>_<task>_<split>_<policy>_<mode>_<commit>` under
`$VLNCE_OUTPUT_ROOT`, with `_<tag>` at the end when `--tag` names one, and prints it first, as
`[vlnce] run_dir=...`. `<mode>` is `g1_physics` for a run with `--physics`, and `<commit>` is
`nogit` outside a git checkout. Below, `<k>` is the number of a shard, from 0.

| File                                   | Content                                                                                                                                                                                                                                                                                                   |
| -------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `summary.md`, `summary.json`           | The scores of the run, see below                                                                                                                                                                                                                                                                          |
| `protocol.json`                        | Every setting of the evaluation: task, split, mode, caps and rules, the simulator's configuration, the camera, the model as its server described it, and digests of the source files of the runner and the policy. `--resume` refuses a run directory whose record differs. `protocol.lock` belongs to it |
| `run.env`                              | The options and variables of the launch, which `--resume` reads                                                                                                                                                                                                                                           |
| `episode_ids.txt`                      | With `--episodes-file`: the ids of the file, each once, one per line. The runner and `--resume` read them here, not in the file they came from                                                                                                                                                            |
| `job.sh`                               | The script the launcher wrote and ran                                                                                                                                                                                                                                                                     |
| `run.log`                              | What the launcher printed after the line with the run directory: the output of `job.sh`, with the summary at its end                                                                                                                                                                                      |
| `run.lock`, `stop_requested`           | The lock of a run that is going on, and the mark a signal leaves when it stops one                                                                                                                                                                                                                        |
| `shard-<k>.out`                        | Output of the runner of the shard: what the simulator says, and one line per finished episode                                                                                                                                                                                                             |
| `shard-<k>.rc`                         | Exit status of the shard: 0 when every episode was run and none failed                                                                                                                                                                                                                                    |
| `shard-<k>.error.json`                 | Only when the runner gave up before its last episode: the reason                                                                                                                                                                                                                                          |
| `server-shard-<k>.out`                 | Model runs: output of the policy server of the shard                                                                                                                                                                                                                                                      |
| `server_info_shard<k>_attempt<n>.json` | Model runs: what the policy server reported of itself and of the model when the runner connected                                                                                                                                                                                                          |
| `_server/`                             | Model runs: `info.json`, the same report once the server was ready; `policy_requests_<port>.jsonl`, one line per prediction the server made, the first for its warm-up; `policy_server_<port>.ready.json`, the address the server bound                                                                   |
| `attempt-<n>/`                         | After `--resume`: the logs, `run.env`, `job.sh` and the summary of attempt `n`                                                                                                                                                                                                                            |
| `episodes/<id>/metrics.json`           | The measures and the outcome of the episode                                                                                                                                                                                                                                                               |
| `episodes/<id>/steps.jsonl`            | One row for the start of the episode, then one per step                                                                                                                                                                                                                                                   |
| `episodes/<id>/decisions.jsonl`        | One row per prediction                                                                                                                                                                                                                                                                                    |
| `episodes/<id>/.done`                  | Written last: the episode is finished                                                                                                                                                                                                                                                                     |
| `episodes/<id>/error.json`             | In place of `.done`: the episode raised an error, with its traceback                                                                                                                                                                                                                                      |
| `episodes/<id>/frames/`                | `step_<4 digits>.png` with `--save-frames`; with `--dump-frames N`, `d<prediction>_h<slot>_step<step>.png`: the frames the policy was given for the first `N` predictions                                                                                                                                 |
| `episodes/<id>/<measure>.<suffix>`     | With `--measures`: the files a measure keeps for itself, named by its name, a dot and anything after it, and its folder `episodes/<id>/<measure>/`. `blocked_frames` keeps none                                                                                                                           |

`protocol.json`, `run.env`, `job.sh` and the logs hold absolute paths of your machine. The logs
and the reports of the policy server (`server_info_shard<k>_attempt<n>.json` and
`_server/info.json`) also hold its host name. Look at them before you share a run directory.

For a model run, `protocol.json` holds under `model.model.sha256` the SHA-256 digest of every
file the model is loaded from: the configuration, the tokenizer, the processor configuration,
the chat template, the weight index and every weight shard that the index names. Other files
of the checkpoint directory, such as a model card, are not part of the record, and a
directory with a file that would be loaded in place of or on top of the ones above, such as
`model.safetensors` or `chat_template.json`, is not loaded: the policy server does not start,
and `server-shard-<k>.out` names the file. The policy server computes the digests when it
starts and writes the time this took into `server-shard-<k>.out`. `--resume` compares them
before an episode runs, and a run directory whose record does not hold all of them cannot be
resumed. The rest of what the server reports of the model, except its two start-up times, is
in the record too, including the path of the checkpoint directory, the name of the GPU, the
path and the source digests of the model package and the versions of PyTorch and
Transformers; `--resume` refuses a run directory when any of it differs.

`summary.md` starts with the table row of the task: TL, NE, OSR, SR and SPL for R2R, and NE,
SR, SPL, nDTW and SDTW for RxR. Rates are in percent, distances in metres. `summary.json`
holds two means of every measure:

- `reported` holds the numbers of the table row: the mean over the episodes in which the
  measure is finite. It differs from a plain mean only when goals are unreachable: NE and
  oracle NE leave those episodes out, and SPL counts them as 0.
- `plain_mean`, the "plain means over all finished episodes" of `summary.md`, is the mean
  over every finished episode. It is `null` for NE and oracle NE when a goal is unreachable.
  Quote the table row together with the number of unreachable goals.

Its other entries are `task`, `row` (the columns and the numbers of the table row), `episodes`
(counts: `expected`, `finished`, `errors` for the episodes that raised an error, and
`unreachable` and `initially_unreachable` for the goals without a path at the end and at the
start of the episode), `complete`, `rates_in_percent` and `unreachable_rule` (the units and
the rule above, in words), `stop_reasons` (episodes per `stop_reason`), `decisions` (means per
episode: predictions, steps, predictions without motion, which `summary.md` calls still
chunks, and seconds per prediction and per episode), `protocol` (a copy of `protocol.json`),
`shards` (their exit statuses) and, when measures were selected, `extra_measures`.

The fields of the three files of an episode:

| File              | Field                                                                                          | Meaning                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| ----------------- | ---------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `metrics.json`    | `episode_id`, `scene`                                                                          | The episode and the name of its building                                                                                                                                                                                                                                                                                                                                                                                                                           |
|                   | `instruction`, `scene_file`                                                                    | The instruction, and the scene file as a path below `$VLNCE_DATA_ROOT/scene_datasets`                                                                                                                                                                                                                                                                                                                                                                              |
|                   | `distance_to_goal`                                                                             | NE: geodesic distance to the goal at the end, metres; `Infinity` when the goal has no path                                                                                                                                                                                                                                                                                                                                                                         |
|                   | `success`, `spl`                                                                               | SR and SPL of the episode                                                                                                                                                                                                                                                                                                                                                                                                                                          |
|                   | `path_length`                                                                                  | TL, metres                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
|                   | `oracle_navigation_error`, `oracle_success`                                                    | The smallest distance to the goal on the way, metres, and whether it was within the success radius (OSR)                                                                                                                                                                                                                                                                                                                                                           |
|                   | `ndtw`, `sdtw`                                                                                 | nDTW against the reference path, and nDTW times success                                                                                                                                                                                                                                                                                                                                                                                                            |
|                   | `steps_taken`                                                                                  | Steps the simulator counted, STOP included                                                                                                                                                                                                                                                                                                                                                                                                                         |
|                   | `ne_unreachable`, `initially_unreachable`                                                      | Whether the goal has no path on the navmesh, at the end and at the start of the episode                                                                                                                                                                                                                                                                                                                                                                            |
|                   | `is_stop_called`, `episode_over`                                                               | The simulator's flags at the end: whether STOP was sent, and whether STOP or the step cap ended the episode                                                                                                                                                                                                                                                                                                                                                        |
|                   | `stop_reason`                                                                                  | Why the episode ended. `stop`: the policy predicted no motion, and STOP was sent. `max_steps`: the step cap. `no_progress`: the no-progress rule, without STOP. `fall`: the simulated G1 fell, without STOP                                                                                                                                                                                                                                                        |
|                   | `n_actions`, `n_decisions`                                                                     | Steps and predictions of the episode: the rows of `steps.jsonl` after the first, and the rows of `decisions.jsonl`                                                                                                                                                                                                                                                                                                                                                 |
|                   | `n_still_chunks`                                                                               | Predictions without motion: 1 when the policy stopped the episode, 0 otherwise                                                                                                                                                                                                                                                                                                                                                                                     |
|                   | `infer_s`, `wall_s`                                                                            | Seconds the runner waited for a prediction (`n`, `total`, `mean`, `median`, `min`, `max`), and seconds the episode took                                                                                                                                                                                                                                                                                                                                            |
|                   | `extra_measures`                                                                               | With `--measures`: the number of each selected measure                                                                                                                                                                                                                                                                                                                                                                                                             |
| `steps.jsonl`     | `step_id`                                                                                      | 0 for the start of the episode, then the number of the step                                                                                                                                                                                                                                                                                                                                                                                                        |
|                   | `action`                                                                                       | The action of the step: `move_forward`, `turn_left`, `turn_right` or `stop`; `null` in the first row. In `g1` mode it is the action that the robot's motion since the row before is closest to                                                                                                                                                                                                                                                                     |
|                   | `x`, `y`, `yaw`                                                                                | Planar pose after the step: `x` is the simulator's x and `y` minus its z, in metres; `yaw` is the heading in radians, counter-clockwise from the x axis seen from above                                                                                                                                                                                                                                                                                            |
|                   | `distance_to_goal`                                                                             | Geodesic distance to the goal after the step, metres                                                                                                                                                                                                                                                                                                                                                                                                               |
|                   | `world_*`, `camera_*`, `mount_link_*`, `body_*`                                                | The poses of the body and the camera, see [Poses and frames of a run](#poses-and-frames-of-a-run)                                                                                                                                                                                                                                                                                                                                                                  |
| `decisions.jsonl` | `request_index`, `step_id`                                                                     | The number of the prediction in the episode, from 0, and the step it was made at                                                                                                                                                                                                                                                                                                                                                                                   |
|                   | `frame_indices`                                                                                | The steps whose frames the policy was given, at most eight                                                                                                                                                                                                                                                                                                                                                                                                         |
|                   | `chunk`                                                                                        | The predicted waypoints: eight rows of `[forward_m, left_m, yaw_rad]`, each measured from the pose of the step the prediction was made at                                                                                                                                                                                                                                                                                                                          |
|                   | `actions`                                                                                      | What the waypoints were turned into: up to four action names; `["stop"]` for a prediction without motion; empty for the prediction at which the no-progress rule ended the episode. In `g1` mode an entry is `[action, forward_m, left_m, yaw_rad]`, an action with the waypoint its step ends at                                                                                                                                                                  |
|                   | `no_progress_count`                                                                            | The count of the no-progress rule: how many predictions in a row had left the distance to the goal unchanged                                                                                                                                                                                                                                                                                                                                                       |
|                   | `seed`                                                                                         | Seed of the sampling noise of the prediction, derived from the episode id, `request_index` and `VLNCE_POLICY_SEED_BASE`; `null` for the oracle                                                                                                                                                                                                                                                                                                                     |
|                   | `timings`, `sequence_length`                                                                   | From the policy server: seconds to build the prompt (`pack_s`), to sample (`sample_s`) and for the whole request (`infer_s`), and the length of the prompt in tokens; empty and `null` for the oracle                                                                                                                                                                                                                                                              |
|                   | `infer_s`                                                                                      | Seconds the runner waited for the prediction                                                                                                                                                                                                                                                                                                                                                                                                                       |
|                   | `gait_frames`, `turn_frames`, `blocked_frames`, `planner_calls`, `targets`, `reached`, `ended` | `g1` mode, in the row of a prediction that was walked: the 1/30 s frames the walk took, those spent turning on the spot and those in which the scene stopped the robot, the calls of the gait planner, the places to reach and how many were reached, and how the walk ended: `reached`, `blocked`, `timeout`, `step_cap` or `fell`. The rows of the policy's STOP and of the prediction at which the no-progress rule ended the episode have none of these fields |
|                   | `reference_frames`, `reference_complete`, `support_wait_frames`                                | `g1 --physics`: the frames of the planned motion, whether it was planned to where the actions end, and the frames the robot then stood waiting for both feet, which `turn_frames` leaves out. There is no `reached`, and `ended` is `reference_end` in place of `reached`: the motion was played to its end, wherever the robot is                                                                                                                                 |
|                   | `body_distance_to_target_m`, `body_heading_error_rad`, `handoff_double_support`                | `g1 --physics`, when the prediction was done: the distance of the robot from where the actions end; the angle from the heading of its pelvis to the heading they end with, positive to the left, which is the camera's heading at the start plus the predicted turn, or the direction from the start to where they end when they end with a step forward; and whether both of its feet were on the ground                                                          |

## Poses and frames of a run

Every run records where its body and its camera were, in the simulator's frame: y up, metres,
rotations as unit quaternions `[x, y, z, w]`. These are the
[conventions of the rendering library](../../rendering/README.md#conventions). Beside the
planar pose and the distance to the goal, a row of an episode's `steps.jsonl` holds:

| Field                                        | Mode | Meaning                                                                                                                             |
| -------------------------------------------- | ---- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `world_position`                             | both | Ground point of the body                                                                                                            |
| `world_rotation`                             | both | Level rotation of the body: the heading `yaw` of the row                                                                            |
| `camera_position`, `camera_rotation`         | both | Pose of the camera the frame of the step was rendered from, read back from the simulator                                            |
| `body_heading`                               | `g1` | Yaw of the pelvis in the planar frame, radians                                                                                      |
| `mount_link_position`, `mount_link_rotation` | `g1` | Pose of the robot link that carries the camera, `torso_link`                                                                        |
| `body_qpos`                                  | `g1` | Pose of the robot, 36 values: position and quaternion `[w, x, y, z]` of the pelvis over flat ground, z up, then the 29 joint angles |

- In `g1` mode the `yaw` of a row, and so its `world_rotation`, is the ground heading of the
  camera, except in the first row, which holds the heading the episode starts with.
  `body_heading` is the pelvis in every row.
- `protocol.json` describes the camera of the run under `camera`, with the fields of a
  [camera file](../../rendering/README.md#cameras) of the rendering library. Its name is
  `benchmark` or `g1_d455`.
- An episode's `metrics.json` names its scene file under `scene_file`, as a path below
  `$VLNCE_DATA_ROOT/scene_datasets`.

`--save-frames` also writes the frame of every step, the first included, without loss, as
`episodes/<id>/frames/step_<4 digits>.png`. It is meant for looking at episodes and for the
check below, not for a whole split: a frame takes about 0.7 MB in `benchmark` mode and 1.3 MB
in `g1` mode, so 20 episodes take 1 to 2 GB.

```bash
scripts/launch_eval.sh --task r2r --episodes '10 129' --save-frames
```

A finished run directory can be turned into
[pose episodes](../../rendering/README.md#pose-episodes), the format the rendering library
renders frames from:

```bash
python -m vlnce_eval.runner.export_poses <run directory> <output directory>
```

- Each finished episode becomes one pose episode: a row per step with the poses above, the
  instruction as `goal_value`, with `goal_source` and `subset` empty, the scene file and the
  name of the camera. `body_heading` and `body_qpos` are not part of the format and stay in
  the run directory.
- A row is flagged `stop` when it was recorded after the STOP action. An episode that ended
  without it, at the step cap, by the no-progress rule or with a fall, has no such row.
- The episodes are written as JSON lines into `<output directory>/jsonl` and, when pyarrow is
  installed, as parquet into `<output directory>/parquet`.
- They have no `waypoints` column. In `benchmark` mode the steps of a run are one action
  apart, so the waypoints of a row follow from the poses of the rows after it
  (`a2e_robotics_rendering.labels`). In `g1` mode they are not: a step is also recorded for
  less than an action, and its heading is that of the swaying camera, so waypoints made this
  way are not one action apart.
- Waypoints made this way take the last row of an episode without a `stop` row for the end of
  its path. That row gets all zeros, which the policy reads as STOP, although the policy did
  not stop there, and the waypoints of the seven rows before it end at that row. Leave such
  episodes, or their last eight rows, out of training labels.

The rendering library renders the frames of these episodes again, from your scene files. It
needs its `io` extra for that:

```bash
pip install -e "../../rendering[io]"
python -m a2e_robotics_rendering render --episodes <output directory>/jsonl \
    --scenes "$VLNCE_DATA_ROOT/scene_datasets" --out <rendered directory>
```

The command renders an episode with the camera of that name shipped with the library. If you
changed the camera file of G1 mode, pass `--camera` a camera file with the fields of `camera`
in `protocol.json`; the check below writes that file as `<work directory>/camera.yaml`.

To check that the rendered frames are the frames the run saw, make a run with `--save-frames`
and compare:

```bash
python -m vlnce_eval.runner.check_render_round_trip <run directory> <work directory>
```

It exports the poses, renders them with the camera that `protocol.json` records and compares
every frame with the saved one. For each episode it prints the largest and the mean difference
in grey levels and the share of pixels that differ by more than 1 grey level. A frame counts
as the saved one when it differs by at most 0.5 grey levels on average and in at most 1 % of
its pixels by more than 1 grey level; the check fails when a frame does not.

- In `benchmark` mode the frames come back identical. In `g1` mode a few pixels on the edges
  of objects get another colour, about 0.01 % of a frame in our runs and never more than
  0.15 %: the evaluation gives the simulator the camera pose relative to the body, the
  renderer gives it directly, and the two agree only to single precision.
- Episodes that did not finish are not compared; the check prints how many there are.
- The exit status is 0 when every frame is the saved one, 1 when a frame differs, and 2 when
  the check could not be made. The check runs `render` in a process of its own, so a
  simulator that cannot start, which ends its process, gives 2 and not 1.
- The work directory must not hold the results of an earlier check. A check that could not
  render leaves none, so the same directory can be given again.
- `--pose-source mount` renders from the recorded pose of the camera's mount link, or of the
  body in `benchmark` mode, and the mount of the camera, instead of the camera pose read back
  from the simulator. This is how frames are rendered for episodes that hold a robot's link
  poses and no camera poses. In our `g1` runs it differed from the saved frames as little as
  the camera pose did.

`render` and the check load the simulator and need a GPU. On a machine where the launcher
needs `VLNCE_GL_SHIM`, source that script first.

## Looking at an episode

[notebooks/closed_loop_episode.ipynb](../../notebooks/closed_loop_episode.ipynb) runs one
episode with the oracle and with the model and draws it from its run directory. It also shows
a finished run that was made with `--save-frames`. Two modules of the evaluation are there
for it. They need neither the simulator nor the model and run under either interpreter:

- `vlnce_eval.runner.launch`: `follow_launch(command, environment)` starts
  `scripts/launch_eval.sh` from Python, prints what the runner and the policy server write
  while the run goes, and returns the run directory. Interrupting it stops the run as `TERM`
  does. A launch that fails raises `LaunchError` with the last lines of the launcher, of
  `shard-<k>.out` and of `server-shard-<k>.out`.
- `vlnce_eval.runner.read_run`: `read_episode(run_dir, episode_id)` reads `metrics.json`,
  `steps.jsonl` and `decisions.jsonl` of a finished episode, with the planar pose of every
  step. `waypoints_in_world` places the waypoints of a prediction in the plane,
  `read_step_frame` reads a frame saved with `--save-frames`, and `goal_position` reads the
  goal of an episode from the episode file the run names.

## Tests

Two test files check what the scores depend on. `tests/test_official_measures.py`: the ported
measures and the rule for an unreachable goal, on scripted trajectories against values
computed by hand. `tests/test_g1_reference.py`: how `g1 --physics` plans, follows and records
one walking motion per prediction, and when the scene counts as blocking the robot, with
stand-ins for the gait planner and the robot.

```bash
pip install -e ".[test]"
python -m pytest
```

- Run them in the simulator's interpreter, the conda environment of [Setup](#setup), with the
  `g1` extra for the second. Between them they import habitat-lab, the evaluation and the
  rendering library, so `python -c "import habitat_sim, cv2"` must work as in Setup. The
  model's environment has no habitat-lab and cannot run them.
- They need no GPU, no data, no scene and no SONIC weights: the positions of the agent and of
  the robot are scripted and no frame is rendered. They take a few seconds. One test steps the
  simulated robot and is skipped without the SONIC source of Setup step 4.

Third-party code, weights and data: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## G1 evaluation

Three metrics for a physically simulated Unitree G1, on the `val_unseen` episodes a G1 can be
judged on. The [G1 sample](../../data/g1/README.md) explains why these metrics, how the robot
walks and which episodes are evaluated.

After [Setup](#setup), prepare the G1 assets once and evaluate a checkpoint:

```bash
bash scripts/setup_g1.sh
# 100 episodes, 50 of each task: a little over an hour on eight GPUs.
bash scripts/eval_g1.sh /path/to/checkpoint
# All 3,945 episodes: one to two days on eight GPUs.
bash scripts/eval_g1.sh /path/to/checkpoint --full --out outputs/g1-eval-full
```

`setup_g1.sh` fetches the SONIC source with its robot meshes, which needs `git-lfs`, and the
SONIC weights, and builds the collision body of the robot. The weights go to
`$VLNCE_SONIC_WEIGHTS`, or to `$VLNCE_DATA_ROOT/sonic_weights` when that is not set, and
`eval_g1.sh` reads them from the same folder.

By default `eval_g1.sh` runs 100 episodes: 50 of R2R-CE and 50 of RxR-CE, spread evenly over the
lists of the episodes a G1 can be judged on. `--full` runs every episode of the lists.
`--limit N` runs N of each task, or the whole list of a task that has fewer, and `--tasks r2r`
runs one task only. A run of another checkpoint or with another selection of episodes needs its
own `--out`. Every episode is run twice, on eight GPUs, and the metrics are written to
`results.md` in the output folder: the folder `--out` names, or `outputs/g1-eval` in the
directory the command is run from. Set `GPUS=2` for two GPUs. To resume, run the same command
again from the same directory and with the same `GPUS`. To look at one episode of a run as a
video, see [Video of one episode](../../data/g1/README.md#video-of-one-episode).

| Metric                | Run                          | An episode counts when                                            |
| --------------------- | ---------------------------- | ----------------------------------------------------------------- |
| **Collision-Free SR** | First: contacts are detected | It succeeds without a fall, on one level, and without any contact |
| **Physical-Reach SR** | Second: the scene is solid   | It succeeds without a fall                                        |
| **Blocked rate**      | Second: the scene is solid   | The robot was blocked                                             |

- **Contact**: the convex hull of each robot link against the scene mesh from 5 cm to 140 cm
  above the ground, at every simulated pose. Feet and ankles are excluded; hands and wrists
  count. A contact does not end the episode.
- **One level**: the walked route does not rise or drop more than 0.50 m and ends on the
  storey where it started.
- **Solid scene**: the scene from 5 cm to 130 cm above the ground becomes solid boxes of 2.5 cm
  cells.
- **Blocked**: over one second of walking the robot stayed within 6 cm of where that second
  began, and it had touched the solid scene within the last simulated second. Frames in which
  the robot turns on the spot or waits between two predictions are skipped. An episode that
  arrives later still counts.
- **Fall**: as in [Protocol](#protocol).
- **Episodes**: the lists in `vlnce_eval/configs/episodes/g1/`.
