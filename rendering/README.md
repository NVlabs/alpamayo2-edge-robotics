<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->

<!-- SPDX-License-Identifier: Apache-2.0 -->

# Rendering library

`a2e_robotics_rendering` holds the camera side of navigation data for Alpamayo 2 Edge for
Robotics: the frame conventions, the cameras of the
[evaluation](../evaluation/VLN-CE/README.md), a file format for episodes of poses, and a
renderer of Habitat scenes. The evaluation places and reads its camera through it and exports
the poses of a run in its format. With poses and your scene files it renders the frames the
evaluation would show the policy, for data that is passed on without its frames: pose
episodes, or a LeRobot dataset that holds camera poses in place of its camera.

## Setup

Install the library into the interpreter that uses it, from this directory:

```bash
pip install -e .          # numpy and pyyaml only
pip install -e ".[io]"    # adds pyarrow for parquet episodes and pillow for the frames
```

- It runs in both interpreters of this repository: the simulator's (Python 3.9, numpy 1.23.5)
  and the model's (Python 3.12, numpy 2).
- [Rendering](#rendering) and [Rendering a LeRobot dataset](#rendering-a-lerobot-dataset)
  need the `io` extra, a GPU and habitat-sim, which is not a dependency: use the simulator
  environment of the
  [evaluation](../evaluation/VLN-CE/README.md#setup), which has habitat-sim 0.2.4. Only
  `a2e_robotics_rendering.habitat` imports the simulator, when one of its functions is called.
  The simulator loads two system libraries, `libEGL.so.1` and `libOpenGL.so.0`, which a
  headless server often lacks: step 1 of that Setup says how to check for them and how to
  provide them.
- The model's environment is made by uv and has no pip: a `pip` on the path there belongs to
  another Python. Nothing in this repository needs the library installed there: the evaluation
  uses it in the simulator interpreter, and the closed-loop notebook takes it from this folder.
  To install it anyway, run `uv pip install -e "rendering[io]"` from the repository root with
  `.venv` active, and again after every `uv sync` ([Setup](../README.md#setup) of the root
  README), which removes it.

## Use

The evaluation places the camera of its G1 mode with `set_camera_pose`, and records at every
step the pose that `read_camera_pose` returns, which is the pose the simulator renders from:

```python
from a2e_robotics_rendering.habitat import read_camera_pose, set_camera_pose

# sim: a habitat-sim simulator, or the one habitat-lab makes from it. Poses are world poses.
set_camera_pose(sim, body_position, body_rotation, camera_position, camera_rotation)
camera_position, camera_rotation = read_camera_pose(sim)
```

Such poses, or poses of your own, are stored as [pose episodes](#pose-episodes). Here a body
walks six steps of 0.25 m along its heading and stops, and the benchmark camera rides on it:

```python
import numpy as np

from a2e_robotics_rendering.camera import camera_pose_from_body, load_camera
from a2e_robotics_rendering.conventions import planar_to_world
from a2e_robotics_rendering.labels import history_frame_indices, waypoints_from_poses
from a2e_robotics_rendering.poses import PoseEpisode, read_folder, write_folder

camera = load_camera("benchmark")
steps = np.arange(7)
positions, rotations = planar_to_world(x=0.25 * steps, y=0.0, yaw=0.0, ground_height=0.1)
camera_positions, camera_rotations = camera_pose_from_body(camera, positions, rotations)

episode = PoseEpisode(
    episode_id="example-0",
    scene="my_scenes/room.glb",
    camera=camera.name,
    goal_value="Walk to the end of the corridor.",
    frame_index=steps,
    world_position=positions,
    world_rotation=rotations,
    stop=steps == steps[-1],
    camera_position=camera_positions,
    camera_rotation=camera_rotations,
)
write_folder([episode], "example_poses", form="jsonl")
episode = read_folder("example_poses")[0]

row = 2
print(history_frame_indices(row))  # [0, 1, 2]
print(waypoints_from_poses(episode.world_position, episode.world_rotation, episode.stop, row))
# forward 0.25, 0.5, 0.75, 1.0, then 1.0 held; left and yaw 0
```

One command renders the frames of every episode of a folder, here from the scene file
`/path/to/scenes/my_scenes/room.glb`; [Rendering](#rendering) has its options. No scene comes
with this repository or with pose episodes: the scene folder is yours, such as
`scene_datasets` of the evaluation's data.

```bash
python -m a2e_robotics_rendering render \
    --episodes example_poses --scenes /path/to/scenes --out /path/to/rendered
```

## Conventions

- World frame: Habitat's, y up, metres.
- A rotation is a unit quaternion stored as `[x, y, z, w]`. It takes a vector from the frame of
  a body, a camera or a link to the world frame.
- A body and a camera look along their own -z, with +y up and +x to the right. A body rotation
  is level: a rotation about +y that carries the heading only.
- A link of a robot keeps the axes of its robot model. For the G1 that is x forward, y left,
  z up.
- A planar pose is the evaluation's `(x, y, yaw)` on the ground, in a z-up frame with
  `x = x_world` and `y = -z_world`. `yaw` is the heading in radians, counter-clockwise seen from
  above; it is `pi / 2` at the identity rotation.
- Waypoints are eight rows of `[forward_m, left_m, yaw_rad]`, cumulative, in the frame of the
  current row: x forward, y left, yaw positive to the left.
- A camera that is rendered is an ideal pinhole: width, height, horizontal field of view in
  degrees, principal point at the image centre.

`a2e_robotics_rendering.conventions` has the quaternion helpers and the conversions
(`planar_to_world`, `world_to_planar`, `ground_heading`, `body_rotation_from_yaw`, and
`camera_rotation_from_planar_axes` for the form the evaluation passes a camera in).

## Cameras

A camera file is YAML with exactly these fields:

| Field      | Meaning                                            |
| ---------- | -------------------------------------------------- |
| `name`     | Name of the camera                                 |
| `width`    | Raster width, pixels                               |
| `height`   | Raster height, pixels                              |
| `hfov_deg` | Horizontal field of view, degrees                  |
| `mount`    | Where the camera sits: one of the two mounts below |

| Mount field      | `type: body`: above the ground point of the body | `type: link`: on a robot link                          |
| ---------------- | ------------------------------------------------ | ------------------------------------------------------ |
| `height_m`       | Height above the ground, metres                  |                                                        |
| `pitch_down_deg` | Tilt of the view below the horizon, degrees      |                                                        |
| `link`           |                                                  | Name of the link in the robot model                    |
| `position`       |                                                  | Camera centre in the link frame, `[x, y, z]` metres    |
| `rotation`       |                                                  | `[x, y, z, w]` from the camera frame to the link frame |

A calibration usually gives the OpenCV optical frame (x right, y down, looking along +z). The
camera frame here is that frame turned half a turn about x: negate the second and third columns
of the calibration's rotation matrix before converting it to a quaternion.

Two cameras are shipped, and `load_camera` takes their names or the path of a file:

| Name        | Raster     | Field of view | Mount                                                                                                                           |
| ----------- | ---------- | ------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| `benchmark` | 720 × 720  | 120°          | Body: 0.88 m above the ground, level                                                                                            |
| `g1_d455`   | 1280 × 720 | 90°           | Link `torso_link` of the Unitree G1: the head camera of [G1 mode](../evaluation/VLN-CE/vlnce_eval/configs/cameras/g1_d455.yaml) |

The calibrated field of view of the D455 is 89.7°. The evaluation renders a whole number of
degrees, 90°, and so does `g1_d455`. `camera_pose_from_body` and `camera_pose_from_link` return
the world pose of a camera from the pose of the body or of the link it is mounted on.

## Pose episodes

> The pose episode format has `schema_version` 1 and may change. A file may leave out the
> episode fields `goal_source` and `subset`: they are then empty.

One episode is a set of episode fields and one row per frame. The field lists are closed: the
validator refuses a file with any other field.

| Episode field     | Type | Meaning                                                                                                      |
| ----------------- | ---- | ------------------------------------------------------------------------------------------------------------ |
| `schema_version`  | int  | Version of this format: 1                                                                                    |
| `episode_id`      | text | Name of the episode, unique in its folder or file; letters, digits, `.`, `_`, `-`                            |
| `scene`           | text | Path of the scene file relative to the user's scene folder: forward slashes, no `..`, no `:`, no leading `~` |
| `camera`          | text | Name of the camera the rows are meant for; letters, digits, `.`, `_`, `-`                                    |
| `goal_value`      | text | The instruction; may be empty                                                                                |
| `goal_source`     | text | Where the instruction comes from, for data that refer to it and do not hold its text; may be empty           |
| `subset`          | text | The part of a collection the episode belongs to, for data that come in several parts; may be empty           |
| `length`          | int  | Number of rows                                                                                               |
| `waypoints_frame` | text | Heading the `waypoints` column is measured from: `body` or `camera_heading`; empty without that column       |
| `frame_width`     | int  | Rendered episodes only, else null. Width of every frame, pixels                                              |
| `frame_height`    | int  | Rendered episodes only, else null. Height of every frame, pixels                                             |

| Row field             | Type         | Meaning                                                                                                                         |
| --------------------- | ------------ | ------------------------------------------------------------------------------------------------------------------------------- |
| `frame_index`         | int          | Index of the frame in the episode; increases, from 0 or later                                                                   |
| `world_position`      | 3 floats     | Ground point of the body, world frame, metres                                                                                   |
| `world_rotation`      | 4 floats     | Level heading of the body, `[x, y, z, w]`                                                                                       |
| `stop`                | bool         | Whether the episode ends at this row                                                                                            |
| `camera_position`     | 3 floats     | Optional. World position of the camera to render, metres                                                                        |
| `camera_rotation`     | 4 floats     | Optional. World rotation of the camera to render, `[x, y, z, w]`                                                                |
| `mount_link_position` | 3 floats     | Optional. World position of the link the camera is fixed to, metres                                                             |
| `mount_link_rotation` | 4 floats     | Optional. Rotation from that link's frame to the world, `[x, y, z, w]`                                                          |
| `waypoints`           | 8 × 3 floats | Optional. Explicit labels `[forward_m, left_m, yaw_rad]`, measured at `world_position` from the heading `waypoints_frame` names |
| `frame_jpeg_front`    | bytes        | Rendered episodes only. The frame, JPEG                                                                                         |

- Every row needs the camera pose or the mount link pose. With the mount link pose, any camera
  with a link mount can be applied to the same rows; a camera pose fixes the view.
- An optional column is present in every row of an episode or in none.
- A rendered episode has a frame in every row and the one size of its frames; a pose episode
  has neither.
- `waypoints_frame: body` measures from the heading of `world_rotation`;
  `camera_heading` from the ground heading of the camera's view direction.
- Data that refer to an instruction and do not hold its text leave `goal_value` empty and name
  the instruction in `goal_source`, for example by a collection and the id of the instruction
  in it. The text of `goal_source` is free and is not checked.
- Data that come in several parts name the part an episode belongs to in `subset`. Its text
  is free and is not checked either.
- The validator checks the field names, shapes, finite values, unit quaternions, level body
  rotations and increasing frame indices. It does not decode the images, so it does not compare
  them with the frame size.

A folder holds episodes in one of two forms with the same field names:

- parquet (needs the `io` extra): `episodes.parquet` with the episode fields, one row per
  episode, and the rows of each episode in `episode_<episode_id>.parquet`. Positions and
  rotations are lists of float64.
- JSON lines: one `episode_<episode_id>.jsonl` per episode. The first line is an object with
  the episode fields; each following line is one row. Images are base64 text.

`a2e_robotics_rendering.poses` reads and writes both (`read_folder`, `write_folder`, `read_jsonl`,
`write_jsonl`) and converts between them (`convert_folder`). `FolderWriter` writes a folder one
episode at a time, for episodes that are too large to hold together. An episode is validated
when it is made, read or written.

One parquet file can hold many episodes instead (needs the `io` extra): a table with a row for
each row of each episode. `write_parquet` writes it and `read_parquet` reads it. Here the
folder of the example in [Use](#use) is packed into one file:

```python
from a2e_robotics_rendering.poses import read_folder, read_parquet, write_parquet

write_parquet(read_folder("example_poses"), "example_poses.parquet")
episodes = read_parquet("example_poses.parquet")
```

- The columns are the episode fields and the row fields. The episode fields repeat: they are
  the same in every row of an episode. The rows of an episode are contiguous and in increasing
  `frame_index`, and an `episode_id` is used by one episode of the file. An episode that
  breaks one of these rules is refused.
- The file must have every episode field and the row fields `frame_index`, `world_position`,
  `world_rotation` and `stop`. The other row fields are optional columns: an episode without
  one holds null there in all of its rows, so episodes with and without it share a file.
- `frame_jpeg_front` is such a column, so a rendered folder can be packed into one file. The
  file is read and written as a whole and held in memory.
- Positions and rotations are written as lists of float64 and compressed with zstd; lists of
  float32 are read as well.

To check a folder, or a single file in its place:

```bash
python -m a2e_robotics_rendering validate /path/to/folder
```

It prints one line per problem, then the number of valid episodes, and exits with 0 only when
every episode is valid. A problem of an episode in a single file names the episode. It reads
the episode files only: other files and subfolders of the folder, and the key-value metadata
of a parquet file, are not looked at. `convert_folder` writes nothing but the fields of the
format, so a converted folder holds none of them.

`a2e_robotics_rendering.labels` has the rules for what the policy is shown at a row and what
it is to predict there. Both take row numbers, counted from 0, not values of `frame_index`.

- `history_frame_indices(current_index)` returns the frames a prompt shows: the current one and
  up to seven spread evenly over the frames before it. It is the rule of
  `alpamayo2_edge_robotics.prompt`. The history of a late frame reaches back to frame 0, so
  every row of an episode has to be rendered.
- `waypoints_from_poses(positions, rotations, stop, row)` returns the eight waypoints of a row
  from the body poses of the rows after it. The path ends at the first row flagged `stop`, or
  at the last row; later waypoints hold that pose, and a row at or after the end gets all
  zeros, which the policy reads as STOP. One waypoint is one row. The evaluation turns each step
  between waypoints into forward 0.25 m or a turn of 15° and ignores a step of less than 0.05 m
  and 0.05 rad, so rows that lie closer together than that give labels that say nothing; such
  data needs explicit `waypoints`.

## Rendering

`python -m a2e_robotics_rendering render` writes the rendered episodes into a new folder of
the same form, parquet or JSON lines; the episodes of a single parquet file go into a parquet
folder. A rendered episode is the pose episode with `frame_jpeg_front` in every row and with
`frame_width` and `frame_height`: the raster of the camera, without resizing. Its `camera` and
its camera pose are those that were rendered.

| Option           | Default                       | Meaning                                                                                                                                                                                                    |
| ---------------- | ----------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--episodes`     | required                      | Folder with the pose episodes, or a single parquet file of them                                                                                                                                            |
| `--scenes`       | required                      | Your scene folder: the `scene` of an episode is a path below it                                                                                                                                            |
| `--out`          | required                      | Folder for the rendered episodes; it must not hold episodes yet                                                                                                                                            |
| `--camera`       | the camera each episode names | Camera to render every episode with: a shipped name or a camera file. Its raster and field of view are rendered. Without it, the `camera` of an episode must be a shipped camera                           |
| `--pose-source`  | `camera`                      | `camera` renders the camera pose the rows store. `mount` applies the mount of the camera: to the mount link pose of the rows for a camera on a link, to their body pose for a camera on the body           |
| `--gpu`          | 0                             | Index of the GPU that renders                                                                                                                                                                              |
| `--jpeg-quality` | 90                            | Quality of the JPEG frames, 1 to 100                                                                                                                                                                       |
| `--frames-dir`   | none                          | Also write every frame without loss, as `<frames-dir>/<episode_id>/frame_<frame_index>.png` with the index in at least four digits, to compare frames. Existing frames are kept: the command stops instead |

- Before it renders, the command checks every episode: its scene file exists, its camera is
  known, and its rows store the poses the pose source needs. If a check fails, it prints the
  reasons and renders nothing.
- The episodes of one scene are rendered together, and each is written when it is finished.
  The command fails if a row is left without an image. The output folder then holds only the
  finished episodes; as a parquet folder it has no `episodes.parquet` and is not read.
- The exit status is 0 when every row has its frame, 1 when the episodes cannot be rendered
  as asked or a row was left without an image, and 2 when pyarrow, pillow or habitat-sim
  cannot be imported.
- `render_folder` and `render_episode` of `a2e_robotics_rendering.render` do the same in
  Python, with any renderer that has `render(camera_position, camera_rotation)`. The command
  uses `SceneRenderer` of `a2e_robotics_rendering.habitat`: a bare habitat-sim simulator with
  one colour sensor, which has the raster and the horizontal field of view of the camera.

## Rendering a LeRobot dataset

Navigation data can also be passed on as a [LeRobot](https://github.com/huggingface/lerobot)
dataset of the format v3.0 that holds no camera: every row has the pose its frame is rendered
from, and the scenes are yours. `python -m a2e_robotics_rendering render-lerobot` renders the
frame of every row, as `render` does from a camera pose, and writes the complete dataset,
which the LeRobot library loads:

```bash
python -m a2e_robotics_rendering render-lerobot \
    --dataset /path/to/dataset --scenes /path/to/scenes --out /path/to/dataset_with_frames
```

The command reads these parts of the dataset folder, and refuses a folder that lacks one:

| Part                                   | What it must hold                                                                                                                                                                                                |
| -------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `meta/info.json`                       | `codebase_version` `v3.0`; the feature `observation.camera_pose` of shape `[7]`; no feature of dtype `image` or `video`; `data_path`, `chunks_size` and `data_files_size_in_mb`                                  |
| `data/chunk-*/file-*.parquet`          | The rows of the episodes, one episode after the other in the order of `episode_index`. `observation.camera_pose` is `[x, y, z, qx, qy, qz, qw]`: the world pose of the camera, as in [Conventions](#conventions) |
| `meta/episodes/chunk-*/file-*.parquet` | A row for every episode, in their order from 0, with `episode_index`, `length`, `data/chunk_index`, `data/file_index`, `dataset_from_index` and `dataset_to_index`                                               |
| `meta/source_episodes.parquet`         | A row for every episode with `episode_index` and `scene`, the path of its scene file below your scene folder. LeRobot has no such file and does not read it                                                      |
| `meta/tasks.parquet`                   | The tasks of the dataset, as LeRobot writes them: the rows name their task by its index                                                                                                                          |
| The name of the camera                 | A shipped camera: the column `camera` of `meta/source_episodes.parquet`, the same in every row, or the key `camera` of `meta/info.json`. A dataset that names none is rendered with `--camera`                   |

Render the dataset as it is published. The tools of LeRobot that write a dataset from
another one carry neither `meta/source_episodes.parquet` nor a key `camera` of
`meta/info.json`, so what they write cannot be rendered. Those that change a dataset in place
keep that file and drop the key.

A dataset does not choose which files are read and where files are written:

- `data_path` of `meta/info.json` is taken as LeRobot writes it,
  `data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet`, or with other names for the
  folder and the file: a folder of `data` with `{chunk_index}` in its name and a parquet
  file with `{file_index}` in its name, each once and filled with zeros to three digits or
  more, such as `{file_index:03d}`. There LeRobot and this command read the data files, in
  the order of their names, which is the order they are written in as long as an index
  has no more digits than it is filled to, and no two data files have one path. A path
  that is absolute, that has `..`, `\`, `:` or a leading `~`, that begins with `meta` or
  `rendered`, where the command writes other files, or that passes a symbolic link out of
  the dataset folder is refused, and so is any other field, format or place: with
  `data/{chunk_index}/{file_index}.parquet`, LeRobot would read file 10 before file 2.
- A file of `data`, `meta` or `meta/episodes` that lies outside the dataset folder, where a
  symbolic link leads, is not read and not copied: the command names it and stops. The
  links of a snapshot in the Hugging Face cache lead into the folder `blobs` beside
  `snapshots` and are followed.
- A file is the file itself. Before anything is rendered, the command reads every parquet
  file in the chunk folders of `data` and of `meta/episodes` and every parquet file of
  `meta`, `meta/tasks.parquet` and any other that it copies among them, and
  `meta/info.json` and `meta/stats.json`. A Git LFS pointer in place of one of them, an
  empty file or a part of a file is named, and the command stops: for a pointer, fetch
  the files with `git lfs pull` in the repository of the dataset. A file of `meta` of
  another kind is copied as it is, unless it is such a pointer.

The output is the input with the frames, laid out as the LeRobot library 0.7.0 writes a
dataset with an image feature:

- `data/`: the rows with the column `observation.images.front` before the others. It holds
  the frame as the datasets library stores an image: the JPEG as rendered, in the raster of
  the camera, and a file name, `frame-000000.jpg` for the first row of an episode. Every
  other column is the column of the input, in type and value. A row group is an episode. A
  file is closed before the episode that is expected to take it to `data_files_size_in_mb`,
  and a chunk folder holds `chunks_size` files. The entry `huggingface` of the files, from
  which the datasets library reads what a column is, names the frames as an image and every
  other column as the entry of the input names it. A column that the entry of the input
  does not name, which is every column of an input without the entry, is named as LeRobot
  names its feature of `meta/info.json` if that feature has the shape `[1]`, a value, or one
  dimension, a list of that length. A column of a feature with more dimensions, or without
  a feature, is not named in the entry, and the datasets library reads it by its type.
- `meta/info.json`: `observation.images.front` is the first feature, of dtype `image` and
  shape `[height, width, 3]`. `total_episodes` and `total_frames` count what is written.
  Every other key is kept as it is, `splits` among them; with `--episodes`, `splits` is
  cut to the episodes that are written.
- `meta/episodes/`: the files and rows of the input. `data/chunk_index`, `data/file_index`,
  `dataset_from_index` and `dataset_to_index` name the rows of an episode in the data files
  that are written, and the columns `stats/observation.images.front/...` hold the statistics
  of its frames.
- `meta/stats.json`: the statistics of the input, and those of the frames. The frames have
  the statistics LeRobot computes for an image feature, `min`, `max`, `mean`, `std`, `count`
  and five quantiles for each colour channel in 0 to 1, from the pixels LeRobot samples: a
  grid of every frame of an episode of up to 100 frames, and of 100 or more frames of a
  longer one. So that the numbers are LeRobot's, the routines for the quantiles, for merging
  the statistics of episodes and for choosing frames and pixels are adapted from
  `lerobot/datasets/compute_stats.py` of LeRobot 0.7.0 (Copyright 2024 The HuggingFace Inc.
  team, Apache License 2.0).
- Every other file of `meta`, such as `meta/tasks.parquet` and
  `meta/source_episodes.parquet`, is copied. A folder of `meta` other than `episodes` is
  not, and neither are files outside `data` and `meta`, such as a `README.md` of the dataset.

The dataset that is written holds images of your scenes. The terms under which you have the
scenes, such as the Matterport3D Terms of Use, apply to it as to the scenes: read them before
you pass it on.

| Option           | Default                  | Meaning                                                                                                                                                                      |
| ---------------- | ------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--dataset`      | required                 | Folder of the dataset without frames                                                                                                                                         |
| `--scenes`       | required                 | Your scene folder: the `scene` of an episode is a path below it                                                                                                              |
| `--out`          | required                 | Folder for the dataset with the frames, apart from the dataset folder; it must not exist yet, or be an empty folder that is not a mount point                                |
| `--camera`       | the camera that is named | Camera of a dataset that names none: a shipped name or a camera file. For a dataset that names its camera, only a camera of that name is taken, such as your own file for it |
| `--episodes`     | all                      | Render the first N episodes and write a dataset of these N, to try the whole way on a few                                                                                    |
| `--gpus`         | 0                        | Indices of the GPUs that render, separated by commas. Each renders in a process of its own, and the command's own process does not render                                    |
| `--jpeg-quality` | 90                       | Quality of the JPEG frames, 1 to 100                                                                                                                                         |

- Before it renders, the command checks the dataset. For the whole dataset, also with
  `--episodes`: its format and features, `data_path` and the links as above, that
  `meta/episodes` lists the episodes from 0 with their numbers of rows, that the data files
  hold exactly these rows in that order, that `meta/tasks.parquet` and
  `meta/source_episodes.parquet` are there, and that the files it reads or copies are the
  files themselves, as above. For the episodes it renders, all or the first N: that each
  has its row in `meta/source_episodes.parquet`, that every camera pose is seven numbers,
  finite and with a unit rotation, that one camera is named or given and is known, that
  every scene file exists, and, where N is a part of the dataset, that `meta/episodes`
  holds the statistics of every feature for them and that `splits` of `meta/info.json` can
  be cut to them. The camera poses and the scene files of the episodes after the first N
  are not looked at. If a check fails, the command prints the reason with what to do and
  writes nothing.
- The dataset is written into a new folder beside `--out`, named `--out` with `.rendering-`
  and eight characters, which is renamed to `--out` when it is complete. After an error that
  folder is removed: `--out` gets the whole dataset or nothing.
- An `--out` that is an empty folder gives way to the dataset. Whether it can is tried
  before anything is rendered: an empty folder with the same mode is renamed to `--out`, as
  the dataset is at the end. Where that fails, as it does on a mount point, such as a
  volume mounted into a container, the command says why and stops, and `--out` is as it
  was: name a folder inside it. Should the rename at the end fail all the same, the
  command removes the dataset and names `--out` and the reason.
- An interrupt (Ctrl-C), SIGTERM and SIGHUP end the command like an error: it stops its
  processes, removes the new folder and says which signal stopped it. A command that is
  killed (SIGKILL) can do neither. Its processes end when it is gone, and the new folder
  stays beside `--out`: it holds the frames of the episodes that were rendered and nothing a
  later run reads, so delete it.
- The episodes of a scene are rendered together by one process, which opens the scene once;
  with several GPUs the scenes are shared out by their numbers of rows. The frames of an
  episode are kept in the new folder until every episode is rendered. One process then
  writes the data files in the order of the episodes, so the dataset that is written does
  not depend on the number of GPUs.
- If a process fails, the command stops the others, removes what was written and ends with
  the reason of the process that failed first, after what that process printed. A simulator
  that gets no GL context, as with a GPU index that does not exist or without EGL, ends the
  process it is in. The command does not render in its own process, so it is left to remove
  the new folder and to end with one sentence below the lines of the simulator, such as
  `The process that rendered on GPU 0 stopped with exit status 1: see its output above, and render the dataset again`.
- With `--episodes`, `total_episodes` and `total_frames` of `meta/info.json` count the N
  episodes, `meta/episodes` and `meta/source_episodes.parquet` hold their rows, and
  `meta/stats.json` holds the statistics that `meta/episodes` has of them, merged as
  LeRobot merges the statistics of episodes. `meta/tasks.parquet` keeps every task,
  because the rows name their task by its index.
- With `--episodes`, `splits` of `meta/info.json` keeps its names and their order, and
  each range of episodes is cut to the first N. Of a dataset with
  `{"train": "0:80", "validation": "80:100"}`, the first 90 episodes get
  `{"train": "0:80", "validation": "80:90"}` and the first 20 get `{"train": "0:20"}`: a
  split that holds none of them is left out. A dataset that names no split, without the
  key or with `{}` or `null` for it, gets `{"train": "0:N"}`, which is what LeRobot writes
  of the episodes of a dataset. A `splits` that is not a name for each range as LeRobot
  writes it, the first episode and the one after the last with a colon between them,
  cannot be cut: the command says so before it renders. Without `--episodes`, and with
  all episodes as N, `splits` is written as the dataset has it, whatever it holds.
- The exit status is 0 when the dataset is written, 1 when the dataset cannot be rendered
  as asked, `--out` holds something or cannot give way to the dataset, a row was left
  without an image or a process stopped, 2 when pyarrow, pillow or habitat-sim cannot be
  imported, and 128 plus the number of the signal when an interrupt, SIGTERM or SIGHUP
  stopped the command.
- `render_dataset` of `a2e_robotics_rendering.lerobot_dataset` does the same in Python, with
  any renderer that is a function or a class of a module: it is sent to the processes that
  render. They import the script that calls `render_dataset`, as `multiprocessing` does, so
  the script calls it below `if __name__ == "__main__":`.

What it needs, and how long it takes:

- The simulator environment with the `io` extra, as for [Rendering](#rendering), a GPU for
  each process, and your scene folder.
- Free space for the dataset with its frames on the file system of `--out`, where the frames
  are kept while the episodes are rendered.
- The time is that of rendering, which the processes share, and of writing the data files
  from the rendered frames, which one process does afterwards.
- Measured with the camera `g1_d455`, frames of 1280 x 720, on 83,974 rows of 1,992 episodes
  in 55 Matterport3D scenes: 5.2 minutes on eight H100 GPUs, rendering and writing the data
  files together; the first 20 episodes, 386 rows, took 13 s on one GPU. The dataset with its
  frames is 14.8 GB, 176 kB for a row.
