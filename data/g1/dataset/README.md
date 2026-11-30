# G1 navigation sample data

Sample data for fine-tuning (SFT) Alpamayo 2 Edge for Robotics on a humanoid, the Unitree G1, as a
[LeRobot](https://github.com/huggingface/lerobot) v3.0 dataset. It is a small subset of the data
we created for G1 navigation, meant to show the effect of a short fine-tuning run: results
obtained with it do not represent final humanoid navigation performance.

Each episode pairs one instruction, such as *"immediately turn right and walk towards the long
glass table, wait here"*, with a path that carries it out in a Matterport3D scene. The path is
planned for the body of a G1 and seen from its head camera. Each step gives where the robot
stands and faces, the pose of the camera, and the label to predict: the next eight waypoints
and a stop flag.

The dataset holds poses and text only. The [rendering library](../../../rendering/README.md)
renders the camera frames from your own copy of the Matterport3D scenes;
[the sample](../README.md) runs it and fine-tunes on the result.

|          |                                                  |
| -------- | ------------------------------------------------ |
| Episodes | 1,992                                            |
| Steps    | 83,974                                           |
| Scenes   | 55 Matterport3D scenes                           |
| Format   | LeRobot v3.0, robot type `unitree_g1`            |
| Camera   | `g1_d455`, the head camera of the G1, 1280 × 720 |

The camera is fixed within an episode and differs between episodes: it looks down by 19.5° to
29.5° from 1.29 m to 1.35 m above the ground point.

## Features

| Feature                   | Type         | Meaning                                                                                               |
| ------------------------- | ------------ | ----------------------------------------------------------------------------------------------------- |
| `observation.state`       | float32 [7]  | Navigation pose: ground point of the body `[x, y, z]` in metres and heading quaternion `[x, y, z, w]` |
| `observation.camera_pose` | float32 [7]  | Camera pose in the same scene coordinates; the frame of the step is rendered from it                  |
| `action`                  | float32 [24] | The next eight navigation poses, each `[forward m, left m, yaw rad]` relative to this step            |
| `stop`                    | bool         | True on the last step of an episode                                                                   |
| task                      | text         | The instruction                                                                                       |

`meta/source_episodes.parquet` gives, for every episode, its name, its scene file as a path
below your scene folder (`mp3d/<scan>/<scan>.glb`), the camera to render it with, and the
public annotation its instruction comes from. The annotation is empty for 117 episodes: the
115 reworded instructions, which are no public annotation, and 2 Fine-Grained R2R instructions
that match more than one annotation. `meta/tasks.parquet` lists 1,966 instructions, of which
the episodes use 1,958.

Scene coordinates are those of the Habitat simulator: y is up, metres. Poses look along their
own -z axis. Waypoints beyond the end of an episode repeat its last pose. One step is one move
of the planned path, so the frame rate of 2 per second is nominal. 1,439 steps in 837 episodes
repeat the pose of the step before; in 61 episodes these are the last two steps, and only the
last of them has `stop`.

`action` is the label a policy is trained to predict, the path ahead, not a command for one
time step. The files were written with `lerobot` 0.7.0.

## License and sources

Released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/):
non-commercial use, with attribution, and adaptations shared under the same license. The terms
of the sources continue to apply; [`LICENSE.txt`](LICENSE.txt) has the full notice. In
particular, the scenes and what is derived from them, these poses included, stay under the
[Matterport3D Terms of Use](https://kaldir.vc.in.tum.de/matterport/MP_TOS.pdf), which allow
non-commercial academic use only. Frames you render from the scenes are Matterport3D data and
are not covered by this license.

- Scenes and poses: [Matterport3D](https://niessner.github.io/Matterport/), under the
  Matterport3D Terms of Use.
- Instructions: [Room-to-Room](https://github.com/peteanderson80/Matterport3DSimulator) as
  distributed by [VLN-CE](https://github.com/jacobkrantz/VLN-CE),
  [Fine-Grained R2R](https://github.com/YicongHong/Fine-Grained-R2R) and
  [Room-Across-Room](https://github.com/google-research-datasets/RxR). 115 instructions are
  rewordings of Room-to-Room and Room-Across-Room instructions made for this dataset; the
  others have formatting changes only, listed in `LICENSE.txt`.
