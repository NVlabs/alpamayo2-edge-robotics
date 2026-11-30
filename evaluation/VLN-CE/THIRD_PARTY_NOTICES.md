# Third-party notices

## VLN-CE

The measures, the RxR-CE episode loader and the task constants of this package are ported from
the official VLN-CE code, [github.com/jacobkrantz/VLN-CE](https://github.com/jacobkrantz/VLN-CE), at commit
[`729d141b`](https://github.com/jacobkrantz/VLN-CE/tree/729d141b2ee10628061ada74dd3a5b9f70faeba5):

| Here                                  | Upstream file                                                              |
| ------------------------------------- | -------------------------------------------------------------------------- |
| `vlnce_eval/habitat_port/measures.py` | `habitat_extensions/measures.py`                                           |
| `vlnce_eval/habitat_port/datasets.py` | `habitat_extensions/task.py`                                               |
| `vlnce_eval/configs/*.yaml`           | `habitat_extensions/config/vlnce_task.yaml`, `rxr_vlnce_english_task.yaml` |

The upstream code targets habitat-lab 0.1.7; each ported module lists its differences. It is
distributed under the MIT License:

```text
MIT License

Copyright (c) 2020 Jacob Krantz, Erik Wijmans, Arjun Majumdar, Dhruv Batra,
Stefan Lee

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## SONIC

G1 mode uses the gait planner and, with physics, the tracker of NVIDIA's SONIC whole-body
controller,
[github.com/NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl). The
`third_party/sonic` checkout uses its source at commit
[`124d74a1`](https://github.com/NVlabs/GR00T-WholeBodyControl/tree/124d74a1d2e0a9f55db211f69a2f691e55456c19),
under the Apache License 2.0. `vlnce_eval/g1` reads the G1 robot model from it and follows its
runtime (`gear_sonic_deploy/src/g1/g1_deploy_onnx_ref`): the calling convention of the planner,
the observations of the tracker, the joint order, the gains and the constants. The passive joint
dynamics of the simulated robot are those of its simulation model
(`gear_sonic/data/robot_model/model_data/g1`).

The weights, `planner_sonic.onnx`, `model_encoder.onnx` and `model_decoder.onnx` of
[nvidia/GEAR-SONIC](https://huggingface.co/nvidia/GEAR-SONIC), are not part of this repository.
You download them yourself; they are released under the NVIDIA Open Model License.

## Data

The evaluation reads scenes and episodes that are not part of this repository: it contains no
scene and no evaluation episode. The G1 sample data in `data/g1/dataset` is separate: it holds
training instructions and poses under its own license,
[data/g1/dataset/LICENSE.txt](../../data/g1/dataset/LICENSE.txt). You download the scenes and
the evaluation episodes yourself, as the
[VLN-CE repository](https://github.com/jacobkrantz/VLN-CE#data) describes, and their own terms
apply to your use of them:

- The Matterport3D scenes (`scene_datasets/mp3d`). Access is requested from the
  [Matterport3D project](https://niessner.github.io/Matterport/) by signing its
  [Terms of Use](http://kaldir.vc.in.tum.de/matterport/MP_TOS.pdf), which govern the data.
- The R2R-CE and RxR-CE episodes (`R2R_VLNCE_v1-3_preprocessed`, `RxR_VLNCE_v0`), which the
  VLN-CE project distributes. Its
  [README](https://github.com/jacobkrantz/VLN-CE/tree/729d141b2ee10628061ada74dd3a5b9f70faeba5#license)
  states that task datasets based on Matterport3D are distributed with the Matterport3D Terms
  of Use and under the
  [CC BY-NC-SA 3.0 US license](https://creativecommons.org/licenses/by-nc-sa/3.0/us/). The
  [RxR project](https://github.com/google-research-datasets/RxR#license) states that the
  Matterport3D dataset is governed by the same Terms of Use and that the RxR annotations are
  released under the CC-BY license.

## Unitree G1 collision body

The optional G1 metric builds its collision body from
[Unitree's unitree_ros](https://github.com/unitreerobotics/unitree_ros/tree/157ff950351e5f535e03c5d85a16b7d594b3dbcc),
revision `157ff950351e5f535e03c5d85a16b7d594b3dbcc`: the
`robots/g1_description/g1_29dof_rev_1_0.urdf` and its 35 referenced STL meshes.
These assets are distributed under the upstream
[BSD-3-Clause license](https://github.com/unitreerobotics/unitree_ros/blob/157ff950351e5f535e03c5d85a16b7d594b3dbcc/LICENSE).
`python -m vlnce_eval.g1.build_collision_body` copies the complete upstream
copyright, conditions and disclaimer to `LICENSE.unitree` beside the generated body.
Retain that file when distributing the generated XML and meshes. No Unitree
asset is included in this repository, and this use does not imply endorsement.

## trimesh

The optional metrics extra uses [trimesh](https://github.com/mikedh/trimesh),
licensed under the [MIT License](https://github.com/mikedh/trimesh/blob/4.11.1/LICENSE.md).
Copyright (c) 2023 Michael Dawson-Haggerty.
