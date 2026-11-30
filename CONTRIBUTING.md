<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->

<!-- SPDX-License-Identifier: Apache-2.0 -->

# Contributing to Alpamayo 2 Edge for Robotics

## Report an issue

Open a GitHub issue for code bugs, documentation issues, or feature requests.

For a bug report, include the command, expected result, actual result, and steps to reproduce it.
Include relevant package versions and GPU details. Use public inputs that others can access.
Report security vulnerabilities through [SECURITY.md](SECURITY.md).

## Development setup

Follow [Setup](README.md#setup). The evaluation has its own environment, described in
[evaluation/VLN-CE](evaluation/VLN-CE/README.md#setup).

## Checks

Follow the code style in the files that you change. Add or update tests when a change affects
behavior. Run the tests and Ruff before submitting, from the repository root in the
environment from [Setup](README.md#setup):

```bash
python -m pytest
ruff check .
git diff --check
```

- `python -m pytest` runs the tests in `tests/`: those of the model package, and one file for
  the scripts of the G1 sample and of the G1 evaluation. See [Tests](README.md#tests) for the
  checkpoint tests.
- The evaluation has two test files in `evaluation/VLN-CE/tests/`, for the measures behind its
  scores and for the walking of the simulated G1. They do not run in the environment from
  Setup. Run them in the simulator environment of the evaluation's
  [Setup](evaluation/VLN-CE/README.md#setup),
  Python 3.9, when a change touches `evaluation/VLN-CE/`:
  [evaluation/VLN-CE](evaluation/VLN-CE/README.md#tests) has the commands.
- The rendering library in `rendering/` has no tests in this repository. After a change to
  it, make a run of the evaluation with `--save-frames` and run the check of
  [Poses and frames of a run](evaluation/VLN-CE/README.md#poses-and-frames-of-a-run), which
  renders the frames of the run again through the library and compares them with the saved
  ones.

A change to the model, the prompt or the processor must leave the waypoints of the released
checkpoint unchanged. The repository holds no reference waypoints: they differ slightly
between devices and attention backends. Show it by a comparison on one machine:

1. Write a script that loads the model directory with `WaypointPolicy`, calls `predict` with
   fixed frames, a fixed goal and a `seed`, once for `indoor` and once for `offroad`, and
   saves the two arrays. [tests/test_released_checkpoint.py](tests/test_released_checkpoint.py)
   has such observations.
2. Run it on `main` and with your change, with the same `device`, `dtype` and
   `attn_implementation`.
3. Compare the arrays with `numpy.array_equal`. They must be equal: a seed reproduces a draw
   exactly on one machine, so a difference comes from the change.

State the device, the attention backend and the result in the pull request.

## Pull requests

Keep each pull request focused on one change. Open it against `main`.
Update the documentation when the change affects use.
Include the following information in the pull request description:

- The problem and the resulting behavior.
- The commands used to check the change and their results.
- Any checks that you could not run.

Keep model weights, dataset files, caches, and evaluation outputs out of the pull request.
Do not include credentials, private paths, private URLs, or non-public data.
