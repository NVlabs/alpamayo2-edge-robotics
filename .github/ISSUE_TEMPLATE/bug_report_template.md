---
name: Bug report
about: Create a bug report to help us improve Alpamayo 2 Edge for Robotics
title: "[BUG]"
labels: "? - Needs Triage, bug"
assignees: 'yesfandiari'
---

**Describe the bug**
A clear and concise description of what the bug is.

**Steps/Code to reproduce bug**
The command or code you ran and the full error message or wrong result. Use public inputs that others can access. This guide helps to craft a minimal bug report: http://matthewrocklin.com/blog/work/2018/02/28/minimal-bug-reports

**Expected behavior**
A clear and concise description of what you expected to happen.

**Environment**

- Part of the repository: [model package, closed-loop evaluation, rendering library, notebook]
- Operating system and CPU architecture
- GPU model, driver version and memory, or "CPU only"
- Output of the CUDA check in the README's Setup section
- Model package: the `device` and `attn_implementation` given to `WaypointPolicy`
- Evaluation: the `scripts/launch_eval.sh` command, and `run.log`, `shard-<k>.out` and `server-shard-<k>.out` of the run directory

**Additional context**
Add any other context about the problem here.
