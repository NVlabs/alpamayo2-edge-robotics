# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Helpers of the G1 sample, called by setup.sh and e2e.sh."""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import zipfile
from pathlib import Path, PurePosixPath

SCENE_ARCHIVE = "downloads/mp3d/v1/tasks/mp3d_habitat.zip"
SCENE_FILES = (".glb", ".navmesh", ".house")
EVALUATION_ANNOTATIONS = (
    ("R2R_VLNCE_v1-3_preprocessed", "val_unseen"),
    ("RxR_VLNCE_v0", "val_unseen_guide"),
)


def unpack_scenes(data_root: Path) -> None:
    """Unpack the Matterport3D Habitat archive into scene_datasets/mp3d, keeping existing files."""
    with zipfile.ZipFile(data_root / SCENE_ARCHIVE) as bundle:
        for member in bundle.infolist():
            path = PurePosixPath(member.filename)
            scene = path.parent.name
            expected = {scene + suffix for suffix in (*SCENE_FILES, "_semantic.ply")}
            if member.is_dir() or path.name not in expected:
                continue
            target = data_root / "scene_datasets/mp3d" / scene / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                temporary = target.with_name(target.name + ".part")
                with bundle.open(member) as source, temporary.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                temporary.replace(target)


def check_data(data_root: Path) -> None:
    """Stop unless the evaluation annotations and the scenes they name are present."""
    required = set()
    for corpus, stem in EVALUATION_ANNOTATIONS:
        folder = data_root / "datasets" / corpus / "val_unseen"
        episodes, truth = folder / (stem + ".json.gz"), folder / (stem + "_gt.json.gz")
        required.update((episodes, truth))
        if episodes.is_file():
            with gzip.open(episodes, "rt") as stream:
                scenes = {
                    PurePosixPath(row["scene_id"]).stem for row in json.load(stream)["episodes"]
                }
            required.update(
                data_root / "scene_datasets/mp3d" / scene / (scene + suffix)
                for scene in scenes
                for suffix in SCENE_FILES
            )
    missing = sorted(str(path) for path in required if not path.is_file())
    if missing:
        raise SystemExit("Missing required files:\n" + "\n".join(missing))
    print("Evaluation annotations and referenced MP3D scene files are present.")


def embodiment(checkpoint: Path) -> None:
    """Print the embodiment that the evaluation asks a checkpoint for.

    The rule is the policy server's, so this needs the inference interpreter.
    """
    from vlnce_eval.policy.server import check_checkpoint

    from alpamayo2_edge_robotics.checkpoint import validate_checkpoint
    from alpamayo2_edge_robotics.config import Alpamayo2EdgeRoboticsConfig

    try:
        validate_checkpoint(checkpoint)
        print(check_checkpoint(Alpamayo2EdgeRoboticsConfig.from_pretrained(checkpoint)))
    except (OSError, ValueError) as error:
        raise SystemExit(f"Checkpoint {checkpoint} cannot be used: {error}") from None


def main() -> None:
    """Run one helper, selected by the first argument."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("unpack-scenes", "check-data"):
        commands.add_parser(name).add_argument("data_root", type=Path)
    commands.add_parser("embodiment").add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    if args.command == "unpack-scenes":
        unpack_scenes(args.data_root)
    elif args.command == "check-data":
        check_data(args.data_root)
    else:
        embodiment(args.checkpoint)


if __name__ == "__main__":
    main()
