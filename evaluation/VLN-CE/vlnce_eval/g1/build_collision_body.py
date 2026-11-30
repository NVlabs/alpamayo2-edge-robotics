# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the collision body from Unitree's public G1 rev_1_0 description.

Requires the existing MuJoCo dependency; no SONIC policy weights or scene assets.
"""

from __future__ import annotations

import argparse
import copy
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco


def build(source: str | Path, output: str | Path) -> Path:
    """Retain the public URDF geometry and give its collision geoms stable names."""
    source, output = Path(source).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source.parents[2] / "LICENSE", output / "LICENSE.unitree")
    robot = ET.parse(source).getroot()
    compiler = robot.find("mujoco/compiler")
    compiler.set("meshdir", str(source.parent / "meshes"))
    compiler.set("discardvisual", "false")
    compiler.set("fusestatic", "false")
    for mesh in robot.iter("mesh"):
        mesh.set("filename", Path(mesh.get("filename")).name)
    for side in ("left", "right"):
        hand = robot.find(f"link[@name='{side}_rubber_hand']")
        if hand.find("collision") is None:
            collision = ET.SubElement(hand, "collision")
            for child in hand.find("visual"):
                if child.tag in ("origin", "geometry"):
                    collision.append(copy.deepcopy(child))
    if robot.find("link[@name='world']") is None:
        ET.SubElement(robot, "link", name="world")
        floating = ET.SubElement(robot, "joint", name="floating_base_joint", type="floating")
        ET.SubElement(floating, "parent", link="world")
        ET.SubElement(floating, "child", link="pelvis")
    urdf = output / "public_g1.urdf"
    ET.ElementTree(robot).write(urdf, encoding="unicode")
    model = mujoco.MjModel.from_xml_path(str(urdf))
    xml = output / "collision_body.xml"
    mujoco.mj_saveLastXML(str(xml), model)
    root = ET.parse(xml).getroot()
    root.set("model", "g1_body_collision")
    root.find("compiler").set("meshdir", "meshes")
    meshes = output / "meshes"
    meshes.mkdir(exist_ok=True)
    for mesh in root.find("asset"):
        if mesh.tag == "mesh":
            name = Path(mesh.get("file")).name
            shutil.copyfile(source.parent / "meshes" / name, meshes / name)
            mesh.set("file", name)
    for gid, geom in enumerate(root.find("worldbody").iter("geom")):
        if model.geom_contype[gid] or model.geom_conaffinity[gid]:
            geom.set("name", f"g1_collision_{gid}")
    ET.ElementTree(root).write(xml, encoding="unicode")
    mujoco.MjModel.from_xml_path(str(xml))
    return xml


def main() -> None:
    """Build and validate one publicly sourced collision XML."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.urdf, args.out))


if __name__ == "__main__":
    main()
