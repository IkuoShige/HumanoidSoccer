#!/usr/bin/env python3

from __future__ import annotations

import argparse
import pathlib
import sys
import xml.etree.ElementTree as ET

import numpy as np

try:
    from booster_assets import BOOSTER_ASSETS_DIR
    from booster_assets.motions import K1_JOINT_NAMES
except ImportError:
    WORKSPACE_DIR = pathlib.Path(__file__).resolve().parents[2]
    BOOSTER_ASSETS_DIR = str(WORKSPACE_DIR / "booster_assets")
    sys.path.insert(0, str(pathlib.Path(BOOSTER_ASSETS_DIR) / "src"))
    from booster_assets.motions import K1_JOINT_NAMES


def _swap_lr_name(name: str) -> str:
    if "ALeft_" in name:
        return name.replace("ALeft_", "ARight_", 1)
    if "ARight_" in name:
        return name.replace("ARight_", "ALeft_", 1)
    if "Left_" in name:
        return name.replace("Left_", "Right_", 1)
    if "Right_" in name:
        return name.replace("Right_", "Left_", 1)
    if "left_" in name:
        return name.replace("left_", "right_", 1)
    if "right_" in name:
        return name.replace("right_", "left_", 1)
    return name


def _joint_mirror_sign(name: str) -> float:
    lowered = name.lower()
    if "roll" in lowered or "yaw" in lowered:
        return -1.0
    return 1.0


def _swap_kick_leg(label) -> str | None:
    if label is None:
        return None
    value = label.item() if hasattr(label, "item") else label
    value = value.decode() if isinstance(value, bytes) else str(value)
    lowered = value.strip().lower()
    if lowered == "left":
        return "right"
    if lowered == "right":
        return "left"
    return value


def _load_k1_body_names() -> list[str]:
    urdf_path = pathlib.Path(BOOSTER_ASSETS_DIR) / "robots" / "K1" / "K1_22dof.urdf"
    root = ET.parse(urdf_path).getroot()
    return [link.attrib["name"] for link in root.findall("link")]


def _build_source_index(names: list[str]) -> np.ndarray:
    name_to_idx = {name: idx for idx, name in enumerate(names)}
    source_indices = []
    for target_name in names:
        source_name = _swap_lr_name(target_name)
        source_indices.append(name_to_idx.get(source_name, name_to_idx[target_name]))
    return np.asarray(source_indices, dtype=np.int64)


def mirror_k1_motion(input_path: pathlib.Path, output_path: pathlib.Path) -> None:
    data = np.load(input_path, allow_pickle=True)

    joint_names = list(K1_JOINT_NAMES)
    body_names = _load_k1_body_names()

    joint_source_idx = _build_source_index(joint_names)
    body_source_idx = _build_source_index(body_names)
    joint_sign = np.asarray([_joint_mirror_sign(name) for name in joint_names], dtype=np.float32)

    mirrored: dict[str, np.ndarray] = {}
    mirrored["fps"] = np.asarray(data["fps"]).copy()

    joint_pos = np.asarray(data["joint_pos"], dtype=np.float32)
    joint_vel = np.asarray(data["joint_vel"], dtype=np.float32)
    mirrored["joint_pos"] = joint_pos[:, joint_source_idx] * joint_sign[None, :]
    mirrored["joint_vel"] = joint_vel[:, joint_source_idx] * joint_sign[None, :]

    body_pos = np.asarray(data["body_pos_w"], dtype=np.float32)[:, body_source_idx].copy()
    body_pos[..., 1] *= -1.0
    mirrored["body_pos_w"] = body_pos

    body_quat = np.asarray(data["body_quat_w"], dtype=np.float32)[:, body_source_idx].copy()
    body_quat[..., 1] *= -1.0
    body_quat[..., 3] *= -1.0
    mirrored["body_quat_w"] = body_quat

    body_lin_vel = np.asarray(data["body_lin_vel_w"], dtype=np.float32)[:, body_source_idx].copy()
    body_lin_vel[..., 1] *= -1.0
    mirrored["body_lin_vel_w"] = body_lin_vel

    body_ang_vel = np.asarray(data["body_ang_vel_w"], dtype=np.float32)[:, body_source_idx].copy()
    body_ang_vel[..., 0] *= -1.0
    body_ang_vel[..., 2] *= -1.0
    mirrored["body_ang_vel_w"] = body_ang_vel

    if "kick_leg" in data.files:
        mirrored["kick_leg"] = np.asarray(_swap_kick_leg(data["kick_leg"]))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **mirrored)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mirror a motion npz to swap left and right sides.")
    parser.add_argument("--input_file", required=True, help="Source motion npz file.")
    parser.add_argument("--output_file", required=True, help="Output mirrored motion npz file.")
    parser.add_argument("--robot", choices=["k1"], default="k1", help="Robot preset.")
    args = parser.parse_args()

    input_path = pathlib.Path(args.input_file).expanduser().resolve()
    output_path = pathlib.Path(args.output_file).expanduser().resolve()

    if args.robot != "k1":
        raise ValueError(f"Unsupported robot preset: {args.robot}")

    mirror_k1_motion(input_path, output_path)
    print(f"[INFO] Mirrored motion saved to {output_path}")


if __name__ == "__main__":
    main()
