"""Measure sampled wrist bracket/camera clearance against the 450 and the tabletop."""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from itertools import product
from pathlib import Path

import coal
import numpy as np
from scipy.spatial.transform import Rotation

from mycobot450_isaaclab.utils.lift_vision import transform
from mycobot450_isaaclab.utils.reach_policy import read_kinematic_chain

# The installed solid fixes all dimensions used for clearance and optical checks.
STEP_11_SHA256 = "300439c203db89ed8b96673bf137103f74b364c10762273a20aeb9b5718e5a2b"
# In addition to clearing the entire bracket above the sensor, reserve
# 40 pixels inside the sensor for the white border and corner refinement.
STEP_11_CLEAR_ROW = 40


def uses_step_11(cad):
    """Accept the current solid directly or its checkout. No build logs or slicer files required."""
    if cad is None:
        return False
    path = cad / "models/CameraBracket.step" if cad.is_dir() else cad
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != STEP_11_SHA256:
        raise ValueError("Expected the reviewed 11-degree CameraBracket.step")
    return True


def enclosing_box(name, lo_mm, hi_mm):
    lo, hi = np.asarray([lo_mm, hi_mm], dtype=float) * 0.001
    dims = hi - lo
    corners = np.array(list(product(*zip(-dims / 2, dims / 2, strict=True))))
    return name, coal.Box(*dims), transform(np.eye(3), (lo + hi) / 2), corners


def step_11_envelopes():
    # F100 coordinates in mm. The first two boxes enclose the entire STEP,
    # including the screw bosses. Housing bounds include both the assembly
    # placement and the measured optical correction. No cable model.
    return [
        enclosing_box("bracket", [1, -66, -20], [83, 31, -10]),
        enclosing_box("bracket_rear", [10, -66, -59], [31, 31, -19]),
        enclosing_box("camera_envelope", [19, -83, -66], [61, 16, -19]),
    ]


def verify_step_11_view(capture):
    """Require the measured camera to see past both padded boxes, before simulating a centered pinch."""
    rgb = capture["rgb_intrinsics"]
    k = np.asarray(rgb["K"], dtype=float)
    extrinsic = np.asarray(capture["mount_from_camera"], dtype=float)
    if (
        capture["extrinsic_source"] != "validated" or rgb["resolution"] != [1280, 720]
        or k.shape != (3, 3) or not np.isfinite(k).all() or not np.allclose(k[2], [0, 0, 1])
        or any(rgb["coeffs"]) or not 880 <= k[1, 1] <= 940
        or extrinsic.shape != (4, 4) or not np.isfinite(extrinsic).all()
        or not np.allclose(extrinsic[3], [0, 0, 0, 1])
        or not np.allclose(extrinsic[:3, :3].T @ extrinsic[:3, :3], np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(extrinsic[:3, :3]), 1)
    ):
        raise ValueError("Need a calibrated rectified wrist RGB frame for the 11-degree STEP")
    front, rear, housing = step_11_envelopes()

    def optical(box):
        return (box[3] + box[2][:3, 3] - extrinsic[:3, 3]) @ extrinsic[:3, :3]

    # The front plate has to be entirely above v=-40. Test the homogeneous
    # half-space so edges crossing the focal plane are included. The rear
    # support must be behind the lens. Extrema of both tests occur at corners.
    if np.max(optical(front) @ (k[1] + 40 * k[2])) >= 0 or np.max(optical(rear)[:, 2]) >= -0.008:
        raise ValueError("The measured camera does not clear the 11-degree bracket")
    # Also check the housing using the actual lens pose, independently of CAD.
    body = np.array(list(product([-0.0125, 0.0775], [-0.0125, 0.0125], [-0.02075, 0.0043])))
    corners = body @ extrinsic[:3, :3].T + extrinsic[:3, 3] - housing[2][:3, 3]
    if not np.all(np.abs(corners) <= housing[3].max(axis=0)):
        raise ValueError("Measured camera lies outside the checked housing envelope")


def verify_step_11_audit(sim, audit):
    """Bind the updated visibility rule to collision checks for the same bracket."""
    parts = {part for part, *_ in step_11_envelopes()}
    targets = ["table", "base_link", *(f"Link{i}" for i in range(1, 7))]
    expected = {f"{part}/{target}" for part in parts for target in targets}
    minima = audit.get("minima", {})
    if (
        audit.get("bracket_sha256") != STEP_11_SHA256
        or audit.get("conservative_box_bounds") is not True
        or audit.get("checked_episodes") != sim["num_envs"]
        or audit.get("sampled_poses") != sum(sim["steps"])
        or audit.get("intersecting_frames") != {}
        or set(minima) != expected
        or any(not 0 < gap.get("distance_m", 0) < np.inf for gap in minima.values())
    ):
        raise ValueError("Missing or inconsistent 11-degree wrist clearance audit")


def coal_pose(matrix):
    return coal.Transform3s(matrix[:3, :3], matrix[:3, 3])


class WristClearance:
    def __init__(self, cad):
        if not uses_step_11(cad):
            raise ValueError("Missing 11-degree CameraBracket.step")
        model = Path(__file__).resolve().parents[1] / "src/mycobot450_isaaclab/assets/data/robots/sim_450_f100/config"
        urdf = model / "450_f100.urdf"
        self.names = ["base_link", *(f"Link{i}" for i in range(1, 7))]
        self.arm, self.visual_poses = [], []
        robot = ET.parse(urdf).getroot()
        for name in self.names:
            # The exported URDF repeats mesh references on ancestor links.
            visuals = [
                v
                for v in robot.findall(f"link[@name='{name}']/visual")
                if Path(v.find("geometry/mesh").get("filename")).stem == name
            ]
            if len(visuals) != 1:
                raise ValueError(f"Ambiguous native mesh for {name}")
            origin = visuals[0].find("origin")
            if origin is None:
                origin = ET.Element("origin")
            xyz, rpy = (np.fromstring(origin.get(k, "0 0 0"), sep=" ") for k in ("xyz", "rpy"))
            self.visual_poses.append(transform(Rotation.from_euler("xyz", rpy).as_matrix(), xyz))
            self.arm.append(coal.MeshLoader().load(str(model / "meshes" / f"{name}.obj")))
        self.fixed = [
            transform(Rotation.from_euler("xyz", j["rpy"]).as_matrix(), j["xyz"]) for j in read_kinematic_chain(urdf)
        ]
        self.bracket_hash = STEP_11_SHA256
        self.parts = step_11_envelopes()
        self.link_boxes = []
        for mesh in self.arm:
            mesh.computeLocalAABB()
            box = mesh.aabb_local
            self.link_boxes.append(np.array(list(product(*zip(box.min_, box.max_, strict=True)))))

    def distances(self, q, table_z, link_ids=None):
        if np.shape(q) != (6,) or not np.isfinite(q).all() or not np.isfinite(table_z):
            raise ValueError("Expected six finite joint angles and a finite tabletop height")
        poses = [np.eye(4)]
        for joint, angle in zip(self.fixed[:6], q, strict=True):
            poses.append(poses[-1] @ joint @ transform(Rotation.from_rotvec([0, 0, angle]).as_matrix(), [0, 0, 0]))
        mount = poses[-1] @ self.fixed[-1]
        gaps = {}
        visual = [pose @ offset for pose, offset in zip(poses, self.visual_poses, strict=True)]
        boxes = np.asarray(self.link_boxes) @ np.asarray(visual)[:, :3, :3].transpose(0, 2, 1)
        boxes += np.asarray(visual)[:, None, :3, 3]
        lower, upper = boxes.min(axis=1), boxes.max(axis=1)
        for name, geometry, local, vertices in self.parts:
            pose = mount @ local
            gaps[name + "/table"] = float(np.min(vertices @ pose[2, :3] + pose[2, 3]) - table_z)
            pts = vertices @ pose[:3, :3].T + pose[:3, 3]
            # A separating world axis gives a lower bound, never a larger
            # clearance than the two solids. Always run narrow phase up close.
            sep = np.maximum(pts.min(axis=0) - upper, lower - pts.max(axis=0)).max(axis=1)
            for i in range(len(self.arm)) if link_ids is None else link_ids:
                if sep[i] > 0.020:
                    gaps[name + "/" + self.names[i]] = float(sep[i])
                    continue
                gaps[name + "/" + self.names[i]] = coal.distance(
                    geometry,
                    coal_pose(pose),
                    self.arm[i],
                    coal_pose(visual[i]),
                    coal.DistanceRequest(),
                    coal.DistanceResult(),
                )
        return gaps


def trajectory_clearance(joints, steps, table_z, cad_dir):
    if (
        joints.ndim != 3
        or joints.shape[2] != 6
        or len(steps) != joints.shape[1]
        or not len(steps)
        or min(steps) < 1
        or max(steps) > len(joints)
    ):
        raise ValueError("Invalid joint trajectories")
    wrist = WristClearance(cad_dir)
    minima, collisions = {}, {}
    for env, count in enumerate(steps):
        for frame, q in enumerate(joints[:count, env]):
            for key, gap in wrist.distances(q, table_z).items():
                if not np.isfinite(gap):
                    raise ValueError(f"Non-finite CAD distance for {key} at env {env}, frame {frame}")
                if key not in minima or gap < minima[key]["distance_m"]:
                    minima[key] = dict(env=env, frame=frame, distance_m=gap)
                if gap <= 0:
                    collisions[key] = collisions.get(key, 0) + 1
    return dict(
        checked_episodes=len(steps),
        sampled_poses=sum(steps),
        bracket_sha256=wrist.bracket_hash,
        conservative_box_bounds=wrist.bracket_hash == STEP_11_SHA256,
        minima=minima,
        intersecting_frames=collisions,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--simulation", required=True, type=Path, help="wrist_sim result.json and adjacent trajectory.npz"
    )
    parser.add_argument("--cad-dir", required=True, type=Path, help="CameraBracket.step or its 450_wrist_camera checkout")
    args = parser.parse_args()
    report = json.loads(args.simulation.read_text())
    if report.get("simulation_only") is not True or not report["steps"] or min(report["steps"]) < 1:
        parser.error("Expected completed Isaac Sim episodes")
    with np.load(args.simulation.with_name("trajectory.npz"), allow_pickle=False) as trajectory:
        raw = trajectory["policy_input_base"]
        joints = trajectory["q_rad"] if "q_rad" in trajectory else raw[:, None, :6]
    if raw.shape != (report["steps"][0], 34):
        parser.error("Trajectory length or observation dimensions differ from the simulation report")
    if joints.ndim != 3:
        parser.error("Invalid joint trajectories")
    audit = trajectory_clearance(joints, report["steps"][: joints.shape[1]], report["assumed_table_z_m"], args.cad_dir)
    print(json.dumps(audit, indent=2))
    if audit["intersecting_frames"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
