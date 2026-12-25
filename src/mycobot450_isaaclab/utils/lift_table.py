"""Bind a new Lift-State export to a fixed table in the wrist policy frame."""

import hashlib
import math
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .lift_kinematics import CarryKinematics
from .lift_policy import rotate
from .lift_vision import tabletop_frame
from .lift_wrist_grasp import GOAL_M, pregrasp_poses
from .reach_policy import quat_mul


class TableApproach(torch.nn.Module):
    """Blend a damped pad-centering controller into the learned grasp only near the surveyed site."""

    def __init__(self, base, rotation, center, yaw, pose):
        super().__init__()
        self.base = base
        self.fk = CarryKinematics("free")
        self.z0 = float(center[2])
        self.gain = 0.12
        self.settled_probe = True
        local = Rotation.from_euler("z", -yaw)
        xy = local.apply(center)[:2]
        q = np.array(pose, dtype=float)
        q[0] -= yaw
        # Keep the support over the descent from the observation pose to the table.
        q[1:4] = np.deg2rad([-35, -89, 17.5])
        for name, value in (
            ("anchor", [0.1569, -0.0012, 0.00038]),  # F100 pad center in the mount, metres
            ("desired_rotation", rotation),
            ("table_anchor", xy),
            ("goal", local.apply(GOAL_M)),
            ("site", np.r_[q, xy]),
            ("support", [0.26, 0.22, 0.23, 0.25, 0.22, 0.24, 0.055, 0.042]),
            ("j1_bounds", np.deg2rad([90.4, 109.6]) - yaw),
            ("damp", np.diag(np.square([0.10] + [0.035] * 5))),
        ):
            self.register_buffer(name, torch.tensor(value, dtype=torch.float32))

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        base = self.base(raw)
        q, speed, cube = raw[:, :6], raw[:, 6:12], raw[:, 14:17]
        key = torch.cat((q, cube[:, :2]), 1)
        distance = ((key - self.site) / self.support).abs().amax(1, True)
        goal_error = (raw[:, 24:27] - self.goal).abs().amax(1, True)
        height = cube[:, 2:3] - self.z0
        weight = ((2 - distance) * 2).clamp(0, 1) * ((0.04 - goal_error) / 0.02).clamp(0, 1)
        weight = weight * ((0.047 - height) / 0.027).clamp(0, 1)
        if torch.all(weight == 0):
            return base

        pos, rot, jac = self.fk.mount(raw)
        offset = rotate(rot, self.anchor.expand_as(pos))
        pad = pos + offset
        spin = jac[:, 3:]
        linear = jac[:, :3] + torch.linalg.cross(spin.transpose(1, 2), offset[:, None]).transpose(1, 2)
        inverse = torch.cat((-rot[:, :3], rot[:, 3:]), 1)
        err = quat_mul(self.desired_rotation.expand_as(rot), inverse)
        omega = torch.where(err[:, 3:] < 0, -2 * err[:, :3], 2 * err[:, :3])
        target = cube - pad
        near = (target.norm(p=2, dim=1, keepdim=True) <= 0.004) & (omega.norm(p=2, dim=1, keepdim=True) < 0.09)
        aperture = raw[:, 12:13] * 70
        stabilize = ((16 - aperture) / 5).clamp(0, 1)
        probe = ((8 - aperture) / 2).clamp(0, 1) * ((raw[:, 13:14].abs() <= 0.02) | (height > 0.003))
        velocity = (linear @ speed.unsqueeze(-1)).squeeze(-1)
        xy = (1.4 * (self.table_anchor - pad[:, :2]) - 0.055 * velocity[:, :2]).clamp(-0.012, 0.012)
        dz = torch.minimum(self.z0 + 0.051 - pad[:, 2:3], target[:, 2:3] + 0.013).clamp(-0.0045, 0.0045)
        target = torch.cat((torch.lerp(target[:, :2], xy, stabilize), torch.lerp(target[:, 2:3], dz, probe)), 1)
        reg = torch.lerp(self.damp[None], 0.0004 * torch.eye(6, device=raw.device)[None], stabilize.unsqueeze(-1))
        lt, at = linear.transpose(1, 2), spin.transpose(1, 2)
        lhs = lt @ linear + 0.0064 * (at @ spin) + reg
        rhs = lt @ target.unsqueeze(-1) + 0.0064 * (at @ omega.unsqueeze(-1))
        rhs = rhs + 0.04 * self.damp @ (self.site[:6] - q).unsqueeze(-1)
        first = torch.linalg.solve(lhs, rhs)[:, :1, 0]
        first = torch.clamp(first, self.j1_bounds[0] - q[:, :1], self.j1_bounds[1] - q[:, :1])
        # Solve the remaining axes with J1 fixed to the feasible value.
        rest = torch.linalg.solve(lhs[:, 1:, 1:], rhs[:, 1:] - lhs[:, 1:, :1] * first.unsqueeze(-1))
        delta = torch.cat((first, rest.squeeze(-1)), 1) / 0.05
        goal = delta.clamp(-0.8, 0.8)
        prev = raw[:, 27:33]
        tracking = 0.5 * (goal + prev) + 0.38 * (goal - speed / 0.25)
        arm = torch.lerp((self.gain * delta).clamp(-0.65, 0.65), tracking.clamp(-1, 1), stabilize)
        pinch = ((14 - aperture) / 3).clamp(0, 1)
        arm = torch.lerp(arm, (0.12 * prev - speed).clamp(-0.5, 0.5), pinch * (1 - probe))
        jaw = torch.where(near | (aperture <= 12), -torch.ones_like(height), torch.zeros_like(height))
        return torch.lerp(base, torch.cat((arm, jaw), 1), weight)


class FixedTable(torch.nn.Module):
    def __init__(self, approach, frame, vertical):
        super().__init__()
        self.approach = approach
        self.yaw, self.edge = frame["yaw_rad"], frame["edge_rad"]
        self.serial, self.source = frame["camera_serial"], frame["source_capture_sha256"]
        self.register_buffer("vertical", torch.as_tensor(vertical, dtype=torch.float32))

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        return self.approach(raw)

    @torch.jit.export
    def wrist_observation_frame(self):
        return self.yaw, self.edge, self.serial, self.source

    @torch.jit.export
    def correct_carry(
        self,
        action: torch.Tensor,
        q: torch.Tensor,
        rise: torch.Tensor,
        confirmed: torch.Tensor,
        previous: torch.Tensor,
        elapsed: torch.Tensor,
    ):
        """Bounded correction against a fresh IK reference, only after the controller confirms grip."""
        h = rise.reshape(-1, 1)
        level = (h / 0.002).clamp(0, 21)
        i = level.flatten().long().clamp(0, 20)
        ref = torch.lerp(self.vertical[i], self.vertical[i + 1], level - i[:, None].float())
        ramp = ((h - 0.002) / 0.016).clamp(0, 1)
        fade = ((0.042 - h) / 0.010).clamp(0, 1)
        bound = 0.009599310885968812  # 0.55 degrees
        desired = ramp.square() * (3 - 2 * ramp) * bound * torch.tanh(0.22 * (ref - q) / bound)
        alpha = 1 - torch.exp(math.log(0.8) * 30 * elapsed.clamp(0, 0.1).reshape(-1, 1))
        corr = torch.where(confirmed.reshape(-1, 1), torch.lerp(previous, desired, alpha), torch.zeros_like(previous))
        limit = bound * fade.square() * (3 - 2 * fade)
        corr = torch.clamp(corr, -limit, limit)
        return torch.cat(((action[:, :6] + corr / 0.05).clamp(-1, 1), action[:, 6:]), 1), corr


def face_aligned_rotation(local_cube, pitch_deg):
    """Aim F100 +X down from the table normal and place +Y across opposing faces."""
    axes = local_cube.as_matrix()
    if not np.isfinite(pitch_deg) or not 0 <= pitch_deg < 90 or axes[2, 2] > -np.cos(np.deg2rad(5)):
        raise ValueError("Face alignment needs a flat, top-up cube and a downward approach")
    # Pick the horizontal cube axis pointing back toward the base in the policy frame.
    # Project the tag onto the table so a small label tilt cannot make one jaw arrive first.
    heading = np.arctan2(axes[1, 0], axes[0, 0])
    nearest = heading + np.round((np.pi - heading) / (np.pi / 2)) * (np.pi / 2)
    return (
        Rotation.from_euler("z", nearest)
        * Rotation.from_euler("x", np.pi)
        * Rotation.from_euler("y", pitch_deg - 90, degrees=True)
    )


def build_table_policy(parent, center, cube, joints, table_z, serial, mount, capture_hash, *, preview=False):
    yaw, edge = tabletop_frame(center, cube.as_quat())
    local = Rotation.from_euler("z", -yaw) * cube
    desired = face_aligned_rotation(local, 18).as_quat()
    frame = dict(yaw_rad=float(yaw), edge_rad=float(edge), camera_serial=serial, source_capture_sha256=capture_hash)
    origin = np.array([*center[:2], table_z + 0.015])
    body = TableApproach(parent.model, desired, origin, yaw, joints)
    table = dict(
        camera_serial=serial,
        source_sha256=capture_hash,
        mount_from_camera=mount,
        cube_base_m=center.tolist(),
        table_z_m=table_z,
        desired_xyzw=desired.tolist(),
        goal_base_m=list(GOAL_M),
        policy_yaw_rad=yaw,
        face_pitch_deg=18.0,
        pad_center_mm=(1000 * body.anchor).tolist(),
        fixed_xy_policy_m=body.table_anchor.tolist(),
    )
    grasp = dict(
        parent_sha256=parent.contract["policy_sha256"],
        camera_serial=serial,
        table_reference=table,
        native_f100_closing="measured_feedback",
        center_pinch=True,
        fixed_observation_frame=frame,
        simulation_only=preview,
        method="table_geometry_v1",
    )
    contract = dict(parent.contract, wrist_grasp_finetune=grasp)
    probe = SimpleNamespace(model=SimpleNamespace(approach=body), contract=contract)
    # pregrasp_poses solves the last 18 mm above each supplied center.
    points = origin + np.arange(22)[:, None] * [0, 0, 0.002] - [0, 0, 0.018]
    vertical = pregrasp_poses(probe, frame, points, joints, original=True)
    if not np.isfinite(vertical).all() or np.max(abs(np.diff(vertical, axis=0))) > 0.05:
        raise ValueError("Discontinuous vertical IK solution")
    feedback = dict(
        source_sha256=hashlib.sha256(vertical.tobytes()).hexdigest(),
        method="vertical_pad_ik",
        max_correction_deg=0.55,
        active_rise_m=[0.002, 0.042],
    )
    return FixedTable(body, frame, vertical), grasp, feedback
