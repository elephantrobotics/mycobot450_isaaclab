"""Observable-state kinematic carry baseline for diagnosing learned Lift actions."""

import hashlib
import json
import math
from pathlib import Path

import torch

from .lift_policy import LiftFeatureLayer, LiftPolicy, rotate
from .reach_policy import quat_mul


class CarryKinematics(LiftFeatureLayer):
    """URDF forward kinematics and geometric Jacobian, without simulator state."""

    def __init__(self, orientation_mode="pitch"):
        super().__init__()
        if orientation_mode not in ("pitch", "free", "near_goal"):
            raise ValueError("Unknown carry orientation mode")
        self.orientation_mode = orientation_mode

    def mount(self, raw: torch.Tensor):
        position = torch.zeros_like(raw[:, :3])
        rotation = torch.zeros_like(raw[:, :4])
        rotation[:, 3] = 1
        origins = torch.zeros((raw.shape[0], 6, 3), device=raw.device, dtype=raw.dtype)
        axes = torch.zeros_like(origins)
        z_axis = torch.zeros_like(position)
        z_axis[:, 2] = 1
        for index in range(7):
            position = position + rotate(rotation, self.offsets[index].expand_as(position))
            rotation = quat_mul(rotation, self.rotations[index].expand_as(rotation))
            if index < 6:
                origins[:, index] = position
                axes[:, index] = rotate(rotation, z_axis)
                half = raw[:, index] * 0.5
                joint = torch.stack((half * 0, half * 0, half.sin(), half.cos()), dim=-1)
                rotation = quat_mul(rotation, joint)
        linear = torch.linalg.cross(axes, position[:, None, :] - origins)
        jacobian = torch.cat((linear.transpose(1, 2), axes.transpose(1, 2)), dim=1)
        return position, rotation, jacobian

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        position, rotation, jacobian = self.mount(raw)
        free_delta = torch.zeros_like(raw[:, :6])
        if self.orientation_mode != "pitch":
            offset = raw[:, 14:17] - position
            point_jacobian = jacobian[:, :3] + torch.linalg.cross(
                jacobian[:, 3:].transpose(1, 2), offset[:, None, :].expand(-1, 6, -1)
            ).transpose(1, 2)
            error = raw[:, 24:27] - raw[:, 14:17]
            transpose = point_jacobian.transpose(1, 2)
            regularizer = 0.01 * torch.eye(3, device=raw.device, dtype=raw.dtype)
            free_delta = (transpose @ torch.linalg.solve(point_jacobian @ transpose + regularizer, error[:, :, None]))[
                :, :, 0
            ]
            if self.orientation_mode == "free":
                return free_delta
        inverse = torch.cat((-rotation[:, :3], rotation[:, 3:]), dim=-1)
        # Preserve the measured cube-to-mount offset as the wrist changes pitch.
        local_cube = rotate(inverse, raw[:, 14:17] - position)
        pitch = (1 - ((raw[:, 26] - 0.2) / 0.16).clamp(0, 1)) * (torch.pi / 2)
        half = pitch / 2
        desired_rotation = torch.stack((half * 0, half.sin(), half * 0, half.cos()), dim=-1)
        desired_position = raw[:, 24:27] - rotate(desired_rotation, local_cube)
        error_rotation = quat_mul(desired_rotation, inverse)
        error_rotation = torch.where(error_rotation[:, 3:] < 0, -error_rotation, error_rotation)
        sine = error_rotation[:, :3].norm(p=2, dim=-1, keepdim=True)
        angle = 2 * torch.atan2(sine, error_rotation[:, 3:])
        rotation_vector = error_rotation[:, :3] * torch.where(sine > 1e-6, angle / sine.clamp(min=1e-6), 2.0)
        error = torch.cat((desired_position - position, rotation_vector), dim=-1)
        transpose = jacobian.transpose(1, 2)
        regularizer = 0.01 * torch.eye(6, device=raw.device, dtype=raw.dtype)
        delta = (transpose @ torch.linalg.solve(jacobian @ transpose + regularizer, error[:, :, None]))[:, :, 0]
        if self.orientation_mode == "near_goal":
            distance = (raw[:, 24:27] - raw[:, 14:17]).norm(p=2, dim=-1, keepdim=True)
            weight = ((0.10 - distance) / 0.04).clamp(0, 1)
            delta = torch.lerp(delta, free_delta, weight)
        return delta


class KinematicCarryBaseline(torch.nn.Module):
    """Learned grasp/F100 plus explicit DLS carry; not an end-to-end learned actor."""

    def __init__(
        self,
        learned,
        action_scale=0.05,
        orientation_mode="pitch",
        grasp_goal=None,
        handoff=(0.08, 0.12),
        carry_opening=None,
        gripper_delta=0.02,
        carry_gain=1.0,
    ):
        super().__init__()
        if not 0.025 <= handoff[0] < handoff[1] <= 0.2:
            raise ValueError("Carry handoff must be above the table and span a positive height interval")
        self.handoff_start, self.handoff_end = float(handoff[0]), float(handoff[1])
        self.learned = learned
        self.kinematics = CarryKinematics(orientation_mode)
        self.action_scale = action_scale
        if type(carry_gain) not in (int, float) or not math.isfinite(carry_gain) or not 0 < carry_gain <= 1:
            raise ValueError("Carry action gain must be finite and in (0, 1]")
        self.carry_gain = float(carry_gain)
        if carry_opening is not None and not 0 <= carry_opening <= 1:
            raise ValueError("Carry opening must be normalized to 0..1")
        if not 0 < gripper_delta <= 0.05:
            raise ValueError("Invalid gripper action delta")
        self.hold_carry_gripper = carry_opening is not None
        self.carry_opening = float(carry_opening) if carry_opening is not None else 0.0
        self.gripper_delta = gripper_delta
        self.mask_grasp_goal = grasp_goal is not None
        self.register_buffer("grasp_goal", torch.tensor(grasp_goal if grasp_goal is not None else [0.0, 0.0, 0.0]))

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        action = self.learned(raw).clamp(-1, 1)
        weight = ((raw[:, 16:17] - self.handoff_start) / (self.handoff_end - self.handoff_start)).clamp(0, 1)
        if self.mask_grasp_goal:
            masked = raw.clone()
            masked[:, 24:27] = self.grasp_goal
            action = torch.lerp(self.learned(masked).clamp(-1, 1), action, weight)
        delta = self.kinematics(raw)
        # Scale the complete IK displacement, rather than clipping each joint
        # independently: independent saturation changes the Cartesian direction.
        scale = delta.abs().amax(dim=-1, keepdim=True).clamp(min=self.action_scale)
        carry = self.carry_gain * (delta / scale)
        grip = action[:, 6:]
        if self.hold_carry_gripper:
            hold = ((self.carry_opening - raw[:, 12:13]) / self.gripper_delta).clamp(-1, 1)
            grip = torch.lerp(grip, hold, weight)
        return torch.cat((torch.lerp(action[:, :6], carry, weight), grip), dim=-1)


def export_kinematic_baseline(
    bundle,
    output,
    orientation_mode="free",
    mask_grasp_goal=False,
    handoff=(0.08, 0.12),
    scene_profile=None,
    carry_opening=None,
    carry_gain=1.0,
):
    """Package the explicit control baseline with honest provenance and no validation claim."""
    policy = LiftPolicy(bundle)
    if scene_profile not in (None, "legacy_dex", "yellow_cube_hold_v1"):
        raise ValueError("Unknown Lift scene profile")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    goal = (
        [sum(policy.contract["goal_position_ranges_m"][axis]) / 2 for axis in ("x", "y", "z")]
        if mask_grasp_goal
        else None
    )
    learned = policy.model
    if policy.contract.get("architecture") in (
        "learned_grasp_and_gripper_with_explicit_kinematic_carry",
        "learned_grasp_with_explicit_kinematic_carry_and_f100_hold",
    ):
        # Rebuild the existing composition once; nesting it would blend the arm
        # handoff twice and silently change its already-validated motion.
        learned = policy.model.learned
    model = torch.jit.script(
        KinematicCarryBaseline(
            learned,
            policy.contract["arm_action_scale_rad"],
            orientation_mode,
            goal,
            handoff,
            carry_opening,
            policy.contract["gripper_opening_delta"],
            carry_gain,
        ).eval()
    )
    model.save(str(output / "policy.pt"))
    contract = dict(policy.contract)
    contract.update(
        policy_sha256=hashlib.sha256((output / "policy.pt").read_bytes()).hexdigest(),
        architecture="learned_grasp_and_gripper_with_explicit_kinematic_carry"
        if carry_opening is None
        else "learned_grasp_with_explicit_kinematic_carry_and_f100_hold",
        carry_gripper_opening=carry_opening,
        carry_action_gain=float(carry_gain),
        learned_source_sha256=policy.contract["policy_sha256"],
        deployment_validated=False,
        independent_policy_validated=False,
        independent_validation_passed=False,
        simulation_validation_reports=[],
        urdf_gravity_compensation=False,
        carry_orientation=orientation_mode,
        grasp_conditioning_goal_m=goal,
        carry_handoff_height_m=list(handoff),
        learned_source_scene_profile=policy.contract.get("scene_profile", "legacy_dex"),
    )
    if scene_profile is not None:
        contract.update(
            scene_profile=scene_profile,
            goal_type="cube_position_only",
            hold_seconds=2.0 if scene_profile == "yellow_cube_hold_v1" else 0.5,
        )
    (output / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    return output


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--orientation", choices=("pitch", "free", "near_goal"), default="free")
    parser.add_argument("--mask-grasp-goal", action="store_true")
    parser.add_argument("--handoff", nargs=2, type=float, default=(0.08, 0.12), metavar=("START_M", "END_M"))
    parser.add_argument("--scene-profile", choices=("legacy_dex", "yellow_cube_hold_v1"))
    parser.add_argument("--carry-opening", type=float, help="Optional fixed normalized F100 target after grasp handoff")
    parser.add_argument(
        "--carry-gain", type=float, default=1.0, help="Arm correction gain after grasp handoff, in (0, 1]"
    )
    args = parser.parse_args()
    print(
        export_kinematic_baseline(
            args.bundle,
            args.output,
            args.orientation,
            args.mask_grasp_goal,
            args.handoff,
            args.scene_profile,
            args.carry_opening,
            args.carry_gain,
        )
    )
