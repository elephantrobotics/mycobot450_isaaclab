"""Deployable Lift observations and sample-and-hold joint position actions."""

import torch

from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.managers import ManagerTermBase
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse, quat_conjugate, quat_mul, subtract_frame_transforms

from mycobot450_isaaclab.utils.lift_policy import LiftFeatureLayer, gripper_target, joint_targets, observation

from .pure_ppo import GraspProgress, Milestones, SlewGripperAction, SlewGripperActionCfg, progress

POTENTIAL_WEIGHTS = dict(
    approach=2.0, alignment=0.5, centering=1.0, pinch_ready=1.5, contact=3.0, lift=12.0, target=16.0, precision=5.0
)


class PoseGraspProgress(GraspProgress):
    """Measure holding motion from actual poses, not contact-solver velocity impulses."""

    def __init__(self, count, device):
        super().__init__(count, device)
        self.previous_position = torch.zeros(count, 3, device=device)
        self.previous_quaternion = torch.zeros(count, 4, device=device)
        self.previous_quaternion[:, 3] = 1
        self.pose_valid = torch.zeros(count, dtype=torch.bool, device=device)

    def reset(self, ids):
        super().reset(ids)
        self.pose_valid[ids] = False

    def update(self, values, dt):
        measured = dict(values)
        measured["solver_speed"] = values["speed"]
        measured["solver_angular_speed"] = values["angular_speed"]
        speed = (values["pos"] - self.previous_position).norm(dim=-1) / dt
        rotation = quat_mul(quat_conjugate(self.previous_quaternion), values["quat"])
        angular_speed = 2 * torch.atan2(rotation[:, :3].norm(dim=-1), rotation[:, 3].abs()) / dt
        measured["speed"] = torch.where(self.pose_valid, speed, 0.0)
        measured["angular_speed"] = torch.where(self.pose_valid, angular_speed, 0.0)
        self.previous_position.copy_(values["pos"])
        self.previous_quaternion.copy_(values["quat"])
        self.pose_valid[:] = True
        super().update(measured, dt)


def potential_difference(previous, current, terminated, gamma):
    """Telescoping shaping: waiting at a good pose cannot farm positive reward."""
    return gamma * torch.where(terminated, torch.zeros_like(current), current) - previous


class LiftProgressReward(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.previous = torch.zeros(env.num_envs, device=env.device)
        self.valid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def __call__(self, env, gamma=0.998):
        state = progress(env)
        current = sum(weight * state.components[name] for name, weight in POTENTIAL_WEIGHTS.items())
        previous = torch.where(self.valid, self.previous, current)
        value = potential_difference(previous, current, env.termination_manager.terminated, gamma)
        self.previous.copy_(current)
        self.valid[:] = True
        return value / env.step_dt

    def reset(self, env_ids=None):
        self.valid[slice(None) if env_ids is None else env_ids] = False


class StablePoseGraspProgress(PoseGraspProgress):
    """Keep any acquired orientation, but require two seconds of low cube motion."""

    hold_seconds = 2.0
    max_hold_speed = 0.02
    max_hold_angular_speed = 0.2

    def update(self, values, dt):
        super().update(values, dt)
        # Alignment helps acquisition only; carrying has no preferred orientation.
        for name in ("alignment", "pinch_ready"):
            self.components[name] *= (~self.held).float()


def holding_motion(env):
    state = progress(env)
    near_goal = state.held & (state.values["goal_distance"] < 0.03)
    return near_goal.float() * (
        (state.values["speed"] / 0.02).square().clamp(max=4)
        + (state.values["angular_speed"] / 0.2).square().clamp(max=4)
    )


class LiftStateMilestones(Milestones):
    def __call__(self, env):
        state = progress(env)
        return (state.events * state.events.new_tensor([2, 5, 8, 50])).sum(-1) / env.step_dt


def opening_interval(cfg):
    joint = "joint2_left_joint"
    opened, closed = cfg.open_command_expr[joint], cfg.close_command_expr[joint]
    if not opened < closed <= 0:
        raise ValueError("Expected the F100 opening angle to be below its pinch angle")
    return closed, opened - closed


class SampledGripperAction(SlewGripperAction):
    """A small measured-opening delta avoids large force errors from absolute BC bias."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._opening_joint = self._asset.find_joints("joint2_left_joint")[0][0]

    def process_actions(self, actions):
        steps = getattr(self.cfg, "feedback_steps", 0)
        if not self.cfg.relative and not steps:
            return super().process_actions(actions)
        closed, span = opening_interval(self.cfg)
        opening = ((self._asset.data.joint_pos.torch[:, self._opening_joint] - closed) / span).clamp(0, 1)
        if steps:
            opening = torch.round(opening * steps) / steps
        target = gripper_target(opening[:, None], actions, relative=self.cfg.relative, delta=self.cfg.opening_delta)
        if steps:
            target = torch.round(target * steps) / steps
        super().process_actions(2 * target - 1)
        self._raw_actions[:] = actions


@configclass
class SampledGripperActionCfg(SlewGripperActionCfg):
    class_type: type = SampledGripperAction
    relative: bool = True
    opening_delta: float = 0.02
    feedback_steps: int = 0


def quantized_opening_feedback(env, opening, steps):
    """Emulate the SDK's integer feedback and the deployer's finite difference."""
    measured = torch.round(opening * steps) / steps
    step = env.common_step_counter
    cached = getattr(env, "_lift_opening_feedback", None)
    if cached is None:
        velocity = torch.zeros_like(measured)
    elif step != cached[0]:
        velocity = (measured - cached[1]) / env.step_dt
    else:
        velocity = cached[2].clone()
    velocity[env.episode_length_buf == 0] = 0
    env._lift_opening_feedback = (step, measured.clone(), velocity.clone())
    return measured, velocity


def sampled_arm_velocity(env, position):
    """Use the same control-period angle difference as hardware deployment."""
    step = env.common_step_counter
    cached = getattr(env, "_lift_arm_feedback", None)
    if cached is None:
        velocity = torch.zeros_like(position)
    elif step != cached[0]:
        velocity = (position - cached[1]) / env.step_dt
    else:
        velocity = cached[2].clone()
    velocity[env.episode_length_buf == 0] = 0
    env._lift_arm_feedback = (step, position.clone(), velocity.clone())
    return velocity


class SampledJointAction(JointPositionAction):
    def process_actions(self, actions):
        self._raw_actions[:] = actions
        q = self._asset.data.joint_pos.torch[:, self._joint_ids]
        limits = self._asset.data.soft_joint_pos_limits.torch[:, self._joint_ids]
        padded = torch.cat((actions, torch.zeros_like(actions[:, :1])), dim=-1)
        self._processed_actions[:] = joint_targets(q, padded, limits, self.cfg.scale)
        if self.cfg.compensate_gravity:
            dofs = [index + self._asset.num_base_dofs for index in self._joint_ids]
            bias = self._asset.data.gravity_compensation_forces.torch[:, dofs] / self.cfg.gravity_stiffness
            self._processed_actions[:] = torch.clamp(self._processed_actions + bias, limits[..., 0], limits[..., 1])


@configclass
class SampledJointActionCfg(JointPositionActionCfg):
    class_type: type = SampledJointAction
    compensate_gravity: bool = False
    gravity_stiffness: float = 400.0


def observations(env):
    robot, cube = env.scene["robot"], env.scene["object"]
    arm = robot.find_joints([f"joint{i}" for i in range(1, 7)], preserve_order=True)[0]
    finger = robot.find_joints("joint2_left_joint")[0][0]
    root = robot.data.root_pose_w.torch
    cube_pos, cube_quat = subtract_frame_transforms(
        root[:, :3], root[:, 3:], cube.data.root_pos_w.torch, cube.data.root_quat_w.torch
    )
    # Fix quaternion sign for an unambiguous actor input (Isaac Lab uses XYZW).
    cube_quat = torch.where(cube_quat[:, 3:] < 0, -cube_quat, cube_quat)
    closed, span = opening_interval(env.cfg.actions.gripper_action)
    opening = ((robot.data.joint_pos.torch[:, finger : finger + 1] - closed) / span).clamp(0, 1)
    opening_velocity = robot.data.joint_vel.torch[:, finger : finger + 1] / span
    steps = env.cfg.actions.gripper_action.feedback_steps
    if steps:
        opening, opening_velocity = quantized_opening_feedback(env, opening, steps)
    arm_position = robot.data.joint_pos.torch[:, arm]
    arm_velocity = robot.data.joint_vel.torch[:, arm]
    if env.cfg.arm_velocity_estimator == "finite_difference":
        arm_velocity = sampled_arm_velocity(env, arm_position)
    elif env.cfg.arm_velocity_estimator != "instantaneous":
        raise ValueError("Unsupported arm velocity estimator")
    raw = observation(
        arm_position_rad=arm_position,
        arm_velocity_rad_s=arm_velocity,
        gripper_opening=opening,
        gripper_opening_velocity_s=opening_velocity,
        cube_position_m=cube_pos,
        cube_quaternion_xyzw=cube_quat,
        cube_velocity_m_s=quat_apply_inverse(root[:, 3:], cube.data.root_lin_vel_w.torch),
        goal_position_m=env.command_manager.get_command("object_pose")[:, :3],
        previous_action=env.action_manager.action.clamp(-1, 1),
    )
    if not hasattr(env, "_lift_features"):
        env._lift_features = torch.jit.script(LiftFeatureLayer().to(env.device))
    return env._lift_features(raw)
