"""Joint-space PPO grasping: current physical contact gates all carrying rewards."""

from __future__ import annotations

import torch

from isaaclab.envs.mdp.actions import BinaryJointPositionAction, BinaryJointPositionActionCfg
from isaaclab.managers import ManagerTermBase
from isaaclab.utils import configclass
from isaaclab.utils.math import combine_frame_transforms, quat_apply_inverse, subtract_frame_transforms

from .rewards import _as_torch

REST_HEIGHT = 0.021
POSITION_TOLERANCE = 0.03
HOLD_SECONDS = 0.5


class SlewGripperAction(BinaryJointPositionAction):
    """Keep the verified open/pinch targets; bound their rate to avoid contact impulses."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        joint_ids, _ = self._asset.find_joints(cfg.joint_names, as_proxy=True)
        self._torch_joint_ids = joint_ids.torch
        self._target = self._asset.data.joint_pos.torch[:, self._torch_joint_ids].clone()

    def process_actions(self, actions):
        if not self.cfg.continuous:
            return super().process_actions(actions)
        # Optional ablation: -1 selects the same pinch target, +1 the same
        # open target, and 0 their midpoint. Physics and slew limits are shared.
        self._raw_actions[:] = actions
        opening = (actions.clamp(-1, 1) + 1) * 0.5
        self._processed_actions = torch.lerp(self._close_command, self._open_command, opening)
        if self.cfg.clip is not None:
            self._processed_actions = torch.clamp(
                self._processed_actions, min=self._clip[:, :, 0], max=self._clip[:, :, 1]
            )

    def apply_actions(self):
        delta = self.cfg.speed * self._env.physics_dt
        self._target += (self.processed_actions - self._target).clamp(-delta, delta)
        self._asset.set_joint_position_target_index(target=self._target, joint_ids=self._joint_ids)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._target[ids] = self._asset.data.joint_pos.torch[ids][:, self._torch_joint_ids]


@configclass
class SlewGripperActionCfg(BinaryJointPositionActionCfg):
    class_type: type = SlewGripperAction
    speed: float = 2.0
    continuous: bool = False


def geometry(env):
    robot, cube = env.scene["robot"], env.scene["object"]
    ee = env.scene["ee_frame"].data
    pos, quat = _as_torch(cube.data.root_pos_w), _as_torch(cube.data.root_quat_w)
    tcp, tcp_quat = _as_torch(ee.target_pos_w)[:, 0], _as_torch(ee.target_quat_w)[:, 0]
    local, _ = subtract_frame_transforms(tcp, tcp_quat, pos)
    goal, _ = combine_frame_transforms(
        _as_torch(robot.data.root_pos_w),
        _as_torch(robot.data.root_quat_w),
        env.command_manager.get_command("object_pose")[:, :3],
    )
    forces = []
    for side in ("left", "right"):
        matrix = env.scene[f"{side}_cube_contact"].data.force_matrix_w
        if matrix is None:
            raise RuntimeError("Cube-filtered fingertip contacts are required for the pure PPO task")
        forces.append(_as_torch(matrix).reshape(env.num_envs, -1, 3).sum(dim=1))
    forces = torch.stack(forces, dim=1)
    magnitude = forces.norm(dim=-1)
    opposing = (forces[:, 0] * forces[:, 1]).sum(-1) / (magnitude.prod(-1) + 1e-8)
    joint_id = robot.find_joints("joint2_left_joint")[0][0]
    closure = ((_as_torch(robot.data.joint_pos)[:, joint_id] + 1.012) / (1.012 - 0.28)).clamp(0, 1)
    # TCP +X is the approach axis; reward vertical approach continuously.
    down = torch.zeros_like(local)
    down[:, 2] = -1
    alignment = quat_apply_inverse(tcp_quat, down)[:, 0].abs().clamp(0, 1)
    return {
        "pos": pos,
        "quat": quat,
        "local": local,
        "distance": local.norm(dim=-1),
        "height": pos[:, 2] - env.scene.env_origins[:, 2] - REST_HEIGHT,
        "goal_distance": (pos - goal).norm(dim=-1),
        "velocity": _as_torch(cube.data.root_lin_vel_w),
        "speed": _as_torch(cube.data.root_lin_vel_w).norm(dim=-1),
        "angular_speed": _as_torch(cube.data.root_ang_vel_w).norm(dim=-1),
        "force": magnitude,
        "opposing": opposing,
        "closure": closure,
        "alignment": alignment,
    }


class GraspProgress:
    """One update per control step; terminal snapshots survive automatic resets."""

    hold_seconds = HOLD_SECONDS
    max_hold_speed = 0.08
    max_hold_angular_speed = 1.0

    def __init__(self, count, device):
        self.seen = torch.zeros(count, 4, dtype=torch.bool, device=device)
        self.terminal = self.seen.clone()
        self.contact_time = torch.zeros(count, device=device)
        self.hold_time = torch.zeros(count, device=device)
        self.held = torch.zeros(count, dtype=torch.bool, device=device)
        self.events = torch.zeros(count, 4, device=device)
        self.last_step = -1
        self.values = None

    def reset(self, ids):
        self.terminal[ids] = self.seen[ids]
        self.seen[ids] = False
        self.contact_time[ids] = 0
        self.hold_time[ids] = 0
        self.held[ids] = False
        self.events[ids] = 0

    def update(self, values, dt):
        self.values = values
        in_jaws = (values["local"].abs() < values["local"].new_tensor([0.04, 0.03, 0.03])).all(-1)
        contact = (values["force"] > 0.05).all(-1) & (values["opposing"] < -0.2)
        physical = contact & in_jaws & (values["closure"] > 0.25)
        self.contact_time = torch.where(physical, self.contact_time + dt, 0.0)
        # Three consecutive control steps at 50 Hz reject transient impacts.
        self.held = physical & (self.contact_time >= 0.06 - 1e-6)
        lifted = self.held & (values["height"] >= 0.06)
        at_goal = lifted & (values["goal_distance"] < POSITION_TOLERANCE)
        stable = (
            at_goal & (values["speed"] < self.max_hold_speed) & (values["angular_speed"] < self.max_hold_angular_speed)
        )
        self.hold_time = torch.where(stable, self.hold_time + dt, 0.0)
        achieved = torch.stack((self.held, lifted, at_goal, self.hold_time >= self.hold_seconds - 1e-6), dim=-1)
        self.events = (achieved & ~self.seen).float()
        self.seen |= achieved
        self.components = reward_components(values, self.held)


def progress(env, *, update=True):
    if not hasattr(env, "_lift_progress"):
        cls = getattr(getattr(env, "cfg", None), "grasp_progress_class", GraspProgress)
        env._lift_progress = cls(env.num_envs, env.device)
    state = env._lift_progress
    if update and state.last_step != env.common_step_counter:
        state.update(geometry(env), env.step_dt)
        state.last_step = env.common_step_counter
    return state


def reset_progress(env, env_ids):
    progress(env, update=False).reset(env_ids)


def success(env):
    state = progress(env)
    return state.hold_time >= state.hold_seconds - 1e-6


def reward_components(values, held):
    """Pure tensor semantics, also exercised against empty-hand/drop/throw counterexamples."""
    reach = 1 - torch.tanh(values["distance"] / 0.12)
    centering = torch.exp(-((values["local"][:, 1:] / 0.035) ** 2).sum(-1))
    near = 1 - torch.tanh(values["distance"] / 0.05)
    # A policy that always leaves the jaws open can maximize reaching without
    # ever discovering sustained contact. Reward measured closing only when the
    # cube is seated between the pads; this is state shaping, not an action label.
    seated = torch.exp(-((values["local"] / values["local"].new_tensor([0.025, 0.015, 0.015])) ** 2).sum(-1))
    contact_quality = (values["force"].amin(-1) / 0.5).clamp(0, 1)
    contact_quality *= (values["opposing"] < -0.2).float() * near
    current = held.float()
    lift = current * (values["height"] / 0.14).clamp(0, 1)
    transported = current * (values["height"] > 0.04).float()
    target = transported * (1 - torch.tanh(values["goal_distance"] / 0.15))
    precision = transported * (1 - torch.tanh(values["goal_distance"] / 0.035))
    return {
        "approach": reach * (1 - 0.8 * current),
        "alignment": reach * values["alignment"],
        "centering": near * centering,
        "pinch_ready": seated * values["closure"] * values["alignment"],
        "contact": contact_quality,
        "lift": lift,
        "target": target,
        "precision": precision,
        "early_close": values["closure"] * torch.tanh(values["distance"] / 0.07),
        "throw": ((values["height"] > 0.04) & ~held).float() * values["speed"].clamp(max=2),
        "excess_force": (values["force"].amax(-1) - 15).clamp(0, 30) / 30,
    }


def reward(env, component):
    state = progress(env)
    return state.components[component]


class Milestones(ManagerTermBase):
    def __call__(self, env):
        # RewardManager multiplies by dt; milestones pay once, independent of control rate.
        state = progress(env)
        return (state.events * state.events.new_tensor([2, 5, 8, 20])).sum(-1) / env.step_dt

    def reset(self, env_ids=None):
        state = progress(self._env, update=False)
        ids = slice(None) if env_ids is None else env_ids
        for i, name in enumerate(("grasp", "lift", "target", "hold_success")):
            self._env.extras["log"][f"Metrics/{name}"] = state.terminal[ids, i].float().mean()


def observations(env):
    robot = env.scene["robot"]
    values = geometry(env)
    state = progress(env, update=False)
    root_pos, root_quat = _as_torch(robot.data.root_pos_w), _as_torch(robot.data.root_quat_w)
    cube_pos, cube_quat = subtract_frame_transforms(root_pos, root_quat, values["pos"], values["quat"])
    gripper_joint = robot.find_joints("joint2_left_joint")[0][0]
    return torch.cat(
        (
            _as_torch(robot.data.joint_pos) - _as_torch(robot.data.default_joint_pos),
            _as_torch(robot.data.joint_vel) * 0.1,
            cube_pos,
            cube_quat,
            values["velocity"],
            values["local"],
            env.command_manager.get_command("object_pose")[:, :3],
            (values["force"] / 5).clamp(0, 1),
            state.seen.float(),
            (state.contact_time / 0.06).clamp(max=1).unsqueeze(-1),
            (state.hold_time / state.hold_seconds).clamp(max=1).unsqueeze(-1),
            env.action_manager.action,
            values["closure"].unsqueeze(-1),
            _as_torch(robot.data.joint_pos_target)[:, gripper_joint].unsqueeze(-1),
        ),
        dim=-1,
    )
