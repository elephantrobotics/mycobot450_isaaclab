"""Replay the measured tabletop setup with physical cube contacts in Isaac Sim."""

import argparse
import hashlib
import json
import math
import sys
import tempfile
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from lift_live import configure_bundle_scene
from lift_wrist_replay import simulated_grip_motion, simulated_pinch_center
from scipy.spatial.transform import Rotation

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import mycobot450_isaaclab.tasks  # noqa: F401
from mycobot450_isaaclab.tasks.lift.mdp.pure_ppo import SlewGripperAction, progress
from mycobot450_isaaclab.tasks.lift.mdp.state_policy import SampledJointAction
from mycobot450_isaaclab.utils.lift_hybrid import QUIET_ARM_WRITE_TICKS, WRIST_SCHEDULE, wrist_arm_write_due
from mycobot450_isaaclab.utils.lift_kinematics import CarryKinematics
from mycobot450_isaaclab.utils.lift_policy import (
    LiftPolicy,
    check_wrist_recording,
    configure_control_timing,
    gripper_target,
    measurement_contract,
    wrist_sector_action,
)
from mycobot450_isaaclab.utils.lift_vision import (
    WRIST_BRACKET_CLEAR_ROW,
    WristHold,
    WristJawPreview,
    loaded_drive_sdk,
    project_top_marker,
    side_observation,
    tabletop_frame,
    tabletop_lift_evidence,
)
from mycobot450_isaaclab.utils.lift_wrist_grasp import (
    BRAKE_DISTANCE_M,
    HALF_WIDTH_M,
    aligned_pinch_rotation,
    approach_for,
    approach_settings,
    bind_grasp,
    capture_center,
    check_center,
    check_recorded_grasp,
    pregrasp_poses,
    region_reference,
    stationary_center,
)

WRIST_TOOL_INTERVAL = 8


class DelayedCubeObservation:
    """Model the age of a 30 Hz camera exposure and the wrist reader's five-position velocity fit."""

    def __init__(self, delay_steps):
        if delay_steps not in (1, 2):
            raise ValueError("Expected one or two camera delay steps")
        self.history = deque(maxlen=5 + delay_steps)

    def observe(self, state, dt):
        pose = state[:, 14:21].clone()
        if not self.history:
            # The stationary wrist preflight supplies a full history before the first policy tick.
            self.history.extend([pose] * self.history.maxlen)
        else:
            self.history.append(pose)
        observed = state.clone()
        observed[:, 14:21] = self.history[4]
        # Least-squares slope of five equally spaced positions at exposure time.
        outer = self.history[4][:, :3] - self.history[0][:, :3]
        inner = self.history[3][:, :3] - self.history[1][:, :3]
        observed[:, 21:24] = (2 * outer + inner) / (10 * dt)
        return observed


class ScheduledWristArm(SampledJointAction):
    """Between arm writes PhysX continues tracking the last absolute drive target."""

    def process_actions(self, actions):
        tick = self._env.common_step_counter
        if tick % WRIST_TOOL_INTERVAL < QUIET_ARM_WRITE_TICKS:
            if tick == 0:
                # The physical arm is holding its current pose when the first status poll reserves slots 0/1.
                super().process_actions(torch.zeros_like(actions))
            due = self._env.action_manager.get_term("gripper_action").arm_write_mask(tick)
            held_targets = self._processed_actions.clone()
            super().process_actions(actions)
            self._processed_actions.copy_(torch.where(due, self._processed_actions, held_targets))


class CalibratedWristArm(SampledJointAction):
    """Drive the dynamic PhysX articulation with the measured SDK position response."""

    def configure(self, weights):
        q = self._asset.data.joint_pos.torch[:, self._joint_ids]
        self.weights = q.new_tensor(weights)
        self.history = q[None].repeat(len(weights), 1, 1)
        self.setpoint = q.clone()
        self.reference = q.clone()

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if hasattr(self, "history"):
            ids = slice(None) if env_ids is None else env_ids
            q = self._asset.data.joint_pos.torch[:, self._joint_ids][ids]
            self.history[:, ids] = q
            self.setpoint[ids] = q
            self.reference[ids] = q

    def process_actions(self, actions):
        q = self._asset.data.joint_pos.torch[:, self._joint_ids]
        limits = self._asset.data.soft_joint_pos_limits.torch[:, self._joint_ids]
        due = self._env.action_manager.get_term("gripper_action").arm_write_mask(self._env.common_step_counter)
        self._raw_actions.copy_(actions)
        target = torch.clamp(q + self.cfg.scale * actions.clamp(-1, 1), limits[..., 0], limits[..., 1])
        self.setpoint = torch.where(due, target, self.setpoint)
        self.history = torch.cat((self.setpoint[None], self.history[:-1]), dim=0)
        # The next physics step predicts q(t+1). Until the next SDK slot, u(t+1) is held at u(t).
        self.reference = self.weights[0] * self.setpoint + (self.history[:-1] * self.weights[1:, None, None]).sum(0)
        target = self.reference
        if self.cfg.compensate_gravity:
            dofs = [i + self._asset.num_base_dofs for i in self._joint_ids]
            target = target + self._asset.data.gravity_compensation_forces.torch[:, dofs] / self.cfg.gravity_stiffness
        self._processed_actions.copy_(torch.clamp(target, limits[..., 0], limits[..., 1]))


class ScheduledWristJaw(SlewGripperAction):
    """Sample the physical simulated finger on read slots and hold its target between writes."""

    free_drive_steps = None
    jaw_map = None
    initial_drive_opening = None
    last_status_tick = -8
    last_motor_command = None
    free_feedback_steps = None
    stopped = None
    motor_commands_by_step = None

    def arm_write_mask(self, tick):
        due = torch.as_tensor(wrist_arm_write_due(tick, self.last_status_tick), device=self._env.device)
        return due if self.stopped is None else due & ~self.stopped

    def sample_feedback(self, observation, held=None):
        tick = self._env.common_step_counter
        if tick == 0:
            self._feedback = observation[:, 12].clone()
            self._velocity = torch.zeros_like(self._feedback)
            self._sample_tick = tick
        elif tick % WRIST_TOOL_INTERVAL == WRIST_SCHEDULE["gripper_read_phase"]:
            new = observation[:, 12].clone()
            if self.free_feedback_steps is not None and self.last_motor_command is not None:
                # Do not infer a loaded opening from a motor target. Physical contact
                # feedback and the final pinch retain the measured PhysX finger angle.
                step = (new * self.cfg.feedback_steps).round().long()
                free = ~held & (self.last_motor_command[:, 0] > self.jaw_map.contact_command_sdk)
                new = torch.where(free, self.free_feedback_steps[step] / self.cfg.feedback_steps, new)
            self._velocity = (new - self._feedback) / ((tick - self._sample_tick) * self._env.step_dt)
            self._feedback, self._sample_tick = new, tick
        observation[:, 12], observation[:, 13] = self._feedback, self._velocity

    def request(self, actions):
        target = gripper_target(
            self._feedback[:, None], actions, relative=self.cfg.relative, delta=self.cfg.opening_delta
        )
        steps = torch.round(target * self.cfg.feedback_steps)
        command = steps
        if self.jaw_map is not None and self.jaw_map.native_closing:
            command, steps = self.jaw_map.native_drive(target, self._feedback[:, None])
        elif self.free_drive_steps is not None:
            if self.jaw_map is not None:
                steps = self.jaw_map.drive_step(
                    steps, torch.round(self._feedback[:, None] * self.cfg.feedback_steps)
                )
                command = self.motor_commands_by_step[steps.long()]
            steps = self.free_drive_steps[steps.long()]
        return command, steps

    def process_actions(self, actions):
        tick = self._env.common_step_counter
        if tick == 0:
            if self.initial_drive_opening is not None:
                super().process_actions(torch.full_like(actions, 2 * self.initial_drive_opening - 1))
                self._target.copy_(self._processed_actions)
            self._processed_actions = self._target.clone()
        if tick % WRIST_TOOL_INTERVAL == WRIST_SCHEDULE["gripper_write_phase"]:
            command, steps = self.request(actions)
            if self.stopped is not None and self.last_motor_command is not None:
                command = torch.where(self.stopped, self.last_motor_command, command)
            if self.last_motor_command is not None:
                self.last_status_tick = torch.where(
                    command == self.last_motor_command, tick, torch.full_like(command, -8)
                )
            self.last_motor_command = command
            target = steps / self.cfg.feedback_steps
            previous = self._processed_actions
            super().process_actions(2 * target - 1)
            if self.stopped is not None:
                self._processed_actions = torch.where(self.stopped, previous, self._processed_actions)


class WristPinchHold:
    """Keep the measured arm pose until a new contact reply and a tabletop exposure coincide."""

    status_latency_s = 0.075

    def __init__(self, joints, pinch_sdk, table_center_z, period, delay, min_row=WRIST_BRACKET_CLEAR_ROW):
        self.pinch_sdk, self.table_center_z = pinch_sdk, table_center_z
        self.min_row = min_row
        self.period, self.delay = period, delay
        self.reply_ticks = math.ceil(self.status_latency_s / period)
        self.anchor = torch.zeros_like(joints)
        self.ack = torch.full_like(joints[:, 0], -1, dtype=torch.long)
        self.resume = self.ack.clone()
        self.confirmation = self.ack.clone()
        self.exposure = self.ack.clone()
        self.baseline_rise = torch.zeros_like(joints[:, 0])
        self.commands, self.polls = [], []
        self.last_tool = -WRIST_TOOL_INTERVAL

    def record_tool(self, tick, sim_tick, term, q, held, finished):
        command = term.last_motor_command[:, 0]
        polled = (
            torch.as_tensor(term.last_status_tick, device=q.device).expand_as(term.last_motor_command)[:, 0] == sim_tick
        )
        waiting = (self.ack >= 0) & (self.resume < 0) & ~finished
        changed = waiting & (command != self.pinch_sdk)
        if torch.any(changed):
            index = int(changed.nonzero()[0, 0])
            raise ValueError(
                f"Policy changed the F100 target while waiting for confirmed tabletop contact "
                f"(tick {tick}, env {index}, ACK {int(self.ack[index])}, SDK {int(command[index])})"
            )
        first = (self.ack < 0) & (command == self.pinch_sdk) & ~polled & ~finished
        self.anchor = torch.where(first[:, None], q, self.anchor)
        self.ack = torch.where(first, tick, self.ack)
        # -1 means a goal write. 0 and 2 model the actual physical contact sampled at this query.
        self.polls.append(torch.where(polled, held.to(torch.int8) * 2, -1))
        self.commands.append(command.to(torch.int16))
        self.last_tool = tick

    def apply(self, tick, q_history, observed_cube, action, scale, capture):
        waiting = (self.ack >= 0) & (self.resume < 0)
        if self.polls and tick == self.last_tool + self.reply_ticks:
            status = self.polls[-1]
            fresh = (status >= 0) & waiting & (self.last_tool > self.ack)
            self.confirmation = torch.where(fresh & (status == 2), self.last_tool, self.confirmation)
            self.confirmation = torch.where(fresh & (status != 2), -1, self.confirmation)
        exposure = max(0, tick - self.delay)
        rise = observed_cube[:, 2] - self.table_center_z
        ready = (
            waiting
            & (self.confirmation >= 0)
            & (exposure >= self.confirmation + self.reply_ticks)
            & (tick - self.confirmation <= 9)
            & (rise.abs() <= 0.003)
        )
        if self.polls and tick < self.last_tool + self.reply_ticks:
            ready &= self.polls[-1] < 0
        if ready.any():
            ids = ready.nonzero().flatten()
            clear, _ = marker_geometry(
                q_history[exposure][ids].cpu(), observed_cube[ids].cpu().numpy(), capture, self.min_row
            )
            ready[ids] = torch.as_tensor(clear, device=ready.device)
            self.resume = torch.where(ready, tick, self.resume)
            self.exposure = torch.where(ready, exposure, self.exposure)
            self.baseline_rise = torch.where(ready, rise, self.baseline_rise)
        correction = (self.anchor - q_history[-1]) / scale
        holding = waiting & ~ready
        phase = tick % WRIST_TOOL_INTERVAL
        command_slot = phase < QUIET_ARM_WRITE_TICKS or phase == WRIST_SCHEDULE["gripper_write_phase"]
        if command_slot and torch.any(holding & (correction.abs().amax(-1) > 1)):
            raise ValueError("Measured arm departed the pinch hold pose by more than one action step")
        action[:, :6] = torch.where(holding[:, None], correction, action[:, :6])

    def evidence(self):
        return dict(
            command_sdk=self.pinch_sdk,
            status_latency_s=self.status_latency_s,
            status_source="simulated_opposing_finger_contacts",
            command_ack_tick=self.ack.tolist(),
            first_confirming_status_request_tick=self.confirmation.tolist(),
            confirming_status_received_s=[
                t * self.period + self.status_latency_s if t >= 0 else None for t in self.confirmation.tolist()
            ],
            baseline_exposure_tick=self.exposure.tolist(),
            resume_tick=self.resume.tolist(),
            baseline_center_rise_m=self.baseline_rise.tolist(),
            anchor_joint_rad=self.anchor.tolist(),
        )


class SimTerminalStop:
    """Issue one simulated SDK STOP, then score fresh exposures and independent grasp polls."""

    def __init__(self, n, dt, delay, goal, rest_z, seconds, device, *, regional=False):
        self.dt, self.delay, self.goal, self.rest_z = dt, delay, goal, rest_z
        self.regional = regional
        self.holds = [WristHold(seconds) for _ in range(n)]
        self.required_ticks = math.ceil(seconds / dt - 1e-6)
        self.stop = np.full(n, -1, dtype=int)
        self.stationary = self.stop.copy()
        self.last_settled_window = self.stop.copy()
        self.hold_start = self.stop.copy()
        self.hold_end = self.stop.copy()
        self.post_grip = self.stop.copy()
        self.crossing = self.stop.copy()
        self.lift = self.stop.copy()
        self.local_cube = np.full((n, 3), np.nan)
        self.fk = CarryKinematics("free").to(device)
        self.arm_writes, self.jaw_writes, self.stop_events = [], [], []

    def update(self, tick, inputs, q_history, pinch, last_poll, jaw, arm, finished, requested_motor):
        n = len(self.stop)
        exposure = max(0, tick - self.delay)
        now_q = q_history[-1]
        cube, quat, vel = np.split(inputs[:, 14:24].cpu().numpy(), (3, 7), axis=1)
        resumed = pinch.resume.cpu().numpy()
        baseline = self.rest_z + pinch.baseline_rise.cpu().numpy()
        last_poll = last_poll.cpu().numpy()
        active = ~finished.cpu().numpy()
        checking = active & (resumed >= 0) & (self.lift < 0)
        if checking.any():
            pos, rot, _ = self.fk.mount(q_history[exposure])
            pos = pos.cpu().numpy()
            rot = Rotation.from_quat(rot.cpu().numpy())
            new = checking & (resumed == tick)
            if new.any():
                self.local_cube[new] = rot[new].inv().apply(cube[new] - pos[new])
            point = pos + rot.apply(self.local_cube)
            rise = (cube[:, 2] - baseline >= 0.02) & (point[:, 2] - baseline >= 0.02)
            self.crossing[checking & (self.crossing < 0) & rise] = exposure
            self.lift[checking & (self.crossing >= 0) & (last_poll >= self.crossing) & (tick - last_poll <= 9)] = tick
        can_send = jaw.arm_write_mask(tick).expand(n, 1)[:, 0].cpu().numpy()
        tool = tick % WRIST_TOOL_INTERVAL == WRIST_SCHEDULE["gripper_write_phase"]
        due = can_send | tool
        current_motor = None if jaw.last_motor_command is None else jaw.last_motor_command[:, 0].cpu().numpy()
        fresh = tick - last_poll <= 9
        newly_stopped = np.zeros(n, dtype=bool)
        complete = np.zeros(n, dtype=bool)
        # Ten separate 30 Hz measurements span 0.30s.
        observed_stop = active & (self.stop >= 0) & (self.stationary < 0) & (tick - self.stop > 9)
        if observed_stop.any():
            recent = torch.stack(q_history[-10:])
            span = (recent.amax(0) - recent.amin(0)).abs().amax(-1)
            within = observed_stop & (span.cpu().numpy() <= math.radians(0.02))
            self.stationary[within & (self.last_settled_window == tick - 1)] = tick
            self.last_settled_window[within] = tick
        for i in np.flatnonzero(active & (self.lift >= 0)):
            hold = self.holds[i]
            if self.stop[i] < 0:
                hold.update(exposure * self.dt, cube[i], quat[i], vel[i], self.goal, self.rest_z, True)
                brake = not self.regional or np.linalg.norm(cube[i] - self.goal) <= BRAKE_DISTANCE_M
                if (brake and hold.since is not None and due[i] and fresh[i] and current_motor is not None
                        and current_motor[i] == requested_motor[i] == pinch.pinch_sdk):
                    self.stop[i] = tick
                    newly_stopped[i] = True
                    hold.history.clear()
                    hold.since = None
                continue
            if self.stationary[i] < 0 or last_poll[i] <= self.stationary[i]:
                continue
            if self.post_grip[i] < 0:
                self.post_grip[i] = last_poll[i] + pinch.reply_ticks
            if exposure < self.post_grip[i]:
                continue
            hold.update(exposure * self.dt, cube[i], quat[i], vel[i], self.goal, self.rest_z, True)
            if hold.since is None or not fresh[i]:
                continue
            start = round(hold.since / self.dt)
            end = min(exposure, last_poll[i])
            if end - start >= self.required_ticks:
                self.hold_start[i], self.hold_end[i] = start, end
                complete[i] = True
        # A stationary SDK target acts on the articulated PhysX drive; its response history,
        # contact forces, cube gravity and velocity continue evolving through the STOP.
        stop_now = torch.as_tensor(newly_stopped, device=now_q.device)[:, None]
        arm.setpoint = torch.where(stop_now, now_q, arm.setpoint)
        jaw.stopped = torch.as_tensor(self.stop >= 0, device=now_q.device)[:, None]
        self.stop_events.append(newly_stopped)
        self.arm_writes.append(can_send & (self.stop < 0) & active)
        return torch.as_tensor(complete, device=now_q.device)

    def report(self):
        return dict(stop_tick=self.stop.tolist(), stationary_tick=self.stationary.tolist(),
                    hold_start_tick=self.hold_start.tolist(), hold_end_tick=self.hold_end.tolist(),
                    lift_confirmed_tick=self.lift.tolist(), first_post_stationary_reply_tick=self.post_grip.tolist())


def marker_geometry(joints, cube_pose, capture, min_row=0):
    position, quaternion, _ = CarryKinematics("free").mount(joints)
    mount, cube = np.tile(np.eye(4), (2, len(joints), 1, 1))
    mount[:, :3, 3], mount[:, :3, :3] = position.numpy(), Rotation.from_quat(quaternion.numpy()).as_matrix()
    cube[:, :3, 3], cube[:, :3, :3] = cube_pose[:, :3], Rotation.from_quat(cube_pose[:, 3:]).as_matrix()
    intrinsics = capture["rgb_intrinsics"]
    return project_top_marker(
        mount @ np.asarray(capture["mount_from_camera"]),
        cube,
        capture["cube_side_m"],
        capture["marker_m"],
        np.asarray(intrinsics["K"]),
        intrinsics["resolution"],
        min_row=min_row,
    )


def projected_view(raw, held, capture):
    visible, depth = marker_geometry(raw[:, :6], raw[:, 14:21], capture)
    hidden = np.diff(np.r_[0, (~visible).astype(int), 0])
    runs = np.flatnonzero(hidden == -1) - np.flatnonzero(hidden == 1)
    return dict(
        env=0,
        extrinsic_source=capture["extrinsic_source"],
        frames=len(raw),
        all_corners_in_front_and_in_image=int(visible.sum()),
        frames_during_bilateral_grasp=int(held.sum()),
        visible_during_bilateral_grasp=int(visible[held].sum()),
        longest_outside_view_s=float(runs.max(initial=0)) / 30,
        min_visible_tag_depth_m=float(depth[visible].min()) if visible.any() else None,
    )


def read_approach(path, start, limits, sign, zero):
    with np.load(path, allow_pickle=False) as data:
        q, hz = data["q_rad"], data["hz"].item()
    if hz != 30 or q.ndim != 2 or q.shape[1] != 6 or len(q) < 2 or not np.isfinite(q).all():
        raise ValueError("Expected a 30 Hz path of six finite model joint angles")
    if np.max(np.abs(q[0] - start)) > math.radians(0.2):
        raise ValueError("Approach start differs from the measured high pose")
    sdk_j1 = np.rad2deg(q[:, 0]) * sign + zero
    if not ((sdk_j1 >= 90) & (sdk_j1 <= 110)).all() or not ((limits[:, 0] <= q) & (q <= limits[:, 1])).all():
        raise ValueError("Approach leaves the J1 sector or model joint limits")
    return q


def approach_pregrasp(env, obs, path, ticks, opening, jaw, capture, out):
    sim = env.unwrapped
    sign, zero = capture["sdk_j1_sign"], capture["sdk_j1_zero_deg"]
    q_path = torch.as_tensor(path, device=sim.device, dtype=torch.float32)
    start_cube = obs["policy"][:, 14:17].clone()
    term = sim.action_manager.get_term("gripper_action")
    scale = sim.cfg.actions.arm_action.scale
    bias = torch.zeros_like(obs["policy"][:, :6])
    trajectory, cube_shift, finger_force, camera_states = [], [], [], []
    for i in range(ticks):
        raw = obs["policy"][:, :34].clone()
        term.sample_feedback(raw)
        error = q_path[min(i, len(path) - 1)] - raw[:, :6]
        bias = (bias + error * sim.step_dt).clamp(-scale, scale)
        action = torch.zeros_like(raw[:, 27:34])
        action[:, :6] = ((error + bias) / scale).clamp(-1, 1)
        action[:, 6] = ((opening - raw[:, 12]) / term.cfg.opening_delta).clamp(-1, 1)
        action = wrist_sector_action(action, raw[:, 0], scale, sign, zero)
        obs, _, done, _ = env.step(action)
        q = obs["policy"][:, :6]
        sdk = torch.rad2deg(q[:, 0]) * sign + zero
        if done.any() or not torch.isfinite(q).all() or not torch.all((sdk >= 90) & (sdk <= 110)):
            raise RuntimeError(f"Approach reset, invalid joints or J1 sector violation at tick {i + 1}")
        trajectory.append(q.clone())
        camera_states.append(obs["policy"][0, :34].clone())
        cube_shift.append((obs["policy"][:, 14:17] - start_cube).norm(dim=1))
        finger_force.append(progress(sim, update=False).values["force"].amax(dim=1))
    q_log = torch.stack(trajectory).cpu().numpy()
    end_error = float(np.rad2deg(np.abs(q_log[-8:] - path[-1])).max())
    settled_range = float(np.rad2deg(np.ptp(q_log[-8:], axis=0)).max())
    opening_error = float((obs["policy"][:, 12] - opening).abs().max()) * jaw.steps
    summary = dict(
        simulation_only=True,
        ticks=ticks,
        control_hz=30,
        target_model_deg=np.rad2deg(path[-1]).tolist(),
        final_model_deg=np.rad2deg(q_log[-1]).tolist(),
        max_final_error_deg=end_error,
        settled_range_deg=settled_range,
        max_opening_error_steps=opening_error,
        max_cube_displacement_m=float(torch.stack(cube_shift).max()),
        max_finger_cube_force_n=float(torch.stack(finger_force).max()),
        j1_range_deg=[
            float((np.rad2deg(q_log[:, :, 0]) * sign + zero).min()),
            float((np.rad2deg(q_log[:, :, 0]) * sign + zero).max()),
        ],
        predicted_rgb_geometry=projected_view(torch.stack(camera_states).cpu(), np.zeros(ticks, dtype=bool), capture),
    )
    np.savez_compressed(out.with_name("approach_trajectory.npz"), q_rad=q_log)
    out.with_name("approach_result.json").write_text(json.dumps(summary, indent=2) + "\n")
    if (
        end_error > 0.2
        or settled_range > 0.15
        or opening_error > 1
        or summary["max_cube_displacement_m"] > 0.002
        or summary["max_finger_cube_force_n"] > 0.05
    ):
        raise RuntimeError(f"Pregrasp handoff not reached: {summary}")
    return obs, q_log, summary


def regional_starts(cfg, args, region, policy, seed_q, cube_z):
    """Proposed open starts for coverage tests only. Real trials re-simulate a fresh measured start."""
    half = HALF_WIDTH_M
    ymin, ymax = (-half, 0) if args.region_sweep == "near" else (0, half)
    if args.region_grid:
        offsets = np.array([(x, y) for x in np.linspace(-half, half, 11) for y in np.linspace(ymin, ymax, 6)])
        if len(offsets) != args.num_envs:
            raise ValueError("Grid coverage uses 66 starts per half, including the boundary")
    else:
        offsets = np.random.default_rng(args.seed).uniform((-half, ymin), (half, ymax), (args.num_envs, 2))
    centers = np.column_stack((offsets + np.array(region["origin_m"][:2]), np.full(len(offsets), cube_z)))
    starts = pregrasp_poses(policy, region, centers, seed_q)

    class RegionalReset(cfg.events.reset_object_position.func):
        def __call__(self, env, env_ids, pose_range, velocity_range, asset_cfg):
            robot = env.scene["robot"]
            q = robot.data.default_joint_pos.torch[env_ids].clone()
            ids = robot.find_joints([f"joint{i}" for i in range(1, 7)], preserve_order=True)[0]
            q[:, ids] = q.new_tensor(starts)[env_ids]
            robot.write_joint_position_to_sim_index(position=q, env_ids=env_ids)
            robot.actuators.target_command.set_position_index(value=q, env_ids=env_ids)
            obj = env.scene[asset_cfg.name]
            pose = obj.data.default_root_pose.torch[env_ids].clone()
            pose[:, :2] = pose.new_tensor(centers[:, :2])[env_ids]
            pose[:, :3] += env.scene.env_origins[env_ids]
            obj.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
            obj.write_root_velocity_to_sim_index(
                root_velocity=obj.data.default_root_vel.torch[env_ids], env_ids=env_ids
            )

    cfg.events.reset_object_position.func = RegionalReset
    return centers, starts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path, help="Stationary wrist capture result.json")
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--capture-bundle", type=Path, help="Model bundle used for the original wrist calibration")
    parser.add_argument(
        "--recording-bundle",
        type=Path,
        help="Sibling policy that recorded the raw poses under the same measurement contract",
    )
    parser.add_argument("--table-z-m", required=True, type=float, help="Tabletop Z relative to robot base")
    parser.add_argument("--region-reference", type=Path, help="Stationary wrist capture of the original tabletop mark")
    parser.add_argument(
        "--align-grasp-yaw", action="store_true",
        help="Align the original wrist branch to the measured square before closing. Freeze yaw through the trial.",
    )
    parser.add_argument(
        "--tabletop-handoff", action="store_true",
        help="Blend in carry at 20 to 30 mm above the policy's calibrated tabletop cube center.",
    )
    parser.add_argument(
        "--observation-start", action="store_true",
        help="Start the aligned policy at the verified high observation pose with an open F100",
    )
    parser.add_argument("--region-sweep", choices=("near", "far"), help="Offline only: survey one half of the square")
    parser.add_argument(
        "--region-preview-pose", type=float, nargs=7, metavar=("X", "Y", "Z", "QX", "QY", "QZ", "QW"),
        help="Offline only: simulate a tabletop pose in base_link (m, XYZW) with --region-pregrasp",
    )
    parser.add_argument(
        "--region-grid", action="store_true", help="Check boundaries and a 10 mm grid instead of sampling"
    )
    parser.add_argument(
        "--goal-base-m", nargs=3, type=float, metavar=("X", "Y", "Z"), help="Cube-center goal in base_link"
    )
    parser.add_argument("--pinch-rad", type=float, help="Simulated F100 drive angle at normalized opening zero")
    parser.add_argument("--jaw-preview-map", type=Path, help="Replay recorded SDK openings using sampled jaw positions")
    parser.add_argument(
        "--tabletop-pinch", action="store_true", help="Use the measured loaded F100 target for the final closing steps"
    )
    parser.add_argument(
        "--limit-jaw-targets", action="store_true", help="Limit simulated finger targets to the jaw preview map"
    )
    parser.add_argument(
        "--sim-min-jaw-step",
        type=int,
        help="Lower simulated drive setpoint in policy steps; the cube can stop the measured fingers above it",
    )
    parser.add_argument("--mass-kg", type=float, default=0.04, help="Simulated cube mass (default from training)")
    parser.add_argument(
        "--cube-yaw-offset-deg", type=float, default=0.0, help="Rotate the free cube on the table before simulation"
    )
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--start", choices=("home", "capture"), default="home")
    start.add_argument("--start-joints-deg", type=float, nargs=6, help="Simulated arm start angles with F100 open")
    start.add_argument(
        "--region-pregrasp", choices=("original", "cross"),
        help="Offline only: solve an open start from the observed cube, using the original or perpendicular faces",
    )
    start.add_argument("--grasp-start", type=Path, help="Replay a measured stationary grasp near the tabletop")
    parser.add_argument(
        "--pregrasp-path", type=Path, help="Follow a 30 Hz model-joint NPZ path from capture before inference"
    )
    parser.add_argument(
        "--start-jaw-sdk",
        type=int,
        help="Proposed starting F100 feedback at --start-joints-deg, from the sampled jaw map",
    )
    parser.add_argument(
        "--j1-sector", action="store_true", help="Replay with the measured SDK 90–110 degree J1 constraint"
    )
    parser.add_argument(
        "--arm-response", type=Path,
        help="Use measured SDK tracking. Proposed arm and jaw starts are for offline simulation only.",
    )
    parser.add_argument(
        "--terminal-stop", action="store_true", help="Brake at the goal and verify a new two-second loaded hold"
    )
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument(
        "--cad-dir", type=Path, help="Check all completed joint trajectories against the wrist assembly"
    )
    parser.add_argument(
        "--camera-delay-steps",
        type=int,
        choices=(0, 1, 2),
        default=0,
        help="Delay only the cube by 1 or 2 camera frames and estimate velocity from five exposures",
    )
    parser.add_argument(
        "--hardware-schedule",
        action="store_true",
        help="Replay the 30 Hz controller's eight-tick arm/F100 I/O schedule with ideal acknowledgements",
    )
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/lift"))
    add_launcher_args(parser)
    parser.set_defaults(visualizer=[])
    args, overrides = setup_preset_cli(parser)
    sys.argv = [sys.argv[0], *overrides]
    if args.num_envs < 1 or not 0 < args.mass_kg <= 0.2 or not math.isfinite(args.table_z_m):
        parser.error("Invalid environment count, simulated mass or table height")
    if args.pregrasp_path and not (args.start == "capture" and args.tabletop_pinch and args.j1_sector and args.cad_dir):
        parser.error("--pregrasp-path requires --start capture, --tabletop-pinch, --j1-sector and --cad-dir")
    if not -180 <= args.cube_yaw_offset_deg <= 180 or (args.grasp_start and args.cube_yaw_offset_deg):
        parser.error("A yaw offset must be within +/-180 degrees and requires a free tabletop cube")
    capture = json.loads(args.capture.read_text())
    if capture.get("error"):
        parser.error(f"Failed capture {args.capture}: {capture['error']}")
    if "dynamic_grasp" in capture and args.region_reference is None:
        args.region_reference = Path(capture["dynamic_grasp"]["region"]["reference"])
    if args.align_grasp_yaw and (
        not args.region_reference or args.region_sweep or args.region_pregrasp == "cross" or args.grasp_start
    ):
        parser.error("--align-grasp-yaw needs one original-branch regional tabletop pose")
    if args.tabletop_handoff and not (args.align_grasp_yaw and args.arm_response and args.start == "capture"):
        parser.error("--tabletop-handoff requires --align-grasp-yaw --arm-response and --start capture")
    if args.observation_start and (
        not args.align_grasp_yaw or args.start != "capture" or args.region_pregrasp or args.pregrasp_path
        or args.start_jaw_sdk is not None or args.start_joints_deg is not None or args.cube_yaw_offset_deg
    ):
        parser.error("--observation-start requires --align-grasp-yaw and an unmodified --start capture")
    min_row = WRIST_BRACKET_CLEAR_ROW
    bracket_source = None
    if args.cad_dir:
        from lift_wrist_clearance import STEP_11_CLEAR_ROW, STEP_11_SHA256, uses_step_11, verify_step_11_view

        if uses_step_11(args.cad_dir):
            verify_step_11_view(capture)
            min_row, bracket_source = STEP_11_CLEAR_ROW, STEP_11_SHA256
    if args.j1_sector and (
        capture.get("sdk_j1_sign") not in (-1, 1) or not math.isfinite(capture.get("sdk_j1_zero_deg", math.nan))
    ):
        parser.error("Sector replay requires SDK J1 sign and zero from a recent wrist capture")
    policy = LiftPolicy(args.bundle)
    c = policy.contract
    source = measurement_contract(c, LiftPolicy(args.capture_bundle).contract) if args.capture_bundle else c
    recorder = LiftPolicy(args.recording_bundle).contract if args.recording_bundle else None
    check_wrist_recording(capture, c, source, recorder)
    if capture.get("kind") not in ("stationary_wrist_readonly", "streaming_wrist_readonly"):
        parser.error("Expected a stationary or streaming wrist capture")
    samples = capture["samples"]
    if len(samples) < 5:
        parser.error("Need a stationary capture with at least five accepted frames")
    joint_samples = [[s["sdk_angles"] for s in samples]]
    if capture["kind"] == "streaming_wrist_readonly":
        if len({s["exposure_s"] for s in samples}) < 5:
            parser.error("Need at least five distinct accepted camera exposures")
        # A stream stores both exposure-time and current joints. Both must have stayed still.
        joint_samples.append(np.rad2deg([s["arm_position_rad"] for s in samples]))
    for joints in joint_samples:
        q = np.asarray(joints)
        if q.shape != (len(samples), 6) or not np.isfinite(q).all() or np.ptp(q, axis=0).max() > 0.2:
            parser.error("Need stationary arm feedback throughout the wrist capture")
    side = capture["cube_side_m"]
    if not 0 < side <= 0.1:
        parser.error("Invalid cube side in capture")
    xyz = np.median([s["cube_position_m"] for s in samples], axis=0)
    rotation = Rotation.from_quat([s["cube_quaternion_xyzw"] for s in samples]).mean()
    preview = args.region_preview_pose is not None
    desired_xyzw = None
    if preview and not args.region_pregrasp:
        parser.error("--region-preview-pose requires --region-pregrasp and is never a measured start")
    if args.region_pregrasp:
        if not args.region_reference or not args.goal_base_m or args.region_sweep or args.start_jaw_sdk is not None:
            parser.error("--region-pregrasp needs a single measured scene and its --region-reference")
        proposal_region = region_reference(args.region_reference, policy, capture["camera_serial"], args.goal_base_m)
        center = stationary_center(samples, capture["table_depth"])
        if preview:
            pose = np.asarray(args.region_preview_pose)
            if not np.isfinite(pose).all() or abs(np.linalg.norm(pose[3:]) - 1) > 1e-5:
                parser.error("Expected a finite preview pose with a unit quaternion")
            xyz, rotation = pose[:3], Rotation.from_quat(pose[3:])
            if (
                abs(xyz[2] - args.table_z_m - side / 2) > 0.003
                or rotation.as_matrix()[2, 2] > -math.cos(math.radians(4))
            ):
                parser.error("Preview requires a flat cube on the table, with the policy frame pointing down")
            center = xyz.copy()
        check_center(center, proposal_region)
        center[2] = args.table_z_m + side / 2 * np.abs(rotation.as_matrix()[2]).sum()
        q_ref = np.median([s["arm_position_rad"] for s in samples], axis=0)
        if args.align_grasp_yaw:
            desired_xyzw = aligned_pinch_rotation(policy, proposal_region, rotation)
        q = pregrasp_poses(
            policy, proposal_region, [center], q_ref,
            original=args.region_pregrasp == "original", desired_xyzw=desired_xyzw,
        )[0]
        route = approach_for(proposal_region, center, q)
        if (route == "original") != (args.region_pregrasp == "original"):
            parser.error("IK solution is on a different wrist branch than the proposed grasp")
        if any(s["sdk_opening"] != 88 for s in samples):
            parser.error("To propose an open regional start, use the calibrated SDK 88 aperture")
        args.start_joints_deg = np.rad2deg(q).tolist()
        args.start_jaw_sdk = 88
        print(f"Proposed model angles (deg), offline only: {args.start_joints_deg}")
    if args.cube_yaw_offset_deg:
        rotation = Rotation.from_euler("z", args.cube_yaw_offset_deg, degrees=True) * rotation
    yaw, edge = tabletop_frame(xyz, rotation.as_quat(), policy=policy, camera_serial=capture.get("camera_serial"))
    heading = math.atan2(rotation.as_matrix()[1, 0], rotation.as_matrix()[0, 0])
    task = "Mycobot450Isaaclab-Lift-State"
    cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point")
    configure_bundle_scene(cfg, c)
    configure_control_timing(cfg, c, 30)
    cfg.seed, cfg.scene.num_envs = args.seed, args.num_envs
    cfg.arm_velocity_estimator = c["arm_velocity_estimator"]
    cfg.actions.arm_action.scale = c["arm_action_scale_rad"]
    cfg.actions.arm_action.compensate_gravity = c["simulated_arm_gravity_compensation"]
    grip = cfg.actions.gripper_action
    if args.hardware_schedule:
        cfg.actions.arm_action.class_type = ScheduledWristArm
        grip.class_type = ScheduledWristJaw
    grip.relative, grip.opening_delta, grip.feedback_steps = (
        True,
        c["gripper_opening_delta"],
        c["gripper_feedback_steps"],
    )
    if args.terminal_stop:
        if not args.arm_response or not hasattr(policy.model, "correct_carry"):
            parser.error("--terminal-stop requires the calibrated arm response and the wrist tabletop carry policy")
        # The deployment measures its own hold after braking; keep drop and timeout terminations active.
        cfg.terminations.success = None
    arm_response = None
    if args.arm_response:
        # Forecast a restart before moving the hardware. Keep the measured cube,
        # calibration and schedule. WristTrial rejects specified_joints_and_jaw.
        proposed = args.start_joints_deg is not None and args.start_jaw_sdk is not None
        if not (
            (args.start == "capture" or proposed)
            and args.hardware_schedule
            and args.tabletop_pinch
            and args.j1_sector
            and args.camera_delay_steps == 2
            and not args.pregrasp_path
            and not args.grasp_start
        ):
            parser.error(
                "--arm-response requires the full 30 Hz wrist schedule and either --start capture "
                "or a simulation-only --start-joints-deg with --start-jaw-sdk"
            )
        if proposed:
            print("Proposed arm and jaw start: offline simulation only. A fresh capture is required for deployment.")
        from mycobot450_isaaclab.utils.lift_arm_response import load_arm_response

        arm_response = load_arm_response(args.arm_response, capture)
        drive = arm_response["drive"]
        arm_cfg = cfg.scene.robot.actuators["arm"]
        if (
            arm_cfg.joint_effort_limit != drive["effort_limit_nm"]
            or cfg.actions.arm_action.compensate_gravity != drive["gravity_compensation"]
        ):
            raise ValueError("Arm response was measured with different force limits or gravity settings")
        arm_cfg.stiffness = drive["stiffness_nm_rad"]
        arm_cfg.damping = drive["damping_nm_s_rad"]
        cfg.actions.arm_action.gravity_stiffness = arm_cfg.stiffness
        cfg.actions.arm_action.class_type = CalibratedWristArm
    jaw = None
    jaw_data = capture.get("jaw_preview_map")
    if args.jaw_preview_map:
        override = json.loads(args.jaw_preview_map.read_text())
        if jaw_data is not None and override != jaw_data:
            parser.error("Jaw preview map conflicts with the recorded map")
        jaw_data = override
    if args.jaw_preview_map or jaw_data is not None:
        jaw = WristJawPreview(
            jaw_data, source, capture.get("camera_serial"), side, tabletop_pinch=args.tabletop_pinch, policy_contract=c
        )
        drive_range = jaw.motor_steps if jaw.free_drive_steps is not None else jaw.bins
        if args.pinch_rad is not None and not math.isclose(args.pinch_rad, jaw.pinch_rad):
            parser.error("Pinch angle differs from the jaw preview simulation")
    pinch = jaw.pinch_rad if jaw else c["gripper_pinch_joint_rad"]
    if args.pinch_rad is not None:
        pinch = args.pinch_rad
    opened = grip.open_command_expr["joint2_left_joint"]
    if not opened < pinch <= 0:
        parser.error("Pinch angle must lie between the open angle and zero radians")
    grip.close_command_expr = {k: v * (pinch / opened) for k, v in grip.open_command_expr.items()}
    if args.tabletop_pinch and (not args.hardware_schedule or not args.limit_jaw_targets or jaw is None):
        parser.error("--tabletop-pinch requires the wrist hardware schedule and a bounded measured jaw map")
    if jaw and jaw.center_pinch and not (args.terminal_stop and bracket_source and args.tabletop_pinch):
        parser.error("Centered tabletop pinches need the 11-degree STEP, --terminal-stop and --tabletop-pinch")
    if args.limit_jaw_targets:
        if jaw is None or grip.clip is not None:
            parser.error("Limiting simulated jaw targets requires a preview map and no existing gripper clip")
        bounds = drive_range[[0, -1]] / jaw.steps
        if args.sim_min_jaw_step is not None:
            lowest = drive_range[0] if jaw.free_drive_steps is not None else 0
            if not lowest <= args.sim_min_jaw_step < drive_range[-1]:
                parser.error("Simulated pinch target exceeds the supported drive range")
            bounds[0] = args.sim_min_jaw_step / jaw.steps
        grip.clip = {}
        for name, open_rad in grip.open_command_expr.items():
            closed_rad = grip.close_command_expr[name]
            grip.clip[name] = tuple(sorted((closed_rad + bounds * (open_rad - closed_rad)).tolist()))
    elif args.sim_min_jaw_step is not None:
        parser.error("--sim-min-jaw-step requires --limit-jaw-targets")
    if args.start_jaw_sdk is not None and (jaw is None or args.start_joints_deg is None):
        parser.error("--start-jaw-sdk requires a sampled jaw map and --start-joints-deg")
    grasp = json.loads(args.grasp_start.read_text()) if args.grasp_start else None
    if args.grasp_start and (
        not isinstance(grasp, dict)
        or grasp.get("kind") != "stationary_wrist_grasp"
        or grasp.get("policy_sha256") != c["policy_sha256"]
        or not grasp.get("camera_serial")
        or grasp["camera_serial"] != capture.get("camera_serial")
        or grasp.get("sdk_status") != 2
        or type(grasp.get("sdk_opening")) is not int
        or not 0 <= grasp["sdk_opening"] <= 100
        or grasp.get("cube_side_m") != side
    ):
        parser.error("Expected a confirmed grasp of the same cube with the same policy")
    opening = jaw.opening(args.start_jaw_sdk) if args.start_jaw_sdk is not None else None
    drive_sdk = loaded_drive_sdk(grasp)
    if drive_sdk is not None and (
        not args.hardware_schedule
        or jaw is None
        or not jaw.native_closing
        or not jaw.motor_sdk[0] <= drive_sdk <= jaw.motor_sdk[-1]
    ):
        parser.error("Recorded F100 drive target requires its calibrated motor curve and hardware schedule")
    if args.start == "capture" or grasp:
        joints = (
            np.asarray(grasp["arm_position_rad"])
            if grasp
            else np.median([s["arm_position_rad"] for s in samples], axis=0)
        )
        limits = np.asarray(c["joint_limits_rad"])
        if joints.shape != (6,) or not np.all((limits[:, 0] <= joints) & (joints <= limits[:, 1])):
            parser.error("Expected six measured model joint angles in capture")
        for i, value in enumerate(joints, 1):
            cfg.scene.robot.init_state.joint_pos[f"joint{i}"] = float(value)
        # Reproduce the measured F100 opening as well as the arm start pose.
        if jaw:
            opening = (
                jaw.opening(grasp["sdk_opening"])
                if grasp
                else float(np.median([jaw.opening(s["sdk_opening"]) for s in samples]))
            )
            if grasp and not math.isclose(opening, grasp["opening"], abs_tol=1e-6):
                parser.error("Jaw preview disagrees with the measured grasp replay")
        else:
            opening = float(grasp["opening"] if grasp else np.median([s["opening"] for s in samples]))
    elif args.start_joints_deg is not None:
        joints = np.deg2rad(args.start_joints_deg)
        limits = np.asarray(c["joint_limits_rad"])
        if not np.all((limits[:, 0] <= joints) & (joints <= limits[:, 1])):
            parser.error("Simulation start angles exceed model limits")
        for i, value in enumerate(joints, 1):
            cfg.scene.robot.init_state.joint_pos[f"joint{i}"] = float(value)
    else:
        cfg.scene.robot.init_state.joint_pos["joint1"] += yaw
    if opening is None and args.limit_jaw_targets:
        opening = float(jaw.bins[-1] / jaw.steps)
    if opening is not None:
        if not 0 <= opening <= 1:
            parser.error("Invalid initial F100 opening")
        for name, open_rad in grip.open_command_expr.items():
            closed_rad = grip.close_command_expr[name]
            cfg.scene.robot.init_state.joint_pos[name] = closed_rad + opening * (open_rad - closed_rad)
    obj, table = cfg.scene.object, cfg.scene.table
    obj.spawn.scale = (side / 0.04,) * 3
    obj.spawn.mass_props[0].mass = args.mass_kg
    table.init_state.pos = (*table.init_state.pos[:2], args.table_z_m)
    # A free cube is already resting on the table when the wrist policy starts.
    support_z = args.table_z_m + side / 2
    obj.init_state.pos = (*xyz[:2], support_z)
    obj.init_state.rot = (math.cos(heading / 2), math.sin(heading / 2), 0.0, 0.0)
    fixed_frame = c.get("wrist_grasp_finetune", {}).get("fixed_observation_frame")
    if fixed_frame and not grasp:
        # Preserve the measured tilt as contact settles. The lowest physical corner rests on the table.
        support_z = args.table_z_m + side / 2 * np.abs(rotation.as_matrix()[2]).sum()
        obj.init_state.pos = (*xyz[:2], float(support_z))
        obj.init_state.rot = tuple(rotation.as_quat().tolist())
    if grasp:
        # Keep the original workspace frame while the cube rotates between the fingers.
        loaded_frame = (grasp.get("policy_yaw_rad"), grasp.get("cube_edge_rotation_rad"))
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in loaded_frame):
            parser.error("Grasp replay requires the workspace frame established before contact")
        if fixed_frame and not np.allclose(loaded_frame, [yaw, edge], rtol=0, atol=1e-7):
            parser.error("Loaded observation frame differs from the calibrated policy frame")
        yaw, edge = loaded_frame
        center, quat = np.asarray(grasp["cube_position_m"]), np.asarray(grasp["cube_quaternion_xyzw"])
        if (
            center.shape != (3,)
            or not np.isfinite(center).all()
            or quat.shape != (4,)
            or not np.isclose(np.linalg.norm(quat), 1)
        ):
            parser.error("Invalid measured cube position or orientation")
        support_z = args.table_z_m + side / 2 * np.abs(Rotation.from_quat(quat).as_matrix()[2]).sum()
        if abs(support_z - center[2]) > 0.01:
            parser.error("Measured grasp does not place the cube on the specified tabletop within 10 mm")
        # A held cube may already be clear of the table. Only correct penetration.
        obj.init_state.pos = (*center[:2], max(float(support_z), float(center[2])))
        obj.init_state.rot = tuple(quat.tolist())
    cfg.events.reset_object_position.params["pose_range"].update(x=(-0.002, 0.002), y=(-0.002, 0.002))
    goal = args.goal_base_m or capture["preview_goal_base_m"]
    if np.shape(goal) != (3,) or not np.isfinite(goal).all() or goal[2] <= args.table_z_m + side / 2:
        parser.error("Expected a finite goal above the tabletop cube center")
    for axis, target in zip("xyz", goal, strict=True):
        setattr(cfg.commands.object_pose.ranges, f"pos_{axis}", (target, target))
    if (args.region_sweep and not args.region_reference) or (args.region_grid and not args.region_sweep):
        parser.error("A regional grid needs --region-sweep and a sweep needs --region-reference")
    region = survey = None
    if args.region_reference:
        if not (
            args.terminal_stop and not args.cube_yaw_offset_deg
            and (args.start == "capture" or (
                args.start_joints_deg is not None and args.start_jaw_sdk is not None and not args.region_sweep
            ))
            and not grasp and bracket_source and jaw and jaw.center_pinch and capture.get("motion_commands") == 0
            and capture["preview_goal_base_m"] == goal and capture.get("extrinsic_source") == "validated"
        ):
            parser.error("Regional grasp requires the measured free tabletop setup with terminal STOP and wrist CAD")
        region = region_reference(args.region_reference, policy, capture["camera_serial"], goal)
        check_recorded_grasp(capture, region)
        measured = xyz if preview else capture_center(capture)
        if args.region_sweep:
            route = args.region_sweep
            centers, starts = regional_starts(cfg, args, region, policy, joints, support_z)
        else:
            route = approach_for(region, measured, joints)
        if args.align_grasp_yaw:
            if route != "original":
                parser.error("--align-grasp-yaw requires the original wrist branch")
            if desired_xyzw is None:
                desired_xyzw = aligned_pinch_rotation(policy, region, rotation)
        survey = "preview" if preview else None
        if args.region_sweep:
            survey = "grid" if args.region_grid else "random"
        print(f"Dynamic wrist center: {route}, survey={survey}", flush=True)
    args.output_root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="wrist_sim_", dir=args.output_root)) / "result.json"
    approach = None
    if args.pregrasp_path:
        approach = read_approach(args.pregrasp_path, joints, limits, capture["sdk_j1_sign"], capture["sdk_j1_zero_deg"])
        # Allow three seconds to settle and begin inference on the first slot of an SDK cycle.
        approach_ticks = 8 * math.ceil((len(approach) + 90) / 8)
        cfg.episode_length_s += approach_ticks / 30
    else:
        approach_ticks = 0
    with launch_simulation(cfg, args):
        env = RslRlVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=1.0)
        try:
            sim = env.unwrapped
            arm_reference, arm_setpoints = [], []
            if arm_response:
                arm_term = sim.action_manager.get_term("arm_action")
                arm_term.configure(arm_response["weights"])
            actor = policy.model.to(sim.device)
            obs = env.get_observations()
            if region:
                observed = obs["policy"][:, 14:17].cpu().numpy()
                if args.region_sweep and (
                    not np.allclose(observed, centers, rtol=0, atol=1e-5)
                    or not np.allclose(obs["policy"][:, :6].cpu().numpy(), starts, rtol=0, atol=1e-5)
                ):
                    raise ValueError("Regional start differs from the requested pregrasp or cube position")
                anchors = bind_grasp(
                    policy, region, route, observed, desired_xyzw=desired_xyzw,
                    observation=capture if args.observation_start else None,
                    tabletop_handoff=args.tabletop_handoff,
                )
            initial_z = obs["policy"][:, 16]
            if not torch.allclose(initial_z, torch.full_like(initial_z, obj.init_state.pos[2]), atol=1e-4, rtol=0):
                raise RuntimeError("Initial simulated cube center differs from its configured height")
            if fixed_frame and not grasp:
                initial_q = obs["policy"][:, 17:21]
                expected_q = initial_q.new_tensor(obj.init_state.rot)
                if not torch.all((initial_q @ expected_q).abs() >= 1 - 1e-6):
                    raise RuntimeError("Initial simulated cube orientation differs from the measured wrist orientation")
            initial_cube_center_z = float(initial_z[0])
            initial_openings = obs["policy"][:, 12]
            initial_opening = float(initial_openings[0])
            if opening is not None and not torch.allclose(
                initial_openings,
                torch.full_like(initial_openings, opening),
                atol=0.51 / max(1, grip.feedback_steps),
                rtol=0,
            ):
                raise RuntimeError("Initial F100 observation differs from the configured opening")
            finished = torch.zeros(sim.num_envs, dtype=torch.bool, device=sim.device)
            milestones = torch.zeros(sim.num_envs, 4, dtype=torch.bool, device=sim.device)
            elapsed = torch.zeros(sim.num_envs, dtype=torch.long, device=sim.device)
            poses, held, batch_q = [], [], []
            contact_trace = []
            jaw_requests = []
            jaw_write_slots = []
            schedule_trace = []
            camera = DelayedCubeObservation(args.camera_delay_steps) if args.camera_delay_steps else None
            true_cube = []
            check_bracket = bracket_source is not None or "grasp_offset_mm" in c.get("wrist_grasp_finetune", {})
            measure_free_lift = args.hardware_schedule and not grasp and approach is None
            pinch_hold = None
            if args.tabletop_pinch and not grasp:
                pinch_hold = WristPinchHold(
                    obs["policy"][:, :6],
                    jaw.contact_command_sdk,
                    initial_cube_center_z,
                    sim.step_dt,
                    args.camera_delay_steps,
                    min_row=min_row,
                )
                # Keep the trajectory through the camera delay and the next independent F100
                # reply after the full two seconds. A simulation reset would erase that evidence.
                state = progress(sim, update=False)
                confirmation_tail = WRIST_TOOL_INTERVAL + pinch_hold.reply_ticks + args.camera_delay_steps + 2
                state.hold_seconds += confirmation_tail * sim.step_dt
            carry_feedback = "wrist_carry_feedback" in c
            if carry_feedback != hasattr(actor, "correct_carry"):
                raise ValueError("Wrist carry feedback contract and TorchScript methods disagree")
            if carry_feedback:
                if pinch_hold is None or not args.j1_sector or args.camera_delay_steps != 2:
                    raise ValueError("Carry feedback requires a measured free start and the calibrated wrist schedule")
                carry_corr = torch.zeros_like(obs["policy"][:, :6])
                last_positive_poll = torch.full_like(pinch_hold.ack, -100)
                first_lost_poll = torch.full_like(pinch_hold.ack, -1)
                carry_trace = []
            ending = (SimTerminalStop(sim.num_envs, sim.step_dt, args.camera_delay_steps, goal,
                                      initial_cube_center_z, max(2.0, c["hold_seconds"]), sim.device,
                                      regional=region is not None)
                      if args.terminal_stop else None)
            cube_poses = []
            previous_action = torch.zeros_like(obs["policy"][:, 27:34])
            if args.hardware_schedule:
                scheduled_jaw = sim.action_manager.get_term("gripper_action")
                if args.limit_jaw_targets and jaw.free_drive_steps is not None:
                    scheduled_jaw.jaw_map = jaw
                    if arm_response and jaw.native_closing == "measured_feedback":
                        scheduled_jaw.free_feedback_steps = jaw.sim_free_feedback_steps.to(sim.device)
                    scheduled_jaw.free_drive_steps = torch.as_tensor(
                        jaw.free_drive_steps, dtype=torch.float32, device=sim.device
                    )
                    if not jaw.native_closing:
                        motor_commands = [jaw.motor_command_preview(i / jaw.steps) for i in range(jaw.steps + 1)]
                        scheduled_jaw.motor_commands_by_step = torch.as_tensor(
                            np.asarray(motor_commands, dtype=np.float32), device=sim.device
                        )
                if drive_sdk is not None:
                    scheduled_jaw.initial_drive_opening = float(jaw.sdk_to_step[drive_sdk]) / jaw.steps
                if grasp:
                    scheduled_jaw.last_status_tick = -1
            with torch.inference_mode():
                if approach is not None:
                    obs, approach_q, approach_summary = approach_pregrasp(
                        env, obs, approach, approach_ticks, opening, jaw, capture, out
                    )
                for step in range(1, sim.max_episode_length - approach_ticks + 2):
                    actor_state = obs["policy"][:, :34]
                    physical_hold = progress(sim, update=False).held
                    if args.hardware_schedule:
                        actor_state = actor_state.clone()
                        scheduled_jaw.sample_feedback(actor_state, physical_hold)
                        actor_state[:, 27:34] = previous_action
                    if check_bracket or measure_free_lift:
                        cube_poses.append(actor_state[:, 14:21].clone())
                    if camera is not None:
                        true_cube.append(actor_state[0, 14:24].clone())
                        actor_state = camera.observe(actor_state, sim.step_dt)
                    if args.hardware_schedule:
                        schedule_trace.append(torch.cat((actor_state, physical_hold[:, None]), dim=1))
                    poses.append(actor_state[0].clone())
                    batch_q.append(obs["policy"][:, :6].clone())
                    held.append(physical_hold[0].clone())
                    if grasp:
                        state = progress(sim, update=False)
                        contact_trace.append(
                            torch.stack((state.contact_time > 0, state.held, obs["policy"][:, 16]), dim=-1)
                        )
                    raw = side_observation(actor_state, yaw, edge)
                    action = actor(raw).clamp(-1, 1)
                    if carry_feedback:
                        tick = step - 1
                        if pinch_hold.polls and tick == pinch_hold.last_tool + pinch_hold.reply_ticks:
                            polled = pinch_hold.polls[-1]
                            last_positive_poll = torch.where(
                                polled == 2, pinch_hold.last_tool, torch.where(polled == 0, -100, last_positive_poll)
                            )
                            lost = (pinch_hold.resume >= 0) & (polled == 0) & ~finished & (first_lost_poll < 0)
                            first_lost_poll = torch.where(lost, pinch_hold.last_tool, first_lost_poll)
                        qualified = (
                            (pinch_hold.resume >= 0) & (tick - last_positive_poll <= 9)
                            & (first_lost_poll < 0) & ~finished
                        )
                        baseline = initial_cube_center_z + pinch_hold.baseline_rise
                        height = torch.where(qualified, actor_state[:, 16] - baseline, 0.0)
                        action, carry_corr = actor.correct_carry(
                            action,
                            actor_state[:, :6],
                            height,
                            qualified,
                            carry_corr,
                            torch.full_like(height, sim.step_dt),
                        )
                        carry_trace.append(torch.cat((qualified[:, None], height[:, None], carry_corr), dim=1))
                    if args.j1_sector:
                        active = ~finished
                        sdk_j1 = (
                            torch.rad2deg(obs["policy"][:, 0]) * capture["sdk_j1_sign"] + capture["sdk_j1_zero_deg"]
                        )
                        failed = active & ~((sdk_j1 >= 90.0) & (sdk_j1 <= 110.0))
                        if failed.any():
                            state = progress(sim, update=False)
                            failure = dict(
                                step=step,
                                seed=args.seed,
                                capture=str(args.capture.resolve()),
                                policy_sha256=c["policy_sha256"],
                                start_joints_deg=args.start_joints_deg,
                                grasp_source=str(args.grasp_start) if grasp else None,
                                num_envs=args.num_envs,
                                goal_base_m=goal,
                                cube_side_m=side,
                                assumed_mass_kg=args.mass_kg,
                                camera_delay_steps=args.camera_delay_steps,
                                assumed_table_z_m=args.table_z_m,
                                initial_cube_center_base_z_m=initial_cube_center_z,
                                hardware_schedule=args.hardware_schedule,
                                initial_opening=initial_opening,
                                finished=int(finished.sum()),
                                stable_holds=int(milestones[:, 3].sum()),
                                environments=failed.nonzero().flatten().tolist(),
                                sdk_j1_deg=sdk_j1[failed].tolist(),
                                cube_base_m=obs["policy"][failed, 14:17].tolist(),
                                milestones=state.seen[failed].tolist(),
                                held=state.held[failed].tolist(),
                            )
                            out.with_name("sector_failure.json").write_text(json.dumps(failure, indent=2) + "\n")
                            if schedule_trace:
                                np.savez_compressed(
                                    out.with_name("sector_trace.npz"),
                                    policy_input_base_and_held=torch.stack(schedule_trace).cpu().numpy(),
                                    terminal_step=elapsed.cpu().numpy(),
                                )
                            raise ValueError(f"Active replay outside tabletop sector: {failure}")
                        action[active] = wrist_sector_action(
                            action[active],
                            obs["policy"][active, 0],
                            c["arm_action_scale_rad"],
                            capture["sdk_j1_sign"],
                            capture["sdk_j1_zero_deg"],
                        )
                    if jaw:
                        target = gripper_target(
                            raw[:, 12], action[:, -1], relative=grip.relative, delta=grip.opening_delta
                        )
                        jaw_requests.append((target * jaw.steps).round().int().masked_fill(finished, -1))
                        if args.hardware_schedule:
                            jaw_write_slots.append(
                                sim.common_step_counter % WRIST_TOOL_INTERVAL == WRIST_SCHEDULE["gripper_write_phase"]
                            )
                    if args.hardware_schedule:
                        sim_tick = sim.common_step_counter
                        if pinch_hold is not None:
                            pinch_hold.apply(
                                step - 1, batch_q, actor_state[:, 14:21], action, c["arm_action_scale_rad"], capture
                            )
                        if ending is not None:
                            hold_complete = ending.update(
                                sim_tick, actor_state, batch_q, pinch_hold, last_positive_poll,
                                scheduled_jaw, arm_term, finished,
                                scheduled_jaw.request(action[:, 6:7])[0][:, 0].cpu().numpy(),
                            )
                        due = scheduled_jaw.arm_write_mask(sim_tick)
                        previous_action.copy_(torch.where(due, action, previous_action))
                    if arm_response:
                        arm_reference.append(arm_term.reference.clone())
                        # Capture the actual logical SDK setpoint before an automatic physics reset.
                        measured_q = batch_q[-1]
                        limits = arm_term._asset.data.soft_joint_pos_limits.torch[:, arm_term._joint_ids]
                        target_q = torch.clamp(measured_q + c["arm_action_scale_rad"] * action[:, :6].clamp(-1, 1),
                                               limits[..., 0], limits[..., 1])
                        arm_setpoints.append(torch.where(due, target_q, arm_term.setpoint))
                    obs, _, done, _ = env.step(action)
                    if (
                        pinch_hold is not None
                        and sim_tick % WRIST_TOOL_INTERVAL == WRIST_SCHEDULE["gripper_write_phase"]
                    ):
                        try:
                            pinch_hold.record_tool(
                                step - 1, sim_tick, scheduled_jaw, batch_q[-1], schedule_trace[-1][:, -1], finished
                            )
                        except ValueError:
                            np.savez_compressed(
                                out.with_name("pinch_failure.npz"),
                                policy_input_base_and_held=torch.stack(schedule_trace).cpu().numpy(),
                                requested_jaw_step=torch.stack(jaw_requests).cpu().numpy(),
                                motor_command_sdk=torch.stack(
                                    [*pinch_hold.commands, scheduled_jaw.last_motor_command[:, 0]]
                                ).cpu().numpy(),
                                ack_tick=pinch_hold.ack.cpu().numpy(),
                                resume_tick=pinch_hold.resume.cpu().numpy(),
                            )
                            raise
                    terminal = done.bool() & ~finished
                    milestones[terminal] = progress(sim, update=False).terminal[terminal]
                    if ending is not None:
                        tool_write = (
                            (pinch_hold.polls[-1] == -1) & ~finished
                            if sim_tick % 8 == 7 else torch.zeros_like(finished)
                        )
                        ending.jaw_writes.append(tool_write.cpu().numpy())
                        # A drop or reset invalidates this episode even if the last optical row looked settled.
                        milestones[terminal, 3] = False
                        valid = hold_complete & ~done.bool() & ~finished
                        milestones[valid, :3] = progress(sim, update=False).seen[valid, :3]
                        milestones[valid, 3] = True
                        terminal |= valid
                    elapsed[terminal] = step
                    finished |= terminal
                    if step % 8 == 0 and finished.all():
                        break
            finished, milestones, elapsed = finished.cpu(), milestones.cpu(), elapsed.cpu()
            n = int(elapsed[0]) or len(poses)
            first_trajectory = torch.stack(poses[:n]).cpu()
            first_held = torch.stack(held[:n]).cpu().numpy()
            if camera is not None:
                physical = first_trajectory.clone()
                physical[:, 14:24] = torch.stack(true_cube[:n]).cpu()
            else:
                physical = first_trajectory
            view = projected_view(physical, first_held, capture)
            joints = torch.stack(batch_q).cpu().numpy()
            if cube_poses:
                cubes = torch.stack(cube_poses).cpu().numpy()
            if measure_free_lift:
                confirmed = torch.stack([row[:, -1] for row in schedule_trace]).bool().cpu().numpy()
                tabletop = [
                    tabletop_lift_evidence(
                        cubes[: count or None, env], confirmed[: count or None, env], side, args.table_z_m
                    )
                    for env, count in enumerate(elapsed.tolist())
                ]
            if check_bracket:
                if capture["rgb_intrinsics"]["resolution"] != [1280, 720]:
                    raise ValueError("Bracket edge was measured at 1280 x 720")
                occluded = []
                for env_id, count in enumerate(elapsed.tolist()):
                    count = count or len(joints)
                    clear, _ = marker_geometry(
                        torch.from_numpy(joints[:count, env_id]),
                        cubes[:count, env_id],
                        capture,
                        min_row,
                    )
                    occluded.append(int((~clear).sum()))
                view["bracket_clearance"] = dict(
                    min_row_px=min_row,
                    bracket_step_sha256=bracket_source,
                    checked_frames=int(np.where(elapsed.numpy() > 0, elapsed.numpy(), len(joints)).sum()),
                    rejected_frames_by_env=occluded,
                )
            np.savez_compressed(
                out.with_name("trajectory.npz"),
                policy_input_base=first_trajectory.numpy(),
                held=first_held,
                q_rad=joints,
                **(dict(terminal_stop_by_env=np.stack(ending.stop_events),
                        terminal_arm_write_by_env=np.stack(ending.arm_writes),
                        terminal_gripper_write_by_env=np.stack(ending.jaw_writes)) if ending is not None else {}),
                **(dict(arm_response_reference_rad=torch.stack(arm_reference).cpu().numpy(),
                        arm_response_setpoint_rad=torch.stack(arm_setpoints).cpu().numpy()) if arm_response else {}),
                **(
                    dict(
                        tool_command_sdk=torch.stack(pinch_hold.commands).cpu().numpy(),
                        tool_status_poll=torch.stack(pinch_hold.polls).cpu().numpy(),
                    )
                    if pinch_hold is not None
                    else {}
                ),
                **({"physical_cube": physical[:, 14:24].numpy()} if camera is not None else {}),
                **({"qualified_rise_and_carry_correction_rad": torch.stack(carry_trace).cpu().numpy()}
                   if carry_feedback else {}),
                **(
                    {"physical_cube_pose_by_env": cubes, "bilateral_hold_by_env": confirmed}
                    if measure_free_lift
                    else {}
                ),
            )
            # A cube can pivot and settle again. The deployed controller stops on the
            # first excessive excursion even if the final pose would satisfy the task.
            successful = milestones[:, 3].clone()
            if ending is not None:
                fk = CarryKinematics("free")
                grip_motion = []
                centers = []
                if jaw.center_pinch:
                    tool_targets = torch.stack(pinch_hold.commands).cpu().numpy()
                intervals = zip(pinch_hold.exposure.tolist(), elapsed.tolist(), strict=True)
                for env_id, (anchor, count) in enumerate(intervals):
                    if jaw.center_pinch:
                        center = None
                        if 0 <= anchor < count:
                            center = simulated_pinch_center(
                                fk, joints[:count, env_id], cubes[:count, env_id], tool_targets[:, env_id],
                                anchor, args.camera_delay_steps, env_id,
                            )
                        centers.append(center)
                        if center is None or not center["passed"]:
                            successful[env_id] = False
                    motion = None
                    if 0 <= anchor < count:
                        motion = simulated_grip_motion(
                            fk, joints[anchor:count, env_id], cubes[anchor:count, env_id], env_id
                        )
                    grip_motion.append(motion)
                    if motion is None or not motion["within_limits"]:
                        successful[env_id] = False
            failed_ids = (~successful).nonzero().flatten()
            if len(failed_ids) and schedule_trace:
                # Keep the real failed replica; env 0's displayed trajectory may have succeeded.
                ids = failed_ids.to(sim.device)
                trace = torch.stack([frame[ids] for frame in schedule_trace])
                assert trace.shape[1:] == (len(failed_ids), 35)
                fields = dict(
                    env_ids=failed_ids.numpy(),
                    active_steps=elapsed[failed_ids].numpy(),
                    policy_input_base_and_held=trace.cpu().numpy(),
                )
                if jaw_requests:
                    fields["requested_jaw_step"] = torch.stack(jaw_requests)[:, ids].cpu().numpy()
                np.savez_compressed(out.with_name("failed_episodes.npz"), **fields)
        finally:
            env.close()
        start_kind = "specified_open" if args.start_joints_deg is not None else args.start
        report = dict(
            simulation_only=True,
            measurement_policy_sha256=source["policy_sha256"],
            recording_policy_sha256=capture["policy_sha256"],
            wrist_cad_passed=None,
            capture=str(args.capture.resolve()),
            policy_sha256=c["policy_sha256"],
            start="region_survey" if survey else start_kind,
            start_arm_deg=args.start_joints_deg,
            j1_sector=args.j1_sector,
            num_envs=args.num_envs,
            seed=args.seed,
            control_hz=30,
            camera_delay_steps=args.camera_delay_steps,
            hardware_schedule=WRIST_SCHEDULE if args.hardware_schedule else None,
            tabletop_pinch=args.tabletop_pinch,
            cube_side_m=side,
            assumed_mass_kg=args.mass_kg,
            assumed_table_z_m=args.table_z_m,
            initial_cube_center_base_z_m=initial_cube_center_z,
            goal_base_m=goal,
            policy_yaw_deg=math.degrees(yaw),
            cube_edge_rotation_deg=math.degrees(edge),
            pinch_rad=pinch,
            placement_jitter_m=HALF_WIDTH_M if args.region_sweep else 0.002,
            cube_yaw_offset_deg=args.cube_yaw_offset_deg,
            completed=int(finished.sum()),
            successful=int(successful.sum()),
            steps=elapsed.tolist(),
            milestone_order=["bilateral_grasp", "lift", "at_goal", "stable_hold"],
            milestones=milestones.tolist(),
            predicted_rgb_geometry=view,
        )
        if ending is not None:
            report["grip_motion_by_env"] = grip_motion
            report["stable_holds_before_grip_check"] = int(milestones[:, 3].sum())
            terminal_report = report["terminal_stop"] = ending.report()
            spans = [float(np.rad2deg(np.ptp(joints[stationary-9:n, i], axis=0)).max())
                     if 0 <= stationary < n else None
                     for i, (stationary, n) in enumerate(zip(ending.stationary, report["steps"], strict=True))]
            terminal_report["joint_span_deg"] = spans

        if region:
            report["dynamic_grasp"] = dict(
                region=region,
                approach=route,
                approach_settings=approach_settings(policy),
                align_grasp_yaw=args.align_grasp_yaw,
                tabletop_handoff=args.tabletop_handoff,
                observation_start=args.observation_start,
                brake_distance_m=BRAKE_DISTANCE_M,
                capture_sha256=hashlib.sha256(args.capture.read_bytes()).hexdigest(),
                anchors_xy_policy_m=anchors,
                initial_cube_base_m=observed.tolist(),
                survey=survey,
            )
            if preview:
                report.update(forecast_only=True, physical_acceptance=False, preview_pose=args.region_preview_pose)
        if measure_free_lift:
            report["tabletop_lift_by_env"] = tabletop
        if fixed_frame and not grasp:
            report["initial_cube_quaternion_xyzw"] = obj.init_state.rot
            report["table_support_center_correction_m"] = float(support_z - xyz[2])
        if pinch_hold is not None:
            report["pinch_hold"] = pinch_hold.evidence()
            report["pinch_hold"]["confirmation_tail_ticks"] = confirmation_tail
        if carry_feedback:
            correction_trace = torch.stack(carry_trace)
            magnitudes = torch.rad2deg(correction_trace[:, :, 2:].abs().amax(-1))
            last = elapsed.to(magnitudes.device).clamp(min=1) - 1
            report["wrist_carry_feedback"] = dict(
                baseline="fresh_grip",
                source_sha256=c["wrist_carry_feedback"]["source_sha256"],
                first_lost_poll=first_lost_poll.tolist(),
                peak_correction_deg=magnitudes.amax(0).tolist(),
                qualified_ticks=(correction_trace[:, :, 0] > 0).sum(0).tolist(),
                active_ticks=(magnitudes > 1e-5).sum(0).tolist(),
                final_abs_deg=magnitudes[last, torch.arange(len(last), device=last.device)].tolist(),
            )
        if args.j1_sector:
            active = np.arange(len(joints))[:, None] < np.where(elapsed.numpy() > 0, elapsed.numpy(), len(joints))
            j1_deg = np.rad2deg(joints[:, :, 0][active]) * capture["sdk_j1_sign"] + capture["sdk_j1_zero_deg"]
            report["simulated_sdk_j1_range_deg"] = [float(j1_deg.min()), float(j1_deg.max())]
        if approach is not None:
            report.update(
                start="simulated_approach", pregrasp_path=str(args.pregrasp_path.resolve()), approach=approach_summary
            )
        if arm_response:
            report["calibrated_free_feedback"] = scheduled_jaw.free_feedback_steps is not None
            reference = torch.stack(arm_reference).cpu().numpy()
            peaks = [float(np.rad2deg(abs(joints[:n or len(joints), i] - reference[:n or len(joints), i])).max())
                     for i, n in enumerate(report["steps"])]
            report["arm_response"] = arm_response
            report["arm_response_tracking"] = dict(active_samples_by_env=report["steps"],
                max_error_deg_by_env=peaks, limit_deg=math.degrees(c["arm_action_scale_rad"]))
        if jaw:
            report["jaw_preview_map"] = jaw_data
            report["native_f100_closing"] = jaw.native_closing
            report["center_pinch"] = jaw.center_pinch
            if jaw.center_pinch:
                report["pinch_center_by_env"] = centers
            report["jaw_targets_limited_in_sim"] = args.limit_jaw_targets
            report["integer_free_stroke_drive"] = (
                args.hardware_schedule and args.limit_jaw_targets and jaw.free_drive_steps is not None
            )
            report["simulated_drive_minimum_step"] = (
                int(round(bounds[0] * jaw.steps)) if args.limit_jaw_targets else None
            )
            requests = torch.stack(jaw_requests).cpu().numpy()
            outside = (requests >= 0) & ((requests < drive_range[0]) | (requests > drive_range[-1]))
            bins, counts = np.unique(requests[outside], return_counts=True)
            report["jaw_targets_outside_map"] = dict(
                episodes=int(outside.any(axis=0).sum()),
                ticks=int(outside.sum()),
                total_active_ticks=int((requests >= 0).sum()),
                policy_step_counts=dict(zip(map(str, bins), counts.tolist(), strict=True)),
            )
            if args.hardware_schedule:
                slots = np.asarray(jaw_write_slots, dtype=bool)
                contact = torch.stack([v[:, -1] for v in schedule_trace]).cpu().numpy().astype(bool)
                out_of_range = outside[slots]
                report["jaw_targets_outside_map"]["gripper_write_slots"] = dict(
                    total_active=int((requests[slots] >= 0).sum()),
                    outside=int(out_of_range.sum()),
                    outside_in_bilateral_contact=int((out_of_range & contact[slots]).sum()),
                    outside_without_bilateral_contact=int((out_of_range & ~contact[slots]).sum()),
                )
            report["initial_simulated_opening"] = initial_opening
            if args.start_jaw_sdk is not None:
                if not preview:
                    report["start"] = "specified_joints_and_jaw"
                report["proposed_initial_feedback_sdk"] = args.start_jaw_sdk
        if grasp:
            trace = torch.stack(contact_trace).cpu().numpy()
            report.update(
                start="measured_tabletop_grasp",
                grasp_source=str(args.grasp_start.resolve()),
                sdk_opening=grasp["sdk_opening"],
                initial_f100_drive_sdk=drive_sdk,
                simulated_opening=opening,
                tabletop_support_center_z_m=float(support_z),
                cube_support_z_correction_m=float(obj.init_state.pos[2] - center[2]),
                first_bilateral_step=[],
                continuous_contact_to_20mm=[],
            )
            for i, count in enumerate(report["steps"]):
                physical, contact, height = trace[: count or len(trace), i].T
                contacts = np.flatnonzero(contact)
                lifted = np.flatnonzero((height >= initial_cube_center_z + 0.02) & contact.astype(bool))
                report["first_bilateral_step"].append(int(contacts[0]) if len(contacts) else None)
                report["continuous_contact_to_20mm"].append(
                    bool(
                        len(lifted) and physical[1 : lifted[0] + 1].all() and contact[contacts[0] : lifted[0] + 1].all()
                    )
                )
        out.write_text(json.dumps(report, indent=2) + "\n")
        label = "stable holds within grip limits" if ending is not None else "stable holds"
        print(f"{report['successful']}/{args.num_envs} {label}; {out}", flush=True)
        if ending is not None and report["stable_holds_before_grip_check"] > report["successful"]:
            holds = report["stable_holds_before_grip_check"]
            print(
                f"Full grip trajectory check rejected {holds - report['successful']}/{holds} final holds.",
                flush=True,
            )
        if check_bracket and any(occluded):
            print(
                f"Marker visibility failed in {np.count_nonzero(occluded)}/{args.num_envs} environments "
                f"({sum(occluded)} frames outside the usable view).",
                flush=True,
            )
        if jaw:
            print(f"F100 targets outside the sampled SDK map: {report['jaw_targets_outside_map']}", flush=True)
        if grasp:
            print(
                f"{sum(report['continuous_contact_to_20mm'])}/{args.num_envs} maintained contact to 20 mm", flush=True
            )
        if (
            report["successful"] != args.num_envs
            or (ending is not None and any(v is None or not math.isfinite(v) or v > 0.02 + 1e-9 for v in spans))
            or (
                arm_response
                and not all(math.isfinite(v) and v <= report["arm_response_tracking"]["limit_deg"] for v in peaks)
            )
            or (pinch_hold is not None and any(t < 0 for t in report["pinch_hold"]["resume_tick"]))
            or (carry_feedback and any(t >= 0 for t in report["wrist_carry_feedback"]["first_lost_poll"]))
            or (grasp and not all(report["continuous_contact_to_20mm"]))
            or (check_bracket and any(occluded))
        ):
            raise SystemExit(1)

        if args.cad_dir is not None:
            # Kit can exit the Python process when the simulation context closes.
            from lift_wrist_clearance import trajectory_clearance

            if approach is not None:
                approach_audit = trajectory_clearance(
                    approach_q, [approach_ticks] * args.num_envs, args.table_z_m, args.cad_dir
                )
                out.with_name("approach_cad.json").write_text(json.dumps(approach_audit, indent=2) + "\n")
                if approach_audit["intersecting_frames"]:
                    raise ValueError(f"Wrist CAD intersection during approach: {approach_audit['intersecting_frames']}")
            audit = trajectory_clearance(joints, report["steps"], args.table_z_m, args.cad_dir)
            if bracket_source:
                audit["trajectory_sha256"] = hashlib.sha256(out.with_name("trajectory.npz").read_bytes()).hexdigest()
            cad_path = out.with_name("cad_gaps.json")
            cad_path.write_text(json.dumps(audit, indent=2) + "\n")
            if bracket_source:
                report["cad_sha256"] = hashlib.sha256(cad_path.read_bytes()).hexdigest()
            report["wrist_cad_passed"] = not audit["intersecting_frames"]
            out.write_text(json.dumps(report, indent=2) + "\n")
            if not report["wrist_cad_passed"]:
                print(f"Wrist CAD intersection: {audit['intersecting_frames']}", flush=True)
                raise SystemExit(1)
            print(f"Wrist CAD checked {audit['sampled_poses']} joint poses; no intersections.", flush=True)


if __name__ == "__main__":
    main()
