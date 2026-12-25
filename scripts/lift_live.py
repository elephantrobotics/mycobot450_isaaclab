"""Hybrid Lift scene: mirror measured joints and simulate the cube on this host.

This process never opens a robot socket. It sends cube/goal state to the policy
process on localhost and accepts measured robot state on a separate UDP port.
"""

import argparse
import hashlib
import json
import math
import sys
import time
import uuid
from collections import deque
from pathlib import Path

import torch

from mycobot450_isaaclab.utils.lift_policy import configure_control_timing
from mycobot450_isaaclab.utils.lift_telemetry import (
    ROBOT_PORT,
    SCENE_PORT,
    io_pause_within_target,
    validate_robot_state,
    validate_scene_state,
)
from mycobot450_isaaclab.utils.reach_telemetry import TelemetryPublisher, TelemetryReceiver


def configure_bundle_scene(cfg, contract):
    """Restore the model's task geometry before the first cube reset."""
    from mycobot450_isaaclab.tasks.lift.config.mycobot450.state_env_cfg import configure_lift_scene

    configure_lift_scene(cfg, contract.get("scene_profile", "legacy_dex"))
    home = contract["home_rad"]
    if len(home) != 6 or not all(math.isfinite(v) for v in home):
        raise ValueError("Invalid model home pose")
    cfg.scene.robot.init_state.joint_pos.update({f"joint{i + 1}": value for i, value in enumerate(home)})
    for key, destination, allowed in (
        ("goal_position_ranges_m", cfg.commands.object_pose.ranges, {"x", "y", "z"}),
        (
            "cube_reset_pose_range",
            cfg.events.reset_object_position.params["pose_range"],
            {"x", "y", "z", "roll", "pitch", "yaw"},
        ),
    ):
        ranges = contract.get(key)
        if ranges is None:
            continue  # Older v1 bundles used the task's original full ranges.
        if not set(ranges) <= allowed:
            raise ValueError(f"Unknown {key} fields")
        for axis, bounds in ranges.items():
            if len(bounds) != 2 or not all(math.isfinite(v) for v in bounds) or bounds[0] > bounds[1]:
                raise ValueError(f"Invalid {key} bounds")
            if isinstance(destination, dict):
                destination[axis] = tuple(bounds)
            else:
                setattr(destination, f"pos_{axis}", tuple(bounds))


def configure_feedback_dynamics(cfg, *, solver_position_iterations=16):
    """Prescribed real arm motion; these are virtual tracking gains, not SDK gains."""
    # The arm pose is prescribed, but F100 contacts are still simulated. Keep
    # the linkage under the same gravity as training; disabling it changes grip
    # equilibrium enough to lose the cube during a measured trajectory replay.
    cfg.scene.robot.spawn.rigid_props.disable_gravity = False
    if solver_position_iterations not in (8, 16):
        raise ValueError("Feedback position solver iterations must be 8 or 16")
    cfg.scene.robot.spawn.articulation_props.solver_position_iteration_count = solver_position_iterations
    cfg.scene.object.spawn.rigid_props.solver_position_iteration_count = solver_position_iterations
    arm = cfg.scene.robot.actuators["arm"]
    arm.stiffness, arm.damping, arm.joint_effort_limit = 100000.0, 500.0, 100000.0
    # Keep the F100's physical linkage and finite drive compliance. Its passive
    # joints must respond to contact rather than be teleported to ideal ratios.


class LiftMirror:
    def __init__(self, env, policy_hash, *, gripper_mode="measured", clock=time.monotonic):
        if env.num_envs != 1:
            raise ValueError("Hybrid Lift requires one scene")
        self.env, self.robot, self.policy_hash = env, env.scene["robot"], policy_hash
        self.solver_position_iterations = (
            env.cfg.scene.robot.spawn.articulation_props.solver_position_iteration_count
            if hasattr(env.cfg, "scene")
            else 16
        )
        self.period = getattr(env, "step_dt", 1 / 30)
        self.feedback_max_age = max(0.1, 3 * self.period)
        if gripper_mode not in ("measured", "empty_hand"):
            raise ValueError("Unknown gripper mirror mode")
        self.gripper_mode, self.clock = gripper_mode, clock
        self.arm, _ = self.robot.find_joints([f"joint{i}" for i in range(1, 7)], preserve_order=True)
        cfg = env.cfg.actions.gripper_action
        self.gripper, names = self.robot.find_joints(list(cfg.open_command_expr), preserve_order=True)
        primary = self.gripper[names.index("joint2_left_joint")]
        self.primary_gripper = primary
        self.passive_gripper = [joint for joint in self.gripper if joint != primary]
        self.open = torch.tensor([cfg.open_command_expr[name] for name in names], device=env.device)
        self.pinch = torch.tensor([cfg.close_command_expr[name] for name in names], device=env.device)
        self.latest = None
        self.physics_continuous = True
        self.gaps = 0
        self.io_pause_segments = 0
        self.full_q = self.robot.data.joint_pos.torch.clone()
        self.full_dq = torch.zeros_like(self.full_q)
        self.last_substeps = 0
        self.last_physics_timing = {}

    def _write(self, q, dq, *, target=None):
        if self.gripper_mode == "empty_hand":
            # Preserve physical finger contact; only the measured arm is imposed.
            velocity_target = dq.clone()
            velocity_target[:, self.gripper] = 0
            self.robot.write_joint_state_to_sim_index(
                position=q[:, self.arm], velocity=dq[:, self.arm], joint_ids=self.arm
            )
            self.robot.set_joint_position_target_index(target=q if target is None else target)
            self.robot.set_joint_velocity_target_index(target=velocity_target)
        else:
            q, dq = q.clone(), dq.clone()
            q[:, self.passive_gripper] = self.robot.data.joint_pos.torch[:, self.passive_gripper]
            dq[:, self.passive_gripper] = self.robot.data.joint_vel.torch[:, self.passive_gripper]
            self.robot.write_joint_state_to_sim_index(position=q, velocity=dq)
            self.robot.set_joint_position_target_index(target=q if target is None else target)
            self.robot.set_joint_velocity_target_index(target=dq)

    def apply(self, packet):
        validate_robot_state(packet)
        if packet["policy_sha256"] != self.policy_hash:
            raise ValueError("Robot and scene use different policy bundles")
        if packet.get("control_hz", 1 / self.period) != 1 / self.period:
            raise ValueError("Robot and scene control frequencies differ")
        q = self.full_q.clone()
        dq = self.full_dq.clone()
        q[:, self.arm] = q.new_tensor(packet["q_rad"])
        dq[:, self.arm] = dq.new_tensor(packet["dq_rad_s"])
        drive_opening = (
            packet.get("virtual_gripper_target", packet["opening"])
            if self.gripper_mode == "empty_hand"
            else packet["opening"]
        )
        q[:, self.gripper] = self.pinch + drive_opening * (self.open - self.pinch)
        dq[:, self.gripper] = packet["opening_velocity_s"] * (self.open - self.pinch)
        limits = self.robot.data.joint_pos_limits.torch
        if ((q < limits[..., 0] - 1e-5) | (q > limits[..., 1] + 1e-5)).any():
            raise ValueError("Measured joints exceed the display articulation's limits")
        dt = 0.0
        if self.latest is None and packet["seq"] != 0:
            self.physics_continuous = False
            self.gaps += 1
        if self.latest is not None and packet["run_id"] != self.latest["run_id"]:
            self.physics_continuous = False
            self.gaps += 1
        if self.latest is not None and packet["run_id"] == self.latest["run_id"]:
            dt = packet["monotonic_s"] - self.latest["monotonic_s"]
            terminal = packet["state"] in ("stopped", "fault")
            if dt < 0 or (dt == 0 and not terminal):
                raise ValueError("Non-increasing robot feedback time")
            if terminal:
                # End measured replay here; the session resumes wall-clock
                # physics from this final pose without inventing stop feedback.
                dt = 0
            elif packet["seq"] != self.latest["seq"] + 1:
                # Continue showing actual feedback, but never resume the virtual
                # contact history after a missing sequence.
                self.physics_continuous = False
                self.gaps += 1
                dt = 0
            elif packet.get("io_pause", False) or dt > self.feedback_max_age:
                if packet.get("io_pause", False) and io_pause_within_target(
                    self.full_q[0, self.arm].tolist(),
                    q[0, self.arm].tolist(),
                    packet["target_rad"] if packet["sent"] else None,
                    dt,
                    previous_velocity=self.latest["dq_rad_s"],
                    period=self.period,
                ):
                    # A bounded synchronous SDK pause supplies measured endpoints,
                    # not intermediate measurements. Interpolate only within the
                    # active acknowledged target, and report this modeled segment.
                    if self.physics_continuous:
                        self.io_pause_segments += 1
                else:
                    self.physics_continuous = False
                    self.gaps += 1
                    dt = 0
        if packet.get("start_stream", False):
            if (
                self.latest is None
                or self.latest["run_id"] != packet["run_id"]
                or self.latest["seq"] != 0
                or packet["seq"] != 1
                or self.latest["sent"]
                or packet["sent"]
                or (q[:, self.arm] - self.full_q[:, self.arm]).abs().max() > 0.001
                or abs(packet["opening"] - self.latest["opening"]) > 0.02
            ):
                raise ValueError("Stream initialization requires stationary, command-free startup feedback")
            # Both startup samples precede any policy command. Rebase the clock
            # after the handshake instead of simulating its communication wait.
            dt = 0
        # Advance the virtual cube over the measured motion segment. The final
        # rendered robot pose is always the actual newest feedback, not the target.
        steps = max(1, round(dt / self.env.physics_dt)) if dt and self.physics_continuous else 0
        self.last_substeps = steps
        previous = self.full_q.clone()
        stages = dict(joint_write_ms=0.0, scene_write_ms=0.0, physics_step_ms=0.0, scene_update_ms=0.0)
        for index in range(steps):
            # Integrate from the substep's start, not from its future end pose.
            # Writing the end pose plus measured velocity advances twice and
            # then snaps backward at the final feedback write, disturbing contact.
            pose = torch.lerp(previous, q, index / steps)
            target = torch.lerp(previous, q, (index + 1) / steps)
            if self.gripper_mode == "empty_hand":
                # This packet carries the command issued after the preceding
                # feedback sample. Hold it across that measured motion segment;
                # interpolating commands would add an extra control-period lag.
                pose[:, self.gripper] = q[:, self.gripper]
                target[:, self.gripper] = q[:, self.gripper]
            stamp = time.perf_counter()
            self._write(pose, dq, target=target)
            written = time.perf_counter()
            self.env.scene.write_data_to_sim()
            flushed = time.perf_counter()
            self.env.sim.step(render=False)
            advanced = time.perf_counter()
            self.env.scene.update(self.env.physics_dt)
            updated = time.perf_counter()
            for key, duration in zip(
                stages, (written - stamp, flushed - written, advanced - flushed, updated - advanced), strict=True
            ):
                stages[key] += duration * 1000
        self.full_q, self.full_dq = q, dq
        self._write(q, dq)
        # Publish Fabric transforms at render time, not again for every feedback.
        self.env.sim.physics_manager.update_kinematics()
        if dt:
            self.env.command_manager.compute(dt=dt)
        self.latest = packet
        self.last_physics_timing = stages

    def advance_held(self, steps):
        """Keep the last measured arm pose while gravity and contact continue."""
        velocity = torch.zeros_like(self.full_dq)
        stages = dict(joint_write_ms=0.0, scene_write_ms=0.0, physics_step_ms=0.0, scene_update_ms=0.0)
        for _ in range(steps):
            stamp = time.perf_counter()
            self._write(self.full_q, velocity)
            written = time.perf_counter()
            self.env.scene.write_data_to_sim()
            flushed = time.perf_counter()
            self.env.sim.step(render=False)
            advanced = time.perf_counter()
            self.env.scene.update(self.env.physics_dt)
            updated = time.perf_counter()
            for key, duration in zip(
                stages, (written - stamp, flushed - written, advanced - flushed, updated - advanced), strict=True
            ):
                stages[key] += duration * 1000
        self._write(self.full_q, velocity)
        self.env.sim.physics_manager.update_kinematics()
        self.last_substeps, self.last_physics_timing = steps, stages

    def scene_state(self, run_id, seq):
        from isaaclab.utils.math import quat_apply_inverse, subtract_frame_transforms

        if (
            not torch.isfinite(self.robot.data.joint_pos.torch).all()
            or not torch.isfinite(self.robot.data.joint_vel.torch).all()
        ):
            self.physics_continuous = False
            raise RuntimeError("Non-finite virtual articulation state; contact history is invalid")
        root = self.robot.data.root_pose_w.torch
        cube = self.env.scene["object"]
        pos, quat = subtract_frame_transforms(
            root[:, :3], root[:, 3:], cube.data.root_pos_w.torch, cube.data.root_quat_w.torch
        )
        quat = torch.where(quat[:, 3:] < 0, -quat, quat)
        now = self.clock()
        fresh = self.latest is not None and 0 <= now - self.latest["monotonic_s"] <= self.feedback_max_age
        terminal = self.latest is not None and self.latest["state"] in ("stopped", "fault")
        return {
            "schema": 1,
            "type": "lift_scene_state",
            "run_id": run_id,
            "seq": seq,
            "monotonic_s": now,
            "state": "fault"
            if not self.physics_continuous
            else self.latest["state"]
            if fresh or terminal
            else "read_only",
            "physics_continuous": self.physics_continuous,
            "frame": "base_link",
            "policy_sha256": self.policy_hash,
            "control_hz": 1 / self.period,
            "solver_position_iterations": self.solver_position_iterations,
            "physics_device": str(self.env.device),
            "cube_position_m": pos[0].tolist(),
            "cube_quaternion_xyzw": quat[0].tolist(),
            "cube_velocity_m_s": quat_apply_inverse(root[:, 3:], cube.data.root_lin_vel_w.torch)[0].tolist(),
            "goal_position_m": self.env.command_manager.get_command("object_pose")[0, :3].tolist(),
            "mirrored_q_rad": self.robot.data.joint_pos.torch[0, self.arm].tolist(),
            "gripper_mode": self.gripper_mode,
            "measured_opening": self.latest["opening"] if self.latest else None,
            "virtual_opening": float(
                ((-self.robot.data.joint_pos.torch[0, self.primary_gripper] - 0.28) / 0.732).clamp(0, 1)
            ),
            "robot_run_id": self.latest["run_id"] if self.latest else None,
            "robot_seq": self.latest["seq"] if self.latest else -1,
            "robot_sample_s": self.latest["monotonic_s"] if self.latest else 0.0,
        }


class LiftSceneSession:
    """Explicit home/reset transitions around independent policy episodes.

    Outside policy replay, gravity/contact continue at the last measured pose.
    Only a reset at the measured home/open pose authorizes a fresh policy run.
    """

    def __init__(self, mirror, home, *, reset_env, settle_steps=30):
        self.mirror, self.home, self.reset_env = mirror, list(home), reset_env
        self.settle_steps = settle_steps
        self.phase = "idle"
        self.scene_reset_id = None
        self.episode_reset_count = 0
        self.reset_records = deque(maxlen=128)
        self.previous_gaps = self.previous_io_pauses = 0
        self.transition_run_id = None
        self.display_time = mirror.clock()

    def advance_display(self):
        """Advance only outside policy replay; never refresh robot timestamps."""
        now = self.mirror.clock()
        if self.phase == "policy":
            self.display_time = None
            return 0
        if self.display_time is None:
            self.display_time = now
        steps = max(0, math.floor((now - self.display_time) / self.mirror.env.physics_dt + 1e-9))
        if steps:
            self.display_time += steps * self.mirror.env.physics_dt
            self.mirror.advance_held(steps)
        return steps

    @property
    def gaps(self):
        return self.previous_gaps + self.mirror.gaps

    @property
    def io_pause_segments(self):
        return self.previous_io_pauses + self.mirror.io_pause_segments

    def _display_feedback(self, packet):
        mirror = self.mirror
        q, dq = mirror.full_q.clone(), mirror.full_dq.clone()
        q[:, mirror.arm] = q.new_tensor(packet["q_rad"])
        dq[:, mirror.arm] = dq.new_tensor(packet["dq_rad_s"])
        q[:, mirror.gripper] = mirror.pinch + packet["opening"] * (mirror.open - mirror.pinch)
        dq[:, mirror.gripper] = packet["opening_velocity_s"] * (mirror.open - mirror.pinch)
        limits = mirror.robot.data.joint_pos_limits.torch
        if ((q < limits[..., 0] - 1e-5) | (q > limits[..., 1] + 1e-5)).any():
            raise ValueError("Transition feedback exceeds articulation limits")
        # The real arm pose is imposed; virtual fingers retain physical contact
        # as their drive opens, so releasing the cube does not teleport it.
        mirror._write(q, dq)
        mirror.full_q, mirror.full_dq, mirror.latest = q, dq, packet
        mirror.last_substeps, mirror.last_physics_timing = 0, {}
        mirror.env.sim.forward()

    def _check_transition(self, packet):
        if self.phase not in ("idle", "stopped", "homing", "ready") or not self.mirror.physics_continuous:
            raise ValueError("Scene transition requires a stopped policy episode")
        if self.phase in ("homing", "ready"):
            if packet["run_id"] != self.transition_run_id:
                raise ValueError("Homing/reset session changed before policy restart")
            last = self.mirror.latest
            if last is not None and (packet["seq"] <= last["seq"] or packet["monotonic_s"] <= last["monotonic_s"]):
                raise ValueError("Non-increasing transition feedback")
        else:
            if packet["seq"] != 0:
                raise ValueError("A homing/reset session must begin at sequence zero")
            self.transition_run_id = packet["run_id"]

    def apply(self, packet):
        validate_robot_state(packet)
        mirror = self.mirror
        if packet["policy_sha256"] != mirror.policy_hash:
            raise ValueError("Robot and scene use different policy bundles")
        if packet.get("control_hz", 1 / mirror.period) != 1 / mirror.period:
            raise ValueError("Robot and scene control frequencies differ")
        reset_id = packet.get("scene_reset_id")
        if reset_id is not None or packet.get("homing", False):
            self._check_transition(packet)
            if reset_id is not None:
                if (
                    max(abs(q - home) for q, home in zip(packet["q_rad"], self.home, strict=True)) > 0.0025
                    or abs(packet["opening"] - 1.0) > 1e-6
                    or any(abs(v) > 1e-6 for v in packet["dq_rad_s"])
                    or abs(packet["opening_velocity_s"]) > 1e-6
                ):
                    raise ValueError("Scene reset requires measured stationary home and fully open F100")
                if reset_id != self.scene_reset_id:
                    self.previous_gaps += mirror.gaps
                    self.previous_io_pauses += mirror.io_pause_segments
                    self.reset_env()  # No seed: advance the existing random stream.
                    self.mirror = LiftMirror(
                        mirror.env, mirror.policy_hash, gripper_mode=mirror.gripper_mode, clock=mirror.clock
                    )
                    mirror = self.mirror
                    self._display_feedback(packet)
                    for _ in range(self.settle_steps):
                        mirror._write(mirror.full_q, mirror.full_dq)
                        mirror.env.scene.write_data_to_sim()
                        mirror.env.sim.step(render=False)
                        mirror.env.scene.update(mirror.env.physics_dt)
                    self._display_feedback(packet)
                    self.display_time = mirror.clock()
                    self.scene_reset_id = reset_id
                    self.episode_reset_count += 1
                    sampled = mirror.scene_state("reset-record", 0)
                    self.reset_records.append(
                        dict(
                            reset_id=reset_id,
                            cube_position_m=sampled["cube_position_m"],
                            goal_position_m=sampled["goal_position_m"],
                        )
                    )
                else:
                    self._display_feedback(packet)
                self.phase = "ready"
            else:
                if self.phase == "ready":
                    raise ValueError("Homing cannot resume after scene reset acknowledgement")
                self._display_feedback(packet)
                self.phase = "homing"
            return
        if (
            self.phase in ("homing", "ready")
            and packet["state"] in ("stopped", "fault")
            and packet["run_id"] == self.transition_run_id
        ):
            self._display_feedback(packet)
            self.phase = packet["state"]
            return
        if self.phase == "homing":
            raise ValueError("Policy cannot start until scene reset is acknowledged")
        if self.phase == "ready":
            if (
                packet["seq"] != 0
                or packet["run_id"] == self.transition_run_id
                or packet["sent"]
                or packet["state"] != "read_only"
            ):
                raise ValueError("Reset authorizes one new command-free policy session at sequence zero")
            mirror.latest = None
            self.phase = "policy"
        elif self.phase == "idle":
            self.phase = "policy"
        elif self.phase == "policy" and mirror.latest is not None and packet["run_id"] != mirror.latest["run_id"]:
            raise ValueError("Policy session changed without an acknowledged scene reset")
        elif self.phase in ("stopped", "fault"):
            # Permit repeated terminal updates, but never a fresh policy without reset.
            if packet["state"] not in ("stopped", "fault") or packet["run_id"] != mirror.latest["run_id"]:
                raise ValueError("A stopped policy requires homing and scene reset before restart")
        mirror.apply(packet)
        if packet["state"] in ("stopped", "fault"):
            if self.phase == "policy":
                self.display_time = mirror.clock()
            self.phase = packet["state"]

    def scene_state(self, run_id, seq):
        packet = self.mirror.scene_state(run_id, seq)
        packet["scene_reset_id"] = self.scene_reset_id
        packet["session_phase"] = self.phase
        return packet


def mirror_feedback(
    session, receiver, publisher, metrics, *, run_id, frames=0, render_hz=30.0, clock=time.monotonic, sleep=time.sleep
):
    """Replay every measured segment promptly; render on an independent clock."""
    if frames < 0 or not math.isfinite(render_hz) or not 0 < render_hz <= 30:
        raise ValueError("Invalid viewer frame limit or render frequency")
    sim = session.mirror.env.sim
    period = session.mirror.period
    metrics.update(
        frames=0,
        rendered_frames=0,
        feedback_updates=0,
        loop_ms_max=0.0,
        loop_ms_first_10=[],
        active_rendered_frames=0,
        stale_rendered_frames=0,
        active_render_feedback_age_max_ms=0.0,
    )
    frame_timings = deque(maxlen=3000)
    next_render = clock()
    last_status = None
    history_batch_limit = math.ceil(0.75 / period) + 2
    try:
        while sim.is_running() and (not frames or metrics["rendered_frames"] < frames):
            started = clock()
            packets = receiver.poll_batch(max_packets=history_batch_limit)
            if not packets and started < next_render:
                # Do not wait a full policy period for newly arriving feedback.
                sleep(min(0.005, next_render - started))
                continue
            substeps = 0
            physics_timing = {}
            for packet in packets:
                session.apply(packet)
                mirror = session.mirror
                metrics["feedback_updates"] += 1
                substeps += mirror.last_substeps
                for key, value in mirror.last_physics_timing.items():
                    physics_timing[key] = physics_timing.get(key, 0.0) + value
            display_steps = session.advance_display()
            if display_steps:
                substeps += display_steps
                for key, value in session.mirror.last_physics_timing.items():
                    physics_timing[key] = physics_timing.get(key, 0.0) + value
            mirror = session.mirror
            applied = clock()
            catching_up = bool(packets) and (
                len(packets) > 1
                or (packets[-1]["state"] not in ("stopped", "fault") and applied - packets[-1]["monotonic_s"] > period)
            )
            scene_packet = session.scene_state(run_id, metrics["frames"])
            sampled = clock()
            publisher.publish(scene_packet)
            published = clock()
            if scene_packet["state"] != last_status:
                last_status = scene_packet["state"]
                print(f"[Lift scene] {last_status}; continuous cube physics={mirror.physics_continuous}", flush=True)
            render_due = clock() >= next_render
            if render_due:
                # Never starve the viewport while replay catches up. Display only
                # the newest applied measurement; its age is recorded below.
                sim.render()
                metrics["rendered_frames"] += 1
                now = clock()
                next_render += (math.floor(max(0.0, now - next_render) * render_hz) + 1) / render_hz
            rendered = clock()
            if render_due and mirror.latest is not None and mirror.latest["state"] not in ("stopped", "fault"):
                age = rendered - mirror.latest["monotonic_s"]
                if not math.isfinite(age) or age < 0:
                    raise ValueError("Invalid rendered feedback age")
                metrics["active_rendered_frames"] += 1
                metrics["stale_rendered_frames"] += int(age > mirror.feedback_max_age)
                metrics["active_render_feedback_age_max_ms"] = max(
                    metrics["active_render_feedback_age_max_ms"], age * 1000
                )
            # Keep the bounded diagnostic history after a stopped/faulted viewer
            # remains open; idle frames must not evict the actual motion timings.
            if (
                mirror.latest is not None
                and mirror.latest["state"] not in ("stopped", "fault")
                and 0 <= rendered - mirror.latest["monotonic_s"] <= mirror.feedback_max_age
            ):
                frame_timings.append(
                    dict(
                        frame=metrics["frames"],
                        robot_seq=scene_packet["robot_seq"],
                        feedback_batch_size=len(packets),
                        catching_up=catching_up,
                        substeps=substeps,
                        physics=physics_timing,
                        apply_ms=(applied - started) * 1000,
                        state_ms=(sampled - applied) * 1000,
                        publish_ms=(published - sampled) * 1000,
                        render_ms=(rendered - published) * 1000,
                        rendered=render_due,
                        rendered_feedback_age_ms=(rendered - mirror.latest["monotonic_s"]) * 1000
                        if render_due and mirror.latest is not None
                        else None,
                        robot_state=mirror.latest["state"] if mirror.latest else None,
                    )
                )
            metrics["frames"] += 1
            elapsed_ms = (clock() - started) * 1000
            if len(metrics["loop_ms_first_10"]) < 10:
                metrics["loop_ms_first_10"].append(elapsed_ms)
            metrics["loop_ms_max"] = max(metrics["loop_ms_max"], elapsed_ms)
    except KeyboardInterrupt:
        pass
    finally:
        metrics["frame_timings"] = list(frame_timings)
        metrics["frame_timings_scope"] = "fresh_nonterminal_feedback"


def main():
    import gymnasium as gym

    from isaaclab.app import add_launcher_args, launch_simulation

    from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

    import mycobot450_isaaclab.tasks  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--robot-port", type=int, default=ROBOT_PORT)
    parser.add_argument("--scene-port", type=int, default=SCENE_PORT)
    parser.add_argument("--frames", type=int, default=0, help="Render frames; 0 runs until the viewer closes")
    parser.add_argument("--control-hz", type=int, choices=(15, 30), help="Feedback cadence; default follows the bundle")
    parser.add_argument("--seed", type=int, default=2027, help="Reproducible cube and target sampling")
    parser.add_argument("--render-hz", type=float, default=30.0, help="Viewport refresh rate, separate from control")
    parser.add_argument(
        "--solver-iterations",
        type=int,
        choices=(8, 16),
        default=16,
        help="Position solver iterations; 16 preserves training contact settings",
    )
    parser.add_argument(
        "--fabric",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use PhysX Fabric instead of per-substep USD state writes",
    )
    parser.add_argument("--gripper-mode", choices=("measured", "empty_hand"), default="measured")
    parser.add_argument("--report", type=Path, required=True)
    add_launcher_args(parser)
    parser.set_defaults(visualizer=["kit"])
    args, overrides = setup_preset_cli(parser)
    if any(item != "physics=isaacsim_physx" for item in overrides) or args.frames < 0 or args.report.exists():
        parser.error("Use a new report path, nonnegative frames, and no task overrides")
    if not math.isfinite(args.render_hz) or not 0 < args.render_hz <= 30:
        parser.error("--render-hz must be in (0, 30]")
    sys.argv = [sys.argv[0], *overrides]
    contract = json.loads((args.bundle / "contract.json").read_text())
    if (
        contract.get("interface") != "lift_state_v1"
        or hashlib.sha256((args.bundle / "policy.pt").read_bytes()).hexdigest() != contract["policy_sha256"]
    ):
        raise ValueError("Invalid Lift model bundle")
    torch.set_num_threads(1)
    cfg, _ = resolve_task_config("Mycobot450Isaaclab-Lift-State", "rsl_rl_cfg_entry_point")
    configure_bundle_scene(cfg, contract)
    period = configure_control_timing(cfg, contract, args.control_hz)
    # A live grasp holds its sampled target. A timer must not silently move the
    # target while a slower physical arm is still completing the same grasp.
    cfg.commands.object_pose.resampling_time_range = (1e9, 1e9)
    cfg.seed = args.seed
    configure_feedback_dynamics(cfg, solver_position_iterations=args.solver_iterations)
    cfg.scene.num_envs = 1
    cfg.sim.use_fabric = args.fabric
    # Live inference uses cube state, not training reward/contact sensors. Keep
    # physical collision response but avoid collecting unused contact reports.
    cfg.scene.robot.spawn.activate_contact_sensors = False
    cfg.scene.left_cube_contact = cfg.scene.right_cube_contact = None
    cfg.commands.object_pose.debug_vis = True
    cfg.ui_window_class_type = None
    cfg.actions.arm_action.scale = contract["arm_action_scale_rad"]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with (
        launch_simulation(cfg, args),
        # This window retains measured history for physics replay only. The
        # mirror and controller still require fresh <=3-period observations.
        TelemetryReceiver(args.robot_port, max_age_s=0.75, validator=validate_robot_state) as receiver,
        TelemetryPublisher(args.scene_port, validator=validate_scene_state) as publisher,
    ):
        import carb.settings

        settings = carb.settings.get_settings()
        render_runtime = {
            key: settings.get(key)
            for key in (
                "/app/runLoops/main/rateLimitEnabled",
                "/app/runLoops/main/rateLimitFrequency",
                "/app/runLoops/rendering_0/rateLimitEnabled",
                "/app/runLoops/rendering_0/rateLimitFrequency",
                "/persistent/physics/numThreads",
                "/defaults/persistent/physics/numThreads",
            )
        }
        print(json.dumps({"event": "lift_render_runtime", **render_runtime}), flush=True)
        env = gym.make("Mycobot450Isaaclab-Lift-State", cfg=cfg)
        env.reset()
        # mirror_feedback owns the render clock; Kit must not sleep after each render.
        original_rate_limits = {}
        for loop in ("main", "rendering_0"):
            key = f"/app/runLoops/{loop}/rateLimitEnabled"
            original_rate_limits[key] = settings.get_as_bool(key)
            settings.set_bool(key, False)
            render_runtime[key] = settings.get_as_bool(key)
        render_runtime["rate_limits_before_mirror"] = original_rate_limits
        u = env.unwrapped
        mirror = LiftMirror(u, contract["policy_sha256"], gripper_mode=args.gripper_mode)
        for _ in range(30):
            mirror._write(mirror.full_q, mirror.full_dq)
            u.scene.write_data_to_sim()
            u.sim.step(render=False)
            u.scene.update(u.physics_dt)
        mirror._write(mirror.full_q, mirror.full_dq)
        u.sim.forward()
        # Warm the complete feedback path (including lazy GPU/renderer setup)
        # before advertising readiness to a timed controller. These are local
        # setup poses, never presented as measured robot feedback.
        for index in range(10):
            mirror.apply(
                dict(
                    schema=1,
                    type="lift_robot_state",
                    run_id="scene-warmup",
                    seq=index,
                    monotonic_s=index * period,
                    state="read_only",
                    frame="base_link",
                    policy_sha256=contract["policy_sha256"],
                    q_rad=mirror.full_q[0, mirror.arm].tolist(),
                    dq_rad_s=[0.0] * 6,
                    target_rad=mirror.full_q[0, mirror.arm].tolist(),
                    opening=1.0,
                    opening_velocity_s=0.0,
                    sent=False,
                )
            )
            mirror.scene_state("scene-warmup", index)
            u.sim.render()
        mirror.latest = None
        viewport = None
        if u.sim.has_gui:
            from omni.kit.viewport.utility import get_active_viewport

            viewport = get_active_viewport()
        original_resolution = tuple(viewport.resolution) if viewport else None
        if viewport:
            # Preview pixels are not policy observations; reserve GPU time for contact replay.
            viewport.resolution = (960, 540)
        render_runtime["viewport_resolution_before_mirror"] = original_resolution
        render_runtime["viewport_resolution"] = list(viewport.resolution) if viewport else None
        session = LiftSceneSession(mirror, contract["home_rad"], reset_env=env.reset)
        run_id = uuid.uuid4().hex
        metrics = {}
        try:
            mirror_feedback(
                session, receiver, publisher, metrics, run_id=run_id, frames=args.frames, render_hz=args.render_hz
            )
        finally:
            mirror = session.mirror
            render_runtime["viewport_resolution"] = list(viewport.resolution) if viewport else None
            for key in original_rate_limits:
                render_runtime[key] = settings.get_as_bool(key)
            result = {
                **metrics,
                "control_hz": 1 / period,
                "use_fabric": cfg.sim.use_fabric,
                "physics_device": str(u.device),
                "solver_position_iterations": args.solver_iterations,
                "render_hz": args.render_hz,
                "render_runtime": render_runtime,
                "feedback_history_window_s": 0.75,
                "robot_commands_sent": 0,
                "gripper_mode": mirror.gripper_mode,
                "physics_continuous": mirror.physics_continuous,
                "feedback_gaps": session.gaps,
                "io_pause_segments": session.io_pause_segments,
                "episode_reset_count": session.episode_reset_count,
                "reset_records": list(session.reset_records),
                "last_robot_run_id": mirror.latest["run_id"] if mirror.latest else None,
                "joint_buffer_q_rad": u.scene["robot"].data.joint_pos.torch[0, mirror.arm].tolist(),
                "last_measured_q_rad": mirror.latest["q_rad"] if mirror.latest else None,
                "physics_link_poses_xyz_xyzw": dict(
                    zip(
                        mirror.robot.backend_body_names,
                        mirror.robot.root_view.get_link_transforms().numpy()[0].tolist(),
                        strict=True,
                    )
                ),
            }
            with args.report.open("x") as stream:
                json.dump(result, stream, indent=2)
            for key, value in original_rate_limits.items():
                settings.set_bool(key, value)
            if viewport:
                viewport.resolution = original_resolution
            env.close()


if __name__ == "__main__":
    main()
