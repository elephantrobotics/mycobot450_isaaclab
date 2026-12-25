"""Train, export, and evaluate the camera-free Lift actor; collect physical IK demonstrations."""

import argparse
import copy
import hashlib
import json
import math
import signal
import sys
import time
from collections import deque
from contextlib import contextmanager
from itertools import count
from pathlib import Path
from threading import Event

import gymnasium as gym
import torch
from rsl_rl.modules.normalization import EmpiricalNormalization

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils.io import dump_yaml

from isaaclab_rl.rsl_rl import (
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)

from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import mycobot450_isaaclab.tasks  # noqa: F401
from mycobot450_isaaclab.tasks.lift.config.mycobot450.pure_ppo_env_cfg import configure_stage
from mycobot450_isaaclab.tasks.lift.config.mycobot450.state_env_cfg import configure_lift_scene
from mycobot450_isaaclab.tasks.lift.mdp.pure_ppo import geometry, progress
from mycobot450_isaaclab.utils.lift_actor import LiftPhaseActor, install_phase_actor
from mycobot450_isaaclab.utils.lift_policy import (
    OBSERVATION_FIELDS,
    LiftExport,
    LiftFeatureLayer,
    LiftPhasePolicy,
    LiftPolicy,
    canonical_cube_features,
    configure_control_timing,
)

TASK = "Mycobot450Isaaclab-Lift-State"


@contextmanager
def playback_interrupt(enabled):
    """Finish the current step on Ctrl+C so statistics and simulation close cleanly."""
    stop = Event()
    previous = None
    if enabled:
        previous = signal.signal(signal.SIGINT, lambda *_: stop.set())
    try:
        yield stop
    finally:
        if enabled:
            signal.signal(signal.SIGINT, previous)


def check_feature_geometry(observations, sensor_local, just_reset):
    # Same-step autoreset writes new joint/cube states before PhysX refreshes
    # the FrameTransformer's body poses. Those sensor rows still describe the
    # terminal pose; the actor's analytic FK already describes the new state.
    # Compare every continuing environment, including all no-reset hold runs.
    continuing = ~just_reset.bool()
    torch.testing.assert_close(observations[continuing, 34:37], sensor_local[continuing], atol=1e-3, rtol=1e-3)


class CubeSignNormalizer(EmpiricalNormalization):
    """Learn and apply statistics on the same antipodal-invariant cube representation."""

    def __init__(self, shape, eps=1e-2, until=None, *, ignore_arm_dynamics=False, grasp_actor=False):
        super().__init__(shape, eps, until)
        self.ignore_arm_dynamics = ignore_arm_dynamics
        self.grasp_actor = grasp_actor

    def transform(self, features: torch.Tensor) -> torch.Tensor:
        result = canonical_cube_features(features)
        if self.ignore_arm_dynamics:
            result[:, 6:12] = 0
            result[:, 27:33] = 0
        if self.grasp_actor:
            result[:, 24:27] = 0
            result[:, 37:40] = 0
        return result

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return (self.transform(features) - self._mean) / (self._std + self.eps)

    @torch.jit.unused
    def update(self, features):
        super().update(self.transform(features))


def load_demonstrations(
    dataset_paths,
    action_scale,
    gripper_cfg,
    device,
    *,
    velocity_mode="instantaneous",
    arm_compensation=False,
    scene_profile=None,
):
    """Load successful trajectories, preserving action semantics across bundle versions."""
    rows = []
    for dataset_path in dataset_paths:
        data = torch.load(dataset_path, map_location="cpu", weights_only=True)
        if data.get("interface") != "lift_state_v1" or not data.get("trajectories"):
            raise ValueError("Expected successful Lift state demonstrations")
        if scene_profile is not None and data.get("scene_profile", "legacy_dex") != scene_profile:
            raise ValueError("Demonstration scene differs; collect demonstrations in the selected scene")
        if data.get("gripper_feedback_steps", 0) != getattr(gripper_cfg, "feedback_steps", 0):
            raise ValueError("Demonstration SDK resolution differs; collect matching physical trajectories")
        if data.get("simulated_arm_gravity_compensation", False) != arm_compensation:
            raise ValueError("Demonstration arm compensation semantics differ; collect matching physical trajectories")
        source_velocity = data.get("arm_velocity_estimator", "instantaneous")
        if velocity_mode == "instantaneous" and source_velocity != velocity_mode:
            raise ValueError("Cannot reconstruct instantaneous velocities from finite-difference demonstrations")
        if data.get("f100_mimic_damping_ratio", 0.005) != 0.005 or data.get("diagnostic_physics", False):
            raise ValueError("Diagnostic physics demonstrations cannot train the standard Lift task")
        source_scale = data.get("arm_action_scale_rad", 0.02)  # Original v1 demonstrations used 0.02 rad.
        if not 0 < source_scale <= 0.05:
            raise ValueError("Invalid demonstration action scale")
        source_kind = data.get("gripper_action_type", "absolute_opening")
        if source_kind not in ("absolute_opening", "relative_opening"):
            raise ValueError("Invalid demonstration gripper action")
        source_relative = source_kind == "relative_opening"
        source_delta = data.get("gripper_opening_delta", 0.02)
        if not 0 < source_delta <= 0.05:
            raise ValueError("Invalid demonstration gripper delta")
        for trajectory in data["trajectories"]:
            previous_opening = None
            previous_q = None
            for x, y in trajectory:
                physical_state = x.clone()
                if velocity_mode == "finite_difference":
                    period = data.get("policy_dt_s", 1 / 30)
                    if not math.isfinite(period) or period <= 0:
                        raise ValueError("Invalid demonstration period")
                    physical_state[6:12] = 0 if previous_q is None else (x[:6] - previous_q) / period
                previous_q = x[:6]
                physical_state[27:33] *= source_scale / action_scale
                label = y.clone()
                label[:6] *= source_scale / action_scale
                if source_relative != gripper_cfg.relative or source_delta != gripper_cfg.opening_delta:
                    target_opening = x[12] + source_delta * y[-1] if source_relative else (y[-1] + 1) / 2
                    label[-1] = (
                        ((target_opening - x[12]) / gripper_cfg.opening_delta).clamp(-1, 1)
                        if gripper_cfg.relative
                        else 2 * target_opening.clamp(0, 1) - 1
                    )
                    if previous_opening is None:
                        physical_state[33] = 0
                    else:
                        prior_target = previous_opening + source_delta * x[33] if source_relative else (x[33] + 1) / 2
                        physical_state[33] = (
                            ((prior_target - previous_opening) / gripper_cfg.opening_delta).clamp(-1, 1)
                            if gripper_cfg.relative
                            else 2 * prior_target.clamp(0, 1) - 1
                        )
                previous_opening = x[12]
                rows.append((physical_state, label))
    x = torch.stack([row[0] for row in rows]).to(device)
    y = torch.stack([row[1] for row in rows]).to(device)
    if x.shape[1] != 34 or y.shape != (len(x), 7) or not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("Invalid demonstration tensors")
    if y.abs().max() > 1:
        raise ValueError("Expert actions must use the bounded task interface")
    return x, y


def balanced_stage_weights(x, features):
    distance = features[:, 34:37].norm(dim=-1)
    goal_error = features[:, 37:40].norm(dim=-1)
    phase = torch.where(
        x[:, 16] > 0.06, 3 + (goal_error < 0.03).long(), torch.where(x[:, 12] < 0.9, 2, (distance < 0.08).long())
    )
    counts = torch.bincount(phase, minlength=5).clamp(min=1)
    return 1 / counts[phase].float(), counts


def refresh_actor_normalization(actor, features):
    """Expand input statistics without changing the pretrained actor's function."""
    normalizer = actor.obs_normalizer
    if isinstance(normalizer, CubeSignNormalizer):
        features = normalizer.transform(features)
    first = actor.mlp[0]
    if not isinstance(first, torch.nn.Linear):
        raise TypeError("Normalization refresh requires the Lift MLP actor")
    with torch.no_grad():
        old_mean = normalizer._mean.clone()
        old_scale = normalizer._std.clone() + normalizer.eps
        mean = features.mean(0, keepdim=True)
        var = features.var(0, unbiased=False, keepdim=True)
        std = var.sqrt()
        weight = first.weight.clone()
        first.weight.mul_((std + normalizer.eps) / old_scale)
        first.bias.add_(weight @ ((mean - old_mean) / old_scale).squeeze(0))
        normalizer._mean.copy_(mean)
        normalizer._var.copy_(var)
        normalizer._std.copy_(std)
        normalizer.count.fill_(len(features))


def warmstart(
    runner,
    dataset_paths,
    epochs,
    action_scale,
    gripper_cfg,
    *,
    randomize_arm_history=False,
    refresh_normalizer=False,
    velocity_mode="instantaneous",
    arm_compensation=False,
    grasp_actor=False,
    scene_profile=None,
):
    """Initialize only the actor from complete successful, physically collected episodes."""
    from tensordict import TensorDict

    x, y = load_demonstrations(
        dataset_paths,
        action_scale,
        gripper_cfg,
        runner.device,
        velocity_mode=velocity_mode,
        arm_compensation=arm_compensation,
        scene_profile=scene_profile,
    )
    features = LiftFeatureLayer().to(runner.device)
    obs = TensorDict({"policy": features(x)}, batch_size=[len(x)])
    weights, counts = balanced_stage_weights(x, obs["policy"])
    print(f"BC stage sample counts={counts.tolist()}", flush=True)
    actor = runner.alg.actor
    if refresh_normalizer:
        refresh_actor_normalization(actor, obs["policy"])
    else:
        actor.update_normalization(obs)
    actor.train()
    optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)
    loss_weight = x.new_tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 if gripper_cfg.relative else 3.0])
    for epoch in range(epochs):
        order = torch.multinomial(weights, len(x), replacement=True)
        # Compute noisy FK for the whole dataset once per epoch. Per-minibatch
        # FK launches dominate this small actor's training time on the GPU.
        noisy_x = x.clone()
        noisy_x[:, 27:34] += torch.randn_like(noisy_x[:, 27:34]) * 0.05
        if randomize_arm_history:
            noisy_x[:, 27:33] = 2 * torch.rand_like(noisy_x[:, 27:33]) - 1
        noisy_x[:, :6] += torch.randn_like(noisy_x[:, :6]) * 0.002
        epoch_features = features(noisy_x)
        for ids in order.split(256):
            batch = TensorDict({"policy": epoch_features[ids]}, batch_size=[len(ids)])
            error = actor(batch) - y[ids]
            squared = (error * loss_weight).square()
            if grasp_actor:
                arm_mask = (x[ids, 16] < 0.12).float()
                loss = (squared[:, :6].mean(-1) * arm_mask).sum() / arm_mask.sum().clamp(min=1)
                loss = loss + squared[:, 6].mean()
            else:
                loss = squared.mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch % 20 == 0 or epoch == epochs - 1:
            print(f"BC epoch={epoch} loss={loss.item():.6f}", flush=True)


def export(runner, env, output):
    output.mkdir(parents=True, exist_ok=True)
    # Compile source once at runner creation, then update only tensors. A long
    # training run must not re-read edited Python source when exporting later.
    runner._lift_export.actor.load_state_dict(runner.alg.actor.as_jit().cpu().state_dict())
    runner._lift_export.save(str(output / "policy.pt"))
    robot = env.scene["robot"]
    ids = robot.find_joints([f"joint{i}" for i in range(1, 7)], preserve_order=True)[0]
    contract = {
        "interface": "lift_state_v1",
        "observation_fields": OBSERVATION_FIELDS,
        "joint_order": [f"joint{i}" for i in range(1, 7)],
        "policy_dt_s": env.step_dt,
        "control_dt_s": env.physics_dt,
        "arm_action_scale_rad": env.cfg.actions.arm_action.scale,
        "gripper_action_type": "relative_opening" if env.cfg.actions.gripper_action.relative else "absolute_opening",
        "gripper_opening_delta": env.cfg.actions.gripper_action.opening_delta,
        "gripper_feedback_steps": env.cfg.actions.gripper_action.feedback_steps,
        "action_type": "sampled_measured_relative_position_and_continuous_f100",
        "home_rad": robot.data.default_joint_pos.torch[0, ids].tolist(),
        "arm_velocity_estimator": env.cfg.arm_velocity_estimator,
        "simulated_arm_gravity_compensation": env.cfg.actions.arm_action.compensate_gravity,
        "ignore_arm_dynamics": getattr(runner.alg.actor.obs_normalizer, "ignore_arm_dynamics", False),
        "grasp_actor": getattr(runner.alg.actor.obs_normalizer, "grasp_actor", False),
        "joint_limits_rad": robot.data.soft_joint_pos_limits.torch[0, ids].tolist(),
        "gripper_open_joint_rad": -1.012,
        "gripper_pinch_joint_rad": -0.28,
        "policy_sha256": hashlib.sha256((output / "policy.pt").read_bytes()).hexdigest(),
        "camera_observations": False,
        "actor_feature_dim": 43,
        "actor_normalizer_frozen": runner.alg.actor.obs_normalizer.until == 0,
        "reward_mode": type(env.cfg.rewards).__name__,
        "cube_quaternion_features": "largest_component_positive"
        if isinstance(runner.alg.actor.obs_normalizer, CubeSignNormalizer)
        else "raw",
        "training_stage": env.cfg.training_stage,
        "scene_profile": env.cfg.scene_profile,
        "goal_type": "cube_position_only",
        "hold_seconds": env.cfg.grasp_progress_class.hold_seconds,
        "goal_position_ranges_m": {
            axis: list(getattr(env.cfg.commands.object_pose.ranges, f"pos_{axis}")) for axis in ("x", "y", "z")
        },
        "cube_reset_pose_range": env.cfg.events.reset_object_position.params["pose_range"],
        "derived_geometry": "FK cube-in-TCP, goal-minus-cube, gravity-in-TCP; inside policy.pt",
        "deployment_validated": False,
        "actor_uses_frozen_grasp": isinstance(runner.alg.actor, LiftPhaseActor),
    }
    if isinstance(runner.alg.actor, LiftPhaseActor):
        contract["frozen_grasp_policy"] = runner.alg.actor.grasp_source
        contract["frozen_grasp_policy_sha256"] = runner.alg.actor.grasp_hash
    (output / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    # Compare the actual export, including its normalizer, with runner inference.
    model = torch.jit.load(str(output / "policy.pt"), map_location=env.device).eval()
    obs = env.observation_manager.compute()
    was_training = runner.alg.actor.training
    expected = runner.get_inference_policy(device=env.device)(obs)
    with torch.inference_mode():
        torch.testing.assert_close(model(obs["policy"][:, :34]), expected, atol=1e-5, rtol=1e-5)
        if isinstance(runner.alg.actor, LiftPhaseActor):
            features = LiftFeatureLayer().to(env.device)
            for height in (0.04, 0.10, 0.20):
                raw = obs["policy"][:, :34].clone()
                raw[:, 16] = height
                expected = runner.alg.actor({"policy": features(raw)})
                torch.testing.assert_close(model(raw), expected, atol=1e-5, rtol=1e-5)
    runner.alg.actor.train(was_training)


def save_dagger_snapshot(runner, env, directory, args, phase_export, filename="model.pt"):
    directory.mkdir(parents=True, exist_ok=True)
    runner.save(str(directory / filename))
    output = directory / "exported"
    export(runner, env, output)
    if phase_export is not None:
        phase_export.carry.load_state_dict(runner._lift_export.state_dict())
        phase_export.save(str(output / "policy.pt"))
        contract = json.loads((output / "contract.json").read_text())
        contract.update(
            policy_sha256=hashlib.sha256((output / "policy.pt").read_bytes()).hexdigest(),
            architecture="two_learned_actors_height_blend",
            phase_height_m=[0.08, 0.12],
            grasp_policy_sha256=hashlib.sha256(args.grasp_policy.read_bytes()).hexdigest(),
        )
        (output / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")


def correct_on_policy(runner, env, args):
    """DAgger: label the student's visited states, including recovery states.

    These labels are expert corrections, not claims of successful demonstrations.
    The exported student receives neither expert phase nor contact measurements.
    """
    from tensordict import TensorDict

    u = env.unwrapped
    actor = runner.alg.actor
    behavior = copy.deepcopy(actor).eval().requires_grad_(False) if args.frozen_rollout_steps else actor
    expert = Expert(u, force_hold=True, adaptive_carry=args.expert_adaptive_carry, corrective=True)
    capacity = 131072
    states = torch.empty(capacity, 43, device=u.device)
    labels = torch.empty(capacity, 7, device=u.device)
    optimizer = torch.optim.Adam(actor.parameters(), lr=1e-4)
    loss_weight = states.new_tensor(
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 if u.cfg.actions.gripper_action.relative else 3.0]
    )
    occupied = cursor = successes = episodes = 0
    obs = env.get_observations()
    losses = []
    rounds = []
    round_counts = torch.zeros(u.num_envs, dtype=torch.long, device=u.device)
    round_successes = 0
    behavior_bundle = args.checkpoint.parent / "exported"
    initial_lr, final_lr = (2e-5, 5e-6) if args.frozen_rollout_steps else (1e-4, 2e-5)
    updates_per_step = 1 if args.frozen_rollout_steps else 4
    reference_x = reference_y = reference_weights = None
    grasp = torch.jit.load(str(args.grasp_policy), map_location=u.device).eval() if args.grasp_policy else None
    phase_export = (
        torch.jit.script(
            LiftPhasePolicy(torch.jit.load(str(args.grasp_policy), map_location="cpu").eval(), runner._lift_export)
        )
        if args.grasp_policy
        else None
    )
    if args.demonstrations:
        raw, reference_y = load_demonstrations(
            args.demonstrations,
            u.cfg.actions.arm_action.scale,
            u.cfg.actions.gripper_action,
            u.device,
            velocity_mode=u.cfg.arm_velocity_estimator,
            arm_compensation=u.cfg.actions.arm_action.compensate_gravity,
            scene_profile=u.cfg.scene_profile,
        )
        reference_x = LiftFeatureLayer().to(u.device)(raw)
        reference_weights, _ = balanced_stage_weights(raw, reference_x)
        if args.refresh_actor_normalizer:
            refresh_actor_normalization(actor, reference_x)
        if grasp is not None:
            reference_weights *= (raw[:, 16] > 0.08).float()
            if reference_weights.sum() == 0:
                raise ValueError("Carry training requires lifted demonstration states")
    for step in range(args.steps):
        learning_rate = initial_lr + (final_lr - initial_lr) * step / max(1, args.steps - 1)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        with torch.no_grad():
            label = expert.action()
            student = behavior(obs).clamp(-1, 1)
            action = args.teacher_probability * label + (1 - args.teacher_probability) * student
            carry_weight = ((obs["policy"][:, 16:17] - 0.08) / 0.04).clamp(0, 1)
            if grasp is not None:
                action = torch.lerp(grasp(obs["policy"][:, :34]).clamp(-1, 1), action, carry_weight)
            if args.student_arm_only:
                action[:, -1] = label[:, -1]
            ids = (torch.arange(u.num_envs, device=u.device) + cursor) % capacity
            states[ids], labels[ids] = obs["policy"], label
            cursor = (cursor + u.num_envs) % capacity
            occupied = min(occupied + u.num_envs, capacity)
            replay_weights, _ = balanced_stage_weights(states[:occupied, :34], states[:occupied])
        # Include current states in every update and retain past recovery states.
        for _ in range(updates_per_step):
            sampled = torch.multinomial(replay_weights, min(512, occupied), replacement=True)
            batch_x = torch.cat((states[sampled], obs["policy"].detach()))
            batch_y = torch.cat((labels[sampled], label))
            if reference_x is not None:
                reference_ids = torch.multinomial(reference_weights, len(batch_x), replacement=True)
                batch_x = torch.cat((batch_x, reference_x[reference_ids]))
                batch_y = torch.cat((batch_y, reference_y[reference_ids]))
            if args.randomize_arm_history:
                batch_x[:, 27:33] = 2 * torch.rand_like(batch_x[:, 27:33]) - 1
            error = actor(TensorDict({"policy": batch_x}, batch_size=[len(batch_x)])) - batch_y
            row_weight = (batch_x[:, 16] > 0.08).float() if grasp is not None else torch.ones_like(batch_x[:, 16])
            loss = ((error * loss_weight).square().mean(-1) * row_weight).sum() / row_weight.sum().clamp(min=1)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            optimizer.step()
        with torch.no_grad():
            obs, reward, done, _ = env.step(action)
            if not torch.isfinite(obs["policy"]).all() or not torch.isfinite(reward).all():
                raise RuntimeError("Non-finite DAgger rollout")
            progress_state = progress(u, update=False)
            episodes += int(done.sum())
            successes += int(progress_state.terminal[done.bool(), 3].sum())
            first_done = done.bool() & (round_counts == 0)
            round_successes += int(progress_state.terminal[first_done, 3].sum())
            round_counts[done.bool()] += 1
        if step % 300 == 0:
            row = dict(step=step, loss=float(loss.detach()), assisted_successes=successes, assisted_episodes=episodes)
            losses.append(row)
            print(json.dumps(row), flush=True)
        if args.frozen_rollout_steps and (step + 1) % args.frozen_rollout_steps == 0:
            row = dict(
                round=len(rounds),
                behavior_bundle=str(behavior_bundle),
                first_completed_episodes=int((round_counts > 0).sum()),
                first_episode_successes=round_successes,
                fixed_behavior=True,
                teacher_weight=args.teacher_probability,
            )
            rounds.append(row)
            (args.output / "rollout_rounds.json").write_text(json.dumps(rounds, indent=2) + "\n")
            print(json.dumps(row), flush=True)
            if step + 1 < args.steps:
                directory = args.output / f"round_{len(rounds):03d}"
                save_dagger_snapshot(runner, u, directory, args, phase_export)
                behavior.load_state_dict(actor.state_dict())
                behavior_bundle = directory / "exported"
                obs, _ = env.reset()
                round_counts.zero_()
                round_successes = 0
        elif not args.frozen_rollout_steps and (step + 1) % 1500 == 0 and step + 1 < args.steps:
            save_dagger_snapshot(runner, u, args.output / f"step_{step + 1:06d}", args, phase_export)
    save_dagger_snapshot(runner, u, args.output, args, phase_export, "final.pt")
    (args.output / "corrections.json").write_text(
        json.dumps(
            {
                "kind": "on_policy_expert_corrections",
                "steps": args.steps,
                "teacher_weight": args.teacher_probability,
                "expert_gripper": args.student_arm_only,
                "expert_recovers_dropped_cube": True,
                "expert_adaptive_carry": args.expert_adaptive_carry,
                "expert_gripper_anchors_executed_target": True,
                "frozen_grasp_policy": str(args.grasp_policy) if args.grasp_policy else None,
                "fixed_reference_samples": 0 if reference_x is None else len(reference_x),
                "replay_stage_balanced": True,
                "learning_rate_initial_final": [initial_lr, final_lr],
                "updates_per_step": updates_per_step,
                "frozen_rollout_steps": args.frozen_rollout_steps,
                "snapshot_interval_steps": 1500,
                "randomize_arm_history": args.randomize_arm_history,
                "assisted_episodes": episodes,
                "assisted_successes": successes,
                "independent_policy_validated": False,
                "training": losses,
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "train", "play", "expert", "dagger", "export"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--source-contract", type=Path, help="Action contract for an intermediate checkpoint")
    parser.add_argument(
        "--reset-optimizer", action="store_true", help="Start new PPO moments after imitation or reward changes"
    )
    parser.add_argument("--canonical-cube-quaternion", action="store_true")
    parser.add_argument(
        "--ignore-arm-dynamics", action="store_true", help="Use arm pose, not arm speed/action-history features"
    )
    parser.add_argument(
        "--grasp-actor", action="store_true", help="Train grasp arms and all-stage F100 without goal dependence"
    )
    parser.add_argument("--bc-only", action="store_true", help="Export imitation initialization without a PPO update")
    parser.add_argument(
        "--finite-difference-velocity", action="store_true", help="Use deployment-style angle differences"
    )
    parser.add_argument(
        "--compensated-arm", action="store_true", help="Keep training gravity bias outside policy actions"
    )
    parser.add_argument(
        "--frozen-rollout-steps",
        type=int,
        default=0,
        help="Hold the behavior actor fixed over each complete DAgger collection round",
    )
    parser.add_argument("--fine-tune-std", type=float, help="Reset PPO arm exploration; F100 uses at most 0.01")
    parser.add_argument(
        "--critic-warmup", type=int, default=0, help="Fit the critic with a frozen pretrained actor first"
    )
    parser.add_argument("--policy", type=Path)
    parser.add_argument(
        "--control-hz", type=int, choices=(15, 30), help="Playback execution frequency; weights unchanged"
    )
    parser.add_argument("--snapshot", action="store_true", help="Save a Kit viewport PNG after scene startup")
    parser.add_argument("--scene-profile", choices=("yellow_cube_hold_v1", "legacy_dex"))
    parser.add_argument(
        "--hold", action="store_true", help="Single-scene play: retain goal and keep controlling after success"
    )
    parser.add_argument("--grasp-policy", type=Path, help="Freeze an exported grasp actor while DAgger trains carrying")
    parser.add_argument("--demonstrations", type=Path, nargs="+")
    parser.add_argument("--bc-epochs", type=int, default=100)
    parser.add_argument(
        "--refresh-actor-normalizer",
        action="store_true",
        help="Reparameterize pretrained input normalization for an expanded demonstration distribution",
    )
    parser.add_argument(
        "--randomize-arm-history",
        action="store_true",
        help="Prevent imitation from learning only to copy previous arm actions",
    )
    parser.add_argument(
        "--freeze-actor-normalizer",
        action="store_true",
        help="Keep pretrained input statistics fixed during PPO fine-tuning",
    )
    parser.add_argument("--filter-f100-linkage", action="store_true")
    parser.add_argument("--diagnostic-no-self-collision", action="store_true")
    parser.add_argument("--expert-force-hold", action="store_true")
    parser.add_argument(
        "--expert-adaptive-carry",
        action="store_true",
        help="Tilt the gripper for high carry targets instead of keeping an unreachable downward pose",
    )
    parser.add_argument(
        "--teacher-probability",
        type=float,
        default=1.0,
        help="Expert-mode DAgger mixture; --policy supplies the student",
    )
    parser.add_argument("--teacher-blend", action="store_true", help="Blend teacher/student actions continuously")
    parser.add_argument(
        "--student-arm-only", action="store_true", help="Keep expert F100 control during DAgger collection"
    )
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=250)
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--episodes-per-env", type=int, default=2)
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="Play repeated randomized episodes until Ctrl+C; ignore step and episode limits",
    )
    parser.add_argument("--trace-every", type=int, default=30, help="Record environment zero every N policy steps")
    parser.add_argument(
        "--sdk-gripper-span", type=int, default=None, help="SDK integer opening span; 0 disables quantization"
    )
    parser.add_argument("--real-time", action="store_true", help="Pace playback at the simulation policy period")
    parser.add_argument("--stage", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--seed", type=int, default=2026)
    add_launcher_args(parser)
    parser.set_defaults(visualizer=[])
    args, overrides = setup_preset_cli(parser)
    if min(args.num_envs, args.iterations, args.steps, args.episodes_per_env, args.trace_every) < 1:
        parser.error("Counts must be positive")
    if args.mode == "play" and args.policy is None:
        parser.error("play requires the exported --policy")
    if args.control_hz is not None and args.mode != "play":
        parser.error("--control-hz currently supports exported-policy playback only")
    if args.continuous and (args.mode != "play" or args.hold):
        parser.error("--continuous requires play mode without --hold")
    if args.bc_only and (args.mode != "train" or not args.demonstrations):
        parser.error("--bc-only requires train mode and successful demonstrations")
    args.ignore_arm_dynamics |= args.grasp_actor
    if args.sdk_gripper_span is not None and args.sdk_gripper_span != 0 and not 2 <= args.sdk_gripper_span <= 100:
        parser.error("SDK opening span must be zero or 2..100")
    if args.mode == "export" and args.checkpoint is None:
        parser.error("export requires --checkpoint")
    if args.source_contract and not args.checkpoint:
        parser.error("--source-contract requires --checkpoint")
    if args.fine_tune_std is not None and (args.mode != "train" or not 0 < args.fine_tune_std <= 0.3):
        parser.error("Fine-tuning exploration must be in (0, 0.3] and requires train mode")
    if args.critic_warmup < 0 or (args.critic_warmup and (args.mode != "train" or not args.checkpoint)):
        parser.error("Critic warmup requires a pretrained checkpoint and train mode")
    if args.mode == "dagger" and (args.checkpoint is None or args.num_envs > 131072):
        parser.error("dagger requires --checkpoint and at most 131072 environments")
    if args.frozen_rollout_steps < 0 or (args.frozen_rollout_steps and args.mode != "dagger"):
        parser.error("Frozen collection rounds require dagger mode and a positive length")
    if args.grasp_policy and args.mode not in ("train", "export", "dagger", "expert"):
        parser.error("--grasp-policy requires train, export, dagger, or expert mode")
    if args.demonstrations and (args.mode not in ("train", "dagger") or (args.mode == "train" and args.bc_epochs < 1)):
        parser.error("Demonstrations require BC training or a DAgger reference dataset")
    if args.refresh_actor_normalizer and (args.mode not in ("train", "dagger") or not args.demonstrations):
        parser.error("Normalization refresh requires demonstration training")
    if (args.diagnostic_no_self_collision or args.filter_f100_linkage) and args.mode != "expert":
        parser.error("Collision ablation is diagnostic-only")
    if not 0 <= args.teacher_probability <= 1:
        parser.error("Teacher probability must be inside [0, 1]")
    sys.argv = [sys.argv[0], *overrides]
    cfg, agent = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    agent = handle_deprecated_rsl_rl_cfg(agent, check_rsl_rl_version())
    cfg.scene.num_envs, cfg.seed, agent.seed = args.num_envs, args.seed, args.seed
    if args.demonstrations or args.checkpoint:
        agent.actor.distribution_cfg.init_std = 0.15
        agent.algorithm.learning_rate = 3e-5
        agent.algorithm.schedule = "fixed"
    configure_stage(cfg, args.stage)
    if args.hold and (args.mode != "play" or args.num_envs != 1):
        parser.error("--hold is for single-environment play, not episode evaluation")
    if args.policy or args.checkpoint or args.grasp_policy:
        contract_path = (
            args.policy.parent / "contract.json"
            if args.policy
            else args.checkpoint.parent / "exported" / "contract.json"
            if args.checkpoint
            else args.grasp_policy.parent / "contract.json"
        )
        saved_contract = json.loads((args.source_contract or contract_path).read_text())
        configure_lift_scene(cfg, saved_contract.get("scene_profile", "legacy_dex"))
        if saved_contract.get("actor_uses_frozen_grasp") and args.checkpoint:
            if args.mode not in ("train", "export") or args.grasp_policy is None:
                parser.error("This phase-actor checkpoint requires train/export and its --grasp-policy")
            if (
                hashlib.sha256(args.grasp_policy.read_bytes()).hexdigest()
                != saved_contract["frozen_grasp_policy_sha256"]
            ):
                parser.error("Frozen grasp model differs from the phase-actor checkpoint")
        args.canonical_cube_quaternion |= saved_contract.get("cube_quaternion_features") == "largest_component_positive"
        args.ignore_arm_dynamics |= saved_contract.get("ignore_arm_dynamics", False)
        args.grasp_actor |= saved_contract.get("grasp_actor", False)
        scale = saved_contract["arm_action_scale_rad"]
        if not 0 < scale <= 0.05 or saved_contract["observation_fields"] != OBSERVATION_FIELDS:
            raise ValueError("Model deployment interface does not match this task")
        cfg.actions.arm_action.scale = scale
        cfg.arm_velocity_estimator = saved_contract.get("arm_velocity_estimator", "instantaneous")
        cfg.actions.arm_action.compensate_gravity = saved_contract.get("simulated_arm_gravity_compensation", False)
        gripper_type = saved_contract.get("gripper_action_type", "absolute_opening")
        if gripper_type not in ("absolute_opening", "relative_opening"):
            raise ValueError("Unsupported model gripper action")
        cfg.actions.gripper_action.relative = gripper_type == "relative_opening"
        cfg.actions.gripper_action.opening_delta = saved_contract.get("gripper_opening_delta", 0.02)
        cfg.actions.gripper_action.feedback_steps = saved_contract.get("gripper_feedback_steps", 0)
        if not 0 < cfg.actions.gripper_action.opening_delta <= 0.05:
            raise ValueError("Unsupported model gripper delta")
        if args.grasp_policy:
            grasp_contract = LiftPolicy(args.grasp_policy.parent).contract
            for key in (
                "observation_fields",
                "joint_order",
                "policy_dt_s",
                "arm_action_scale_rad",
                "gripper_action_type",
                "gripper_opening_delta",
            ):
                if grasp_contract[key] != saved_contract[key]:
                    raise ValueError(f"Grasp/carry interface mismatch: {key}")
    if args.scene_profile:
        if args.mode == "export" and args.scene_profile != cfg.scene_profile:
            parser.error("Export cannot change the checkpoint scene profile")
        configure_lift_scene(cfg, args.scene_profile)
    if args.mode == "play":
        configure_control_timing(cfg, saved_contract, args.control_hz)
    if args.hold:
        cfg.terminations.success = None
        cfg.terminations.time_out = None
        cfg.commands.object_pose.resampling_time_range = (1e9, 1e9)
    if args.mode == "play" or args.snapshot:
        cfg.commands.object_pose.debug_vis = True
    if args.finite_difference_velocity:
        if args.mode == "export" and cfg.arm_velocity_estimator != "finite_difference":
            parser.error("Export cannot change the checkpoint's observation estimator")
        cfg.arm_velocity_estimator = "finite_difference"
    if args.compensated_arm:
        if args.mode == "export" and not cfg.actions.arm_action.compensate_gravity:
            parser.error("Export cannot change the checkpoint's arm compensation semantics")
        cfg.actions.arm_action.compensate_gravity = True
    if args.filter_f100_linkage:
        from mycobot450_isaaclab.tasks.lift.config.mycobot450.state_env_cfg import spawn_linkage_filtered

        cfg.scene.robot.spawn.func = spawn_linkage_filtered
    if (
        args.mode == "export"
        and args.sdk_gripper_span is not None
        and args.sdk_gripper_span != cfg.actions.gripper_action.feedback_steps
    ):
        parser.error("Export cannot change a checkpoint's trained SDK resolution")
    if args.sdk_gripper_span is not None:
        cfg.actions.gripper_action.feedback_steps = args.sdk_gripper_span
    args.sdk_gripper_span = cfg.actions.gripper_action.feedback_steps
    if (
        type(args.sdk_gripper_span) is not int
        or args.sdk_gripper_span < 0
        or args.sdk_gripper_span == 1
        or args.sdk_gripper_span > 100
    ):
        parser.error("Invalid SDK resolution in model contract")
    if args.diagnostic_no_self_collision:
        cfg.scene.robot.spawn.articulation_props.enabled_self_collisions = False
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    for relative in (
        "scripts/lift_state.py",
        "src/mycobot450_isaaclab/utils/lift_policy.py",
        "src/mycobot450_isaaclab/utils/lift_actor.py",
        "src/mycobot450_isaaclab/utils/lift_kinematics.py",
        "src/mycobot450_isaaclab/tasks/lift/mdp/state_policy.py",
        "src/mycobot450_isaaclab/tasks/lift/mdp/commands.py",
        "src/mycobot450_isaaclab/tasks/lift/mdp/pure_ppo.py",
        "src/mycobot450_isaaclab/tasks/lift/config/mycobot450/mycobot450_lift_env_cfg.py",
        "src/mycobot450_isaaclab/tasks/lift/config/mycobot450/state_env_cfg.py",
        "src/mycobot450_isaaclab/tasks/lift/config/mycobot450/pure_ppo_env_cfg.py",
        "src/mycobot450_isaaclab/assets/data/lift/table.usda",
        "src/mycobot450_isaaclab/assets/data/lift/yellow_cube.usda",
    ):
        snapshot = args.output / "source" / relative
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes((root / relative).read_bytes())
    (args.output / "run.json").write_text(
        json.dumps(
            {
                "arguments": vars(args),
                "overrides": overrides,
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            },
            default=str,
            indent=2,
        )
    )
    dump_yaml(str(args.output / "env.yaml"), cfg)
    dump_yaml(str(args.output / "agent.yaml"), agent)
    with launch_simulation(cfg, args):
        env = RslRlVecEnvWrapper(gym.make(TASK, cfg=cfg), clip_actions=1.0)
        u = env.unwrapped
        torch.testing.assert_close(
            env.get_observations()["policy"][:, 34:37], geometry(u)["local"], atol=1e-3, rtol=1e-3
        )
        if args.mode in ("train", "dagger", "export"):
            runner = create_rsl_rl_runner(env, agent, log_dir=str(args.output))
            if args.canonical_cube_quaternion or args.ignore_arm_dynamics:
                old = runner.alg.actor.obs_normalizer
                normalizer = CubeSignNormalizer(
                    old._mean.shape[-1],
                    eps=old.eps,
                    until=old.until,
                    ignore_arm_dynamics=args.ignore_arm_dynamics,
                    grasp_actor=args.grasp_actor,
                ).to(u.device)
                normalizer.load_state_dict(old.state_dict())
                runner.alg.actor.obs_normalizer = normalizer

            def attach_grasp_actor():
                install_phase_actor(
                    runner.alg,
                    torch.jit.load(str(args.grasp_policy), map_location=u.device),
                    grasp_source=str(args.grasp_policy.resolve()),
                    grasp_hash=hashlib.sha256(args.grasp_policy.read_bytes()).hexdigest(),
                )

            if args.checkpoint and saved_contract.get("actor_uses_frozen_grasp"):
                attach_grasp_actor()
            if args.checkpoint:
                load_cfg = {"actor": True, "critic": True, "iteration": True} if args.reset_optimizer else None
                runner.load(str(args.checkpoint), load_cfg=load_cfg)
                runner.current_learning_iteration += 1
                if args.freeze_actor_normalizer or saved_contract.get("actor_normalizer_frozen", False):
                    runner.alg.actor.obs_normalizer.until = 0
            if (
                args.grasp_policy
                and args.mode in ("train", "export")
                and not isinstance(runner.alg.actor, LiftPhaseActor)
            ):
                attach_grasp_actor()
            runner._lift_export = torch.jit.script(LiftExport(runner.alg.actor.as_jit()).eval().cpu())
            if args.mode == "export":
                export(runner, u, args.output / "exported")
                path = args.output / "exported" / "contract.json"
                contract = json.loads(path.read_text())
                contract["reward_mode"] = saved_contract.get("reward_mode", "unrecorded")
                contract["training_stage"] = saved_contract.get("training_stage")
                contract["source_checkpoint"] = str(args.checkpoint)
                path.write_text(json.dumps(contract, indent=2) + "\n")
                env.close()
                return
            if args.mode == "dagger":
                correct_on_policy(runner, env, args)
                env.close()
                return
            if args.demonstrations:
                warmstart(
                    runner,
                    args.demonstrations,
                    args.bc_epochs,
                    cfg.actions.arm_action.scale,
                    cfg.actions.gripper_action,
                    randomize_arm_history=args.randomize_arm_history,
                    refresh_normalizer=args.refresh_actor_normalizer,
                    velocity_mode=cfg.arm_velocity_estimator,
                    arm_compensation=cfg.actions.arm_action.compensate_gravity,
                    grasp_actor=args.grasp_actor,
                    scene_profile=cfg.scene_profile,
                )
                with torch.no_grad():
                    runner.alg.actor.distribution.std_param[-1] = 0.03
                if args.freeze_actor_normalizer:
                    runner.alg.actor.obs_normalizer.until = 0
                runner.save(str(args.output / "behavior_cloning.pt"))
                export(runner, u, args.output / ("exported" if args.bc_only else "behavior_cloning_exported"))
                if args.bc_only:
                    env.close()
                    return
            if args.fine_tune_std is not None:
                with torch.no_grad():
                    runner.alg.actor.distribution.std_param.fill_(args.fine_tune_std)
                    runner.alg.actor.distribution.std_param[-1] = min(args.fine_tune_std, 0.01)
            if isinstance(runner.alg.actor, LiftPhaseActor):
                export(runner, u, args.output / "initial_exported")
            if args.critic_warmup:
                trainable = [parameter.requires_grad for parameter in runner.alg.actor.parameters()]
                for parameter in runner.alg.actor.parameters():
                    parameter.requires_grad_(False)
                runner.learn(num_learning_iterations=args.critic_warmup, init_at_random_ep_len=False)
                for parameter, requires_grad in zip(runner.alg.actor.parameters(), trainable, strict=True):
                    parameter.requires_grad_(requires_grad)
            runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=False)
            runner.save(str(args.output / "final.pt"))
            export(runner, u, args.output / "exported")
        else:
            model = torch.jit.load(str(args.policy), map_location=u.device).eval() if args.policy else None
            grasp = torch.jit.load(str(args.grasp_policy), map_location=u.device).eval() if args.grasp_policy else None
            expert = (
                Expert(
                    u,
                    force_hold=args.expert_force_hold,
                    adaptive_carry=args.expert_adaptive_carry,
                    corrective=bool(args.policy or args.grasp_policy),
                )
                if args.mode == "expert"
                else None
            )
            obs = env.get_observations()
            successes, episodes = 0, 0
            trajectories = [[] for _ in range(u.num_envs)]
            accepted = []
            # Bound diagnostic memory during indefinite viewing; aggregate totals cover all episodes.
            trace = deque(maxlen=10000 if args.continuous else None)
            records = deque(maxlen=10000 if args.continuous else None)
            completed_milestones = torch.zeros(4, dtype=torch.long, device=u.device)
            counts = torch.zeros(u.num_envs, dtype=torch.long, device=u.device)
            peaks = torch.zeros(4, device=u.device)
            hold_snapshot = False
            hold_monitor = dict(first_success_s=None, post_success_steps=0, lost_contact_steps=0, max_error_m=0.0)
            deadline = time.monotonic()
            actual_steps = 0
            with torch.inference_mode(), playback_interrupt(args.continuous) as stop:
                for step in count() if args.continuous else range(args.steps):
                    if stop.is_set():
                        break
                    action = torch.zeros(u.num_envs, 7, device=u.device)
                    action[:, -1] = 1
                    if model is not None:
                        action = model(obs["policy"][:, :34]).clamp(-1, 1)
                    if expert is not None:
                        label = expert.action()
                        if model is None:
                            action = label
                        else:
                            if args.teacher_blend:
                                action = args.teacher_probability * label + (1 - args.teacher_probability) * action
                            else:
                                mask = torch.rand(u.num_envs, 1, device=u.device) < args.teacher_probability
                                action = torch.where(mask, label, action)
                            if args.student_arm_only:
                                action[:, -1] = label[:, -1]
                        if grasp is not None:
                            weight = ((obs["policy"][:, 16:17] - 0.08) / 0.04).clamp(0, 1)
                            action = torch.lerp(grasp(obs["policy"][:, :34]).clamp(-1, 1), action, weight)
                        for i in range(u.num_envs):
                            target = action if grasp is not None else label
                            trajectories[i].append((obs["policy"][i, :34].cpu().clone(), target[i].cpu().clone()))
                    goals_before_step = u.command_manager.get_command("object_pose")[:, :3].clone()
                    input_before_step = obs["policy"][:, :34].clone()
                    obs, reward, done, _ = env.step(action)
                    if args.snapshot and step == 30:
                        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

                        viewport = get_active_viewport()
                        if viewport is None:
                            raise RuntimeError("--snapshot requires --viz kit")
                        capture_viewport_to_file(viewport, str(args.output / "preview.png"))
                    if args.real_time:
                        deadline += u.step_dt
                        time.sleep(max(0.0, deadline - time.monotonic()))
                    if not torch.isfinite(obs["policy"]).all() or not torch.isfinite(reward).all():
                        raise RuntimeError("Non-finite simulation state")
                    state = progress(u, update=False)
                    if args.hold:
                        if hold_monitor["first_success_s"] is None and bool(state.seen[0, 3]):
                            hold_monitor["first_success_s"] = (step + 1) * u.step_dt
                        if hold_monitor["first_success_s"] is not None:
                            hold_monitor["post_success_steps"] += 1
                            hold_monitor["lost_contact_steps"] += int(not bool(state.held[0]))
                            hold_monitor["max_error_m"] = max(
                                hold_monitor["max_error_m"], float(state.values["goal_distance"][0])
                            )
                        hold_monitor["final_continuous_hold_s"] = float(state.hold_time[0])
                        hold_monitor["final_goal_error_m"] = float(state.values["goal_distance"][0])
                        hold_monitor["final_cube_speed_m_s"] = float(state.values["speed"][0])
                        hold_monitor["final_cube_angular_speed_rad_s"] = float(state.values["angular_speed"][0])
                    if args.snapshot and not hold_snapshot and bool(state.seen[0, 3]):
                        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

                        capture_viewport_to_file(get_active_viewport(), str(args.output / "hold.png"))
                        hold_snapshot = True
                    if args.mode == "play" and step % 300 == 0:
                        print(
                            json.dumps(
                                dict(
                                    evaluation_step=step,
                                    completed_episodes=episodes,
                                    completed_successes=successes,
                                    current_grasp_lift_target_hold=state.seen.sum(0).tolist(),
                                )
                            ),
                            flush=True,
                        )
                    if step % args.trace_every == 0:
                        actual_local = geometry(u)["local"]
                        try:
                            check_feature_geometry(obs["policy"], actual_local, done)
                        except AssertionError:
                            bad = ((obs["policy"][:, 34:37] - actual_local).abs().amax(-1) > 1e-3).nonzero().flatten()
                            (args.output / "geometry_failure.json").write_text(
                                json.dumps(
                                    dict(
                                        step=step,
                                        environments=bad.tolist(),
                                        reset=done[bad].tolist(),
                                        episode_length=u.episode_length_buf[bad].tolist(),
                                        policy_observation=obs["policy"][bad].tolist(),
                                        sensor_local=actual_local[bad].tolist(),
                                    ),
                                    indent=2,
                                )
                            )
                            raise
                        trace.append(
                            {
                                "step": step,
                                "reset_this_step": bool(done[0]),
                                "q": u.scene["robot"].data.joint_pos.torch[0].tolist(),
                                "tcp": u.scene["ee_frame"].data.target_pos_w.torch[0, 0].tolist(),
                                "cube": state.values["pos"][0].tolist(),
                                "cube_quaternion_xyzw": state.values["quat"][0].tolist(),
                                "cube_speed_m_s": state.values["speed"][0].item(),
                                "cube_angular_speed_rad_s": state.values["angular_speed"][0].item(),
                                "solver_cube_speed_m_s": state.values.get("solver_speed", state.values["speed"])[
                                    0
                                ].item(),
                                "solver_cube_angular_speed_rad_s": state.values.get(
                                    "solver_angular_speed", state.values["angular_speed"]
                                )[0].item(),
                                "force": state.values["force"][0].tolist(),
                                "distance": state.values["distance"][0].item(),
                                "goal_position_m": goals_before_step[0].tolist(),
                                "goal_distance_m": state.values["goal_distance"][0].item(),
                                "held": bool(state.held[0]),
                                "hold_time_s": float(state.hold_time[0]),
                                "action": action[0].tolist(),
                                "joint_target": u.scene["robot"].data.joint_pos_target.torch[0].tolist(),
                                "joint_velocity": u.scene["robot"].data.joint_vel.torch[0].tolist(),
                            }
                        )
                    seen = state.seen.clone()
                    seen[done.bool()] = state.terminal[done.bool()]
                    peaks = torch.maximum(peaks, seen.float().sum(0))
                    for i in done.nonzero().flatten().tolist():
                        if args.mode == "play" and not args.continuous and counts[i] >= args.episodes_per_env:
                            continue
                        ok = bool(state.terminal[i, 3])
                        successes += int(ok)
                        episodes += 1
                        counts[i] += 1
                        completed_milestones += state.terminal[i].long()
                        records.append(
                            {
                                "env": i,
                                "success": ok,
                                "milestones": state.terminal[i].tolist(),
                                "goal_distance_m": state.values["goal_distance"][i].item(),
                                "goal_position_m": goals_before_step[i].tolist(),
                                "height_m": state.values["height"][i].item(),
                                "speed_m_s": state.values["speed"][i].item(),
                                "force_n": state.values["force"][i].tolist(),
                                "expert_phase": int(expert.phase[i]) if expert else None,
                                "last_policy_input": input_before_step[i].tolist(),
                                "last_action": action[i].tolist(),
                            }
                        )
                        if expert is not None:
                            if ok:
                                accepted.append(trajectories[i])
                            trajectories[i] = []
                    actual_steps = step + 1
                    if args.mode == "play" and not args.continuous and bool((counts >= args.episodes_per_env).all()):
                        break
                complete = not args.continuous and (
                    args.mode != "play" or bool((counts >= args.episodes_per_env).all())
                )
                result = {
                    "mode": args.mode,
                    "policy_dt_s": u.step_dt,
                    "control_hz": 1 / u.step_dt,
                    "arm_action_scale_rad": cfg.actions.arm_action.scale,
                    "gripper_opening_delta": cfg.actions.gripper_action.opening_delta,
                    "trained_policy_dt_s": saved_contract["policy_dt_s"] if args.policy else u.step_dt,
                    "continuous_playback": args.continuous,
                    "interrupted": stop.is_set(),
                    "hold_playback": args.hold,
                    "continuous_hold": hold_monitor if args.hold else None,
                    "scene_profile": cfg.scene_profile,
                    "goal_type": "cube_position_only",
                    "hold_seconds": cfg.grasp_progress_class.hold_seconds,
                    "scene_matches_policy": not args.policy
                    or cfg.scene_profile == saved_contract.get("scene_profile", "legacy_dex"),
                    "steps": None if args.continuous else args.steps,
                    "actual_steps": actual_steps,
                    "episodes": episodes,
                    "successes": successes,
                    "success_rate": successes / episodes if episodes and complete else None,
                    "observed_success_rate": successes / episodes if episodes else None,
                    "evaluation_complete": complete,
                    "episode_counts": counts.tolist(),
                    "observation_dim": 34,
                    "actor_feature_dim": obs["policy"].shape[-1],
                    "action_dim": 7,
                    "peak_envs_grasp_lift_target_hold": peaks.tolist(),
                    "completed_episode_grasp_lift_target_hold": completed_milestones.tolist(),
                    "successful_demonstrations": len(accepted),
                    "seed": args.seed,
                    "stage": args.stage,
                    "synthetic_sdk_gripper_span": args.sdk_gripper_span,
                    "stability_measurement": "consecutive_cube_poses",
                    "arm_velocity_estimator": cfg.arm_velocity_estimator,
                    "simulated_arm_gravity_compensation": cfg.actions.arm_action.compensate_gravity,
                    "teacher_probability": args.teacher_probability if expert else None,
                    "teacher_blend": args.teacher_blend if expert else False,
                    "student_arm_only": args.student_arm_only if expert else False,
                    "frozen_grasp_policy": str(args.grasp_policy) if args.grasp_policy else None,
                    "policy_sha256": hashlib.sha256(args.policy.read_bytes()).hexdigest() if args.policy else None,
                    "policy_architecture": saved_contract.get("architecture", "learned_actor") if args.policy else None,
                    "diagnostic_history_limit": 10000 if args.continuous else None,
                    "records": list(records),
                }
                (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
                (args.output / "trace.json").write_text(json.dumps(list(trace), indent=2) + "\n")
                if accepted and not args.diagnostic_no_self_collision and not args.filter_f100_linkage:
                    torch.save(
                        {
                            "interface": "lift_state_v1",
                            "scene_profile": cfg.scene_profile,
                            "arm_velocity_estimator": cfg.arm_velocity_estimator,
                            "simulated_arm_gravity_compensation": cfg.actions.arm_action.compensate_gravity,
                            "policy_dt_s": u.step_dt,
                            "trajectories": accepted,
                            "arm_action_scale_rad": cfg.actions.arm_action.scale,
                            "gripper_action_type": "relative_opening"
                            if cfg.actions.gripper_action.relative
                            else "absolute_opening",
                            "gripper_opening_delta": cfg.actions.gripper_action.opening_delta,
                            "gripper_feedback_steps": cfg.actions.gripper_action.feedback_steps,
                            "expert_recovers_dropped_cube": True,
                            "expert_adaptive_carry": args.expert_adaptive_carry,
                        },
                        args.output / "demos.pt",
                    )
                print(json.dumps({key: val for key, val in result.items() if key != "records"}), flush=True)
        env.close()


class Expert:
    """Physical DLS approach/close/lift/carry; only successful episodes are retained."""

    def __init__(self, env, *, force_hold=False, adaptive_carry=False, corrective=False):
        from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg

        self.env = env
        self.robot = env.scene["robot"]
        self.ids = self.robot.find_joints([f"joint{i}" for i in range(1, 7)], preserve_order=True)[0]
        self.body = self.robot.body_names.index("f100_base_link")
        self.gripper_id = self.robot.find_joints("joint2_left_joint")[0][0]
        self.corrective = corrective
        self.feedback_steps = env.cfg.actions.gripper_action.feedback_steps
        self.ik = DifferentialIKController(
            DifferentialIKControllerCfg(
                command_type="pose", use_relative_mode=False, ik_method="dls", ik_params={"lambda_val": 0.1}
            ),
            num_envs=env.num_envs,
            device=env.device,
        )
        self.orientation = torch.tensor([0.0, 2**-0.5, 0.0, 2**-0.5], device=env.device).repeat(env.num_envs, 1)
        self.phase = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.timer = torch.zeros(env.num_envs, device=env.device)
        self.origin = env.scene["object"].data.root_pos_w.torch.clone()
        self.force_hold = force_hold
        self.grip_opening = torch.ones(env.num_envs, device=env.device)
        self.lost_contact = torch.zeros(env.num_envs, device=env.device)
        self.adaptive_carry = adaptive_carry
        self.carry_offset = torch.tensor([[0.015, 0.0, 0.0]], device=env.device).repeat(env.num_envs, 1)

    def track_cube(self, values, held):
        """Recover a dropped/missed cube instead of labelling empty-handed carrying."""
        carrying = self.phase >= 3
        self.lost_contact = torch.where(carrying & ~held, self.lost_contact + self.env.step_dt, 0.0)
        grounded = (values["height"] < 0.03) & (values["speed"] < 0.1)
        dropped = carrying & (self.lost_contact >= 0.2) & grounded
        missed = (self.phase == 2) & (values["distance"] > 0.05)
        recover = dropped | missed
        self.phase[recover], self.timer[recover], self.grip_opening[recover] = 0, 0, 1
        self.lost_contact[recover] = 0
        approaching = self.phase < 3
        self.origin[approaching] = values["pos"][approaching]

    def synchronize_grasp(self, values, held):
        """A student's physical grasp can skip the teacher's approach waypoints."""
        acquired = held & (self.phase < 3)
        self.phase[acquired] = 3
        self.timer[acquired] = 0
        self.grip_opening[acquired] = 1 - values["closure"][acquired]
        self.phase[held & (values["height"] >= 0.08)] = 4

    def update_grip_force(self, force):
        steps = getattr(self, "feedback_steps", 0)
        if self.corrective or steps:
            # The student did not execute the oracle's previous setpoint.
            # Anchor each correction to the actual applied drive target; an
            # independent integral controller otherwise winds up off-policy.
            target = self.robot.data.joint_pos_target.torch[:, self.gripper_id]
            self.grip_opening = ((-target - 0.28) / 0.732).clamp(0, 1)
        if steps:
            # One SDK tick can jump past 2 N. Chasing an unattainable exact
            # force chatters between neighbouring commands and never settles.
            # Retain the actual command throughout a physically useful band.
            correction = ((force < 0.7).float() - (force > 10.0).float()) / steps
        else:
            correction = ((2.0 - force) * 0.1).clamp(-0.3, 0.3) * self.env.step_dt
        self.grip_opening = (self.grip_opening - correction).clamp(0, 1)
        self.grip_opening[self.phase < 2] = 1
        return 2 * self.grip_opening - 1

    def action(self):
        from isaaclab.utils.math import quat_apply, subtract_frame_transforms

        env, robot = self.env, self.robot
        reset = env.episode_length_buf == 0
        self.phase[reset], self.timer[reset] = 0, 0
        self.grip_opening[reset] = 1
        self.lost_contact[reset] = 0
        self.origin[reset] = env.scene["object"].data.root_pos_w.torch[reset]
        values = geometry(env)
        # The correction oracle must recover after a student mistake. Continuing
        # an empty-handed carry after a drop would teach the wrong action for
        # exactly the off-demonstration states DAgger is meant to cover.
        self.track_cube(values, progress(env).held)
        if self.force_hold:
            self.synchronize_grasp(values, progress(env).held)
        target = self.origin.clone()
        target[:, 2] += torch.where(self.phase == 0, 0.08, torch.where(self.phase < 3, 0.015, 0.12))
        root = robot.data.root_pose_w.torch
        goal = env.command_manager.get_command("object_pose")[:, :3] + root[:, :3]
        target = torch.where((self.phase >= 4)[:, None], goal + goal.new_tensor([0, 0, 0.015]), target)
        orientation = self.orientation
        if self.adaptive_carry:
            # High cubes can be carried with the wrist behind them. Holding the
            # downward grasp orientation would put the wrist 15 cm above them.
            pitch = (1 - ((goal[:, 2] - root[:, 2] - 0.2) / 0.16).clamp(0, 1)) * (torch.pi / 2)
            half = pitch / 2
            carry_orientation = torch.stack((half * 0, half.sin(), half * 0, half.cos()), -1)
            orientation = torch.where((self.phase >= 4)[:, None], carry_orientation, orientation)
            held = progress(env).held & (self.phase >= 3)
            self.carry_offset[held] = values["local"][held]
            carry_target = goal - quat_apply(orientation, self.carry_offset)
            target = torch.where((self.phase >= 4)[:, None], carry_target, target)
        offset = torch.tensor([0.15, 0, 0], device=env.device).expand(env.num_envs, -1)
        body_target = target - quat_apply(orientation, offset)
        pos, rot = subtract_frame_transforms(root[:, :3], root[:, 3:], body_target, orientation)
        self.ik.set_command(torch.cat((pos, rot), -1))
        mount = robot.data.body_link_pose_w.torch[:, self.body]
        pos, rot = subtract_frame_transforms(root[:, :3], root[:, 3:], mount[:, :3], mount[:, 3:])
        dofs = [i + robot.num_base_dofs for i in self.ids]
        jac = robot.data.body_link_jacobian_w.torch[:, self.body - 1, :, dofs]
        q = robot.data.joint_pos.torch[:, self.ids]
        desired = self.ik.compute(pos, rot, jac, q)
        reached = (env.scene["ee_frame"].data.target_pos_w.torch[:, 0] - target).norm(dim=-1) < 0.008
        self.timer = torch.where(reached | (self.phase == 2), self.timer + env.step_dt, 0.0)
        ready = self.timer > torch.where(self.phase == 2, 2.0, 0.2)
        if self.force_hold:
            ready = torch.where(self.phase == 2, progress(env).held, ready)
            ready = torch.where(self.phase == 3, progress(env).held & (progress(env).values["height"] >= 0.08), ready)
        advance = ready & (self.phase < 4)
        self.phase[advance] += 1
        self.timer[advance] = 0
        action = torch.zeros(env.num_envs, 7, device=env.device)
        gravity = robot.data.gravity_compensation_forces.torch[:, dofs] / 400.0
        if env.cfg.actions.arm_action.compensate_gravity:
            gravity = torch.zeros_like(gravity)
        action[:, :6] = ((desired + gravity - q) / env.cfg.actions.arm_action.scale).clamp(-1, 1)
        action[:, -1] = torch.where(self.phase < 2, 1.0, -1.0)
        if self.force_hold:
            force = values["force"].mean(-1)
            # Use physical contacts only in the expert, never in policy observations.
            grip = self.update_grip_force(force)
            action[:, -1] = torch.where(self.phase < 2, 1.0, grip)
        if env.cfg.actions.gripper_action.relative:
            opening = 1 - values["closure"]
            if env.cfg.actions.gripper_action.feedback_steps:
                steps = env.cfg.actions.gripper_action.feedback_steps
                opening = torch.round(opening * steps) / steps
            action[:, -1] = (((action[:, -1] + 1) / 2 - opening) / env.cfg.actions.gripper_action.opening_delta).clamp(
                -1, 1
            )
        return action


if __name__ == "__main__":
    main()
