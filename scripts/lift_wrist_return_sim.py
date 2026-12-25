"""Audit one empty-jaw observation return in PhysX, without connecting to any device."""

import argparse
import io
import json
import math
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from lift_wrist_clearance import STEP_11_CLEAR_ROW, uses_step_11, verify_step_11_view
from lift_wrist_manual import LIFT, MARK, MEASURED, MODEL
from lift_wrist_return_cad import OBSERVE
from lift_wrist_sim import CalibratedWristArm, ScheduledWristJaw, configure_bundle_scene, marker_geometry
from scipy.spatial.transform import Rotation

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

from mycobot450_isaaclab.tasks.lift.mdp.pure_ppo import progress
from mycobot450_isaaclab.utils.lift_arm_response import load_arm_response
from mycobot450_isaaclab.utils.lift_policy import configure_control_timing
from mycobot450_isaaclab.utils.lift_wrist_return import _checked

TASK = "Mycobot450Isaaclab-Lift-State"
MODEL_ZERO_DEG = np.array([0, 0, 0, 0, 3.959413491138892, 0])
HZ = 30


def tabletop(capture):
    """Use the entire certified tabletop grid. This audit never connects to a camera."""
    grid = _checked(
        LIFT / "wrist_region50_20261217.8cCtwBOt/singleView19.npz",
        "7ba2df6672fef9f58aedd04a2fa6cedb8297d832cd4982be0539aca9d57fc077",
    )
    with np.load(io.BytesIO(grid), allow_pickle=False) as data:
        centers = data["cubes"]
    rot = Rotation.from_quat([s["cube_quaternion_xyzw"] for s in capture["samples"]]).mean().as_matrix()
    half_yaw = math.atan2(rot[1, 0], rot[0, 0]) / 2
    quat = (math.cos(half_yaw), math.sin(half_yaw), 0.0, 0.0)
    return centers, float(centers[0, 2] - capture["cube_side_m"] / 2), quat


def return_path(start, goal, count):
    """Three plausible interpolation rates, followed by three seconds at rest."""
    delta = np.asarray(goal) - start
    length = float(abs(delta).max())
    if not np.isfinite(length) or length <= 0.15 or not 90.2 <= start[0] <= 109.8:
        raise ValueError("Unnecessary or out-of-sector observation return")
    rates = np.resize([1.45, 1.8, 2.2], count)
    ticks = 5 + math.ceil(HZ * length / rates.min()) + 9
    elapsed = (np.arange(ticks + 3 * HZ)[:, None] - 5) / HZ
    fraction = np.clip(elapsed * rates / length, 0, 1)
    return np.deg2rad(start + fraction[:, :, None] * delta + MODEL_ZERO_DEG), ticks - 7


class ReturnJaw(ScheduledWristJaw):
    def arm_write_mask(self, tick):
        # The controller interpolates one SDK target continuously. Unlike streamed grasp
        # commands its internal trajectory does not pause for a host F100 read slot.
        return torch.ones((), device=self._env.device, dtype=torch.bool)


def configure(contract, capture, centers, path, drive, table_z, quat):
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    configure_bundle_scene(cfg, contract)
    configure_control_timing(cfg, contract, HZ)
    cfg.seed, cfg.scene.num_envs = 7292, len(centers)
    cfg.episode_length_s += len(path) / HZ
    cfg.arm_velocity_estimator = contract["arm_velocity_estimator"]
    cfg.actions.arm_action.scale = contract["arm_action_scale_rad"]
    cfg.actions.arm_action.compensate_gravity = contract["simulated_arm_gravity_compensation"]
    arm = cfg.scene.robot.actuators["arm"]
    if (
        arm.joint_effort_limit != drive["effort_limit_nm"]
        or cfg.actions.arm_action.compensate_gravity != drive["gravity_compensation"]
    ):
        raise ValueError("Return drive differs from the measured 450 dynamics")
    arm.stiffness, arm.damping = drive["stiffness_nm_rad"], drive["damping_nm_s_rad"]
    cfg.actions.arm_action.gravity_stiffness = arm.stiffness
    cfg.actions.arm_action.class_type = CalibratedWristArm
    initial = cfg.scene.robot.init_state.joint_pos
    for index, angle in enumerate(path[0, 0], 1):
        initial[f"joint{index}"] = float(angle)

    # SDK 88 is the measured open aperture for the return, not the full 100% stroke.
    jaw = capture["jaw_preview_map"]
    grip = cfg.actions.gripper_action
    grip.class_type = ReturnJaw
    grip.relative, grip.opening_delta = True, contract["gripper_opening_delta"]
    grip.feedback_steps = contract["gripper_feedback_steps"]
    opening = jaw["policy_step"][jaw["sdk"].index(88)] / grip.feedback_steps
    ratio = jaw["pinch_rad"] / grip.open_command_expr["joint2_left_joint"]
    grip.close_command_expr = {k: v * ratio for k, v in grip.open_command_expr.items()}
    for key, opened in grip.open_command_expr.items():
        closed = grip.close_command_expr[key]
        initial[key] = closed + opening * (opened - closed)

    side = capture["cube_side_m"]
    table, cube = cfg.scene.table, cfg.scene.object
    table.init_state.pos = (*table.init_state.pos[:2], table_z)
    cube.spawn.scale = (side / 0.04,) * 3
    cube.spawn.mass_props[0].mass = 0.04
    cube.init_state.pos = tuple(centers[0].tolist())
    cube.init_state.rot = quat

    class ReturnReset(cfg.events.reset_object_position.func):
        def __call__(self, env, env_ids, pose_range, velocity_range, asset_cfg):
            obj = env.scene[asset_cfg.name]
            pose = obj.data.default_root_pose.torch[env_ids].clone()
            pose[:, :3] = pose.new_tensor(centers)[env_ids] + env.scene.env_origins[env_ids]
            obj.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
            obj.write_root_velocity_to_sim_index(
                root_velocity=obj.data.default_root_vel.torch[env_ids], env_ids=env_ids
            )

    cfg.events.reset_object_position.func = ReturnReset
    return cfg, opening


@torch.inference_mode()
def simulate(env, path, centers, opening, weights):
    sim = env.unwrapped
    sim.action_manager.get_term("arm_action").configure(weights)
    obs = env.get_observations()
    first = obs["policy"].cpu().numpy()
    if not (
        np.allclose(first[:, :6], path[0], rtol=0, atol=1e-5)
        and np.allclose(first[:, 14:17], centers, rtol=0, atol=1e-5)
        and np.allclose(abs(first[:, 17:21] @ sim.cfg.scene.object.init_state.rot), 1, rtol=0, atol=1e-6)
        and np.allclose(first[:, 12], opening, rtol=0, atol=1e-6)
    ):
        raise ValueError("PhysX did not initialize the requested return geometry")
    term = sim.action_manager.get_term("gripper_action")
    scale = sim.cfg.actions.arm_action.scale
    states, forces = [], []
    for tick, target in enumerate(torch.as_tensor(path, dtype=torch.float32, device=sim.device)):
        raw = obs["policy"][:, :34].clone()
        term.sample_feedback(raw)
        error = target - raw[:, :6]
        action = torch.zeros_like(raw[:, 27:34])
        action[:, :6] = (error / scale).clamp(-1, 1)
        action[:, 6] = ((opening - raw[:, 12]) / term.cfg.opening_delta).clamp(-1, 1)
        obs, _, done, _ = env.step(action)
        if done.any() or not torch.isfinite(obs["policy"]).all():
            raise RuntimeError(f"Reset or invalid observation at return tick {tick + 1}")
        states.append(obs["policy"][:, :21].clone())
        forces.append(progress(sim, update=False).values["force"].amax(dim=1))
    return torch.stack(states).cpu().numpy(), torch.stack(forces).cpu().numpy()


def audit(output, path, view_index, centers, opening, limits, capture, states, forces):
    q, cubes = states[:, :, :6], states[:, :, 14:17]
    visible, _ = marker_geometry(
        torch.from_numpy(q[view_index:].reshape(-1, 6)),
        states[view_index:, :, 14:21].reshape(-1, 7),
        capture,
        STEP_11_CLEAR_ROW,
    )
    opened = abs(states[:, :, 12] - opening) * capture["jaw_preview_map"]["feedback_steps"]
    j1 = np.rad2deg(q[:, :, 0])
    summary = dict(
        kind="empty_return_single_target_offline_interpolation",
        physical_acceptance=False,
        motion_commands=0,
        ticks=len(q),
        poses=len(q) * len(centers),
        num_envs=len(centers),
        stage_ticks=1,
        j1_min=float(j1.min()),
        j1_max=float(j1.max()),
        force=float(forces.max()),
        max_shift=float(np.linalg.norm(cubes - centers, axis=2).max()),
        open_error=float(opened.max()),
        end_open_error=float(opened[-1].max()),
        final_deg=float(np.rad2deg(abs(q[-8:] - path[-1])).max()),
        span=float(np.rad2deg(np.ptp(q[-8:], axis=0)).max()),
        lost_after_high=(~visible.reshape(-1, len(centers))).sum(axis=0).tolist(),
    )
    print(json.dumps(summary, allow_nan=False), flush=True)
    if not (
        np.all((limits[:, 0] <= q) & (q <= limits[:, 1]))
        and 90 <= j1.min() <= j1.max() <= 110
        and np.rad2deg(abs(q[0] - path[0])).max() <= 0.05
        and summary["final_deg"] <= 0.15
        and summary["span"] <= 0.15
        and 0 <= summary["force"] <= 0.05
        and summary["max_shift"] <= 0.002
        and summary["open_error"] <= 1
        and not any(summary["lost_after_high"])
    ):
        raise RuntimeError("Observation return did not pass all simulation checks")
    with (output / "approach_audit.npz").open("xb") as f:
        np.savez_compressed(f, qlog=q, cubes=cubes, forces=forces, openings=opened)
    with (output / "approach_audit.json").open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", nargs=6, type=float, required=True, help="Measured SDK degrees")
    parser.add_argument("--output", type=Path, required=True)
    add_launcher_args(parser)
    parser.set_defaults(visualizer=[])
    args, overrides = setup_preset_cli(parser)
    if overrides != ["physics=isaacsim_physx"]:
        parser.error("Use physics=isaacsim_physx without task overrides")
    sys.argv = [sys.argv[0], *overrides]
    output = args.output.resolve()
    if not output.is_dir() or any(output.glob("approach_audit.*")):
        parser.error("Expected an existing output directory with no prior approach audit")
    contract = json.loads(
        _checked(MODEL / "candidate/contract.json", "f5b53336d2832503cab735545fd8b825ed0314657b8fe739097a61c3ab985a6b")
    )
    capture = json.loads(_checked(MARK, "ff49d2aa3763454eec011600dfa1170157ce187d3e790c9b0fc951f34d7d3395"))
    if not uses_step_11(Path.home() / "450_wrist_camera"):
        parser.error("Expected the checked 11-degree camera mount")
    verify_step_11_view(capture)
    start = np.asarray(args.start)
    goal = OBSERVE
    centers, table_z, quat = tabletop(capture)
    limits = np.asarray(contract["joint_limits_rad"])
    # Linear interpolation stays inside the joint box if both endpoints do.
    endpoints = np.deg2rad(np.stack([start, goal]) + MODEL_ZERO_DEG)
    if not np.array_equal(start, start.round(2)) or not np.all(
        (limits[:, 0] <= endpoints) & (endpoints <= limits[:, 1])
    ):
        parser.error("Expected centidegree SDK feedback within the model joint limits")
    path, view_index = return_path(start, goal, len(centers))
    response = load_arm_response(MEASURED / "arm_response.json", capture)
    cfg, opening = configure(contract, capture, centers, path, response["drive"], table_z, quat)
    with launch_simulation(cfg, args):
        env = RslRlVecEnvWrapper(gym.make(TASK, cfg=cfg), clip_actions=1.0)
        try:
            states, forces = simulate(env, path, centers, opening, response["weights"])
            audit(output, path, view_index, centers, opening, limits, capture, states, forces)
        finally:
            env.close()


if __name__ == "__main__":
    main()
