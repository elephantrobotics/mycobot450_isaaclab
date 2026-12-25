"""Export Lift-State tabletop grasp and carry candidates for simulation evaluation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from mycobot450_isaaclab.utils.lift_kinematics import CarryKinematics, KinematicCarryBaseline
from mycobot450_isaaclab.utils.lift_policy import LiftPolicy, measurement_contract, rotate
from mycobot450_isaaclab.utils.lift_table import face_aligned_rotation


def grasp_labels(raw, raising, start_q, table_center_z, pad_depth, fk, contract):
    """Relabel nearby demonstration states with the same fingertip position servo as the teacher."""
    origin, rotation, jacobian = fk.mount(raw)
    offset = rotate(rotation, raw.new_tensor([pad_depth, -0.0012, 0.0]).expand_as(origin))
    pad = origin + offset
    angular = jacobian[:, 3:]
    linear = jacobian[:, :3] + torch.linalg.cross(angular.transpose(1, 2), offset[:, None]).transpose(1, 2)
    target = raw[:, 14:17].clone()
    target[:, 2] = table_center_z
    target[raising] = pad[raising] + raw.new_tensor([0.0, 0.0, 0.015])
    jac = torch.cat((linear, 0.09 * angular), dim=1)
    # Penalize J1 motion more strongly in this side-facing tabletop sector.
    regularizer = torch.diag(raw.new_tensor([0.12, 0.05, 0.05, 0.05, 0.05, 0.05]).square())
    rhs = linear.transpose(1, 2) @ (target - pad).unsqueeze(-1) + regularizer @ (
        (start_q - raw[:, :6]) * 0.04
    ).unsqueeze(-1)
    delta = torch.linalg.solve(jac.transpose(1, 2) @ jac + regularizer, rhs).squeeze(-1)
    arm = (0.65 * delta / contract["arm_action_scale_rad"]).clamp(-0.6, 0.6)
    jaw = ((contract["carry_gripper_opening"] - raw[:, 12:13]) / contract["gripper_opening_delta"]).clamp(-1, 1)
    return torch.cat((arm, jaw), dim=1)


def load_demos(path, contract):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        x, y, raising, steps, stable = (data[k] for k in ("observations", "labels", "raising", "steps", "stable_hold"))
    if (
        meta["kind"] != "wrist_tabletop_grasp_demos_v1"
        or meta["source_policy_sha256"] != contract["policy_sha256"]
        or meta["control_hz"] != 30
        or not 0.14 <= meta["pad_depth_m"] <= 0.17
    ):
        raise ValueError("Expected 30 Hz tabletop demonstrations for this parent")
    if (
        x.ndim != 3
        or x.shape[-1] != 34
        or y.shape != (*x.shape[:2], 7)
        or raising.shape != x.shape[:2]
        or raising.dtype != bool
        or steps.shape != (x.shape[1],)
        or stable.shape != steps.shape
        or not stable.all()
        or len(steps) < 4
        or steps.min() < 1
        or steps.max() > len(x)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or np.abs(y).max() > 1
    ):
        raise ValueError("Invalid successful 34-observation, seven-action simulation trajectories")
    valid = (np.arange(len(x))[:, None] < steps) & (x[:, :, 16] < contract["carry_handoff_height_m"][1] + 0.004)
    # Hold out whole episodes so that neighbouring ticks never straddle the split.
    holdout = np.arange(x.shape[1]) < max(2, x.shape[1] // 5)
    train, test = valid & ~holdout, valid & holdout
    return meta, x[0, 0], x[train], raising[train], x[test], y[test], int(holdout.sum()), len(steps)


def grasp_support(obs: torch.Tensor, centers: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    sample = torch.cat((obs[:, :6], obs[:, 14:16]), dim=1) / scale
    distance = (sample[:, None] - centers).abs().amax(dim=2).amin(dim=1, keepdim=True)
    return (6.0 - distance).clamp(0.0, 1.0)


class LocalGrasp(torch.nn.Module):
    """Use the fitted grasp only near demonstrated arm configurations and cube XY."""

    def __init__(self, parent, local, examples):
        super().__init__()
        self.features = parent.features
        self.base_actor, self.local_actor = parent.actor, local.actor
        self.register_buffer("scale", torch.tensor([0.022] * 6 + [0.003] * 2))
        self.register_buffer("centers", self.coordinates(examples) / self.scale)

    def coordinates(self, obs):
        return torch.cat((obs[:, :6], obs[:, 14:16]), dim=1)

    def forward(self, obs):
        weight = grasp_support(obs, self.centers, self.scale)
        features = self.features(obs)
        if torch.all(weight == 0):
            return self.base_actor(features).clamp(-1, 1)
        local = self.local_actor(features).clamp(-1, 1)
        if torch.all(weight == 1):
            return local
        return torch.lerp(self.base_actor(features).clamp(-1, 1), local, weight)


class CarryTracking(torch.nn.Module):
    """Correct sustained arm velocity error during carry using the last dispatched action."""

    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        original = self.base(raw)
        desired = original[:, :6]
        previous = raw[:, 27:33]
        # Nominal unloaded speed per unit action: (400 / 80) per second * 0.05 rad.
        measured = raw[:, 6:12] / 0.25
        corrected = previous + 0.015 * (desired - previous) + 0.15 * (desired - measured)
        weight = ((raw[:, 16:17] - 0.06) / 0.02).clamp(0, 1)
        arm = torch.lerp(desired, corrected.clamp(-1, 1), weight)
        return torch.cat((arm, original[:, 6:]), dim=1)


class WristGraspOffset(torch.nn.Module):
    """Offset the arm's tabletop grasp point across the finger pads to keep the top tag in view."""

    def __init__(self, base, offset_m, centers, scale):
        super().__init__()
        self.base = base
        self.kinematics = CarryKinematics("free")
        self.register_buffer("offset", torch.tensor([0.0, 0.0, offset_m]))
        self.register_buffer("centers", centers)
        self.register_buffer("scale", scale)

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        original = self.base(raw)
        weight = ((0.060 - raw[:, 16:17]) / 0.025).clamp(0, 1)
        weight = weight * grasp_support(raw, self.centers, self.scale)
        if torch.all(weight == 0):
            return original
        _, rot, _ = self.kinematics.mount(raw)
        lateral = rotate(rot, self.offset.expand_as(raw[:, 14:17]))
        grasp = raw.clone()
        grasp[:, 14:16] += lateral[:, :2]
        arm = torch.lerp(original[:, :6], self.base(grasp)[:, :6], weight)
        return torch.cat((arm, original[:, 6:]), dim=1)


def export_tracking_carry(parent, output):
    c = parent.contract
    if (
        not c.get("wrist_grasp_finetune")
        or "wrist_carry_tracking" in c
        or c["arm_velocity_estimator"] != "finite_difference"
        or c["carry_orientation"] != "free"
        or c["carry_handoff_height_m"][1] != 0.06
        or c["arm_action_scale_rad"] != 0.05
        or c["carry_action_gain"] != 0.25
    ):
        raise ValueError("Expected the tabletop grasp candidate with the original free carry and arm scaling")
    save_wrist_candidate(
        parent,
        output,
        CarryTracking(parent.model),
        "wrist_carry_velocity_tracking",
        wrist_carry_tracking={"control_hz": 30},
    )


def save_wrist_candidate(parent, output, actor, adaptation, **details):
    model = torch.jit.script(actor.eval())
    output.mkdir(parents=True, exist_ok=False)
    dest = output / "policy.pt"
    model.save(str(dest))
    contract = dict(
        parent.contract,
        policy_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
        adaptation=adaptation,
        adaptation_source_sha256=parent.contract["policy_sha256"],
        simulation_validation_reports=[],
        deployment_validated=False,
        independent_validation_passed=False,
        independent_policy_validated=False,
        **details,
    )
    (output / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    LiftPolicy(output)
    print(f"Saved {adaptation} candidate in {output}", flush=True)


def tune_table_approach(body, joint_limits_rad, center_deg, gain):
    """Move the local approach's activation center without widening its support or changing the fallback."""
    site = getattr(body, "site", None)
    if not isinstance(site, torch.Tensor) or site.shape != (8,) or not hasattr(body, "gain"):
        raise ValueError("Expected a local tabletop approach with a six-joint and two-position reference")
    center = np.deg2rad(center_deg)
    limits = np.asarray(joint_limits_rad)[1:4]
    if (center.shape != (3,) or limits.shape != (3, 2)
            or not np.all((limits[:, 0] <= center) & (center <= limits[:, 1]))):
        raise ValueError("Approach center must be inside the model's J2, J3 and J4 limits")
    if not np.isfinite(gain) or not 0 < gain <= body.gain:
        raise ValueError("Approach gain must be positive and no higher than the parent's")
    updated = site.clone()
    updated[1:4] = site.new_tensor(center)
    body.site = updated
    body.gain = float(gain)


def retarget_table(
    parent, capture_path, pad_mm, pitch_deg, output, *,
    settled_probe=False, approach_center_deg=None, approach_gain=None, align_faces=False, center_pinch=False,
):
    """Rebind the near-table references once, before the object moves. No online fitting."""
    from scipy.spatial.transform import Rotation

    from mycobot450_isaaclab.utils.lift_vision import tabletop_frame

    raw = capture_path.read_bytes()
    capture = json.loads(raw)
    actor = parent.model
    samples = capture.get("samples", [])
    if (
        not hasattr(actor, "approach") or not hasattr(actor.approach, "table_anchor")
        or capture.get("kind") != "streaming_wrist_readonly"
        or capture.get("error") or capture.get("motion_commands") != 0
        or capture.get("policy_sha256") != parent.contract["policy_sha256"]
        or capture.get("extrinsic_source") != "validated"
        or capture.get("marker_id") != 3 or capture.get("marker_m") != 0.022
        or capture.get("cube_side_m") != 0.030
        or len({s["exposure_s"] for s in samples}) < 5
    ):
        raise ValueError("Expected a matching calibrated tabletop policy and a read-only ID 3 capture")
    q = np.array([s["sdk_angles"] for s in samples])
    xyz = np.array([s["cube_position_m"] for s in samples])
    table = capture["table_depth"]
    z = table["table_z_at_tag_m"]
    center = np.median(xyz, axis=0)
    if (
        not np.isfinite(q).all() or not np.isfinite(xyz).all()
        or np.ptp(q, axis=0).max() > 0.2 or np.ptp(xyz, axis=0).max() > 0.003
        or not abs(table["tag_height_m"] - 0.030) <= 0.003
        or not abs(center[2] - z - 0.015) <= 0.003
        or len({s["sdk_opening"] for s in samples}) != 1
        or not np.isfinite([*pad_mm, pitch_deg]).all() or abs(pad_mm[2]) > 15
    ):
        raise ValueError("Need a stationary tabletop cube, stationary wrist and a finite pad reference")
    rotations = Rotation.from_quat([s["cube_quaternion_xyzw"] for s in samples])
    cube = rotations.mean()
    if (rotations * cube.inv()).magnitude().max() > np.deg2rad(3):
        raise ValueError("Cube orientation is not stationary")
    yaw, edge = tabletop_frame(center, cube.as_quat(), policy=parent, camera_serial=capture["camera_serial"])
    if not np.allclose([yaw, edge], [capture["policy_yaw_rad"], capture["cube_edge_rotation_rad"]]):
        raise ValueError("Inconsistent observation frame in tabletop capture")
    # The gripper can close across either pair of parallel faces. Keep the nearest
    # quarter turn and leave the global observation frame and the carry target fixed.
    local = Rotation.from_euler("z", -yaw)
    body = actor.approach
    # The activation gate was fitted in an earlier yaw frame. Compare the actual
    # base-frame goal, not that gate's rounded local center.
    goal = parent.contract["wrist_grasp_finetune"]["table_reference"]["goal_base_m"]
    if capture["preview_goal_base_m"] != goal:
        raise ValueError("The tabletop reference must use the existing transport goal")
    if (approach_center_deg is None) != (approach_gain is None):
        raise ValueError("Specify both the approach center and its gain")
    if approach_center_deg is not None:
        tune_table_approach(body, parent.contract["joint_limits_rad"], approach_center_deg, approach_gain)
    if settled_probe:
        if type(getattr(body, "settled_probe", None)) is not bool:
            raise ValueError("The parent approach has no settled-probe switch")
        # Suppress the vertical probe while the measured opening is still changing.
        # The controller still needs the actual F100 ACK and a fresh optical baseline.
        body.settled_probe = True
    axis = (local * cube).as_matrix()[:, 0]
    angle = (np.arctan2(axis[1], axis[0]) + np.pi / 4) % (np.pi / 2) - np.pi / 4
    if align_faces:
        # An absolute target avoids accumulating a yaw correction each time a
        # camera observation is bound to an already retargeted checkpoint.
        orientation = face_aligned_rotation(local * cube, pitch_deg)
    else:
        orientation = (Rotation.from_euler("z", angle) * Rotation.from_quat(body.desired_rotation.numpy())
                       * Rotation.from_euler("y", pitch_deg, degrees=True))
    # Some checkpoints share storage with the fallback approach. Rebind only
    # these buffers so fallback and learned carry tensors remain unchanged.
    body.table_anchor = body.table_anchor.new_tensor(local.apply(center)[:2])
    body.anchor = body.anchor.new_tensor(pad_mm) / 1000
    body.desired_rotation = body.desired_rotation.new_tensor(orientation.as_quat())
    body.z0 = float(z + 0.015)
    reference = dict(
        source=str(capture_path.resolve()), source_sha256=hashlib.sha256(raw).hexdigest(),
        parent_policy_sha256=capture["policy_sha256"], camera_serial=capture["camera_serial"],
        mount_from_camera=capture["mount_from_camera"], cube_base_m=center.tolist(),
        fixed_xy_policy_m=body.table_anchor.tolist(), table_z_m=z, policy_yaw_rad=yaw,
        pad_center_mm=list(pad_mm),
        goal_base_m=capture["preview_goal_base_m"],
    )
    if align_faces:
        reference.update(face_pitch_deg=pitch_deg, desired_xyzw=orientation.as_quat().tolist())
    else:
        reference.update(yaw_delta_deg=float(np.rad2deg(angle)), pitch_delta_deg=pitch_deg)
    if approach_center_deg is not None:
        reference.update(approach_center_deg=list(approach_center_deg), approach_gain=body.gain)
    grasp = dict(parent.contract["wrist_grasp_finetune"], table_reference=reference)
    if center_pinch:
        if not align_faces or not settled_probe or grasp.get("native_f100_closing") != "measured_feedback":
            raise ValueError("Centered pinch requires face alignment, settled probe and measured F100 feedback")
        grasp["center_pinch"] = True
    else:
        grasp.pop("center_pinch", None)
    if settled_probe:
        grasp["centered_tabletop_probe"] = dict(grasp.get("centered_tabletop_probe", {}), settled_probe=True)
    save_wrist_candidate(parent, output, actor, "wrist_table_retarget", wrist_grasp_finetune=grasp)


def export_local_grasp(parent, local, demos, output):
    c = local.contract
    measurement_contract(c, parent.contract)
    evidence = c["wrist_grasp_finetune"]
    if hashlib.sha256(demos.read_bytes()).hexdigest() != evidence["demonstrations_sha256"]:
        raise ValueError("The grasp demonstrations do not match the local fit")
    _, _, _, _, test, _, _, _ = load_demos(demos, parent.contract)
    original = parent.model
    if original.mask_grasp_goal or not original.hold_carry_gripper:
        raise ValueError("Expected the unmasked grasp and fixed F100 carry hold")
    # Demos are ordered by time, then by episode. Keep all training trajectories
    # and thin in time rather than accidentally selecting every nth episode.
    with np.load(demos, allow_pickle=False) as data:
        x, steps = data["observations"], data["steps"]
        keep = (np.arange(len(x))[:, None] < steps) & (x[:, :, 16] < original.handoff_end + 0.004)
        keep[:, : evidence["holdout_episodes"]] = False
        keep[np.arange(len(x)) % 4 != 0] = False
        centers = torch.from_numpy(x[keep])
    local_grasp = LocalGrasp(original.learned, local.model.learned, centers)
    model = torch.jit.script(
        KinematicCarryBaseline(
            local_grasp,
            original.action_scale,
            c["carry_orientation"],
            handoff=(original.handoff_start, original.handoff_end),
            carry_opening=original.carry_opening,
            gripper_delta=original.gripper_delta,
            carry_gain=original.carry_gain,
        ).eval()
    )
    with torch.no_grad():
        sample = torch.from_numpy(test.copy())
        sample[:, 16] = torch.linspace(original.handoff_end + 0.001, 0.27, len(sample))
        torch.testing.assert_close(model(sample), original(sample), rtol=0, atol=0)
    output.mkdir(parents=True, exist_ok=False)
    dest = output / "policy.pt"
    model.save(str(dest))
    details = dict(evidence)
    details.pop("measured_tabletop_sim_acceptance", None)
    details.update(
        local_weights_sha256=c["policy_sha256"],
        support_dimensions="model_joints_rad_and_cube_xy_m",
        support_centers=len(centers),
        local_radius_sigma=5,
        parent_radius_sigma=6,
    )
    out_contract = dict(
        c,
        policy_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
        wrist_grasp_finetune=details,
        adaptation="local_grasp_with_frozen_parent_outside_demonstrations",
        simulation_validation_reports=[],
        deployment_validated=False,
        independent_validation_passed=False,
        independent_policy_validated=False,
    )
    (output / "contract.json").write_text(json.dumps(out_contract, indent=2) + "\n")
    LiftPolicy(output)
    print(f"Saved local grasp candidate with {len(centers)} training centers in {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    method = parser.add_mutually_exclusive_group(required=True)
    method.add_argument("--demonstrations", type=Path)
    method.add_argument("--tracking-carry", action="store_true", help="Add 30 Hz arm tracking after grasp handoff")
    method.add_argument("--grasp-offset-mm", type=float, help="Offset the tabletop grasp across the F100 pads")
    method.add_argument("--table-capture", type=Path, help="Rebind the tabletop references of a fixed-table candidate")
    parser.add_argument("--pad-center-mm", type=float, nargs=3, metavar=("X", "Y", "Z"))
    pitch = parser.add_mutually_exclusive_group()
    pitch.add_argument("--wrist-pitch-deg", type=float, help="Additional pitch about the local closing axis")
    pitch.add_argument("--face-pitch-deg", type=float, help="Align with the cube faces at this tilt from vertical")
    parser.add_argument("--center-pinch", action="store_true", help="Use the calibrated final pinch on 30 mm cubes")
    parser.add_argument(
        "--approach-center-deg", type=float, nargs=3, metavar=("J2", "J3", "J4"),
        help="Local tabletop approach center in model joint degrees, paired with --approach-gain",
    )
    parser.add_argument("--approach-gain", type=float, help="Approach correction gain in the candidate policy")
    parser.add_argument(
        "--settled-probe", action="store_true", help="Use the parent approach's jaw-velocity gate before lifting"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--local-candidate", type=Path, help="Restrict an existing fitted grasp to its demonstration region"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new candidate directory")
    torch.manual_seed(855)
    parent = LiftPolicy(args.bundle)
    contract = parent.contract
    if contract.get("architecture") != "learned_grasp_with_explicit_kinematic_carry_and_f100_hold":
        parser.error("Expected a parent with a fixed kinematic carry and F100 hold")
    if args.table_capture:
        align = args.face_pitch_deg is not None
        tilt = args.face_pitch_deg if align else args.wrist_pitch_deg
        if args.local_candidate or args.pad_center_mm is None or tilt is None:
            parser.error("--table-capture requires --pad-center-mm and one pitch option without --local-candidate")
        retarget_table(
            parent, args.table_capture, args.pad_center_mm, tilt, args.output, align_faces=align,
            settled_probe=args.settled_probe, approach_center_deg=args.approach_center_deg,
            approach_gain=args.approach_gain, center_pinch=args.center_pinch,
        )
        return
    if args.settled_probe or args.center_pinch:
        parser.error("Pinch tuning requires --table-capture")
    if args.approach_center_deg is not None or args.approach_gain is not None:
        parser.error("Approach tuning requires --table-capture")
    if args.pad_center_mm is not None or args.wrist_pitch_deg is not None or args.face_pitch_deg is not None:
        parser.error("Pad geometry is only used with --table-capture")
    if args.grasp_offset_mm is not None:
        if (
            args.local_candidate
            or not 0 < args.grasp_offset_mm <= 15
            or contract.get("wrist_carry_tracking") != {"control_hz": 30}
            or "grasp_offset_mm" in contract["wrist_grasp_finetune"]
        ):
            parser.error("Expected a fresh 30 Hz wrist candidate and an offset within the 30 mm cube half-width")
        learned = parent.model.base.learned
        grasp = dict(contract["wrist_grasp_finetune"], grasp_offset_mm=args.grasp_offset_mm)
        save_wrist_candidate(
            parent,
            args.output,
            WristGraspOffset(parent.model, args.grasp_offset_mm / 1000, learned.centers, learned.scale),
            "wrist_grasp_offset",
            wrist_grasp_finetune=grasp,
        )
        return
    if args.tracking_carry:
        if args.local_candidate:
            parser.error("--local-candidate requires --demonstrations")
        export_tracking_carry(parent, args.output)
        return
    if args.local_candidate:
        export_local_grasp(parent, LiftPolicy(args.local_candidate), args.demonstrations, args.output)
        return
    meta, start, x, phase, test_x, test_y, held_out, count = load_demos(args.demonstrations, contract)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = parent.model.to(device)
    actor = model.learned.actor
    fk = CarryKinematics().to(device)
    x, phase, start, test_x, test_y = [torch.as_tensor(a, device=device) for a in (x, phase, start, test_x, test_y)]
    stage = torch.where(phase, 2, torch.where(x[:, 12] < 0.24, 1, 0))
    weights = torch.bincount(stage)[stage].float().reciprocal()
    indices = torch.multinomial(weights, 1024 * 160, replacement=True)
    features, labels = [], []
    with torch.no_grad():
        for i, batch in enumerate(indices.split(1024)):
            raw = x[batch].clone()
            if i % 5:
                for field, noise in (
                    (slice(0, 6), 0.022),
                    (slice(6, 12), 0.14),
                    (slice(14, 16), 0.003),
                    (16, 0.0004),
                    (slice(21, 24), 0.015),
                    (slice(27, 34), 0.22),
                    (13, 0.05),
                ):
                    raw[:, field] += torch.randn_like(raw[:, field]) * noise
            features.append(model.learned.features(raw))
            labels.append(grasp_labels(raw, phase[batch], start[:6], start[16], meta["pad_depth_m"], fk, contract))
        features, labels = torch.cat(features), torch.cat(labels)
        validation = model.learned.features(test_x)
    optimizer = torch.optim.Adam(actor.parameters(), lr=0.0006)
    best_loss = float("inf")
    best = None
    for step in range(3200):
        batch = torch.randint(len(features), (768,), device=device)
        loss = (actor(features[batch]) - labels[batch]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step in (1700, 2500):
            optimizer.param_groups[0]["lr"] *= 0.4
        if (step + 1) % 400 == 0:
            with torch.no_grad():
                held_out_loss = (actor(validation) - test_y).square().mean().item()
            print(f"Step {step + 1}, held-out demonstration MSE {held_out_loss:.6f}", flush=True)
            if held_out_loss < best_loss:
                best_loss = held_out_loss
                best = {k: v.clone() for k, v in actor.state_dict().items()}
    if best is None:
        raise ValueError("No finite validation loss")
    actor.load_state_dict(best)
    model.cpu().eval()
    # Test the entire seven-output handoff against a fresh copy of the original network.
    carry = test_x.cpu().clone()
    carry[:, 16] = torch.linspace(contract["carry_handoff_height_m"][1] + 0.001, 0.27, len(carry))
    with torch.no_grad():
        reference = LiftPolicy(args.bundle).model(carry)
        if not torch.equal(model(carry), reference):
            raise ValueError("The original carry outputs changed")
    args.output.mkdir(parents=True, exist_ok=False)
    dst = args.output / "policy.pt"
    model.save(str(dst))
    digest = contract["policy_sha256"]
    candidate = dict(contract)
    candidate.pop("arm_weights_preserved_from_sha256", None)
    candidate.update(
        policy_sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),
        adaptation_source_sha256=digest,
        adaptation="simulation_demonstration_behavior_cloning",
        adapted_output="learned_grasp_and_f100",
        independent_validation_passed=False,
        independent_policy_validated=False,
        deployment_validated=False,
        simulation_validation_reports=[],
        wrist_grasp_finetune=dict(
            parent_sha256=digest,
            simulation_only=True,
            control_hz=30,
            seed=855,
            demonstrations_sha256=hashlib.sha256(args.demonstrations.read_bytes()).hexdigest(),
            training_episodes=count - held_out,
            holdout_episodes=held_out,
            validation_mse=best_loss,
            identical_carry_outputs=len(carry),
        ),
    )
    (args.output / "contract.json").write_text(json.dumps(candidate, indent=2) + "\n")
    LiftPolicy(args.output)
    print(f"Saved {dst}; all seven carry outputs matched on {len(carry)} observations.", flush=True)


if __name__ == "__main__":
    main()
