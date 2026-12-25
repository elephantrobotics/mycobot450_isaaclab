"""Shared, camera-free Lift policy interface (all poses relative to robot base)."""

import hashlib
import json
from pathlib import Path

import torch

from .reach_policy import quat_mul, quat_rpy, read_kinematic_chain

OBSERVATION_FIELDS = {
    "arm_position_rad": 6,
    "arm_velocity_rad_s": 6,
    "gripper_opening": 1,
    "gripper_opening_velocity_s": 1,
    "cube_position_m": 3,
    "cube_quaternion_xyzw": 4,
    "cube_velocity_m_s": 3,
    "goal_position_m": 3,
    "previous_action": 7,
}
OBSERVATION_DIM = sum(OBSERVATION_FIELDS.values())
ACTION_SCALE = 0.02


def policy_period(contract, control_hz=None):
    """Select execution cadence without rewriting the model's training contract."""
    trained = contract["policy_dt_s"]
    if "wrist_carry_tracking" in contract:
        if contract["wrist_carry_tracking"] != {"control_hz": 30} or control_hz not in (None, 30):
            raise ValueError("Wrist carry tracking requires 30 Hz")
        control_hz = 30
    if control_hz is not None and control_hz not in (15, 30):
        raise ValueError("Lift control frequency must be 15 or 30 Hz")
    period = trained if control_hz is None else 1 / control_hz
    if not 0.02 <= trained <= 0.1 or not 0.02 <= period <= 0.1:
        raise ValueError("Unsupported Lift period")
    return period


def configure_control_timing(cfg, contract, control_hz=None):
    """Use whole physics steps; faster inference retains the validated wall-time horizon."""
    period = policy_period(contract, control_hz)
    decimation = round(period / cfg.sim.dt)
    if abs(decimation * cfg.sim.dt - period) > 1e-9:
        raise ValueError("Control period must be a whole number of physics steps")
    ratio = max(period, contract["policy_dt_s"]) / (cfg.sim.dt * cfg.decimation)
    cfg.episode_length_s *= ratio
    cfg.commands.object_pose.resampling_time_range = tuple(
        value * ratio for value in cfg.commands.object_pose.resampling_time_range
    )
    cfg.decimation = decimation
    return period


def canonical_cube_features(features: torch.Tensor) -> torch.Tensor:
    """Resolve quaternion sign using its largest component, away from the table-pose w=0 boundary."""
    result = features.clone()
    quat = features[:, 17:21]
    pivot = quat.gather(1, quat.abs().argmax(dim=1, keepdim=True))
    result[:, 17:21] = torch.where(pivot < 0, -quat, quat)
    return result


def gripper_target(opening, action, *, relative, delta=0.02):
    """Normalized measured-opening delta, or the legacy absolute-opening action."""
    if not 0 < delta <= 0.05:
        raise ValueError("Invalid F100 opening delta")
    bounded = action.clamp(-1, 1)
    return (opening.clamp(0, 1) + delta * bounded).clamp(0, 1) if relative else (bounded + 1) / 2


def rotate(quaternion: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    uv = torch.linalg.cross(quaternion[:, :3], vector)
    return vector + 2 * (quaternion[:, 3:] * uv + torch.linalg.cross(quaternion[:, :3], uv))


class LiftFeatureLayer(torch.nn.Module):
    """Deterministic geometry inside the export: 34 physical inputs -> 43 actor features."""

    def __init__(self):
        super().__init__()
        urdf = Path(__file__).resolve().parents[1] / "assets/data/robots/sim_450_f100/config/450_f100.urdf"
        chain = read_kinematic_chain(urdf)
        self.register_buffer("offsets", torch.tensor([joint["xyz"] for joint in chain]))
        self.register_buffer("rotations", torch.stack([quat_rpy(torch.tensor(joint["rpy"])) for joint in chain]))
        self.register_buffer("tcp_offset", torch.tensor([[0.15, 0.0, 0.0]]))
        self.register_buffer("down", torch.tensor([[0.0, 0.0, -1.0]]))

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        position = torch.zeros_like(raw[:, :3])
        rotation = torch.zeros_like(raw[:, :4])
        rotation[:, 3] = 1
        for index in range(7):
            position = position + rotate(rotation, self.offsets[index].expand_as(position))
            rotation = quat_mul(rotation, self.rotations[index].expand_as(rotation))
            if index < 6:
                half = raw[:, index] * 0.5
                joint = torch.stack((half * 0, half * 0, half.sin(), half.cos()), dim=-1)
                rotation = quat_mul(rotation, joint)
        tcp = position + rotate(rotation, self.tcp_offset.expand_as(position))
        inverse = torch.cat((-rotation[:, :3], rotation[:, 3:]), dim=-1)
        local_cube = rotate(inverse, raw[:, 14:17] - tcp)
        down_local = rotate(inverse, self.down.expand_as(position))
        return torch.cat((raw, local_cube, raw[:, 24:27] - raw[:, 14:17], down_local), dim=-1)


class LiftExport(torch.nn.Module):
    """Keep deployment inputs physical and include both geometry and normalization in JIT."""

    def __init__(self, actor):
        super().__init__()
        self.features = LiftFeatureLayer()
        self.actor = actor

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        return self.actor(self.features(raw))


class LiftPhasePolicy(torch.nn.Module):
    """Two learned actors in one export; blend from grasp to carry as the cube rises.

    The gate uses only the observed cube height. No expert, contact sensor, or
    hidden simulator state is needed, and a dropped cube returns to the grasp actor.
    """

    def __init__(self, grasp, carry, lower_height=0.08, upper_height=0.12):
        super().__init__()
        if not 0 < lower_height < upper_height:
            raise ValueError("Invalid Lift phase heights")
        self.grasp, self.carry = grasp, carry
        self.lower_height, self.upper_height = lower_height, upper_height

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        weight = ((raw[:, 16:17] - self.lower_height) / (self.upper_height - self.lower_height)).clamp(0, 1)
        return torch.lerp(self.grasp(raw).clamp(-1, 1), self.carry(raw).clamp(-1, 1), weight)


def hybrid_observation(sim_state, q_rad, dq_rad_s, opening, opening_velocity, previous_action):
    """Replace every robot-origin field; retain only simulated cube and task goal state."""
    state = dict(sim_state)
    state.update(
        arm_position_rad=q_rad,
        arm_velocity_rad_s=dq_rad_s,
        gripper_opening=opening,
        gripper_opening_velocity_s=opening_velocity,
        previous_action=previous_action,
    )
    return observation(**state)


def sdk_joint_targets(q_target, *, signs, zero_deg):
    if q_target.shape != (6,) or signs.shape != (6,) or zero_deg.shape != (6,):
        raise ValueError("Joint mapping requires six entries")
    if not all(torch.isfinite(t).all() for t in (q_target, signs, zero_deg)) or not (signs.abs() == 1).all():
        raise ValueError("Invalid joint mapping")
    return (torch.rad2deg(q_target) * signs + zero_deg).tolist()


def sdk_targets(q_target, gripper_action, *, signs, zero_deg, pinch_sdk, open_sdk):
    """Explicit calibrated robot mapping. SDK pinch must be measured, never guessed."""
    angles = sdk_joint_targets(q_target, signs=signs, zero_deg=zero_deg)
    if not isinstance(pinch_sdk, int) or not isinstance(open_sdk, int) or not 0 <= pinch_sdk < open_sdk <= 100:
        raise ValueError("F100 requires calibrated pinch/open SDK endpoints")
    action = torch.as_tensor(gripper_action)
    if action.numel() != 1 or not torch.isfinite(action).all():
        raise ValueError("Invalid F100 action")
    opening = float((action.clamp(-1, 1) + 1) / 2)
    return angles, round(pinch_sdk + opening * (open_sdk - pinch_sdk))


def observation(**state):
    """Identical assembly in simulation and hybrid deployment; never includes contacts."""
    if set(state) != set(OBSERVATION_FIELDS):
        raise ValueError("Lift observation fields do not match the state contract")
    batch = None
    parts = []
    for name, size in OBSERVATION_FIELDS.items():
        value = state[name]
        if value.ndim != 2 or value.shape[-1] != size or not torch.isfinite(value).all():
            raise ValueError(f"Invalid Lift observation: {name}")
        if batch is not None and len(value) != batch:
            raise ValueError("Inconsistent observation batch sizes")
        batch = len(value)
        parts.append(value)
    quat = state["cube_quaternion_xyzw"]
    if not torch.allclose(quat.norm(dim=-1), torch.ones_like(quat[:, 0]), atol=1e-3):
        raise ValueError("Cube quaternion must be unit XYZW")
    if ((state["gripper_opening"] < -0.05) | (state["gripper_opening"] > 1.05)).any():
        raise ValueError("Gripper opening is outside its calibrated range")
    return torch.cat(parts, dim=-1)


def wrist_sector_action(action, model_j1_rad, scale, sign, zero_deg):
    """Bound the target for the 90–110 degree SDK J1 tabletop setup."""
    if sign not in (-1, 1) or not 0 < scale <= 0.05:
        raise ValueError("Invalid wrist sector mapping or action scale")
    sdk_j1 = torch.rad2deg(model_j1_rad) * sign + zero_deg
    if not ((sdk_j1 >= 90.0) & (sdk_j1 <= 110.0)).all():
        raise ValueError("Measured SDK J1 outside tabletop sector")
    # Leave room for the position servo to settle inside the measured sector.
    desired = sdk_j1 + torch.rad2deg(scale * action[..., 0].clamp(-1, 1)) * sign
    target = desired.clamp(90.4, 109.65)
    bounded = action.clone()
    bounded[..., 0] = (torch.deg2rad(target - sdk_j1) * sign / scale).clamp(-1, 1)
    return bounded


def joint_targets(q, action, limits, scale=ACTION_SCALE):
    """Hold one measured-position-relative target for the complete policy period."""
    if q.shape[-1] != 6 or action.shape != (*q.shape[:-1], 7):
        raise ValueError("Expected six joints and seven actions")
    if not torch.isfinite(q).all() or not torch.isfinite(action).all():
        raise ValueError("Non-finite joint target input")
    if not 0 < scale <= 0.05:
        raise ValueError("Lift position delta scale must be inside (0, 0.05] rad")
    return torch.clamp(q + scale * action[..., :6].clamp(-1, 1), limits[..., 0], limits[..., 1])


def measurement_contract(candidate, parent):
    """Reuse the calibration source only when the scene and sensor settings match."""
    if candidate.get("wrist_grasp_finetune", {}).get("parent_sha256") != parent["policy_sha256"]:
        raise ValueError("Candidate does not identify the capture bundle as its measurement source")
    metadata = {
        "policy_sha256",
        "wrist_grasp_finetune",
        "wrist_carry_tracking",
        "wrist_carry_feedback",
        "adaptation",
        "adaptation_source_sha256",
        "adapted_output",
        "arm_weights_preserved_from_sha256",
        "independent_validation_passed",
        "independent_policy_validated",
        "deployment_validated",
        "simulation_validation_reports",
    }
    for key in (candidate.keys() | parent.keys()) - metadata:
        if key not in candidate or key not in parent or candidate[key] != parent[key]:
            raise ValueError(f"Candidate changed the capture bundle setting {key}")
    return parent


def check_wrist_recording(capture, candidate, source, recorder=None):
    """Verify which policy recorded the physical poses, independently of the replay actor."""
    digest = capture.get("policy_sha256")
    if recorder is not None:
        measurement_contract(recorder, source)
        allowed = (recorder["policy_sha256"],)
    else:
        allowed = (candidate["policy_sha256"], source["policy_sha256"])
    if digest not in allowed or capture.get("measurement_policy_sha256", digest) != source["policy_sha256"]:
        raise ValueError("Wrist recording or its measured calibration belongs to a different policy")


class LiftPolicy:
    def __init__(self, bundle):
        bundle = Path(bundle)
        self.contract = json.loads((bundle / "contract.json").read_text())
        if (
            self.contract.get("interface") != "lift_state_v1"
            or self.contract["observation_fields"] != OBSERVATION_FIELDS
        ):
            raise ValueError("Unsupported Lift bundle")
        path = bundle / "policy.pt"
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.contract["policy_sha256"]:
            raise ValueError("Lift policy hash mismatch")
        self.model = torch.jit.load(str(path), map_location="cpu").eval()
        # TorchScript's first executions specialize the graph. Complete that work
        # before a controller starts its feedback clock or contacts hardware.
        sample = torch.zeros(1, OBSERVATION_DIM)
        sample[0, :6] = torch.tensor(self.contract["home_rad"])
        sample[0, 12] = 1.0
        sample[0, 14:17] = torch.tensor([0.25, 0.0, 0.025])
        sample[0, 20] = 1.0
        sample[0, 24:27] = torch.tensor([0.28, 0.0, 0.2])
        for _ in range(5):
            self.infer(sample)

    @torch.inference_mode()
    def infer(self, obs):
        if obs.ndim != 2 or obs.shape[-1] != OBSERVATION_DIM or not torch.isfinite(obs).all():
            raise ValueError("Expected finite Lift observations")
        action = self.model(obs)
        if action.shape != (len(obs), 7) or not torch.isfinite(action).all():
            raise ValueError("Invalid Lift policy action")
        return action.clamp(-1, 1)
