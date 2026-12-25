"""Reuse calibrated deployment settings while measuring each new grasp independently.

Historical simulation results supply configuration, not a claim that a new cube
position has been simulated. No physics, CAD replay or trajectory tree is loaded.
"""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from mycobot450_isaaclab.utils.lift_arm_response import load_arm_response
from mycobot450_isaaclab.utils.lift_hybrid import WRIST_SCHEDULE
from mycobot450_isaaclab.utils.lift_wrist_return import is_observation_opening
from mycobot450_isaaclab.utils.lift_wrist_grasp import (
    BRAKE_DISTANCE_M,
    aligned_pinch_rotation,
    approach_for,
    approach_settings,
    bind_grasp,
    capture_center,
    check_recorded_grasp,
    region_reference,
)


def build_deployment_profile(source_path, capture_path, *, after_observation_return=False):
    """Read established settings and bind the current stationary camera capture."""
    source_path, capture_path = Path(source_path).resolve(), Path(capture_path).resolve()
    source_bytes, capture_bytes = source_path.read_bytes(), capture_path.read_bytes()
    source, capture = json.loads(source_bytes), json.loads(capture_bytes)
    previous = json.loads(Path(source["capture"]).read_bytes())
    if (
        source.get("simulation_only") is not True
        or source.get("start") != "capture"
        or source.get("forecast_only")
        or source.get("physical_acceptance") is False
        or source.get("num_envs", 0) < 1
        or source.get("successful") != source.get("num_envs")
        or source.get("completed") != source.get("num_envs")
        or source.get("wrist_cad_passed") is not True
        or not source.get("terminal_stop")
        or source.get("control_hz") != 30
        or source.get("hardware_schedule") != WRIST_SCHEDULE
        or source.get("placement_jitter_m") != 0.002
        or source.get("cube_side_m") != 0.030
        or not all(source.get(k) is True for k in (
            "center_pinch", "tabletop_pinch", "j1_sector", "calibrated_free_feedback", "integer_free_stroke_drive"
        ))
    ):
        raise ValueError("Deployment settings require an existing successful calibrated wrist profile")
    if (
        capture.get("kind") != "streaming_wrist_readonly"
        or capture.get("motion_commands") != 0
        or any(capture.get(k) for k in ("error", "end_check_error", "camera_cleanup_error"))
        or capture.get("extrinsic_source") != "validated"
        or capture.get("policy_sha256") != source["policy_sha256"]
        or capture.get("jaw_preview_map") != source["jaw_preview_map"]
        or source["jaw_preview_map"].get("motor_settings") != {"speed": 15, "torque": 20}
        or capture.get("native_f100_closing", False) != source.get("native_f100_closing", False)
    ):
        raise ValueError("Current capture is not a matching stationary wrist measurement")
    for key in (
        "camera_serial", "mount_from_camera", "wrist_fk_correction", "measurement_policy_sha256",
        "rgb_intrinsics", "rgb_manual", "depth_profile", "pose_estimator", "tag_corners",
        "marker_id", "marker_m", "cube_side_m", "center_pinch", "tabletop_pinch", "j1_sector",
    ):
        if capture.get(key) != previous.get(key):
            raise ValueError(f"Deployment calibration changed: {key}")
    zero = capture["encoder_start"]["get_zero_pos"]["result"]
    if zero != capture["encoder_end"]["get_zero_pos"]["result"] or zero != source["arm_response"]["zero_pos"]:
        raise ValueError("Joint zero changed before direct deployment")
    center = capture_center(capture)
    samples = capture["samples"]
    arm = np.asarray([s["sdk_angles"] for s in samples], dtype=float)
    if arm.shape != (len(samples), 6) or not np.isfinite(arm).all() or np.max(np.ptp(arm, axis=0)) > 0.15:
        raise ValueError("Current wrist capture must contain a stationary six-axis start")
    openings = np.asarray([s["opening"] for s in samples], dtype=float)
    if not np.isfinite(openings).all() or any(s["sdk_opening"] < 35 for s in samples):
        raise ValueError("Direct deployment requires the measured open, empty start")
    if after_observation_return:
        if not all(is_observation_opening(s["sdk_opening"]) for s in samples):
            raise ValueError("F100 left the observation opening range during capture")
        # With equal counts at adjacent SDK readings the arithmetic median is half a policy step.
        start_opening = np.sort(openings)[len(openings) // 2]
    else:
        start_opening = np.median(openings)
    plan = source["dynamic_grasp"]
    if plan.get("survey") is not None or not plan.get("align_grasp_yaw") or not plan.get("tabletop_handoff"):
        raise ValueError("Expected the established aligned tabletop deployment settings")
    runtime = {key: copy.deepcopy(source[key]) for key in (
        "policy_sha256", "control_hz", "hardware_schedule", "jaw_preview_map", "goal_base_m",
        "cube_side_m", "placement_jitter_m", "center_pinch", "native_f100_closing",
    )}
    # These two legacy names are consumed by the existing start/hold checks.
    # Their values come only from the present camera/encoder measurement.
    runtime.update(
        initial_cube_center_base_z_m=float(center[2]),
        assumed_table_z_m=float(capture["table_depth"]["table_z_at_tag_m"]),
        initial_simulated_opening=float(start_opening),
        dynamic_grasp={key: copy.deepcopy(plan[key]) for key in (
            "region", "align_grasp_yaw", "tabletop_handoff", "observation_start", "brake_distance_m"
        )},
    )
    if runtime["dynamic_grasp"]["brake_distance_m"] != BRAKE_DISTANCE_M:
        raise ValueError("Deployment stopping distance differs from the controller")
    arm_response = load_arm_response(source["arm_response"]["calibration_path"], capture)
    if arm_response["calibration_sha256"] != source["arm_response"]["calibration_sha256"]:
        raise ValueError("Arm response calibration changed")
    from lift_wrist_clearance import STEP_11_CLEAR_ROW, STEP_11_SHA256, verify_step_11_view

    view = source["predicted_rgb_geometry"]["bracket_clearance"]
    if view.get("bracket_step_sha256") != STEP_11_SHA256 or view.get("min_row_px") != STEP_11_CLEAR_ROW:
        raise ValueError("Deployment settings need the installed 11-degree wrist bracket")
    verify_step_11_view(capture)
    carry = source.get("wrist_carry_feedback", {})
    if carry.get("baseline") != "fresh_grip" or not carry.get("source_sha256"):
        raise ValueError("Deployment settings lack the existing carry feedback configuration")
    return dict(
        kind="wrist_direct_policy_profile_v1", runtime=runtime,
        arm_response=arm_response, min_marker_row=STEP_11_CLEAR_ROW,
        carry_source_sha256=carry["source_sha256"],
        provenance=dict(
            mode="direct_policy", current_start_simulated=False, trajectory_cad_checked=False,
            sdk_trajectory_replayed=False, source=str(source_path),
            source_sha256=hashlib.sha256(source_bytes).hexdigest(), capture=str(capture_path),
            capture_sha256=hashlib.sha256(capture_bytes).hexdigest(),
        ),
    )


def bind_direct_grasp(policy, profile, capture):
    """Configure orientation and closing center from today's cube, before connecting."""
    runtime, plan = profile["runtime"], profile["runtime"]["dynamic_grasp"]
    region = region_reference(plan["region"]["reference"], policy, capture["camera_serial"], runtime["goal_base_m"])
    if region != plan["region"] or policy.contract["policy_sha256"] != runtime["policy_sha256"]:
        raise ValueError("Direct policy or allowed placement region differs from the deployment settings")
    check_recorded_grasp(capture, region)
    center = capture_center(capture)
    arm = np.median([s["arm_position_rad"] for s in capture["samples"]], axis=0)
    route = approach_for(region, center, arm)
    if route != "original":
        raise ValueError("Direct tabletop deployment requires the aligned observation approach")
    rotation = Rotation.from_quat([s["cube_quaternion_xyzw"] for s in capture["samples"]]).mean()
    desired = aligned_pinch_rotation(policy, region, rotation)
    anchor = bind_grasp(
        policy, region, route, center, desired_xyzw=desired,
        observation=capture if plan["observation_start"] else None, tabletop_handoff=plan["tabletop_handoff"],
    )
    plan.update(approach=route, approach_settings=approach_settings(policy), center_base_m=center.tolist(),
                anchor_xy_policy_m=list(anchor[0]))
    return region
