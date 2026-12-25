"""One camera-guided Lift-State trial from a fresh capture or a simulated start."""

import argparse
import hashlib
import json
import math
import signal
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
from lift_deploy import check_validation
from lift_wrist_readonly import rgb_arguments, run_capture
from lift_wrist_replay import RecordedSDK, status_poll_due, terminal_write_ticks
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from mycobot450_isaaclab.utils.lift_arm_response import load_arm_response
from mycobot450_isaaclab.utils.lift_hybrid import (
    ARM_ACK_BUDGET_S,
    PINCH_CONFIRM_TIMEOUT_S,
    QUIET_ARM_WRITE_TICKS,
    WRIST_ARM_WATCHDOG_S,
    WRIST_SCHEDULE,
    WristPinchHold,
    wrist_arm_ack_options,
    wrist_arm_write_due,
)
from mycobot450_isaaclab.utils.lift_vision import (
    CENTERED_CLOSE_OPENING_SDK,
    OPEN_TABLETOP_SDK,
    WRIST_BRACKET_CLEAR_ROW,
    WristGripRecheck,
    WristHold,
    WristOpenContactRecheck,
    WristPinchRecheck,
    WristTurnRecheck,
    at_tabletop_start,
    centered_pinch,
    loaded_drive_sdk,
)
from mycobot450_isaaclab.utils.lift_wrist_grasp import BRAKE_DISTANCE_M, check_center, lock_center
from mycobot450_isaaclab.utils.lift_wrist_return import MotionReported, check_return_idle, is_observation_opening
from mycobot450_isaaclab.utils.robot_interface import NativePro450Interface, _check_robot_status, read_encoder_reference

# Several 8-tick tool periods can pass before a one-count change in the F100 readback.
CLOSING_STALL_S = 2.0


def require_hand_eye(cal):
    rows = cal.get("held_out", [])
    if cal.get("stage") not in (None, "validated") or len(rows) < 4 or len({r["capture"] for r in rows}) != len(rows):
        raise ValueError("Hand-eye calibration lacks independent held-out validation")
    if not all(0 <= r[k] <= 3 for r in rows for k in ("translation_mm", "rotation_deg")):
        raise ValueError("Hand-eye held-out errors exceed 3 mm / 3 degrees")


class WristMilestones:
    """Intersect observed cube motion with intervals bracketed by independent F100 grip confirmations."""

    def __init__(self, seconds):
        self.hold = WristHold(max(2.0, seconds))
        self.grip_from = self.last_request = self.last_exposure = None
        self.baseline = self.crossing = self.lift = self.goal_hold = None

    def interrupt(self):
        self.hold.since = None
        self.hold.history.clear()
        self.baseline = self.crossing = None
        self.last_exposure = None

    def update(self, row, stream, now, goal, start_z, arm_acknowledged, *, rest_z):
        stamp, xyz = row["exposure_s"], row["cube_position_m"]
        request, received = stream.status_time, stream.status_received
        if stream.status != 2 or not (request <= received <= now and received - request <= 9 / 30):
            self.grip_from = self.last_request = None
            self.interrupt()
            return False
        if self.last_request is None or not 0 <= request - self.last_request <= 9 / 30:
            self.interrupt()
            self.grip_from = received
        self.last_request = request
        if self.last_exposure is not None and not 0 <= stamp - self.last_exposure <= 0.1:
            self.interrupt()
        if stamp < self.grip_from or stamp == self.last_exposure or row.get("reused_exposure"):
            return False
        self.last_exposure = stamp
        if self.lift is None:
            mount = np.asarray(row["base_from_mount"])
            if self.baseline is None and abs(xyz[2] - start_z) <= 0.003:
                point = mount[:3, :3].T @ (np.asarray(xyz) - mount[:3, 3])
                self.baseline = stamp, xyz[2], point
            if self.baseline is not None and self.crossing is None and arm_acknowledged:
                began, z0, point = self.baseline
                rise = xyz[2] - z0
                carried_rise = (mount[2, :3] @ point + mount[2, 3]) - z0
                if rise >= 0.020 and carried_rise >= 0.020:
                    self.crossing = dict(
                        start_exposure_s=began,
                        exposure_s=stamp,
                        start_z_m=z0,
                        cube_rise_m=rise,
                        gripper_point_rise_m=float(carried_rise),
                        control_tick=row["control_tick"],
                    )
            if self.crossing is not None and self.crossing["exposure_s"] <= request and now - request <= 9 / 30:
                self.lift = dict(self.crossing, grip_from_s=self.grip_from, confirming_request_s=request)
        # Score optics on its exposure clock. A slow positive reply can confirm earlier
        # exposures, but a future or overdue poll cannot add time to either milestone.
        stable = self.hold.update(stamp, xyz, row["cube_quaternion_xyzw"], row["cube_velocity_m_s"], goal, rest_z, True)
        if not stable or self.lift is None or now - request > 9 / 30:
            return False
        began = max(self.grip_from, self.hold.since, self.lift["exposure_s"])
        end = min(stamp, request)
        if end - began < self.hold.seconds:
            return False
        self.goal_hold = dict(
            start_s=began,
            end_s=end,
            seconds=end - began,
            goal_base_m=list(goal),
            cube_position_m=list(xyz),
            goal_error_m=float(np.linalg.norm(np.subtract(xyz, goal))),
        )
        return True


def verified_zero(snapshot):
    for method in ("get_zero_pos", "get_servo_encoders"):
        entry = snapshot.get(method, {})
        values = entry.get("result")
        if (
            entry.get("error")
            or not isinstance(values, list)
            or len(values) != 6
            or any(type(v) is not int for v in values)
        ):
            raise RuntimeError("Unreadable arm encoder reference")
    return snapshot["get_zero_pos"]["result"]


def check_grasp_idle(robot, report, counts_per_deg, *, allow_recheck, after_observation_return=False,
                     clock=time.monotonic, sleep=time.sleep):
    """Resolve one isolated moving flag before an open-jaw start. Never retry a command."""
    client = robot.client
    try:
        return check_return_idle(client)
    except MotionReported:
        if not allow_recheck:
            raise

    # On the 2.0.0 controller we observed 2B 00 -> 01 -> 00 with identical joint replies.
    # Require independent evidence of rest since connection, including the flagged interval.
    began = clock()
    audit = report["drive_idle_recheck"] = dict(initial_is_moving=1, samples=[], passed=False)
    if report["robot_status_at_start"] != [0] * 20:
        raise RuntimeError("Robot was not idle at connection")
    for name in ("is_paused", "is_motor_pause"):
        value = audit[name] = getattr(client, name)()
        if type(value) is not int or value != 0:
            raise RuntimeError(f"Wrist motion inhibited by {name}()={value!r}")
    opening = audit["opening"] = client.get_pro_gripper_angle(14)
    grip = audit["grip_status"] = client.get_pro_gripper_status(14)
    open_jaw = is_observation_opening(opening) if after_observation_return else type(opening) is int and opening == 88
    if not open_jaw or type(grip) is not int or grip not in (1, 3):
        raise RuntimeError(f"Motion recheck requires an empty F100 at its observation opening "
                           f"(feedback {opening!r}, status {grip!r})")
    zero = verified_zero(report["encoder_start"])
    positions = [report["encoder_start_sdk_deg"]]
    encoders = [report["encoder_start"]["get_servo_encoders"]["result"]]
    first_idle = None
    previous = began
    while True:
        row = dict(unix_ns=time.time_ns())
        audit["samples"].append(row)
        row["angles"], _, _ = robot.read()
        snapshot = row["encoder"] = read_encoder_reference(client)
        if verified_zero(snapshot) != zero:
            raise RuntimeError("Saved zero changed during idle check")
        positions.append(row["angles"])
        encoders.append(snapshot["get_servo_encoders"]["result"])
        q_span = np.ptp(positions, axis=0).max()
        enc_span = (np.ptp(encoders, axis=0) / np.abs(counts_per_deg)).max()
        audit.update(joint_span_deg=float(q_span), encoder_span_deg=float(enc_span))
        if not (q_span <= 0.020001 and enc_span <= 0.02):
            raise RuntimeError("Joint or encoder movement during idle check")
        status = row["robot_status"] = client.get_robot_status()
        _check_robot_status(status)
        if type(status[1]) is not int or status[1] != 0:
            raise RuntimeError("Robot status indicates motion during idle check")
        # Another 1, either pause flag, or an invalid response ends the check immediately.
        try:
            flags = row["flags"] = check_return_idle(client)
        except RuntimeError as exc:
            row["error"] = str(exc)
            raise
        now = clock()
        if now - previous >= 0.1 or now - began >= 0.8:
            raise TimeoutError("Stale feedback during idle check")
        if first_idle is None:
            first_idle = now
        audit["continuous_idle_s"] = now - first_idle
        if len(audit["samples"]) >= 6 and now - first_idle >= 0.3:
            audit["passed"] = True
            return flags
        previous = now
        sleep(0.01)


def checked_encoder_reference(source, scene, startup):
    """Recover encoder polarity off zero, then verify both measured poses and the current startup."""
    for key in ("policy_sha256", "measurement_policy_sha256", "camera_serial", "wrist_fk_correction"):
        if not source.get(key) or source[key] != scene.get(key) or source[key] != startup.get(key):
            raise ValueError(f"External encoder reference has a different {key}")
    zero = np.asarray(verified_zero(source["encoder_start"]))
    if zero.shape != (6,) or zero.dtype.kind not in "iu":
        raise ValueError("Expected six stored integer encoder zeros")

    def counts(snapshot):
        enc = np.asarray(snapshot["get_servo_encoders"]["result"])
        if not np.array_equal(verified_zero(snapshot), zero) or enc.shape != (6,) or enc.dtype.kind not in "iu":
            raise ValueError("External encoder reference or saved zeros differ")
        return enc

    poses, endpoints = [], []
    for recording in (source, scene):
        if (
            recording.get("kind") != "streaming_wrist_readonly"
            or recording.get("motion_commands") != 0
            or recording.get("error")
            or recording.get("end_check_error")
        ):
            raise ValueError("External encoder calibration needs two successful motion-free captures")
        samples = recording["samples"]
        stamps = np.array([s["exposure_s"] for s in samples])
        angles = np.asarray([[s["sdk_angles"], s["current_sdk_angles"]] for s in samples])
        if (
            angles.shape != (len(samples), 2, 6)
            or not np.isfinite(angles).all()
            or len(np.unique(stamps)) < 6
            or not np.isfinite(stamps).all()
            or np.ptp(stamps) < 0.3
            or np.any(np.diff(stamps) < 0)
            or recording["encoder_start"]["get_servo_encoders"]["response_unix_ns"] / 1e9 > stamps[0]
            or recording["encoder_end"]["get_servo_encoders"]["request_unix_ns"] / 1e9 < stamps[-1]
        ):
            raise ValueError("Insufficient stationary six-axis evidence for encoder calibration")
        angles = angles.reshape(-1, 6)
        if np.ptp(angles, axis=0).max() > 0.02 + 1e-9:
            raise ValueError("Arm moved during encoder reference capture")
        poses.append(np.median(angles, axis=0))
        endpoints.append(np.stack([counts(recording[k]) for k in ("encoder_start", "encoder_end")]))
    reference_q = poses[0]
    if np.any(abs(reference_q) <= 0.4):
        raise ValueError("External reference lacks six resolved off-zero axes")
    ratios = (endpoints[0] - zero) / reference_q
    if not np.all((abs(ratios) > 140000) & (abs(ratios) < 150000)) or not np.all(
        np.sign(ratios[0]) == np.sign(ratios[1])
    ):
        raise ValueError("External reference lacks a valid signed six-axis encoder scale")
    scale = np.sign(ratios[1]) * np.median(abs(ratios[1]))
    anchor = endpoints[0][1]
    for q, enc in zip(poses, endpoints, strict=True):
        if np.max(abs((enc[1] - enc[0]) / scale)) > 0.02:
            raise ValueError("Encoders moved across the stationary recording")
        if np.max(abs((enc - zero) / scale - q)) > 0.4 or np.max(abs((enc - anchor) / scale - (q - reference_q))) > 0.4:
            raise ValueError("Encoder and SDK travel disagree across the recorded poses")
    current = counts(startup["encoder_start"])
    q = np.asarray(startup["encoder_start_sdk_deg"])
    receipt = startup["encoder_start"]["get_servo_encoders"]["response_unix_ns"] / 1e9
    if q.shape != (6,) or not np.isfinite(q).all() or not 0 <= startup["encoder_start_joint_s"] - receipt <= 0.1:
        raise ValueError("Startup encoder and angle readings are missing or stale")
    error = (current - anchor) / scale - (q - reference_q)
    if np.max(abs(error)) > 0.4 or np.max(abs((current - endpoints[1][1]) / scale - (q - poses[1]))) > 0.4:
        raise ValueError("Current arm encoder travel disagrees with its SDK angles")
    return scale, error


def checked_bracket_row(sim, ref, path):
    view = sim.get("predicted_rgb_geometry", {}).get("bracket_clearance", {})
    row = WRIST_BRACKET_CLEAR_ROW
    if view.get("bracket_step_sha256") is not None:
        from lift_wrist_clearance import STEP_11_CLEAR_ROW, STEP_11_SHA256, verify_step_11_audit, verify_step_11_view

        audit_data = path.with_name("cad_gaps.json").read_bytes()
        audit = json.loads(audit_data)
        trajectory_hash = hashlib.sha256(path.with_name("trajectory.npz").read_bytes()).hexdigest()
        if (
            view["bracket_step_sha256"] != STEP_11_SHA256
            or sim.get("cad_sha256") != hashlib.sha256(audit_data).hexdigest()
            or audit.get("trajectory_sha256") != trajectory_hash
        ):
            raise ValueError("Unverified wrist STEP or changed CAD trajectories")
        verify_step_11_view(ref)
        verify_step_11_audit(sim, audit)
        row = STEP_11_CLEAR_ROW
    elif sim.get("center_pinch"):
        raise ValueError("A centered pinch requires the calibrated 11-degree bracket")
    if (
        view.get("min_row_px") != row
        or view.get("checked_frames") != sum(sim["steps"])
        or view.get("rejected_frames_by_env") != [0] * sim["num_envs"]
        or ref["rgb_intrinsics"]["resolution"] != [1280, 720]
    ):
        raise ValueError("Expected the top tag to clear the measured wrist bracket in every simulated frame")
    return row


def require_simulated_pinch_baselines(sim):
    hold = sim.get("pinch_hold", {})
    names = (
        "command_ack_tick",
        "first_confirming_status_request_tick",
        "confirming_status_received_s",
        "baseline_exposure_tick",
        "resume_tick",
        "baseline_center_rise_m",
    )
    if hold.get("command_sdk") != sim["jaw_preview_map"]["source"]["loaded_30mm"]["command_sdk"] or any(
        len(hold.get(name, [])) != sim["num_envs"] for name in names
    ):
        raise ValueError("Missing calibrated pinch and baseline evidence for simulated free starts")
    for ack, request, received, exposure, resume, rise in zip(*(hold[n] for n in names), strict=True):
        if received is None or not (
            0 <= ack < request < received * sim["control_hz"] <= exposure
            and received <= (request + WRIST_SCHEDULE["status_to_next_tool_ticks"]) / sim["control_hz"]
            and exposure + sim["camera_delay_steps"] == resume
            and resume - request <= 9
            and abs(rise) <= 0.003
        ):
            raise ValueError("Simulated free start lacks an aligned post-pinch grasp baseline")


def checked_arm_response(sim, capture, trajectory, joints, steps):
    """Rebuild the optional SDK response and check its filtered targets against every active physics frame."""
    keys = ("arm_response_reference_rad", "arm_response_setpoint_rad")
    if "identified_drive_env0" in trajectory:
        raise ValueError("Exploratory arm response trajectories cannot qualify a wrist deployment")
    if "arm_response" not in sim:
        if "arm_response_tracking" in sim or any(key in trajectory for key in keys):
            raise ValueError("Missing measured arm response contract")
        return None
    if sim.get("native_f100_closing") == "measured_feedback" and sim.get("calibrated_free_feedback") is not True:
        raise ValueError("Re-run the simulation with calibrated F100 free-stroke feedback")
    claimed = sim["arm_response"]
    if not isinstance(claimed, dict) or not all(key in trajectory for key in keys):
        raise ValueError("Missing measured arm response or its physical trajectory")
    verified = load_arm_response(claimed["calibration_path"], capture)
    # Re-fitting uses floating-point optimization. Identities and file digests must match exactly.
    def matches(a, b):
        if isinstance(b, dict):
            return isinstance(a, dict) and a.keys() == b.keys() and all(matches(a[k], v) for k, v in b.items())
        if isinstance(b, list):
            return isinstance(a, list) and len(a) == len(b) and all(matches(x, y) for x, y in zip(a, b, strict=True))
        if type(b) is float:
            return type(a) in (float, int) and math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-7)
        return type(a) is type(b) and a == b

    if claimed.keys() != verified.keys() or not all(
        matches(claimed[k], v) if k in ("assessment", "weights") else claimed[k] == v for k, v in verified.items()
    ):
        raise ValueError("Simulated arm response differs from its measured calibration and held-out validation")
    reference, setpoint = (trajectory[key] for key in keys)
    if reference.shape != joints.shape or setpoint.shape != joints.shape or steps.dtype.kind not in "iu":
        raise ValueError("Incomplete measured arm response trajectory")
    ticks = np.arange(len(joints))
    active = ticks[:, None] < steps
    if not all(np.isfinite(values[active]).all() for values in (joints, reference, setpoint)):
        raise ValueError("Non-finite measured arm response trajectory")
    # Observation t precedes the write at t. Tap zero and tap one first see that write at t+1.
    rebuilt = np.zeros_like(reference, dtype=np.float64)
    rebuilt[0] = joints[0]
    for lag, weight in enumerate(verified["weights"]):
        index = ticks[1:] - max(1, lag)
        rebuilt[1:] += weight * np.where(index[:, None, None] >= 0, setpoint[index.clip(min=0)], joints[0])
    if not np.allclose(rebuilt[active], reference[active], rtol=0, atol=3e-6):
        raise ValueError("Simulated arm reference does not follow the calibrated causal SDK response")
    error = np.rad2deg(np.max(np.where(active[..., None], abs(joints - reference), 0.0), axis=(0, 2)))
    tracking = sim.get("arm_response_tracking", {})
    if (
        tracking.get("active_samples_by_env") != steps.tolist()
        or tracking.get("limit_deg") != math.degrees(0.05)
        or np.shape(tracking.get("max_error_deg_by_env")) != error.shape
        or not np.allclose(tracking["max_error_deg_by_env"], error, rtol=0, atol=1e-5)
        or np.any(error > tracking["limit_deg"])
    ):
        raise ValueError("Physical joint tracking failed the calibrated arm response check")
    return verified


class WristTrial:
    termination_requested = False
    after_observation_return = False
    closing_q = None
    await_open_exposure = None
    await_pinch_exposure = None
    verified_pinch_opening = None
    pinch_deadline = None
    last_opening_only_tick = -8

    def request_termination(self, signum, frame):
        # Finish any in-flight serial transaction before entering the usual STOP and readback path.
        self.termination_requested = True

    def __init__(self, path, validation, execute, encoder_reference=None, *, capture=None, profile_source=None,
                 after_observation_return=False):
        self.direct_policy = capture is not None
        if after_observation_return and not self.direct_policy:
            raise ValueError("An observation return requires a fresh wrist capture")
        self.after_observation_return = after_observation_return
        self.simulation_path = path
        self.encoder_reference = encoder_reference
        self.validation = json.loads(validation.read_text())
        if self.direct_policy:
            if path is not None or profile_source is None:
                raise ValueError("Direct deployment needs --capture and --profile-source, without --simulation")
            from lift_wrist_profile import build_deployment_profile

            self.profile = build_deployment_profile(
                profile_source, capture, after_observation_return=after_observation_return
            )
            self.reference = ref = json.loads(capture.read_text())
            # Shared runtime consumers retain this attribute name. This dictionary
            # contains settings and current measurements, never simulated success.
            self.sim = self.profile["runtime"]
            self.start_xyz = np.median([s["cube_position_m"] for s in ref["samples"]], axis=0)
            self.start_rot = Rotation.from_quat([s["cube_quaternion_xyzw"] for s in ref["samples"]]).mean()
            self.held_start = self.contact_possible = False
            self.policy_frame = None
            self.arm_response = self.profile["arm_response"]
            self.terminal_stop_enabled = True
            self.poses = None
            self._initialize_state(ref, execute)
            return
        if profile_source is not None:
            raise ValueError("--profile-source requires --capture")
        self.sim = sim = json.loads(path.read_text())
        if (
            sim.get("start") == "region_survey"
            or sim.get("dynamic_grasp", {}).get("survey") is not None
            or sim.get("forecast_only")
            or sim.get("physical_acceptance") is False
        ):
            raise ValueError("A regional survey cannot qualify motion. Simulate the measured wrist start.")
        if sim.get("start_arm_deg") is not None or sim.get("proposed_initial_feedback_sdk") is not None:
            raise ValueError("A proposed start is simulation-only. Capture the stationary arm and F100 first.")
        self.reference = ref = json.loads(Path(sim["capture"]).read_text())
        if "dynamic_grasp" in ref and "dynamic_grasp" not in sim:
            raise ValueError("A dynamic wrist capture requires a matching dynamic simulation")
        samples = ref["samples"]
        self.start_xyz = np.median([s["cube_position_m"] for s in samples], axis=0)
        self.start_rot = Rotation.from_quat([s["cube_quaternion_xyzw"] for s in samples]).mean()
        self.held_start = sim.get("start") == "measured_tabletop_grasp"
        self.contact_possible = self.held_start or any(s["sdk_opening"] < OPEN_TABLETOP_SDK for s in samples)
        self.policy_frame = None
        if self.held_start:
            held = json.loads(Path(sim["grasp_source"]).read_text())
            initial_z, measured_z = sim["initial_cube_center_base_z_m"], held["cube_position_m"][2]
            if not math.isfinite(initial_z - measured_z) or initial_z < measured_z - 0.0001:
                raise ValueError("Loaded replay started below the measured cube. Replay from the measured height.")
            if (
                held["policy_sha256"] != sim["policy_sha256"]
                or held["camera_serial"] != ref["camera_serial"]
                or held["sdk_status"] != 2
                or held["sdk_opening"] != sim["sdk_opening"]
                or loaded_drive_sdk(held) != sim.get("initial_f100_drive_sdk")
                or sim.get("continuous_contact_to_20mm") != [True] * sim["num_envs"]
                or not np.allclose(
                    np.rad2deg([held["policy_yaw_rad"], held["cube_edge_rotation_rad"]]),
                    [sim["policy_yaw_deg"], sim["cube_edge_rotation_deg"]],
                )
            ):
                raise ValueError("Unverified loaded start or interrupted simulated contact")
            arm = np.median([r["arm_position_rad"] for r in samples], axis=0)
            if (
                np.max(np.abs(arm - held["arm_position_rad"])) > math.radians(0.2)
                or np.linalg.norm(self.start_xyz - held["cube_position_m"]) > 0.002
                or (self.start_rot * Rotation.from_quat(held["cube_quaternion_xyzw"]).inv()).magnitude()
                > math.radians(3)
                or np.median([r["sdk_opening"] for r in samples]) != held["sdk_opening"]
            ):
                raise ValueError("Loaded reference differs from the simulated grasp")
            self.policy_frame = held["policy_yaw_rad"], held["cube_edge_rotation_rad"]
        if (
            sim.get("simulation_only") is not True
            or (not self.held_start and sim.get("start") != "capture")
            or sim.get("cube_yaw_offset_deg") != 0
            or not all(
                sim.get(k) is True
                for k in ("wrist_cad_passed", "integer_free_stroke_drive", "tabletop_pinch", "j1_sector")
            )
            or sim["control_hz"] != 30
            or sim["camera_delay_steps"] != 2
            or sim["hardware_schedule"] != WRIST_SCHEDULE
            or sim["num_envs"] < 1
            or sim["successful"] != sim["completed"]
            or sim["completed"] != sim["num_envs"]
            or sim.get("cube_side_m") != 0.030
            or sim["placement_jitter_m"] != 0.002
            or sim["jaw_preview_map"] != ref["jaw_preview_map"]
            or sim.get("native_f100_closing", False) != ref.get("native_f100_closing", False)
            or sim.get("center_pinch", False) is not ref.get("center_pinch", False)
            or ref.get("error")
            or ref["kind"] != "streaming_wrist_readonly"
            or sim["policy_sha256"] != ref["policy_sha256"]
            or sim["jaw_preview_map"]["motor_settings"] != {"speed": 15, "torque": 20}
        ):
            raise ValueError("Expected a successful sampled 30 Hz wrist simulation with CAD, contact and J1 checks")
        if not self.held_start:
            require_simulated_pinch_baselines(sim)
        steps = np.asarray(sim["steps"])
        with np.load(path.with_name("trajectory.npz"), allow_pickle=False) as trajectory:
            q = trajectory["q_rad"]
            if "dynamic_grasp" in sim:
                self.initial_centers = trajectory["physical_cube_pose_by_env"][0, :, :3].copy()
            if (
                q.ndim != 3
                or q.shape[1:] != (sim["num_envs"], 6)
                or steps.shape != (q.shape[1],)
                or not np.all((steps > 0) & (steps <= len(q)))
            ):
                raise ValueError("Missing simulated joint trajectories")
            self.arm_response = checked_arm_response(sim, ref, trajectory, q, steps)
            self.terminal_stop_enabled = terminal_write_ticks(sim, trajectory) is not None
            if sim.get("center_pinch") and (
                self.held_start or not self.terminal_stop_enabled or self.arm_response is None
                or sim.get("calibrated_free_feedback") is not True
            ):
                raise ValueError("Centered grasp needs a calibrated free start with terminal STOP evidence")
            if execute and "wrist_carry_feedback" in sim and (
                not self.terminal_stop_enabled or self.arm_response is None
            ):
                raise ValueError("Wrist carry needs a calibrated post-STOP hold simulation (--terminal-stop)")
        self.poses = cKDTree(q[np.arange(len(q))[:, None] < steps])
        self._initialize_state(ref, execute)

    def _initialize_state(self, ref, execute):
        self.start_q = np.median([s["sdk_angles"] for s in ref["samples"]], axis=0)
        self.execute = execute
        self.kind = "wrist_execute" if execute else "wrist_shadow"
        self.transport = None if execute else RecordedSDK()
        self.robot = self.last_valid = None
        self.status, self.status_time = None, 0.0
        self.success = self.attempted = self.started = False
        self.start_poses = deque(maxlen=8)
        self.acks = 0
        self.recheck_enabled = False
        self.recheck = self.grip_anchor = self.pinch_image = None
        self.await_turn_exposure = None
        self.grip_images = deque(maxlen=4)
        self.pinch_views = deque(maxlen=2)
        self.optical_reference = None
        self.start_time = self.last_output = None
        self.last_arm_ack_tick = None
        self.terminal_stop_ack_s = self.terminal_stationary_s = None

    def connect(self, host):
        self.robot = NativePro450Interface(host, writable=self.execute, gripper_range=(25, 87))
        if self.execute:
            self.transport = self.robot
        return self.robot.client

    def prepare(self, controller, report, cal):
        self.ctrl = controller
        self.milestones = WristMilestones(controller.policy.contract["hold_seconds"])
        self.pinch = WristPinchHold(None if self.held_start else controller.wrist_jaw.contact_command_sdk)
        ref, sim = self.reference, self.sim
        if getattr(self, "direct_policy", False):
            report["deployment"] = self.profile["provenance"].copy()
            if (controller.carry_method is not None and self.profile["carry_source_sha256"]
                    != controller.policy.contract["wrist_carry_feedback"]["source_sha256"]):
                raise ValueError("Direct deployment carry feedback differs from the established model")
        elif controller.carry_method is not None:
            carry = sim.get("wrist_carry_feedback", {})
            peaks = np.asarray(carry.get("peak_correction_deg", []), dtype=float)
            qualified = np.asarray(carry.get("qualified_ticks", []))
            active = np.asarray(carry.get("active_ticks", []))
            if (
                self.held_start
                or carry.get("source_sha256") != controller.policy.contract["wrist_carry_feedback"]["source_sha256"]
                or carry.get("baseline") != "fresh_grip"
                or peaks.shape != (sim["num_envs"],)
                or not np.all((peaks > 0) & (peaks <= 0.55 + 1e-5))
                or qualified.shape != peaks.shape or active.shape != peaks.shape
                or not np.all((active > 0) & (active <= qualified) & (qualified <= np.asarray(sim["steps"])))
                or carry.get("first_lost_poll") != [-1] * sim["num_envs"]
            ):
                raise ValueError("Unqualified wrist carry feedback in the scene simulation")
        self.zero = verified_zero(ref["encoder_end"])
        enc = np.asarray(ref["encoder_end"]["get_servo_encoders"]["result"])
        self.ref_encoders = enc
        if self.encoder_reference:
            encoded = self.encoder_reference.read_bytes()
            source = json.loads(encoded)
            self.counts_per_deg, error = checked_encoder_reference(source, ref, report)
            report["external_encoder_reference"] = dict(
                path=str(self.encoder_reference.resolve()), sha256=hashlib.sha256(encoded).hexdigest(),
                counts_per_deg=self.counts_per_deg.tolist(),
                startup_travel_error_deg=error.tolist(),
            )
        else:
            if np.any(self.start_q == 0):
                raise ValueError("A zero-degree axis needs an off-zero --encoder-reference")
            scale = (enc - self.zero) / self.start_q
            if not np.all((abs(scale) > 140000) & (abs(scale) < 150000)):
                raise ValueError("Stationary reference lacks a valid signed six-axis encoder scale")
            self.counts_per_deg = np.sign(scale) * np.median(abs(scale))
        check_validation(controller.policy.contract, self.validation, control_hz=30)
        self.center_pinch = controller.wrist_jaw.center_pinch
        if self.center_pinch is not sim.get("center_pinch", False):
            raise ValueError("Simulated and live pinch modes differ")
        if self.center_pinch or "grasp_offset_mm" in controller.policy.contract.get("wrist_grasp_finetune", {}):
            self.min_marker_row = (
                self.profile["min_marker_row"] if getattr(self, "direct_policy", False)
                else checked_bracket_row(sim, ref, self.simulation_path)
            )
            report["min_marker_row"] = self.min_marker_row
            if self.min_marker_row != WRIST_BRACKET_CLEAR_ROW:
                from lift_wrist_clearance import verify_step_11_view

                verify_step_11_view(report)
        if (
            self.zero != verified_zero(report["encoder_start"])
            or self.zero != verified_zero(ref["encoder_start"])
            or report["policy_sha256"] != sim["policy_sha256"]
            or report.get("native_f100_closing", False) != sim.get("native_f100_closing", False)
            or report["camera_serial"] != ref["camera_serial"]
            or not np.allclose(report["mount_from_camera"], ref["mount_from_camera"], rtol=0, atol=1e-9)
            or not np.allclose(
                controller.signs.numpy() * (self.start_q - controller.zero.numpy()),
                np.rad2deg(np.median([s["arm_position_rad"] for s in ref["samples"]], axis=0)),
                atol=0.05,
            )
            or controller.speed != 3
            or not math.isclose(controller.period, 1 / sim["control_hz"], rel_tol=0, abs_tol=1e-9)
        ):
            raise ValueError(
                "Wrist trial model, joint mapping, saved zero or camera differs from the measured reference"
            )
        report["controller_sdk_speed"] = controller.speed
        report["control_hz"] = 1 / controller.period
        self.issues = report["physical_start_checks"] = []
        try:
            require_hand_eye(cal)
        except ValueError as exc:
            self.issues.append(str(exc))
        if self.execute and self.issues:
            raise ValueError(self.issues[0])
        client = self.robot.client
        report["mode_readback"] = {
            k: getattr(client, k)() for k in ("is_power_on", "get_control_mode", "get_fresh_mode")
        }
        if list(report["mode_readback"].values()) != [1, 0, 1]:
            self.issues.append("Requires powered position control with fresh mode 1")
        settings = {k: getattr(client, "get_pro_gripper_" + k)(14) for k in ("speed", "torque")}
        report["f100_settings"] = settings
        if settings != sim["jaw_preview_map"]["motor_settings"]:
            self.issues.append("F100 readback differs from calibrated speed 15 / torque 20")
        firmware = [client.get_pro_gripper_firmware_version(14), client.get_pro_gripper_firmware_modified_version(14)]
        report["f100_firmware"] = firmware
        arm_firmware = [client.get_system_version(), client.get_modified_version()]
        report["arm_firmware"] = arm_firmware
        if self.arm_response is not None:
            report["arm_response_calibration_sha256"] = self.arm_response["calibration_sha256"]
            if arm_firmware != self.arm_response["arm_firmware"] or firmware != self.arm_response["f100_firmware"]:
                self.issues.append(
                    f"Measured arm response firmware differs: calibrated 450 {self.arm_response['arm_firmware']}, "
                    f"F100 {self.arm_response['f100_firmware']}; live 450 {arm_firmware}, F100 {firmware}"
                )
                raise ValueError(str(self.issues))
        if "dynamic_grasp" in sim:
            open_start = (
                not self.issues and not self.held_start and self.center_pinch
                and arm_firmware == [2.0, 0] and firmware == [1.4, 1]
            )
            if open_start:
                initial = report["encoder_start"]["get_servo_encoders"]["result"]
                travel = (np.asarray(initial) - self.ref_encoders) / self.counts_per_deg
                if not np.max(abs(travel - (report["encoder_start_sdk_deg"] - self.start_q))) <= 0.4:
                    raise RuntimeError("Encoder position disagrees at the observation pose")
            try:
                report["drive_idle"] = check_grasp_idle(
                    self.robot, report, self.counts_per_deg, allow_recheck=open_start,
                    after_observation_return=self.after_observation_return,
                )
            except RuntimeError as exc:
                self.issues.append(str(exc))
        if (self.execute or self.held_start) and self.issues:
            raise RuntimeError(str(self.issues))
        initial_status = client.get_pro_gripper_status(14)
        self.recheck_enabled = firmware == [1.4, 1] and not self.held_start
        self.recheck_log = report["grip_rechecks"] = []
        report["f100_initial_status"] = initial_status
        if self.held_start and initial_status != 2:
            raise RuntimeError(f"Loaded start requires F100 grip confirmation, got {initial_status}")
        if self.execute and not self.held_start and initial_status not in (1, 3):
            raise RuntimeError("Expected an open, stationary F100 at the pregrasp start")
        report["writes"] = []
        self.start_time = time.monotonic()

    def check_watchdog(self):
        if self.termination_requested:
            raise InterruptedError("Wrist deployment received SIGTERM")
        if self.started:
            if self.pinch_deadline is not None and time.monotonic() >= self.pinch_deadline:
                if isinstance(getattr(self, "recheck", None), WristPinchRecheck) and self.recheck.turn_trigger:
                    last = self.recheck.last_motion
                    reason = (f"Tabletop pinch turn not cleared within two seconds of the close ACK. "
                              f"Last angle {last['turn_deg']:.2f} deg from closure, "
                              f"{last['reference_turn_deg']:.2f} deg from STOP reference, "
                              f"{len(self.recheck.frames)} consecutive valid views. Lift blocked")
                    self.recheck_log[-1]["evidence"] = dict(self.recheck.report(), state="failed", reason=reason)
                    raise TimeoutError(reason)
                raise TimeoutError("F100 pinch was not confirmed within two seconds of the close ACK")
            if time.monotonic() - self.last_valid > 0.1:
                raise TimeoutError("No fresh wrist policy measurement for 100 ms")
            if (getattr(self, "terminal_stop_ack_s", None) is None and getattr(self, "recheck", None) is None
                    and time.monotonic() - self.last_output > WRIST_ARM_WATCHDOG_S):
                raise TimeoutError("No arm setpoint acknowledgement for 450 ms")
            if getattr(self, "recheck", None) is not None and time.time() - self.recheck.stopped_s >= 2:
                if isinstance(self.recheck, WristOpenContactRecheck):
                    raise TimeoutError(
                        "Open F100 contact recheck exceeded two seconds after stop. "
                        f"Consecutive free replies={len(self.recheck.positives)}, "
                        f"centered frames={self.recheck.centered_frames}, last center check={self.recheck.center}"
                    )
                raise TimeoutError("F100 grip recheck exceeded two seconds after stop")
        if self.start_time is not None and time.monotonic() - self.start_time > 95:
            raise TimeoutError("Wrist trial wall-clock limit reached")

    def requires_grip(self, stream):
        # Arm STOP before the first post-pinch poll, even if it is negative or the camera misses a tick.
        return self.started and (
            self.held_start or stream.grip_confirmed
            or (self.recheck_enabled and self.pinch.phase != "closing")
        )

    def carry_baseline(self, stream, report, exposure, now):
        pinch = report.get("pinch_hold", {})
        if (
            self.ctrl.carry_method is not None
            and getattr(self, "recheck", None) is None
            and "resume_tick" in pinch
            and stream.status == 2
            and stream.status_time is not None and stream.status_received is not None
            and pinch["confirming_request_s"] <= stream.status_time <= stream.status_received <= now
            and now - stream.status_time <= 9 / 30
            and pinch["baseline_exposure_s"] <= exposure
        ):
            return pinch["baseline_z_m"]
        return None

    def stop_to_recheck(self, stream):
        if isinstance(self.recheck, WristPinchRecheck) and stream.status == 3:
            # The arm is already stopped. Do not wait for another camera exposure.
            reason = "F100 reported a dropped object during pinch confirmation (status 3)"
            self.recheck_log[-1]["evidence"] = dict(self.recheck.report(), state="failed", reason=reason)
            raise RuntimeError(reason)
        if isinstance(self.recheck, WristOpenContactRecheck):
            # A new status 2 resets the free-jaw streak in update(), never the STOP deadline.
            return
        if self.recheck is not None and stream.status == 2:
            raise RuntimeError("F100 opened unexpectedly during a loaded recheck")
        if isinstance(self.recheck, WristTurnRecheck):
            raise RuntimeError(f"F100 lost grip during turn recheck: {stream.status}")
        if self.recheck is not None:
            return
        event = dict(trigger_tick=stream.slot - 1, status=stream.status, requested_s=stream.status_time,
                     received_s=stream.status_received, physical_stop=self.execute)
        self.recheck_log.append(event)
        if self.execute and self.robot.call("stop", 1, timeout=0.1) != 1:
            raise RuntimeError("F100 disagreement: arm stop was not acknowledged")
        event["stop_ack_s"] = time.time()
        self.milestones.interrupt()
        self.milestones.grip_from = self.milestones.last_request = None
        if stream.status == 3 and self.pinch.phase == "confirming":
            raise RuntimeError("F100 reported a dropped object during pinch confirmation (status 3)")
        stream.read_status = True
        self.mode_check_tick = None
        if stream.status == 2:
            poll = stream.status_transaction
            event.update(phase="open_contact", poll_tick=poll["tick"], opening_sdk=poll["opening_sdk"],
                         opening_received_s=poll["opening_received_s"], command_sdk=self.ctrl.last_gripper_sdk,
                         table_center_m=self.start_xyz.tolist(), placement_jitter_m=self.sim["placement_jitter_m"])
            if (not self.center_pinch or self.held_start or self.contact_possible or stream.grip_confirmed
                    or self.pinch.phase != "closing" or self.grip_anchor is not None or self.closing_q is not None
                    or self.terminal_stop_ack_s is not None or self.milestones.lift is not None):
                raise RuntimeError("F100 reported open-jaw contact after a possible load. Arm stopped")
            self.recheck = WristOpenContactRecheck(event)
            print(f"[F100] tick={event['trigger_tick']} opening={event['opening_sdk']} status=2 "
                  "STOP. Checking for stationary, centered cube and free jaws.", flush=True)
            return
        # The most recent optical pose is independent of the polling cadence.
        # The earlier positive grasp anchor separately guards against pre-stop slip.
        reference = next((r for r in reversed(self.grip_images) if r["exposure_s"] <= stream.status_received), None)
        event["reference_source"] = "controller"
        if getattr(self, "optical_reference", None) is not None:
            buffered = self.optical_reference(stream, event, reference["exposure_s"] if reference else -math.inf)
            if buffered is not None:
                reference = event["optical_reference"] = buffered
                event["reference_source"] = "optics_worker"
        if reference is None:
            raise RuntimeError("F100 disagreed before a verified optical grasp reference was available")
        event["reference_exposure_s"] = reference["exposure_s"]
        if self.grip_anchor is not None:
            self.recheck = WristGripRecheck(
                stream.status, event["stop_ack_s"], reference,
                trigger_received_s=stream.status_received, anchor_row=self.grip_anchor,
                terminal_stationary_s=self.terminal_turn_since,
            )
        else:
            event.update(phase="tabletop_pinch", poll_tick=stream.last_status_tick)
            self.start_pinch_recheck(event, reference)

    def start_pinch_recheck(self, event, reference):
        if (self.held_start or self.pinch.anchor is None or self.pinch_image is None
                or self.terminal_stop_ack_s is not None or self.milestones.lift is not None
                or self.ctrl.last_gripper_sdk != self.pinch.pinch_sdk):
            raise RuntimeError("F100 disagreed before a verified optical grasp reference was available")
        event.update(command_sdk=self.pinch.pinch_sdk, table_center_z_m=self.measured_start_z,
                     confirmation_deadline_s=self.pinch.ack_s + PINCH_CONFIRM_TIMEOUT_S)
        self.recheck = WristPinchRecheck(
            event, reference, self.pinch_image, ack_s=self.pinch.ack_s,
            contact=self.sim["jaw_preview_map"]["source"]["loaded_30mm"], centered=self.center_pinch,
        )
        event["evidence"] = self.recheck.report()
        turn = self.recheck.turn_trigger
        detail = f" turn={turn['turn_deg']:.2f} deg" if turn else ""
        print(f"[F100] tick={event['trigger_tick']} opening={self.recheck.opening} status={event['status']}"
              f"{detail} STOP. Waiting for confirmed tabletop grip.", flush=True)

    def stop_for_pinch_turn(self, row, motion, stream, report):
        """Stop even if the first F100 poll has not returned or already reports contact."""
        tick = row["control_tick"]
        event = dict(phase="tabletop_turn", trigger_tick=tick, physical_stop=True,
                     reference_exposure_s=row["exposure_s"], status=stream.status,
                     requested_s=row.get("gripper_status_requested_s"), received_s=row.get("gripper_status_received_s"),
                     stop_requested_s=time.time(), **motion)
        self.recheck_log.append(event)
        if self.robot.call("stop", 1, timeout=0.1) != 1:
            raise RuntimeError("Tabletop pinch turn: arm stop was not acknowledged")
        event["stop_ack_s"] = time.time()
        self.milestones.interrupt()
        self.milestones.grip_from = self.milestones.last_request = None
        self.mode_check_tick = None
        stream.read_status = True
        self.start_pinch_recheck(event, row)
        row["gripper_status_pending_s"] = stream.status_started if stream.pending_status is not None else None
        row.update(send_status="stopped_for_pinch_turn", grip_turn_deg=motion["turn_deg"])
        # The stopped stream owns future poll slots. Do not miss the current
        # one or duplicate a status request that is still in flight.
        if tick % 8 == 7 and stream.pending_status is None and self.ctrl.tool_window_ready():
            self.poll_gripper(stream, self.robot.client, report)

    def stop_for_turn(self, row, motion, stream, report):
        """Stop before any write. A terminal STOP remains in force throughout the recheck."""
        tick = row["control_tick"]
        terminal_ack = self.terminal_stop_ack_s
        event = dict(
            trigger_tick=tick, trigger_exposure_s=row["exposure_s"], anchor_exposure_s=self.grip_anchor["exposure_s"],
            terminal=terminal_ack is not None, **motion,
        )
        report.setdefault("grip_turn_rechecks", []).append(event)
        if terminal_ack is None:
            event["requested_s"] = time.time()
            if self.robot.call("stop", 1, timeout=0.1) != 1:
                raise RuntimeError("Cube turn: arm stop was not acknowledged")
        started = time.time()
        event.update(started_s=started, stop_ack_s=started if terminal_ack is None else terminal_ack)
        self.milestones.interrupt()
        self.milestones.grip_from = self.milestones.last_request = self.milestones.goal_hold = None
        if not self.grip_images:
            raise RuntimeError("Missing the prior wrist image for turn recheck")
        reference = self.grip_images[-1]
        event["reference_exposure_s"] = reference["exposure_s"]
        row["gripper_status_pending_s"] = stream.status_started if stream.pending_status is not None else None
        self.recheck = WristTurnRecheck(
            started, row, reference, anchor_row=self.grip_anchor, terminal=event["terminal"],
            terminal_stationary_s=self.terminal_turn_since,
        )
        self.mode_check_tick = None
        stream.read_status = True
        if terminal_ack is None and tick % 8 == 7 and stream.pending_status is None:
            stream.request_status(self.robot.client)
        row.update(send_status="stopped_for_turn_recheck", grip_turn_deg=motion["turn_deg"])

    @property
    def terminal_turn_since(self):
        if getattr(self, "terminal_stop_ack_s", None) is None:
            return None
        # A recheck restarts hold timing, but the original joint envelope stays enforced.
        return getattr(self, "terminal_first_stationary_s", None) or self.terminal_stationary_s

    def record_terminal_stillness(self, event, stamp, angles):
        if self.terminal_min is None:
            self.terminal_min, self.terminal_max = angles.min(axis=0), angles.max(axis=0)
            self.terminal_first_stationary_s = event["turn_stationary_s"] = stamp
            event["stationary_turn_limit_deg"] = WristGripRecheck.MAX_TERMINAL_TURN_DEG

    def restart_terminal_measurement(self, after):
        self.terminal_settle_from = after
        self.terminal_stationary_s = None
        self.terminal_joints = deque()
        self.terminal_quiet_sample = False
        self.milestones.interrupt()
        self.milestones.grip_from = self.milestones.last_request = None
        self.milestones.goal_hold = None

    def start_terminal_stop(self, row, stream, report):
        event = report["terminal_stop"] = dict(
            tick=row["control_tick"], requested_s=time.time(), opening_sdk=row["sdk_opening"],
            physical=self.execute, stationary_s=None,
        )
        if self.execute and self.robot.call("stop", 1, timeout=0.1) != 1:
            raise RuntimeError("Terminal arm STOP was not acknowledged")
        self.terminal_stop_ack_s = event["stop_ack_s"] = time.time()
        self.terminal_min = self.terminal_max = self.terminal_first_stationary_s = None
        self.restart_terminal_measurement(self.terminal_stop_ack_s)
        row["send_status"] = "terminal_arm_stop"
        # From the next tick the stream owns the F100 slot, even if this
        # exposure is rejected or the velocity estimator is warming up.
        stream.read_status = True
        if row["control_tick"] % 8 == 7:
            stream.request_status(self.robot.client)

    def update_terminal_stop(self, row, stream, report):
        now, tick = time.time(), row["control_tick"]
        event = report["terminal_stop"]
        row["send_status"] = "terminal_feedback_only"
        if stream.pending_status is None and (stream.status_time is None or now - stream.status_time > 9 / 30):
            raise TimeoutError("Stale F100 status after terminal STOP")
        stamp = row["joint_feedback_s"]
        q = np.asarray(row["current_sdk_angles"], dtype=float)
        if not 0 <= now - stamp <= 0.1 or q.shape != (6,) or not np.isfinite(q).all():
            raise RuntimeError("Invalid joint feedback after terminal STOP")
        if stamp <= self.terminal_settle_from:
            return
        if self.terminal_stationary_s is None:
            if now - self.terminal_settle_from > 2:
                raise TimeoutError("Six joints did not settle after terminal STOP")
            window = self.terminal_joints
            if window and stamp - window[-1][0] > 0.1:
                window.clear()
                self.terminal_quiet_sample = False
            if window and stamp <= window[-1][0]:
                return
            window.append((stamp, q))
            while len(window) > 6 and stamp - window[1][0] >= 0.3:
                window.popleft()
            if len(window) >= 6 and stamp - window[0][0] >= 0.3:
                angles = np.stack([angle for _, angle in window])
                quiet = np.max(np.ptp(angles, axis=0)) <= 0.02 + 1e-9
                if quiet and self.terminal_quiet_sample:
                    self.record_terminal_stillness(event, stamp, angles)
                    self.terminal_stationary_s = stamp
                    event.update(
                        stationary_s=stamp,
                        stationary_tick=tick,
                        stationary_samples=len(window),
                        stationary_window_s=stamp - window[0][0],
                    )
                self.terminal_quiet_sample = quiet
            return
        if stream.status != 2:
            raise RuntimeError("Terminal hold lost F100 grip confirmation")
        if stream.status_time <= self.terminal_stationary_s or row["exposure_s"] <= self.terminal_stationary_s:
            return
        # A pending F100 poll must not mask optical slip. WristMilestones only
        # credits time through a recent, confirmed request, never a pending one.
        reached = self.milestones.update(
            row, stream, now, self.sim["goal_base_m"], self.measured_start_z, False,
            rest_z=self.sim["initial_cube_center_base_z_m"],
        )
        self.success = self.execute and reached

    def recheck_grip(self, row, stream, command, report):
        turn = isinstance(self.recheck, WristTurnRecheck)
        pinch = isinstance(self.recheck, WristPinchRecheck)
        open_contact = isinstance(self.recheck, WristOpenContactRecheck)
        event = report["grip_turn_rechecks"][-1] if turn else self.recheck_log[-1]
        row["gripper_opening_received_s"] = stream.grip_time
        row["gripper_status_pending_s"] = stream.status_started if stream.pending_status is not None else None
        row["grip_recheck_evaluated_s"] = time.time()
        first_turn = pinch and self.recheck.turn_trigger is None
        state = self.recheck.update(row, row["grip_recheck_evaluated_s"])
        if first_turn and self.recheck.turn_trigger:
            print(f"[F100] tick={row['control_tick']} tabletop turn exceeded 3 deg during STOP. "
                  "Waiting for stable jaws and new wrist images.", flush=True)
        event["evidence"] = self.recheck.report()
        row["send_status"] = "stopped_for_turn_recheck" if turn else "stopped_for_grip_recheck"
        if state == "failed":
            if turn:
                # Only an actual new, out-of-bounds pose belongs in the motion rejection journal.
                if not row.get("reused_exposure"):
                    motion = self.recheck.pose_motion(
                        self.recheck.anchor_pose, self.recheck.local_cube(row), row["exposure_s"]
                    )
                    if not motion["within_limits"]:
                        report["grip_motion_rejection"] = dict(
                            anchor_exposure_s=event["anchor_exposure_s"], trigger_tick=event["trigger_tick"],
                            sample=row, **motion,
                        )
                raise RuntimeError(f"Cube turn recheck failed: {self.recheck.reason}")
            raise RuntimeError(f"F100 grip recheck failed: {self.recheck.reason}")
        if state == "ready_for_revalidation":
            client = self.robot.client
            if self.mode_check_tick is None:
                # Split the SDK readbacks over fresh exposures while the physical stop remains in effect.
                self.robot.check_fault()
                if (client.is_power_on(), client.get_control_mode(), client.get_fresh_mode()) != (1, 0, 1):
                    raise RuntimeError("Arm power or control mode changed during grip recheck")
                if open_contact:
                    event["drive_idle"] = check_return_idle(client, context="Open F100 recheck")
                self.mode_check_tick = row["control_tick"]
                return
            if client.get_zero_pos() != self.zero:
                raise RuntimeError("Saved joint zero changed during grip recheck")
            enc = np.asarray(client.get_servo_encoders())
            if enc.shape != (6,) or enc.dtype.kind not in "iu" or np.max(np.abs(
                (enc - self.ref_encoders) / self.counts_per_deg - (np.asarray(row["current_sdk_angles"]) - self.start_q)
            )) > 0.4:
                raise RuntimeError("Encoder position disagrees after grip recheck")
            # During approach the preview can advance. Discard it and verify the actual held target.
            expected = event["command_sdk"] if open_contact else command["sdk_gripper"]
            if expected != self.ctrl.last_gripper_sdk:
                raise RuntimeError("F100 requested opening changed during grip recheck")
            if self.poses is not None and any(self.poses.query(q.detach().numpy(), p=np.inf)[0] > self.ctrl.scale
                   for q in (command["q_rad"], command["target_rad"])):
                raise RuntimeError("Grip recheck pose is outside the CAD-checked joint trajectories")
            now = time.time()
            if (not 0 <= now - row["exposure_s"] < 0.1 or not 0 <= now - stream.status_time <= 9 / 30
                    or not 0 <= now - stream.grip_time <= 0.3):
                raise TimeoutError("Feedback aged out during grip revalidation")
            self.check_watchdog()
            event.update(revalidated_tick=row["control_tick"], revalidated_s=time.time())
            if getattr(self, "terminal_stop_ack_s", None) is not None:
                if turn and self.terminal_min is None:
                    # A turn while braking can make the recheck the first proof of terminal rest.
                    self.record_terminal_stillness(
                        report["terminal_stop"], self.recheck.stationary_s,
                        np.stack([q for _, q in self.recheck.joints]),
                    )
                self.restart_terminal_measurement(event["revalidated_s"])
                report["terminal_stop"]["stationary_s"] = None
                for key in ("stationary_tick", "stationary_samples", "stationary_window_s"):
                    report["terminal_stop"].pop(key, None)
            elif turn:
                self.await_turn_exposure = event["revalidated_s"]
            elif pinch:
                self.await_pinch_exposure = event["revalidated_s"]
                if self.recheck.turn_trigger:
                    self.verified_pinch_opening = row["sdk_opening"]
                    print(f"[F100] tick={row['control_tick']} tabletop turn cleared with "
                          f"{len(self.recheck.frames)} fresh views. Waiting for a new grasp baseline.", flush=True)
            elif open_contact:
                self.await_open_exposure = (event["revalidated_s"], self.recheck.opening_range)
                self.pinch_views.clear()
                print(f"[F100] tick={row['control_tick']} free jaws confirmed. Waiting for a new view.", flush=True)
            if turn:
                self.grip_images.append(row)
                row.update(send_status="turn_recheck_passed", stationary_turn_frames=len(self.recheck.frames))
            if not open_contact and self.milestones.lift is None:
                # Restart the entire 20 mm measurement above the observed stationary height.
                self.measured_start_z = max(self.measured_start_z, row["cube_position_m"][2])
                event["new_lift_start_z_m"] = self.measured_start_z
            self.arm_acknowledged = False
            self.recheck = None
            stream.read_status = turn or getattr(self, "terminal_stop_ack_s", None) is not None
            self.last_output = time.monotonic()
            return
        self.mode_check_tick = None

    def start_check(self, row, report):
        if self.start_poses:
            gap = row["exposure_s"] - self.start_poses[-1]["exposure_s"]
            if gap == 0:
                return False
            if "dynamic_grasp" in self.sim and not 0 < gap < 0.1:
                self.start_poses.clear()
        self.start_poses.append(row)
        if len(self.start_poses) < 8 or row["control_tick"] % 8 != 0:
            return False
        rows = self.start_poses
        q = np.asarray([s["sdk_angles"] for s in rows])
        xyz = np.asarray([s["cube_position_m"] for s in rows])
        quat = Rotation.from_quat([s["cube_quaternion_xyzw"] for s in rows]).mean()
        table = report.get("table_depth", {})
        if "dynamic_grasp" in self.sim:
            # Opposite ends of the simulated +/-2 mm range can be 4 mm apart.
            # Compare directly with this run's locked center before the first write.
            center = lock_center(rows, table)
            check_center(center, self.sim["dynamic_grasp"]["region"])
            locked = report["dynamic_grasp"]["center_base_m"]
            if np.max(np.abs(center[:2] - locked[:2])) > self.sim["placement_jitter_m"]:
                raise RuntimeError("Cube moved away from the locked wrist center before motion")
            report["dynamic_grasp"]["confirmed_center_base_m"] = center.tolist()
        if np.abs(q - self.start_q).max() > 0.2 or np.ptp(q, axis=0).max() > 0.15:
            self.issues.append("Arm is outside the tested stationary pregrasp start (0.2 degrees)")
        if (
            np.abs(np.median(xyz, axis=0)[:2] - self.start_xyz[:2]).max() > self.sim["placement_jitter_m"]
            or np.ptp(xyz, axis=0).max() > 0.003
            or (quat * self.start_rot.inv()).magnitude() > math.radians(3)
            or abs(np.median(xyz[:, 2]) - self.sim["initial_cube_center_base_z_m"]) > 0.003
            or abs(table.get("table_z_at_tag_m", math.inf) - self.sim["assumed_table_z_m"]) > 0.003
        ):
            self.issues.append("Cube or table differs from the measured start reference")
        jaw = self.ctrl.wrist_jaw
        simulated = self.sim["initial_simulated_opening"]
        start_step = jaw.target_step(simulated)
        if np.float32(simulated) != np.float32(start_step / jaw.steps):
            raise ValueError("Expected quantized F100 opening in the start reference")
        if self.after_observation_return:
            # Valid empty readings span several policy steps. Verify each actual
            # reading against its own calibration rather than the capture median.
            if not all(is_observation_opening(s["sdk_opening"]) for s in rows):
                self.issues.append("F100 left the observation opening range before grasp")
            elif any(jaw.target_step(s["opening"]) != jaw.target_step(jaw.measured_opening(s["sdk_opening"]))
                     for s in rows):
                self.issues.append("F100 observation feedback disagrees with the calibrated opening")
        elif any(abs(jaw.target_step(s["opening"]) - start_step) > 1 for s in rows):
            self.issues.append("F100 differs from the measured starting opening")
        if (self.execute or self.held_start) and self.issues:
            raise RuntimeError(str(self.issues))
        self.started = True
        self.start_tick = row["control_tick"]
        self.measured_start_z = float(np.median(xyz[:, 2]))
        self.last_output = time.monotonic()
        self.arm_acknowledged = False
        return True

    def check_pinch_center(self, row, report):
        if row.get("reused_exposure"):
            raise RuntimeError("Need a fresh exposure to confirm a centered pinch")
        local_m, orientation = WristGripRecheck.local_cube(row)
        evidence = centered_pinch(local_m, orientation, Rotation.from_quat(row["cube_quaternion_xyzw"]))
        report.setdefault("pinch_center_checks", []).append(
            dict(tick=row["control_tick"], opening=row["sdk_opening"], local_mm=(local_m * 1000).tolist(), **evidence)
        )
        if not evidence["passed"]:
            raise RuntimeError(f"Cube face centers outside the calibrated pinch: {evidence}")

    def check_closing_views(self, row, report, now):
        # The SDK opening read and the next tool slot can share one RGB exposure.
        # Count it once. Require two different checked exposures and no camera gap.
        if (len(self.pinch_views) != 2 or self.pinch_views[-1]["exposure_s"] != row["exposure_s"]
                or not 0 < row["exposure_s"] - self.pinch_views[0]["exposure_s"] < 0.1
                or not 0 <= now - row["exposure_s"] < 0.1):
            raise RuntimeError("Missing consecutive wrist views before centered closure")
        for view in self.pinch_views:
            if not self.at_tabletop_start(view):
                raise RuntimeError("Cube left the measured tabletop position before closing the F100")
            self.check_pinch_center(view, report)

    def at_tabletop_start(self, row):
        return at_tabletop_start(row, self.start_xyz, self.sim["placement_jitter_m"])

    def tabletop_evidence(self, stream, now):
        if not 0 <= now - stream.grip_time < 0.1 or len(self.pinch_views) != 2:
            return None
        first, last = self.pinch_views
        if not (0 < last["exposure_s"] - first["exposure_s"] < 0.1 and 0 <= now - last["exposure_s"] < 0.1):
            return None
        for view in self.pinch_views:
            if not self.at_tabletop_start(view):
                return None
            local, orientation = WristGripRecheck.local_cube(view)
            if not centered_pinch(local, orientation, Rotation.from_quat(view["cube_quaternion_xyzw"]))["passed"]:
                return None
        return dict(command_sdk=self.ctrl.last_gripper_sdk, opening_sdk=stream.sdk,
                    exposure_s=[first["exposure_s"], last["exposure_s"]])

    def check_tabletop_closing(self, row, command):
        """Keep the last approach at the table while waiting for physical jaw progress."""
        opening = row["sdk_opening"]
        now = time.monotonic()
        if opening < self.closing_low:
            self.closing_low, self.closing_since = opening, now
        if now - self.closing_since >= CLOSING_STALL_S:
            raise TimeoutError(f"F100 closing stalled at {opening}, target {self.ctrl.last_gripper_sdk}")
        if (not row["action"][-1] < 0 or command["sdk_gripper"] > self.ctrl.last_gripper_sdk
                or opening > self.closing_low + 1):
            raise RuntimeError("F100 reversed during tabletop closure")
        if not self.at_tabletop_start(row):
            raise RuntimeError("Cube left the measured tabletop position before pinch confirmation")
        # Enforce the same 0.2 degree pose envelope as the stationary start, including proposed writes.
        joints = np.asarray([row["current_sdk_angles"], command["sdk_angles"]])
        if not np.max(np.abs(joints - self.closing_q)) <= 0.2:
            raise RuntimeError("Arm left the tabletop closing pose before pinch confirmation")

    def poll_gripper(self, stream, client, report):
        """Validate an unchanged target and return whether a status read was submitted."""
        if self.closing_q is not None and not self.requires_grip(stream):
            evidence = self.tabletop_evidence(stream, time.time())
            target = self.ctrl.last_gripper_sdk
            if (not evidence or not CENTERED_CLOSE_OPENING_SDK <= target < OPEN_TABLETOP_SDK
                    or not 0 <= stream.sdk - target <= 1):
                raise RuntimeError("Cannot verify centered F100 closure at the measured tabletop position")
            report.setdefault("closing_checks", []).append(evidence)
        # Preserve the independent empty-jaw polls in the read-only preflight and
        # continuous protection for a trial that starts with an existing load.
        if self.execute and not self.held_start and self.pinch.pinch_sdk is not None:
            if self.pinch.ack_s is None:
                return False
            if not self.pinch.ack_s < stream.grip_time or stream.sdk >= OPEN_TABLETOP_SDK:
                raise RuntimeError("Expected a fresh closed F100 opening after the final pinch ACK")
        if getattr(self, "center_pinch", False) and not self.held_start and self.pinch.phase == "closing":
            stream.request_status(client, pre_pinch=True)
            report.setdefault("open_approach_polls", []).append(stream.status_transaction)
        else:
            stream.request_status(client)
        return True

    def check_transfer_evidence(self, row, stream, report, now):
        """Do not keep driving toward a stop that can no longer be verified."""
        request = stream.status_time
        z = row["cube_position_m"][2]
        reason = None
        # A pending read already inhibits arm writes and has its own tool deadline.
        if stream.pending_status is None and (
            stream.status != 2 or request is None or not 0 <= now - request <= 9 / 30
        ):
            reason = "No fresh F100 grip confirmation"
        elif (self.milestones.lift is None and self.milestones.baseline is None
              and abs(z - self.measured_start_z) > 0.003):
            reason = "Lost the 20 mm lift baseline outside the start height window"
        if reason:
            report["transfer_interruption"] = dict(
                tick=row["control_tick"], reason=reason, status=stream.status,
                request_age_ms=None if request is None else (now - request) * 1000,
                start_z_m=self.measured_start_z, cube_z_m=z,
            )
            raise RuntimeError(f"{reason} at tick {row['control_tick']}")

    def step(self, row, command, measured, stream, report):
        self.check_watchdog()
        opening_hold = getattr(stream, "opening_hold", None)
        if (
            self.held_start
            and not self.started
            and not (stream.status == 2 and 0 <= time.time() - stream.status_time <= 9 / 30)
        ):
            if row["control_tick"] % 8 == 7 and stream.pending_status is None and not opening_hold:
                stream.request_status(self.robot.client)
            return
        if not self.started and not self.start_check(row, report):
            return
        if getattr(self, "center_pinch", False) and row["sdk_opening"] < OPEN_TABLETOP_SDK:
            self.contact_possible = True
        self.last_valid = time.monotonic()
        tick = row["control_tick"]
        phase = tick % 8
        client = self.robot.client
        if phase == 4:
            self.robot.check_fault()
        if tick % 32 == 5 and client.get_zero_pos() != self.zero:
            raise RuntimeError("Saved joint zero changed or became unreadable")
        if tick % 32 == 13:
            enc = client.get_servo_encoders()
            observed = np.rad2deg(measured["q_rad"].numpy()) * self.ctrl.signs.numpy() + self.ctrl.zero.numpy()
            if (
                not isinstance(enc, list)
                or len(enc) != 6
                or any(type(x) is not int for x in enc)
                or np.max(abs((np.asarray(enc) - self.ref_encoders) / self.counts_per_deg - (observed - self.start_q)))
                > 0.4
            ):
                raise RuntimeError(f"Servo encoder travel disagrees with the measured joint angles: {enc!r}")
            row["servo_encoders"] = enc
        self.status, self.status_time = stream.status, stream.status_time
        row["grip_phase"] = "carrying" if self.held_start else self.pinch.phase
        if self.status is not None:
            row.update(
                gripper_status=self.status,
                gripper_status_tick=getattr(stream, "status_tick", None),
                gripper_status_requested_s=self.status_time,
                gripper_status_received_s=stream.status_received,
            )
        now = time.time()
        if getattr(self, "terminal_stop_ack_s", None) is not None:
            event = report["terminal_stop"]
            if self.poses is not None and self.poses.query(measured["q_rad"].numpy(), p=np.inf)[0] > self.ctrl.scale:
                raise RuntimeError("Stopped arm left the CAD-checked joint trajectories")
            if abs(row["sdk_opening"] - event["opening_sdk"]) > 1:
                raise RuntimeError("F100 opening changed after terminal STOP")
            if getattr(self, "terminal_min", None) is not None:
                # Keep the original stationary envelope during a grip recheck and its new hold window.
                self.terminal_min = np.minimum(self.terminal_min, row["current_sdk_angles"])
                self.terminal_max = np.maximum(self.terminal_max, row["current_sdk_angles"])
                event["joint_span_deg"] = (self.terminal_max - self.terminal_min).tolist()
                if max(event["joint_span_deg"]) > 0.02 + 1e-9:
                    raise RuntimeError("A joint moved during the terminal hold")
        if getattr(self, "recheck", None) is not None:
            self.recheck_grip(row, stream, command, report)
            return
        # Even a buffered exposure too early to authorize lift can still reveal a turn.
        if (self.execute and getattr(self, "center_pinch", False) and self.recheck_enabled
                and self.pinch.phase == "confirming"):
            if self.verified_pinch_opening is not None and row["sdk_opening"] != self.verified_pinch_opening:
                raise RuntimeError("F100 opening changed after the stationary pinch turn check")
            if not row.get("reused_exposure") and row["exposure_s"] > self.pinch.ack_s:
                motion = WristPinchRecheck.relative_motion(
                    WristPinchRecheck.local_cube(self.pinch_image), WristPinchRecheck.local_cube(row)
                )
                if motion["shift_mm"] > WristPinchRecheck.MAX_SHIFT_MM:
                    raise RuntimeError(f"Cube shifted {motion['shift_mm']:.2f} mm during tabletop pinch")
                if not motion["within_limits"]:
                    self.stop_for_pinch_turn(row, motion, stream, report)
                    return
        if self.await_pinch_exposure is not None:
            if row.get("reused_exposure") or row["exposure_s"] <= self.await_pinch_exposure:
                row["send_status"] = "waiting_for_fresh_pinch_exposure"
                return
            self.await_pinch_exposure = None
        if self.await_open_exposure is not None:
            revalidated_s, (low, high) = self.await_open_exposure
            opening = row["sdk_opening"]
            if self.contact_possible or max(high, opening) - min(low, opening) > 1:
                raise RuntimeError("F100 opening changed before resuming approach")
            if row.get("reused_exposure") or row["exposure_s"] <= revalidated_s:
                row["send_status"] = "waiting_for_fresh_open_exposure"
                return
            if (stream.status != 1 or not 0 <= now - stream.status_time <= 0.3
                    or not self.at_tabletop_start(row)):
                raise RuntimeError("Lost open F100 or tabletop confirmation before resuming approach")
            self.check_pinch_center(row, report)
            self.await_open_exposure = None
        if (getattr(self, "center_pinch", False) and self.grip_anchor is None
                and not row.get("reused_exposure")):
            self.pinch_views.append(row)
        if self.closing_q is not None:
            self.check_tabletop_closing(row, command)
        # An F100 "held" reply can persist as a cube pivots between the fingers.
        # Use the original confirmed grasp, never the preceding frame, as the baseline.
        if getattr(self, "grip_anchor", None) is not None and not row.get("reused_exposure"):
            motion = WristGripRecheck.relative_motion(
                WristGripRecheck.local_cube(self.grip_anchor), WristGripRecheck.local_cube(row),
                exposure_s=row["exposure_s"], terminal_stationary_s=self.terminal_turn_since,
            )
            if not motion["within_limits"]:
                if (self.execute and self.recheck_enabled and self.pinch.phase == "carrying"
                        and motion["shift_mm"] <= WristTurnRecheck.MAX_SHIFT_MM):
                    self.stop_for_turn(row, motion, stream, report)
                    return
                report["grip_motion_rejection"] = dict(
                    anchor_exposure_s=self.grip_anchor["exposure_s"], sample=row, **motion
                )
                raise RuntimeError(
                    f"Cube moved relative to the gripper at tick {tick}: "
                    f"{motion['shift_mm']:.2f} mm, {motion['turn_deg']:.2f} deg"
                )
        if getattr(self, "await_turn_exposure", None) is not None:
            if row.get("reused_exposure") or row["exposure_s"] <= self.await_turn_exposure:
                row["send_status"] = "waiting_for_fresh_turn_exposure"
                return
            self.await_turn_exposure = None
            stream.read_status = False
        if getattr(self, "terminal_stop_ack_s", None) is not None:
            if self.grip_anchor is not None and not row.get("reused_exposure"):
                self.grip_images.append(row)
            self.update_terminal_stop(row, stream, report)
            return
        # A pre-pinch status can never establish the free-start lift baseline, including in shadow playback.
        if self.held_start or (
            self.pinch.ack_s is not None
            and stream.status_time is not None
            and stream.status_time > self.pinch.ack_s
            and (self.pinch.phase == "carrying"
                 or (stream.pending_status is None and 0 <= now - stream.status_time <= 9 / 30))
        ):
            reached = self.milestones.update(
                row,
                stream,
                now,
                self.sim["goal_base_m"],
                self.measured_start_z,
                self.arm_acknowledged,
                rest_z=self.sim["initial_cube_center_base_z_m"],
            )
            self.success = self.execute and reached and not getattr(self, "terminal_stop_enabled", False)
            base = self.milestones.baseline
            if (getattr(self, "recheck_enabled", False) and self.grip_anchor is None and base is not None
                    and row["exposure_s"] == base[0] and not row.get("reused_exposure")):
                if getattr(self, "center_pinch", False):
                    self.check_pinch_center(row, report)
                    contact = self.sim["jaw_preview_map"]["source"]["loaded_30mm"]["feedback_sdk"]
                    if (not self.pinch.ack_s < row["gripper_feedback_s"] <= now
                            or now - row["gripper_feedback_s"] > 9 / 30
                            or min(abs(row["sdk_opening"] - v) for v in contact) > 1):
                        raise RuntimeError("F100 opening does not confirm the calibrated tabletop pinch")
                self.grip_anchor = row
            if self.pinch.anchor is not None:
                self.check_watchdog()
            if self.pinch.release(
                stream.status, stream.status_time, stream.status_received, base[0] if base else None, time.time()
            ):
                self.pinch_deadline = None
                row["grip_phase"] = self.pinch.phase
                report["pinch_hold"].update(
                    resume_tick=tick,
                    confirming_request_s=stream.status_time,
                    confirming_received_s=stream.status_received,
                    baseline_exposure_s=base[0],
                    baseline_z_m=base[1],
                )
        if (getattr(self, "recheck_enabled", False) and not row.get("reused_exposure")
                and (self.grip_anchor is not None or self.pinch.anchor is not None)):
            self.grip_images.append(row)
        if self.success:
            return
        carrying = self.pinch.phase == "carrying"
        if carrying:
            self.check_transfer_evidence(row, stream, report, now)
        if opening_hold:
            row["send_status"] = opening_hold
        # Keep the calibrated arm cadence without recording a fictitious F100 transaction.
        last_status_tick = max(stream.last_status_tick, self.last_opening_only_tick)
        if self.held_start:
            last_status_tick = max(last_status_tick, self.start_tick - 1)
        arm = phase < QUIET_ARM_WRITE_TICKS
        tool = phase == 7
        if not arm and not tool:
            return
        policy_target = command["target_rad"]
        command = self.pinch.command(command, measured["q_rad"], self.ctrl)
        if self.pinch.anchor is not None and tool and command["sdk_gripper"] != self.pinch.pinch_sdk:
            raise RuntimeError("Policy changed the calibrated pinch before a fresh grasp baseline")
        if (self.execute or self.held_start) and self.poses is not None:
            deviations = {}
            targets = {"measured": measured["q_rad"], "target": command["target_rad"]}
            if self.pinch.anchor is not None:
                targets["policy_target"] = policy_target
            for kind, values in targets.items():
                distance, nearest = self.poses.query(values.numpy(), p=np.inf)
                if distance > self.ctrl.scale:
                    deviations[kind] = np.rad2deg(values.numpy() - self.poses.data[nearest]).tolist()
            if deviations:
                report["trajectory_rejection"] = dict(
                    tick=tick,
                    arm_slot=arm,
                    tool_slot=tool,
                    limit_deg=math.degrees(self.ctrl.scale),
                    joint_difference_deg=deviations,
                    measured_rad=measured["q_rad"].tolist(),
                    target_rad=command["target_rad"].tolist(),
                    observation=row.copy(),
                )
                raise RuntimeError("Measured or commanded pose is outside the sampled CAD-checked joint trajectories")
        if arm and (not wrist_arm_write_due(tick, last_status_tick) or stream.pending_status is not None):
            row["send_status"] = ("arm_hold_after_opening_only" if last_status_tick == self.last_opening_only_tick
                                  and stream.pending_status is None else "waiting_for_f100_status")
            return
        if arm and carrying and self.milestones.lift is None and self.milestones.baseline is None:
            # Near the starting height a fresh exposure may still re-establish the baseline.
            row["send_status"] = "waiting_for_lift_baseline"
            return
        budget = stream.next_tick - time.monotonic()
        if budget <= 0:
            row["send_status"] = "expired_slot"
            return
        self.check_watchdog()
        if (
            getattr(self, "terminal_stop_enabled", False)
            and self.milestones.lift is not None
            and self.milestones.hold.since is not None
            and ("dynamic_grasp" not in self.sim or
                 np.linalg.norm(np.subtract(row["cube_position_m"], self.sim["goal_base_m"])) <= BRAKE_DISTANCE_M)
            and not row.get("reused_exposure")
            and self.milestones.last_exposure == self.milestones.hold.history[-1][0] == row["exposure_s"]
            and stream.status == 2
            and stream.pending_status is None
            and now - stream.status_time <= 9 / 30
            and self.ctrl.last_gripper_sdk is not None
            and command["sdk_gripper"] == self.ctrl.last_gripper_sdk
        ):
            self.start_terminal_stop(row, stream, report)
            return
        # No motion on a catch-up tick. Once the opening reply is in, keep
        # the normal protective status poll for an unchanged loaded grip.
        poll = tool and command["sdk_gripper"] == self.ctrl.last_gripper_sdk
        if opening_hold and not (poll and carrying and opening_hold == "f100_opening_recovered"):
            return
        if not self.execute:
            self.transport.tick = tick
        if poll:
            if stream.pending_status is not None or not status_poll_due(self.ctrl, self.pinch, stream.status, budget):
                return
            if not self.poll_gripper(stream, client, report):
                self.last_opening_only_tick = tick
                row["send_status"] = "opening_only_until_pinch_ack"
        else:
            if tool and stream.pending_status is not None:
                raise RuntimeError("F100 status transaction overlaps a tool write")
            if (tool and getattr(self, "center_pinch", False) and self.pinch.phase == "closing"
                    and command["sdk_gripper"] < OPEN_TABLETOP_SDK):
                self.check_closing_views(row, report, time.time())
                budget = stream.next_tick - time.monotonic()
                if not 0 <= time.time() - row["exposure_s"] < 0.1:
                    raise TimeoutError("Wrist view expired during pinch center check")
                if budget <= 0:
                    row["send_status"] = "expired_slot"
                    return
            options = {}
            started = time.time()
            if arm:
                # Keep the start deadline on the original tick even after the checks above.
                dispatch = time.monotonic()
                budget = stream.next_tick - dispatch
                if budget <= 0:
                    row["send_status"] = "expired_slot"
                    return
                if budget < ARM_ACK_BUDGET_S:
                    options = wrist_arm_ack_options(
                        tick, self.last_arm_ack_tick, started + budget, row["exposure_s"], row["joint_feedback_s"],
                        row["gripper_feedback_s"], started + (self.last_output + WRIST_ARM_WATCHDOG_S - dispatch),
                    )
            self.attempted = True
            record = dict(
                tick=tick, arm=command["sdk_angles"] if arm else None, opening=command["sdk_gripper"] if tool else None
            )
            if arm and self.pinch.anchor is not None:
                record["pinch_hold"] = True
            report["writes"].append(record)
            self.ctrl.send(
                self.transport, command, deadline=started + budget, update_arm=arm, update_gripper=tool, **options
            )
            record.update(self.ctrl.last_send_status)
            self.acks += int(record["arm_acknowledged"]) + int(record["gripper_acknowledged"])
            if self.execute:
                report["motion_commands"] = self.acks
            if record["arm_acknowledged"]:
                # The native SDK cannot cancel a blocked call. A late reply must not reset either watchdog.
                acknowledged = time.monotonic()
                self.check_watchdog()
                if options and self.ctrl.last_arm_ack_s > options["arm_ack_deadline"]:
                    raise TimeoutError("Wrist arm ACK exceeded the reserved feedback or F100 quiet window")
                self.arm_acknowledged = True
                self.last_arm_ack_tick = tick
                self.last_output = acknowledged
            if record["gripper_acknowledged"]:
                self.status = stream.status = None
                if self.execute and self.after_observation_return and row["action"][-1] < 0:
                    self.ctrl.wrist_jaw.begin_closing(row["gripper_feedback_s"])
                if command["sdk_gripper"] < OPEN_TABLETOP_SDK:
                    self.contact_possible = True
                if self.pinch.ack(command["sdk_gripper"], measured["q_rad"], time.time()):
                    self.pinch_deadline = time.monotonic() + PINCH_CONFIRM_TIMEOUT_S
                    self.closing_q = None
                    row["grip_phase"] = self.pinch.phase
                    self.pinch_image = row
                    report["pinch_hold"] = dict(
                        simulated_ack=not self.execute,
                        command_sdk=command["sdk_gripper"],
                        command_ack_tick=tick,
                        acknowledged_s=self.pinch.ack_s,
                        confirmation_deadline_s=self.pinch.ack_s + PINCH_CONFIRM_TIMEOUT_S,
                        joint_feedback_s=measured["received"],
                        anchor_joint_rad=self.pinch.anchor.tolist(),
                    )
                elif (
                    self.execute and getattr(self, "center_pinch", False) and self.recheck_enabled
                    and not self.held_start and self.pinch.phase == "closing" and self.closing_q is None
                    and CENTERED_CLOSE_OPENING_SDK <= command["sdk_gripper"] < OPEN_TABLETOP_SDK
                ):
                    self.closing_q = np.asarray(row["current_sdk_angles"])
                    self.closing_low, self.closing_since = row["sdk_opening"], time.monotonic()

    def finish(self):
        if self.execute and not self.success:
            raise TimeoutError("Wrist trial ended before a verified physical lift and goal hold")
        if not self.acks:
            raise RuntimeError("No wrist output slots completed")

    def stop(self, report, stream=None):
        evidence = getattr(self, "milestones", None)
        report["lift_20mm_evidence"] = evidence.lift if self.execute and evidence else None
        report["goal_hold_evidence"] = evidence.goal_hold if self.execute and evidence else None
        report["real_lift_20mm_verified"] = False
        report["real_goal_hold_verified"] = report["real_lift_verified"] = False
        if stream is not None:
            report["last_f100_status"] = dict(
                tick=stream.slot - 1,
                value=stream.status,
                requested_s=stream.status_time,
                received_s=stream.status_received,
            )
        if not self.execute:
            report["synthetic_acknowledgements"] = self.acks
        if self.execute and self.attempted:
            terminal = report.get("terminal_stop", {})
            if (self.success and getattr(self, "terminal_stop_ack_s", None) is not None
                    and self.terminal_stationary_s is not None):
                stop = report["stop"] = dict(
                    stop_acknowledged=True,
                    post_stop_stationary=True,
                    stop_ack_latency_ms=1000 * (terminal["stop_ack_s"] - terminal["requested_s"]),
                    stationary_s=self.terminal_stationary_s,
                    joint_span_deg=terminal["joint_span_deg"],
                    source="acknowledged_terminal_stop_and_continuous_joint_readback",
                )
            else:
                stop = report["stop"] = self.robot.stop_and_observe()
            if not (stop["stop_acknowledged"] and stop["post_stop_stationary"]):
                raise RuntimeError(f"Wrist trial stop unconfirmed: {stop}")
            if self.success:
                if stream is not None:
                    stream.worker.shutdown(wait=True)
                    stream.collect_status()
                    if stream.status != 2:
                        raise RuntimeError(f"F100 grip confirmation lost while stopping: {stream.status}")
                report["f100_status_after_stop"] = self.robot.client.get_pro_gripper_status(14)
                if report["f100_status_after_stop"] != 2:
                    raise RuntimeError("F100 did not confirm retention after the arm stopped")

    def confirm_end(self, report):
        stop = report.get("stop", {})
        if (
            self.execute
            and report["lift_20mm_evidence"] is not None
            and stop.get("stop_acknowledged")
            and stop.get("post_stop_stationary")
        ):
            if verified_zero(report["encoder_end"]) != self.zero:
                raise RuntimeError("Saved zero not confirmed at the end of the trial")
            report["real_lift_20mm_verified"] = True
            if (
                self.success
                and report.get("goal_hold_evidence")
                and not report.get("error")
                and report.get("f100_status_after_stop") == 2
            ):
                report["real_goal_hold_verified"] = report["real_lift_verified"] = True


def run_trial(args, *, execute):
    """Use a new camera stream, robot connection and policy state for each pass."""
    if execute or args.manual:
        require_hand_eye(json.loads(args.camera_calibration.read_text()))
        contract = json.loads((args.bundle / "contract.json").read_bytes())
        if (contract.get("adaptation") == "wrist_table_preview"
                or contract.get("wrist_grasp_finetune", {}).get("simulation_only") is True):
            raise ValueError("Simulation-only wrist preview cannot authorize hardware")
    trial = WristTrial(
        args.simulation, args.validation, execute, args.encoder_reference,
        capture=getattr(args, "capture", None), profile_source=getattr(args, "profile_source", None),
        after_observation_return=getattr(args, "after_observation_return", False),
    )
    if (args.terminal_stop or args.manual) and not trial.terminal_stop_enabled:
        raise ValueError("Wrist deployment must enable STOP followed by a fresh goal hold")
    if trial.arm_response is not None:
        expected = trial.arm_response["speed_calibration"]["sha256"]
        if hashlib.sha256(args.calibration.read_bytes()).hexdigest() != expected:
            raise ValueError("Live arm calibration differs from the SDK response calibration")
    args.goal_base_m = trial.sim["goal_base_m"]
    args.stream = args.near_depth = args.j1_sector = args.tabletop_pinch = True
    args.gripper_status = False
    args.jaw_preview_map = None
    previous = signal.signal(signal.SIGTERM, trial.request_termination)
    try:
        report = run_capture(args, trial)
        if trial.termination_requested:
            raise InterruptedError("Wrist deployment received SIGTERM")
        return report
    finally:
        signal.signal(signal.SIGTERM, previous)


def check_shadow_coverage(samples):
    """Count fresh policy inputs and independent readbacks during a shorter preflight."""
    fresh = {s["exposure_s"] for s in samples if "action" in s and not s["reused_exposure"]}
    encoders = sum("servo_encoders" in s for s in samples)
    # Several control ticks can share one F100 response. Count only completed free-jaw polls.
    polls = {s["gripper_status_requested_s"] for s in samples if s.get("gripper_status") in (1, 3)}
    if len(fresh) < 90 or encoders < 2 or len(polls) < 3:
        raise RuntimeError(
            f"Insufficient read-only evidence: {len(fresh)}/90 fresh inferences, "
            f"{encoders}/2 encoder checks, {len(polls)}/3 independent free F100 replies"
        )


def check_shadow_feedback(report, *, require_coverage):
    """Validate feedback quality separately from permission to move the drives."""
    if (report["motion_commands"] or not report["synthetic_acknowledgements"]
            or report["timing"]["skipped_slots"] or report["unmapped_motor_targets"]
            or report["f100_initial_status"] not in (1, 3)
            or report.get("end_check_error") or report.get("camera_cleanup_error")
            or verified_zero(report["encoder_start"]) != verified_zero(report["encoder_end"])):
        raise RuntimeError("Read-only run did not qualify a free start")
    if require_coverage:
        check_shadow_coverage(report["samples"])


def manual_start(report, goal, *, require_coverage=False, confirm_with_enter=False):
    """Wait only after the read-only pass has closed both devices."""
    check_shadow_feedback(report, require_coverage=require_coverage)
    if report["physical_start_checks"]:
        raise RuntimeError(report["physical_start_checks"])
    last = report["samples"][-1]
    print(f"Read-only checks passed. Arm (deg) {last['current_sdk_angles']}, F100 {last['sdk_opening']}")
    print(f"Cube (mm) {np.round(np.asarray(last['cube_position_m']) * 1000, 1).tolist()}, "
          f"goal (mm) {np.round(np.asarray(goal) * 1000, 1).tolist()}")
    print("REAL MOTION. Keep clear and have the emergency stop ready. The F100 will stay closed after the lift.")
    try:
        # Discard keystrokes typed or pasted while the read-only pass was running.
        import termios

        prompt = ("Press Enter to run one physical grasp, or Ctrl+C to cancel > " if confirm_with_enter
                  else "Type LIFT to run once, or press Enter to cancel > ")
        print(prompt, end="", flush=True)
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
        return input() == ("" if confirm_with_enter else "LIFT")
    except (EOFError, KeyboardInterrupt):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    rgb_arguments(parser)
    for key in ("bundle", "calibration", "camera-calibration", "validation", "output-root"):
        parser.add_argument("--" + key, type=Path, required=True)
    start = parser.add_mutually_exclusive_group(required=True)
    start.add_argument("--simulation", type=Path, help="Use a previously simulated measured start")
    start.add_argument("--capture", type=Path, help="Use this fresh wrist capture directly, without running simulation")
    parser.add_argument(
        "--profile-source", type=Path, help="Existing qualified report supplying deployment calibration/settings"
    )
    parser.add_argument("--after-observation-return", action="store_true",
                        help="Recheck the F100 observation opening after the empty return")
    parser.add_argument("--capture-bundle", type=Path, help="Model bundle whose F100 calibration the simulation used")
    parser.add_argument(
        "--encoder-reference", type=Path, help="Same-arm, same-policy static wrist capture with all six axes off zero"
    )
    parser.add_argument("--ip", default="192.168.0.232")
    parser.add_argument("--frames", type=int, default=900)
    parser.add_argument(
        "--shadow-frames", type=int, help="Read-only preflight frames for --manual (150..2700, defaults to --frames)"
    )
    parser.add_argument(
        "--terminal-stop", action="store_true", help="Require STOP and a fresh stationary goal hold"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--execute", action="store_true", help="Drive the real arm and F100 once; default shadows SDK writes"
    )
    mode.add_argument(
        "--manual", action="store_true", help="Run a read-only check, then prompt before one physical tabletop lift"
    )
    args = parser.parse_args()
    if (args.capture is None) != (args.profile_source is None):
        parser.error("--capture and --profile-source must be supplied together")
    if args.after_observation_return and args.capture is None:
        parser.error("--after-observation-return requires --capture")
    if not 12 <= args.frames <= 2700:
        parser.error("Expected 12..2700 wrist frames")
    if args.shadow_frames is not None and (not args.manual or not 150 <= args.shadow_frames <= 2700):
        parser.error("--shadow-frames requires --manual and 150..2700 frames")
    if args.manual:
        if not sys.stdin.isatty():
            parser.error("--manual requires an interactive terminal")
        preflight = argparse.Namespace(**vars(args))
        preflight.frames = args.shadow_frames or args.frames
        print(f"Checking the camera, arm, F100 and policy at 30 Hz for {preflight.frames / 30:.1f} s. No motion.")
        shadow = run_trial(preflight, execute=False)
        try:
            confirmed = manual_start(shadow, preflight.goal_base_m, require_coverage=args.shadow_frames is not None,
                                     confirm_with_enter=args.after_observation_return)
        except RuntimeError as exc:
            raise SystemExit(f"Physical start blocked: {exc}. No motion commands sent.") from None
        if not confirmed:
            print("Cancelled. No motion commands sent.")
            return
        print("Starting one physical lift after fresh start checks.", flush=True)
    report = run_trial(args, execute=args.manual or args.execute)
    if args.manual:
        if not (report["real_lift_20mm_verified"] and report["real_goal_hold_verified"]):
            raise RuntimeError("Physical lift and hold were not both verified")
        hold = report["goal_hold_evidence"]
        print(f"PASS. Hold {hold['seconds']:.3f} s, goal error {1000 * hold['goal_error_m']:.1f} mm. "
              "Arm stopped, gripper still holding.")


if __name__ == "__main__":
    main()
