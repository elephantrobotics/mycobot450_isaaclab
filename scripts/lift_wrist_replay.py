"""Replay wrist observations through the Lift SDK sender with an in-memory transport."""

import argparse
import json
import math
import tempfile
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from mycobot450_isaaclab.utils.lift_hybrid import (
    ARM_ACK_BUDGET_S,
    WRIST_ARM_WATCHDOG_S,
    WRIST_SCHEDULE,
    LiftHybridController,
    WristPinchHold,
    wrist_arm_ack_options,
    wrist_arm_write_due,
)
from mycobot450_isaaclab.utils.lift_kinematics import CarryKinematics
from mycobot450_isaaclab.utils.lift_policy import (
    LiftPolicy,
    check_wrist_recording,
    gripper_target,
    joint_targets,
    measurement_contract,
    wrist_sector_action,
)
from mycobot450_isaaclab.utils.lift_vision import (
    CENTER_CHECK_SDK,
    OPEN_TABLETOP_SDK,
    WRIST_APRILTAG_ESTIMATOR,
    WRIST_FINE_ESTIMATOR,
    WristGripRecheck,
    WristHold,
    WristJawPreview,
    WristOpenContactRecheck,
    WristPinchRecheck,
    centered_pinch,
    joints_at_exposure,
    rgbd_id3_pose,
    side_observation,
    top_marker_corners,
    top_marker_detectors,
    transform,
    wrist_cube_pose,
    wrist_joint_mapping,
)
from mycobot450_isaaclab.utils.lift_wrist_grasp import (
    bind_grasp,
    bind_verified_center,
    check_recorded_grasp,
    region_reference,
    verify_grasp_plan,
)


class RecordedSDK:
    """Record Lift's arm, gripper and STOP writes. ACKs are synthetic."""

    def __init__(self):
        self.writes = []
        self.tick = 0

    def send(self, angles, speed, timeout):
        self.writes.append(dict(tick=self.tick, method="send_angles", angles_deg=angles, speed=speed))

    def call(self, method, *args, timeout):
        if method == "stop" and args == (1,):
            self.writes.append(dict(tick=self.tick, method=method, deceleration=1))
        elif method == "set_pro_gripper_angle" and len(args) == 2 and args[1] == 14:
            self.writes.append(dict(tick=self.tick, method=method, opening_sdk=args[0], device=14))
        else:
            raise ValueError(f"Unexpected wrist SDK operation {method}{args}")
        return 1


def capture_grip_evidence(capture):
    """Summarize actual F100 replies by request, independently of synthetic SDK playback."""
    requested = capture.get("timing", {}).get("gripper_status_requests", 0)
    replies = {}
    for row in capture["samples"]:
        stamp = row.get("gripper_status_requested_s")
        if stamp is not None:
            value = row["gripper_status"]
            if replies.setdefault(stamp, value) != value:
                raise ValueError("Conflicting F100 values for the same native request")
    # The last outstanding SDK read may finish after the last camera exposure.
    last = capture.get("last_f100_transaction") or {}
    if (
        last.get("requested_s") is not None
        and "value" in last
        and replies.setdefault(last["requested_s"], last["value"]) != last["value"]
    ):
        raise ValueError("Final F100 transaction disagrees with its recorded sample")
    ordered = sorted(replies)
    counts = Counter(replies.values())
    return dict(
        requested=requested,
        recorded_replies=len(replies),
        status_counts=dict(counts),
        all_requests_returned_2=requested > 0 and counts == {2: requested},
        max_request_gap_s=max((b - a for a, b in zip(ordered[:-1], ordered[1:], strict=True)), default=None),
    )


def saved_marker(capture, image, stamp, *, linear_refit, denoise_refit=False, fine_depth=False, linear_stereo=True,
                 robust_plane=True):
    intrinsics = capture["rgb_intrinsics"]
    width, height = intrinsics["resolution"]
    bgr, depth, units = image["bgr"], image["depth"], image["units"].item()
    if not (
        image["exposure_s"].item() == stamp
        and bgr.shape == (height, width, 3)
        and depth.shape == (height, width)
        and 0 < units < math.inf
        and (not fine_depth or (abs(units - 0.0001) < 1e-9 and capture["depth_profile"].get("unit_um") == 100))
    ):
        raise ValueError("Saved RGB-D exposure disagrees with cached reference")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    detector, refiner = top_marker_detectors(capture["tag_corners"])
    corners = top_marker_corners(gray, detector, refiner)
    return rgbd_id3_pose(
        gray, corners, depth, units, np.array(intrinsics["K"]), np.array(intrinsics["coeffs"]),
        refiner=refiner if linear_refit else None, denoise_refit=denoise_refit and refiner is not None,
        fine_depth=fine_depth, linear_stereo=linear_stereo, robust_plane=robust_plane,
    )


def replay_rejected_frames(path):
    """Compare saved rejections with the current decoder, never with a newer camera frame."""
    capture = json.loads(path.read_bytes())
    frames = capture.get("rejected_rgbd")
    if frames is None and "last_rejected_rgbd" in capture:
        frames = [dict(capture["last_rejected_rgbd"], file="last_rejected_rgbd.npz")]
    if not frames or capture["marker_id"] != 3 or capture["marker_m"] != 0.022:
        raise ValueError("Expected a saved rejection for the 22 mm top marker ID 3")
    results = []
    for meta in frames:
        tick, name = meta["tick"], meta["file"]
        if type(tick) is not int or name not in ("last_rejected_rgbd.npz", f"rejected_tick_{tick}.npz"):
            raise ValueError("Unexpected rejection filename")
        row = dict(meta, accepted=False)
        with np.load(path.with_name(name), allow_pickle=False) as image:
            try:
                _, rms, residual, _, _, method = saved_marker(
                    capture, image, meta["exposure_s"], linear_refit=True, denoise_refit=True,
                    fine_depth=capture.get("depth_profile", {}).get("unit_um") == 100,
                )
            except ValueError as exc:
                row["error"] = str(exc)
            else:
                row.update(accepted=True, method=method, reprojection_px=rms, depth_residual_mm=residual * 1000)
        results.append(row)
    return results


def check_optical_reference(capture, event, previous, source_dir):
    """Independently reconstruct the cached exposure from its SDK bracket and hand-eye transform."""
    row = event["optical_reference"]
    stamp, stop = row["exposure_s"], event["stop_ack_s"]
    acquired, completed, selected = row["acquired_s"], row["pose_completed_s"], row["selected_s"]
    if not (
        (previous is None or previous["exposure_s"] < stamp)
        and stamp <= event["received_s"] <= stop <= selected
        and stamp <= acquired <= stop
        and acquired <= completed <= selected < stamp + 0.1
        and 0 <= stop - row["gripper_opening_received_s"] <= 0.3
        and row["reused_exposure"] is False
    ):
        raise ValueError("Cached optical reference is stale, reused or was acquired after STOP")
    times, angles = row["joint_bracket_s"], np.array(row["joint_bracket_sdk_deg"])
    if len(times) != 2 or times[1] > stop or angles.shape != (2, 6) or not np.isfinite(angles).all():
        raise ValueError("Missing exposure-time joint pair before STOP ACK")
    q, interval = joints_at_exposure(list(zip(times, angles, strict=True)), stamp)
    if (
        not np.allclose(row["sdk_angles"], q, rtol=0, atol=1e-6)
        or abs(row["joint_bracket_ms"] - interval * 1000) > 1e-6
    ):
        raise ValueError("Exposure joint interpolation disagrees with recorded angles")
    cal = capture["wrist_fk_correction"]
    mapping = wrist_joint_mapping(
        dict(joint_sign=cal["source_joint_sign"], joint_zero_deg=cal["source_joint_zero_deg"]), cal
    )
    raw = torch.zeros(1, 34)
    raw[0, :6] = torch.deg2rad(torch.tensor((q - mapping["joint_zero_deg"]) * mapping["joint_sign"]))
    xyz, quat, _ = CarryKinematics("free").mount(raw)
    mount = transform(Rotation.from_quat(quat[0]).as_matrix(), xyz[0])
    tag = np.asarray(row["camera_from_marker"])
    # Rebuild historical grip evidence with its original estimator, including v5's raw gradients.
    estimator = capture.get("pose_estimator")
    linear_stereo = estimator in (WRIST_FINE_ESTIMATOR, "apriltag_roi_stereo_linear_v11")
    fine_depth = linear_stereo or estimator in ("apriltag_roi_stereo_normal_v7", "apriltag_roi_stereo_normal_v8")
    denoise_refit = fine_depth or capture.get("pose_estimator") == WRIST_APRILTAG_ESTIMATOR
    linear_refit = denoise_refit or capture.get("pose_estimator") == "apriltag_roi_stereo_plane_refit_v5"
    methods = ("outline", "depth_refit", "refined_outline", "interior_rgbd")
    if linear_refit:
        methods += ("linear_outline",)
    if fine_depth:
        methods += ("stereo_outline", "stereo_refined_outline")
    if linear_stereo:
        methods += ("stereo_linear_outline",)
    if not (
        np.allclose(row["base_from_mount"], mount, rtol=0, atol=1e-6)
        and tag.shape == (4, 4)
        and np.allclose(tag[3], [0, 0, 0, 1])
        and np.allclose(tag[:3, :3].T @ tag[:3, :3], np.eye(3), atol=1e-6)
        and abs(np.linalg.det(tag[:3, :3]) - 1) <= 1e-6
        and capture["marker_id"] == 3
        and row["marker_pose_method"] in methods
        and 0 <= row["marker_reprojection_px"] <= 1.5
        and 0 <= row["marker_depth_residual_m"] <= 0.001
        and row["marker_depth_m"] > 0
    ):
        raise ValueError("Invalid cached marker pose, depth or mount FK")
    cube = wrist_cube_pose(mount @ capture["mount_from_camera"], tag, cube_side_m=capture["cube_side_m"])
    if not np.allclose(cube[:3, 3], row["cube_position_m"], rtol=0, atol=1e-6) or not np.allclose(
        cube[:3, :3], Rotation.from_quat(row["cube_quaternion_xyzw"]).as_matrix(), rtol=0, atol=1e-6
    ):
        raise ValueError("Cached cube pose disagrees with the hand-eye camera transform")
    if "reference_rgbd_file" in event:
        expected = f"grip_reference_{event['trigger_tick']}.npz"
        if source_dir is None or event["reference_rgbd_file"] != expected:
            raise ValueError("Cannot locate the cached optical evidence for this trigger")
        with np.load(source_dir / expected, allow_pickle=False) as image:
            if not np.allclose(image["sdk_angles"], q, rtol=0, atol=1e-6):
                raise ValueError("Saved RGB-D exposure disagrees with cached reference")
            actual, _, _, _, _, method = saved_marker(
                capture, image, stamp, linear_refit=linear_refit, denoise_refit=denoise_refit,
                fine_depth=fine_depth, linear_stereo=linear_stereo, robust_plane=estimator == WRIST_FINE_ESTIMATOR,
            )
            if method != row["marker_pose_method"] or not np.allclose(actual, tag, rtol=0, atol=1e-5):
                raise ValueError("Cached marker does not match the saved raw RGB-D observation")
    return row


def closing_motion(capture, anchor, grip_center):
    """Compare the same point on the wrist with the cube over the last closing interval."""
    pinch = capture["pinch_hold"]
    if "command_ack_tick" not in pinch:
        return None
    writes = [w for w in capture.get("writes", []) if w.get("gripper_acknowledged")
              and w["tick"] <= pinch["command_ack_tick"]]
    if (len(writes) < 2 or writes[-1]["tick"] != pinch["command_ack_tick"]
            or writes[-1]["opening"] != pinch["command_sdk"]):
        return None
    previous, final = writes[-2:]
    # A write slot can reuse an image. Identify the actual exposure rather than
    # attributing its pose to the time the motor acknowledged the command.
    rows = capture["samples"]
    slot = next((r for r in rows if r["control_tick"] == previous["tick"]), None)
    if slot is None:
        return None
    start = next((r for r in rows if r["exposure_s"] == slot["exposure_s"] and not r.get("reused_exposure")), None)
    if start is None or not start["exposure_s"] < pinch["acknowledged_s"]:
        return None
    start_center, start_rotation = WristGripRecheck.local_cube(start)
    wrist_z = (np.asarray(start["base_from_mount"]) @ np.r_[grip_center, 1])[2]
    end_z = anchor["cube_position_m"][2]
    result = dict(
        commands_sdk=[previous["opening"], final["opening"]], start_exposure_tick=start["control_tick"],
        wrist_point_rise_mm=float(end_z - wrist_z) * 1000,
        cube_rise_mm=float(end_z - start["cube_position_m"][2]) * 1000,
        cube_shift_in_mount_mm=((grip_center - start_center) * 1000).tolist(),
    )
    if capture.get("cube_side_m") == 0.030:
        result["before_close"] = centered_pinch(
            start_center, start_rotation, Rotation.from_quat(start["cube_quaternion_xyzw"])
        )
        result["confirmed_grip"] = centered_pinch(
            *WristGripRecheck.local_cube(anchor), Rotation.from_quat(anchor["cube_quaternion_xyzw"])
        )
    return result


def grip_rise(anchor, row, reference, current, side_m):
    """Separate wrist lift from cube tilt. Track the same four bottom corners in both exposures."""
    center, rotation = reference
    start_z = anchor["cube_position_m"][2]
    wrist_z = (np.asarray(row["base_from_mount"]) @ np.r_[center, 1])[2]
    rise = row["cube_position_m"][2] - start_z
    out = dict(
        wrist_point_rise_mm=float(wrist_z - start_z) * 1000,
        cube_rise_mm=float(rise) * 1000,
        rotation_vector_mount_deg=(current[1] * rotation.inv()).as_rotvec(degrees=True).tolist(),
    )
    if side_m is not None:
        if not math.isfinite(side_m) or side_m <= 0:
            raise ValueError("Invalid physical cube side")
        # wrist_cube_pose puts +Z on the face opposite the top marker.
        offsets = np.array([[x, y, 1] for x in (-1, 1) for y in (-1, 1)]) * (side_m / 2)
        initial = Rotation.from_quat(anchor["cube_quaternion_xyzw"]).apply(offsets)
        final = Rotation.from_quat(row["cube_quaternion_xyzw"]).apply(offsets)
        dz = (rise + final[:, 2] - initial[:, 2]) * 1000
        out["bottom_corner_rise_range_mm"] = [float(dz.min()), float(dz.max())]
    return out


def recorded_turn_stationary_s(capture):
    """Older runs used 3 degrees throughout, even if they recorded a stationary hold."""
    terminal = capture.get("terminal_stop") or {}
    stamp = terminal.get("turn_stationary_s")
    if stamp is None:
        return None
    ack = terminal.get("stop_ack_s")
    if (terminal.get("physical") is not True or not isinstance(ack, (float, int))
            or not isinstance(stamp, (float, int)) or not ack + 0.3 <= stamp < math.inf
            or terminal.get("stationary_turn_limit_deg") != WristGripRecheck.MAX_TERMINAL_TURN_DEG):
        raise ValueError("Missing terminal STOP or inconsistent stationary turn evidence")
    return stamp


def replay_grip_motion(capture):
    """Audit recorded motion in the gripper frame. Never infer physical success from a replay."""
    pinch = capture.get("pinch_hold") or {}
    if capture.get("kind") != "wrist_execute" or pinch.get("simulated_ack") is not False:
        raise ValueError("Expected a physical tabletop pinch")
    rows = capture["samples"]
    anchor = next((r for r in rows if r["control_tick"] == pinch.get("resume_tick")), None)
    if (
        not anchor or anchor.get("reused_exposure") or anchor.get("gripper_status") != 2
        or anchor["exposure_s"] != pinch.get("baseline_exposure_s")
        or not pinch["acknowledged_s"] < anchor["gripper_status_requested_s"]
        <= anchor["gripper_status_received_s"] <= anchor["exposure_s"]
    ):
        raise ValueError("Missing confirmed physical pinch baseline")
    reference = WristGripRecheck.local_cube(anchor)
    rejection = capture.get("grip_motion_rejection")
    if rejection:
        # The rejected frame is saved before the control loop appends accepted rows.
        rows = [*rows, rejection["sample"]]
    changes = []
    stationary_s = recorded_turn_stationary_s(capture)
    previous = anchor["exposure_s"]
    for row in rows:
        if row["control_tick"] <= anchor["control_tick"] or row.get("reused_exposure"):
            continue
        if not row["exposure_s"] > previous:
            raise ValueError("Non-increasing grip exposure timestamps")
        previous = row["exposure_s"]
        current = WristGripRecheck.local_cube(row)
        delta = WristGripRecheck.relative_motion(
            reference, current, exposure_s=row["exposure_s"], terminal_stationary_s=stationary_s
        )
        if not delta["within_limits"]:
            delta.update(grip_rise(anchor, row, reference, current, capture.get("cube_side_m")))
        changes.append(dict(tick=row["control_tick"], exposure_s=previous, status=row.get("gripper_status"), **delta))
    if not changes:
        raise ValueError("No independent exposures after pinch")
    return dict(
        anchor_tick=anchor["control_tick"], anchor_cube_in_mount_mm=(reference[0] * 1000).tolist(),
        exposures=len(changes),
        closing=closing_motion(capture, anchor, reference[0]),
        first_violation=next((r for r in changes if not r["within_limits"]), None),
        peak_shift_mm=max(r["shift_mm"] for r in changes), peak_turn_deg=max(r["turn_deg"] for r in changes),
    )


def _replay_stopped_rows(capture, event, check, outcome, replies, simulate_stop):
    tick, stop = event["trigger_tick"], event["stop_ack_s"]
    if event.get("phase") == "tabletop_turn":
        # The trigger image was taken before STOP and cannot count towards recovery.
        tick += 1
    rows = capture["samples"]
    for row in rows:
        if row["control_tick"] < tick:
            continue
        if simulate_stop:
            now = row["exposure_s"] + row["exposure_to_action_ms"] / 1000
            if now < stop:
                continue
            # Old captures retained each completed native request/response interval.
            # Only such an interval can prove a request was actually in flight.
            pending = next((s for s, (end, _) in replies.items() if s <= now < end), None)
            row = dict(
                row, gripper_opening_received_s=row["gripper_feedback_s"], gripper_status_pending_s=pending
            )
        else:
            if row.get("send_status") != "stopped_for_grip_recheck":
                break
            if any(w["tick"] == row["control_tick"] for w in capture.get("writes", ())):
                raise ValueError("Recorded motor command during the stopped interval")
            now = row["grip_recheck_evaluated_s"]
        state = check.update(row, now)
        if (
            state == "failed"
            or (simulate_stop and state == "ready_for_revalidation")
            or row["control_tick"] == event.get("revalidated_tick")
        ):
            break
    outcome.update(check.report())
    recorded = event.get("evidence") or {}
    if not simulate_stop and recorded.get("state") == "failed":
        outcome.update(state="failed", reason=recorded.get("reason") or "Recorded recheck failed")
    if check.state == "observing" and outcome["state"] != "failed":
        outcome.update(state="insufficient_evidence", reason="Recording ended before revalidation evidence")


def _pinch_turn_reference(capture, event):
    """A visual STOP can predate the first F100 status reply."""
    tick = event["trigger_tick"]
    pinch = capture["pinch_hold"]
    reference, = (row for row in capture["samples"] if row["control_tick"] == tick)
    stop_requested = event.get("stop_requested_s", event["stop_ack_s"])
    if (
        pinch["command_sdk"] != 25 or event["command_sdk"] != pinch["command_sdk"]
        or reference["send_status"] != "stopped_for_pinch_turn"
        or event.get("reference_source", "controller") != "controller"
        or not reference["exposure_s"] <= stop_requested <= event["stop_ack_s"]
        or any(tick <= w["tick"] <= event.get("revalidated_tick", math.inf) for w in capture["writes"])
    ):
        raise ValueError("Missing verified tabletop turn trigger")
    status, request, received = event["status"], event.get("requested_s"), event.get("received_s")
    sample_reply = (
        reference.get("gripper_status"), reference.get("gripper_status_requested_s"),
        reference.get("gripper_status_received_s"),
    )
    if (sample_reply != (status, request, received) or status not in (None, 2)
            or (status is None and (request is not None or received is not None))
            or (status == 2 and not pinch["acknowledged_s"] < request <= received <= stop_requested)):
        raise ValueError("Inconsistent F100 feedback at tabletop turn trigger")
    return reference


def replay_grip_rechecks(capture, *, stop_latency_ms=None, source_dir=None):
    """Re-evaluate physical measurements after a recorded or explicitly hypothetical stop."""
    kind = capture.get("kind")
    simulate_stop = stop_latency_ms is not None
    if simulate_stop:
        if not 0 <= stop_latency_ms <= 100 or capture.get("error"):
            raise ValueError("Expected a complete physical stream and a hypothetical STOP latency in [0, 100] ms")
        if kind != "streaming_wrist_readonly" or capture.get("motion_commands") != 0:
            raise ValueError("A hypothetical stop requires a real, motion-free wrist capture")
    elif kind != "wrist_execute":
        raise ValueError("A read-only recording has no physical STOP ACK; use --simulate-stop for a counterfactual")
    rows = capture["samples"]
    replies = {}
    events = []
    prior = None
    previous_request = None
    for row in rows:
        request = row.get("gripper_status_requested_s")
        if request is None:
            continue
        value, received = row["gripper_status"], row["gripper_status_received_s"]
        if (
            type(value) is not int
            or value not in (0, 1, 2, 3)
            or not 0 <= received - request <= WRIST_SCHEDULE["status_to_next_tool_ticks"] / 30
        ):
            raise ValueError("Invalid recorded F100 status reply")
        if replies.setdefault(request, (received, value)) != (received, value):
            raise ValueError("Conflicting evidence for the same F100 request")
        if request == previous_request:
            continue
        if previous_request is not None and request < replies[previous_request][0]:
            raise ValueError("Out-of-order or overlapping F100 requests in the recording")
        if simulate_stop and prior == 2 and value != 2:
            # The live caller collects the F100 future after this tick's joint read, before camera inference.
            events.append(
                dict(
                    trigger_tick=row["control_tick"],
                    requested_s=request,
                    received_s=received,
                    status=value,
                    stop_ack_s=max(row["joint_feedback_s"], received) + stop_latency_ms / 1000,
                )
            )
        prior = value
        previous_request = request
    last = capture.get("last_f100_transaction") or {}
    if ("value" in last and (type(last["value"]) is not int or last["value"] not in (0, 1, 2, 3))) or last.get("error"):
        raise ValueError("Invalid final F100 transaction")
    if not simulate_stop:
        events = capture.get("grip_rechecks", [])
        # The STOP callback can abort before the triggering tick reaches the camera/sample journal.
        status = capture.get("last_f100_status") or {}
        request = status.get("requested_s")
        if request is not None and request == last.get("requested_s") and "value" in last:
            received, value = status["received_s"], status["value"]
            if (
                value != last["value"]
                or not request <= received
                or abs(received - last["received_s"]) > 1e-6
                or replies.setdefault(request, (received, value)) != (received, value)
            ):
                raise ValueError("The terminal F100 status disagrees with its native transaction")
    if not events:
        raise ValueError("The recording has no documented grip disagreement to replay")

    outcomes = []
    for event in events:
        tick = event["trigger_tick"]
        outcome = dict(
            trigger_tick=tick,
            trigger_status=event.get("status"),
            stop_ack_source="hypothetical_after_joint_read" if simulate_stop else "recorded_hardware",
        )
        outcomes.append(outcome)
        try:
            stop = event.get("stop_ack_s")
            visual_turn = not simulate_stop and event.get("phase") == "tabletop_turn"
            received = event.get("received_s")
            has_reply = not visual_turn or event["status"] is not None
            if (
                not isinstance(stop, (int, float))
                or (not simulate_stop and event.get("physical_stop") is not True)
                or (has_reply and (
                    not received <= stop or replies.get(event["requested_s"]) != (received, event["status"])
                ))
            ):
                raise ValueError("Missing verified trigger transaction or stop acknowledgement")
            if not simulate_stop and event.get("phase") == "open_contact":
                outcome.update(phase="open_contact", stop_ack_s=stop)
                poll = next((r for r in rows if r["control_tick"] == event["poll_tick"]), None)
                targets = [w["opening"] for w in capture["writes"]
                           if w["tick"] < tick and w.get("gripper_acknowledged")]
                if (not capture.get("center_pinch") or not targets or min(targets) < OPEN_TABLETOP_SDK
                        or targets[-1] != event["command_sdk"] or not event["poll_tick"] < tick
                        or poll is None or poll["sdk_opening"] != event["opening_sdk"]
                        or poll["gripper_feedback_s"] != event["opening_received_s"]):
                    raise ValueError("Missing verified open F100 command or opening before STOP")
                check = WristOpenContactRecheck(event)
                _replay_stopped_rows(capture, event, check, outcome, replies, simulate_stop)
                continue
            # In a read-only trace each negative run is an independent hypothetical stop.
            # Executions use the physical grasp anchor established by the original pinch.
            positive = []
            images = deque(maxlen=4)
            for r in rows:
                if r["control_tick"] >= tick:
                    break
                if not r.get("reused_exposure") and (not images or images[-1]["exposure_s"] != r["exposure_s"]):
                    images.append(r)
                if r.get("gripper_status") == 2 and not r.get("reused_exposure"):
                    decision = r["exposure_s"] + r["exposure_to_action_ms"] / 1000
                    if (
                        r["gripper_status_requested_s"] <= r["gripper_status_received_s"] <= decision
                        and decision - r["gripper_status_requested_s"] <= 0.3
                    ):
                        positive.append(r)
            pinch = capture.get("pinch_hold") or {}
            # An in-motion F100 reply during approach has no loaded baseline.
            # Older recordings ended before this tick could reach the camera journal.
            if (not simulate_stop and not pinch and event["status"] == 0
                    and capture.get("tabletop_pinch") and capture.get("f100_initial_status") in (1, 3)):
                contact = capture["jaw_preview_map"]["source"]["loaded_30mm"]["command_sdk"]
                targets = [w["opening"] for w in capture["writes"]
                           if w["tick"] < tick and w.get("gripper_acknowledged")]
                if targets and min(targets) > contact and images:
                    outcome.update(
                        phase="before_pinch", last_target_sdk=targets[-1], last_feedback_sdk=images[-1]["sdk_opening"],
                        contact_target_sdk=contact, state="insufficient_evidence",
                        reason="F100 reported moving before the calibrated pinch. No loaded grasp was confirmed.",
                    )
                    continue
            tabletop = not simulate_stop and event.get("phase") in ("tabletop_pinch", "tabletop_turn")
            if tabletop:
                closing_tick = pinch["command_ack_tick"]
                if (
                    pinch.get("simulated_ack") is not False or pinch.get("resume_tick", math.inf) <= tick
                    or (not visual_turn and not closing_tick < event["poll_tick"] < tick)
                    or not any(w["tick"] == closing_tick and w["opening"] == event["command_sdk"]
                               and w["gripper_acknowledged"] for w in capture["writes"])
                ):
                    raise ValueError("Missing physical close before the initial pinch check")
                anchor = next((r for r in rows if r["control_tick"] == closing_tick), None)
            elif not positive:
                raise ValueError("No recent confirmed grip reference before the stop")
            elif simulate_stop:
                anchor = next((r for r in positive if r["gripper_status_received_s"] <= r["exposure_s"]), None)
            else:
                anchor = next((r for r in positive if r["control_tick"] == pinch.get("resume_tick")), None)
            if anchor is None:
                raise ValueError("Missing recorded pinch baseline for this execution")
            reference_source = event.get("reference_source", "controller")
            if visual_turn:
                outcome["phase"] = "tabletop_turn"
                reference = _pinch_turn_reference(capture, event)
            else:
                reference = next((r for r in reversed(images) if r["exposure_s"] <= received), None)
                if reference_source == "optics_worker" and not simulate_stop:
                    reference = check_optical_reference(capture, event, reference, source_dir)
                elif reference_source != "controller":
                    raise ValueError("Unknown pre-stop optical reference source")
            if reference is None or (
                not simulate_stop and reference["exposure_s"] != event.get("reference_exposure_s")
            ):
                raise ValueError("Missing or inconsistent recorded pre-stop exposure")
            outcome.update(
                reference_exposure_s=reference["exposure_s"],
                anchor_exposure_s=anchor["exposure_s"],
                stop_ack_s=stop,
                reference_age_ms=(stop - reference["exposure_s"]) * 1000,
                reference_source=reference_source,
            )
            if tabletop:
                check = WristPinchRecheck(
                    event, reference, anchor, ack_s=pinch["acknowledged_s"],
                    contact=capture["jaw_preview_map"]["source"]["loaded_30mm"],
                    centered=capture.get("center_pinch", False),
                )
            else:
                stationary_s = None if simulate_stop else recorded_turn_stationary_s(capture)
                check = WristGripRecheck(
                    event["status"], stop, reference, trigger_received_s=received, anchor_row=anchor,
                    terminal_stationary_s=stationary_s if stationary_s is not None and stationary_s <= stop else None,
                )
            _replay_stopped_rows(capture, event, check, outcome, replies, simulate_stop)
        except (KeyError, OSError, TypeError, ValueError, cv2.error) as exc:
            outcome.update(state="insufficient_evidence", reason=str(exc))
    return outcomes


def camera_inputs(capture, signs, zero):
    for row in capture["samples"]:
        if "action" not in row:
            continue
        if "control_tick" not in row or "send_budget_s" not in row:
            raise ValueError("Repeat the wrist capture to record actual control ticks and remaining send budgets")
        # sdk_angles was interpolated at exposure; arm_position_rad came from the current SDK read.
        expected = np.rad2deg(row["arm_position_rad"]) * signs + zero
        angles = np.asarray(row.get("current_sdk_angles", expected))
        if angles.shape != (6,) or not np.allclose(angles, expected, atol=0.001, rtol=0):
            raise ValueError("Recorded SDK feedback disagrees with the model joint mapping")
        now = row["exposure_s"] + row["exposure_to_action_ms"] * 0.001
        yield (
            row["control_tick"],
            now,
            row["send_budget_s"],
            angles,
            row["joint_feedback_s"],
            row["sdk_opening"],
            row["gripper_feedback_s"],
            row["exposure_s"],
            row["cube_position_m"],
            row["cube_quaternion_xyzw"],
            row["cube_velocity_m_s"],
            (row.get("gripper_status"), row.get("gripper_status_requested_s"), row.get("gripper_status_received_s")),
            row.get("reused_exposure", False),
        )


def simulation_inputs(raw, jaw, signs, zero, delay, polls=None, latency=0.075):
    feedback = (None, None, None)
    for tick, row in enumerate(raw):
        now = 1.0 + tick / 30
        if polls is not None and tick >= 7 + math.ceil(latency * 30):
            slot = (tick - 7 - math.ceil(latency * 30)) // 8
            request = 1 + (7 + 8 * slot) / 30
            status = int(polls[slot])
            received = request + latency
            if status >= 0 and received <= now:
                feedback = (status, request, received)
        if tick == 0 or tick % 8 == 6:
            sdk = jaw.equivalent_sdk_feedback(float(row[12]))
            if sdk is None:
                raise ValueError(f"Simulated jaw feedback outside measured range at tick {tick}")
            grip_stamp = now
        yield (
            tick,
            now,
            1 / 30,
            np.rad2deg(row[:6]) * signs + zero,
            now,
            sdk,
            grip_stamp,
            now - delay / 30,
            row[14:17],
            row[17:21],
            row[21:24],
            feedback,
            tick <= delay,
        )


def simulated_grip_poses(kinematics, joints, cubes, env):
    if (not len(joints) or joints.shape[1:] != (6,) or cubes.shape != (len(joints), 7)
            or not np.isfinite(joints).all() or not np.isfinite(cubes).all()
            or not np.allclose(np.linalg.norm(cubes[:, 3:], axis=1), 1)):
        raise ValueError(f"Invalid simulated grasp poses in environment {env}")
    origin, quat, _ = kinematics.mount(torch.as_tensor(joints, dtype=torch.float32))
    inv = Rotation.from_quat(quat.numpy()).inv()
    xyz = inv.apply(cubes[:, :3] - origin.numpy())
    base = Rotation.from_quat(cubes[:, 3:])
    return xyz, inv * base, base


def simulated_grip_motion(kinematics, joints, cubes, env):
    """Measure peak motion since pinch, including excursions that settle before the final hold."""
    xyz, rotation, _ = simulated_grip_poses(kinematics, joints, cubes, env)
    return WristGripRecheck.relative_motion((xyz[0], rotation[0]), (xyz, rotation))


def simulated_pinch_center(kinematics, joints, cubes, commands, anchor, delay, env):
    """Check from the camera frame guiding the first near-contact write to confirmed grip."""
    slots = np.flatnonzero((commands > 0) & (commands <= CENTER_CHECK_SDK))
    if not len(slots) or not 0 <= anchor < len(joints):
        raise ValueError("Missing near-contact command or confirmed grip")
    first = int(slots[0]) * 8 + WRIST_SCHEDULE["gripper_write_phase"]
    if first > anchor or delay not in (1, 2):
        raise ValueError("Inconsistent near-contact interval")
    # Include the second distinct exposure used by the real pre-close gate.
    window = slice(max(0, first - delay - 1), anchor + 1)
    return centered_pinch(*simulated_grip_poses(kinematics, joints[window], cubes[window], env))


def terminal_write_ticks(sim, trajectory):
    """Verify each simulated drive stopped once and the F100 held its previous target."""
    masks = {
        "stop": "terminal_stop_by_env",
        "send_angles": "terminal_arm_write_by_env",
        "set_pro_gripper_angle": "terminal_gripper_write_by_env",
    }
    terminal = sim.get("terminal_stop")
    if terminal is None:
        if any(key in trajectory for key in masks.values()):
            raise ValueError("Terminal drive traces have no matching STOP report")
        return None
    steps = np.asarray(sim["steps"])
    joints = trajectory["q_rad"]
    shape = joints.shape[:2]
    writes = {method: trajectory[key] for method, key in masks.items()}
    if (len(shape) != 2 or steps.shape != (shape[1],) or steps.dtype.kind not in "iu"
            or not np.all((steps > 0) & (steps <= shape[0]))
            or any(val.dtype != bool or val.shape != shape for val in writes.values())):
        raise ValueError("Invalid per-environment terminal SDK masks")
    fields = ("stop_tick", "stationary_tick", "hold_start_tick", "hold_end_tick",
              "first_post_stationary_reply_tick", "lift_confirmed_tick")
    times = [np.asarray(terminal[key]) for key in fields]
    if any(t.shape != steps.shape or t.dtype.kind not in "iu" for t in times):
        raise ValueError("Missing per-episode terminal stop evidence")
    commands, polls = trajectory["tool_command_sdk"], trajectory["tool_status_poll"]
    if commands.shape != polls.shape or polls.ndim != 2 or polls.shape[1] != len(steps):
        raise ValueError("Incomplete F100 terminal slot evidence")
    cubes, held = trajectory["physical_cube_pose_by_env"], trajectory["bilateral_hold_by_env"]
    if cubes.shape != (*shape, 7) or held.shape != shape or held.dtype != bool:
        raise ValueError("Missing physical cube or contact evidence")
    baselines = np.asarray(sim["pinch_hold"].get("baseline_exposure_tick"))
    if baselines.shape != steps.shape or baselines.dtype.kind not in "iu":
        raise ValueError("Missing per-episode grasp exposure ticks")
    kinematics = CarryKinematics("free")
    reply_ticks = math.ceil(sim["pinch_hold"]["status_latency_s"] * sim["control_hz"])
    for env, n in enumerate(steps):
        stop, stationary, began, end, first, lift = (t[env] for t in times)
        if not (0 < lift <= stop and 11 <= stationary - stop <= 60
                and stationary < began < end < n and end - began >= 60):
            raise ValueError("Incomplete post-stop hold interval")
        anchor = baselines[env]
        if not 0 <= anchor < lift:
            raise ValueError("Expected the confirmed grasp before lift")
        if sim.get("center_pinch"):
            center = simulated_pinch_center(
                kinematics, joints[:n, env], cubes[:n, env], commands[:, env], anchor, sim["camera_delay_steps"], env
            )
            if not center["passed"]:
                raise ValueError(f"Off-center simulated pinch in environment {env}: {center}")
        motion = simulated_grip_motion(kinematics, joints[anchor:n, env], cubes[anchor:n, env], env)
        if not motion["within_limits"]:
            raise ValueError(f"Cube moved relative to the gripper in environment {env}: {motion}")
        stopped_joints = joints[stationary - 9:n, env]
        preceding_window = joints[stationary - 10:stationary, env]
        if any(window.shape[1:] != (6,) or not np.isfinite(window).all()
               or np.max(np.ptp(window, axis=0)) > math.radians(0.02 + 1e-9)
               for window in (preceding_window, stopped_joints)):
            raise ValueError("Joint feedback moved during the terminal stationary interval")
        if (np.flatnonzero(writes["stop"][:n, env]).tolist() != [stop]
                or writes["send_angles"][stop:n, env].any() or writes["set_pro_gripper_angle"][stop:n, env].any()):
            raise ValueError("Expected exactly one terminal STOP followed by no movement writes")
        # Phase seven continues to read the status register, including a STOP on that phase.
        idx = np.arange((stop // 8), n // 8)
        if not len(idx) or idx[0] < 1 or idx[-1] >= len(polls):
            raise ValueError("Missing terminal F100 polls")
        if (commands[idx[0] - 1, env] != sim["pinch_hold"]["command_sdk"]
                or not np.all(commands[idx, env] == commands[idx[0] - 1, env]) or not np.all(polls[idx, env] == 2)):
            raise ValueError("F100 target or physical grip changed during terminal hold")
        if (not stationary < first - reply_ticks < first <= began or (first - reply_ticks) % 8 != 7
                or end % 8 != 7 or end + reply_ticks >= n or not held[stop:n, env].all()):
            raise ValueError("Terminal hold lacks fresh post-stationary grasp confirmations")
        # The camera fit uses five positions spanning four ticks, all in exposure time.
        hold = WristHold(2.0)
        for t in range(first, end + 1):
            points = cubes[t-4:t+1, env, :3]
            velocity = (2 * (points[4] - points[0]) + (points[3] - points[1])) * (sim["control_hz"] / 10)
            hold.update(t / sim["control_hz"], points[-1], cubes[t, env, 3:], velocity,
                        sim["goal_base_m"], sim["initial_cube_center_base_z_m"], True)
        if hold.since is None or round(hold.since * sim["control_hz"]) > began:
            raise ValueError("Physical optical observations failed the reported post-stop hold")
    return {method: np.flatnonzero(val[:steps[0], 0]).tolist() for method, val in writes.items()}


def status_poll_due(controller, pinch, status, budget):
    """An unchanged, confirmed pinch only needs to enqueue a read in this tool slot."""
    carrying = (
        pinch.ack_s is not None and pinch.anchor is None and status == 2
        and controller.last_gripper_sdk == pinch.pinch_sdk
    )
    return budget > 0 and (carrying or budget >= 0.017) and controller.tool_window_ready()


def replay(
    inputs,
    controller,
    transport,
    goal,
    frame,
    set_clock,
    *,
    reserve_status=True,
    held_start=False,
    pinch_baseline=False,
    initial_z=None,
    terminal_stop_tick=None,
):
    count = expired = held = 0
    previous_tick = -1
    last_arm_ack_tick = None
    last_status_tick = -1 if held_start and reserve_status else -8
    pinch = WristPinchHold(controller.wrist_jaw.contact_command_sdk if pinch_baseline and not held_start else None)
    pinch_record = None
    grip_seen = False
    stopped_opening = None
    carry_feedback = "wrist_carry_feedback" in controller.policy.contract
    corrections = []
    for tick, now, budget, q, received, sdk, grip_time, exposure, xyz, quat, vel, feedback, reused in inputs:
        if type(tick) is not int or tick <= previous_tick:
            raise ValueError("Expected increasing wrist control ticks")
        if not math.isfinite(budget):
            raise ValueError("Invalid wrist send budget")
        previous_tick = transport.tick = tick
        set_clock(now)
        measured = controller.measure(q, received, sdk, grip_time)
        state = {
            key: torch.tensor(np.asarray(value), dtype=torch.float32)[None]
            for key, value in (
                ("cube_position_m", xyz),
                ("cube_quaternion_xyzw", quat),
                ("cube_velocity_m_s", vel),
                ("goal_position_m", goal),
            )
        }
        status, requested, replied = feedback
        # Old captures can include early contact replies, even cached across
        # the close. A free-start replay only uses polls requested after its ACK.
        if pinch.pinch_sdk is not None and (
            pinch.ack_s is None or (requested is not None and requested <= pinch.ack_s)
        ):
            status = requested = replied = None
        carry_args = {}
        if carry_feedback:
            fresh = status == 2 and requested <= replied <= now and now - requested <= 9 / 30 + 1e-9
            baseline = pinch_record.get("baseline_z_m") if pinch_record and fresh else None
            carry_args["carry_baseline_z"] = baseline
        command = controller.infer(state, exposure, measured, policy_frame=frame, wrist_sector=True, **carry_args)
        if carry_feedback:
            corrections.append(command["carry_correction_rad"][0].tolist())
        if status in (1, 3) and (grip_seen or held_start):
            raise RuntimeError("Recorded F100 reported loss of grip during transfer")
        grip_seen |= status == 2
        compatible_frame = initial_z is not None and not reused and abs(xyz[2] - initial_z) <= 0.003
        if pinch.release(status, requested, replied, exposure if compatible_frame else None, now):
            pinch_record.update(resume_tick=tick, baseline_exposure_s=exposure, baseline_z_m=float(xyz[2]))
        command = pinch.command(command, measured["q_rad"], controller)
        phase = tick % 8
        arm = wrist_arm_write_due(tick, last_status_tick)
        tool = phase == controller.schedule["gripper_write_phase"]
        if terminal_stop_tick is not None and tick >= terminal_stop_tick:
            if tick == terminal_stop_tick:
                if (not (arm or tool) or not grip_seen or status != 2 or not pinch_record
                        or pinch_record["resume_tick"] is None or not requested <= replied <= now
                        or now - requested > 9 / 30 + 1e-9 or reused
                        or controller.last_gripper_sdk != controller.wrist_jaw.contact_command_sdk
                        or command["sdk_gripper"] != controller.last_gripper_sdk):
                    raise ValueError("Terminal STOP requires a fresh confirmed pinch and a writable slot")
                stopped_opening = sdk
                transport.call("stop", 1, timeout=0.1)
            elif stopped_opening is None or abs(sdk - stopped_opening) > 1:
                raise ValueError("Measured F100 opening changed after terminal STOP")
            count += 1
            continue
        if tool and pinch.anchor is not None and command["sdk_gripper"] != pinch.pinch_sdk:
            raise RuntimeError("Policy changed the calibrated pinch before a fresh grasp baseline")
        if arm or tool:
            if budget <= 0:
                expired += 1
            elif tool and reserve_status and command["sdk_gripper"] == controller.last_gripper_sdk:
                if status_poll_due(controller, pinch, status, budget):
                    last_status_tick = tick
            else:
                options = {}
                if arm and budget < ARM_ACK_BUDGET_S:
                    last_ack = controller.last_arm_ack_s if last_arm_ack_tick is not None else now
                    options = wrist_arm_ack_options(
                        tick, last_arm_ack_tick, now + budget, exposure, received, grip_time,
                        last_ack + WRIST_ARM_WATCHDOG_S,
                    )
                controller.send(
                    transport, command, deadline=now + budget, update_arm=arm, update_gripper=tool, **options
                )
                if controller.last_send_status["arm_acknowledged"]:
                    last_arm_ack_tick = tick
                if controller.last_send_status["gripper_acknowledged"] and pinch.ack(
                    command["sdk_gripper"], measured["q_rad"], now
                ):
                    pinch_record = dict(command_ack_tick=tick, anchor_joint_rad=pinch.anchor.tolist(), resume_tick=None)
                held += int(
                    bool(
                        controller.last_send_status.get("send_budget_held")
                        or controller.last_send_status.get("tool_quiet_held")
                    )
                )
        count += 1
    if count == 0 or not transport.writes:
        raise ValueError("No command slots replayed")
    result = dict(inferences=count, expired_slots=expired, held_slots=held, pinch_hold=pinch_record)
    if carry_feedback:
        result["carry_correction_rad"] = corrections
    return result


def compare_simulation(raw, controller, frame, writes, *, reserve_status=True, held_start=False, sim_hold=None,
                       carry_trace=None, terminal_writes=None):
    """Compare outgoing SDK commands to the sandboxed PhysX actor's own observations/history."""
    state = torch.from_numpy(raw)
    action = controller.policy.infer(side_observation(state, *frame))
    if carry_trace is not None:
        arm = (action[:, :6] + torch.from_numpy(carry_trace[:, 2:]) / controller.scale).clamp(-1, 1)
        action = torch.cat((arm, action[:, 6:]), dim=1)
    sign, zero = controller.signs, controller.zero
    action = wrist_sector_action(action, state[:, 0], controller.scale, sign[0].item(), zero[0].item())
    targets = torch.rad2deg(joint_targets(state[:, :6], action, controller.limits, controller.scale)) * sign + zero
    if sim_hold:
        begin, end = sim_hold["command_ack_tick"][0], sim_hold["resume_tick"][0]
        if begin is not None:
            targets[begin + 1 : end] = torch.rad2deg(torch.tensor(sim_hold["anchor_joint_rad"][0])) * sign + zero
    arm_error = [
        np.max(np.abs(targets[w["tick"]].numpy() - w["angles_deg"])) for w in writes if w["method"] == "send_angles"
    ]
    opening = gripper_target(
        state[:, 12], action[:, -1], relative=controller.relative_gripper, delta=controller.gripper_delta
    )
    motor_writes = {w["tick"]: w["opening_sdk"] for w in writes if w["method"] == "set_pro_gripper_angle"}
    expected_arm = []
    active_ticks = len(raw)
    if terminal_writes is not None:
        for method, ticks in terminal_writes.items():
            if [w["tick"] for w in writes if w["method"] == method] != ticks:
                raise ValueError(f"SDK {method} writes differ from PhysX drive trace")
        active_ticks = terminal_writes["stop"][0]
    last_status_tick = -1 if held_start and reserve_status else -8
    for tick in range(active_ticks):
        if wrist_arm_write_due(tick, last_status_tick):
            expected_arm.append(tick)
        elif reserve_status and tick % 8 == WRIST_SCHEDULE["gripper_write_phase"] and tick not in motor_writes:
            last_status_tick = tick
    if [w["tick"] for w in writes if w["method"] == "send_angles"] != expected_arm:
        raise ValueError("Arm write slots differ from the simulated schedule")
    mismatches = []
    last = None
    slots = range(controller.schedule["gripper_write_phase"], active_ticks, 8)
    for tick in slots:
        last = motor_writes.get(tick, last)
        jaw = controller.wrist_jaw
        expected, _ = jaw.motor_target(float(opening[tick]), float(state[tick, 12]))
        if last != expected:
            mismatches.append(dict(tick=tick, recorded=last, expected=expected))
    comparison = dict(
        arm_write_count=len(arm_error),
        max_arm_error_deg=float(max(arm_error)),
        tool_slots=len(slots),
        tool_mismatches=mismatches,
    )
    if terminal_writes is not None:
        comparison.update(terminal_stop_tick=active_ticks, post_stop_motor_writes=0)
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--capture-bundle", type=Path, help="Model bundle used for the original wrist calibration")
    parser.add_argument("--recording-bundle", type=Path, help="Sibling policy that recorded the raw wrist input")
    parser.add_argument("--jaw-preview-map", type=Path, help="Measured curve for a simulation-only proposed start")
    parser.add_argument("--calibration", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--capture", type=Path, help="30 Hz stationary wrist stream including control ticks")
    group.add_argument("--simulation", type=Path, help="Isaac wrist simulation and adjacent trajectory.npz (env 0)")
    group.add_argument("--recheck", type=Path, help="Check recorded stationary grip evidence only; never resume motion")
    group.add_argument("--grip-motion", type=Path, help="Measure cube motion relative to the confirmed physical pinch")
    group.add_argument("--recheck-vision", type=Path, help="Replay saved rejected RGB-D frames beside a result.json")
    parser.add_argument(
        "--simulate-stop",
        type=float,
        nargs="?",
        const=20.0,
        metavar="LATENCY_MS",
        help="Assume a STOP ACK in a physical read-only capture (default latency 20 ms)",
    )
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    if args.jaw_preview_map and not args.simulation:
        parser.error("--jaw-preview-map only applies to an offline proposed start")
    if args.grip_motion:
        if args.simulate_stop is not None:
            parser.error("--simulate-stop only applies to --recheck")
        summary = replay_grip_motion(json.loads(args.grip_motion.read_bytes()))
        args.output_root.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="grip_motion_", dir=args.output_root)) / "result.json"
        report = dict(
            kind="offline_grip_motion", source=str(args.grip_motion.resolve()),
            motion_commands=0, physical_acceptance=False, **summary,
        )
        out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"Offline grip motion: {json.dumps(summary)}; {out}")
        return
    if args.recheck_vision:
        if args.simulate_stop is not None:
            parser.error("--simulate-stop only applies to --recheck")
        frames = replay_rejected_frames(args.recheck_vision)
        args.output_root.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="vision_recheck_", dir=args.output_root)) / "result.json"
        report = dict(
            kind="offline_wrist_vision_recheck", source=str(args.recheck_vision.resolve()),
            motion_commands=0, physical_acceptance=False, frames=frames,
        )
        out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"Offline vision: {json.dumps(frames)}; {out}")
        if not all(row["accepted"] for row in frames):
            raise SystemExit(1)
        return
    if args.recheck:
        capture = json.loads(args.recheck.read_text())
        args.output_root.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="grip_recheck_", dir=args.output_root)) / "result.json"
        report = dict(
            kind="offline_wrist_grip_recheck",
            source=str(args.recheck.resolve()),
            motion_commands=0,
            simulated_stop=args.simulate_stop is not None,
            hypothetical_stop_latency_ms=args.simulate_stop,
            physical_acceptance=False,
            events=[],
        )
        try:
            report["events"] = replay_grip_rechecks(
                capture, stop_latency_ms=args.simulate_stop, source_dir=args.recheck.parent
            )
        except (KeyError, TypeError, ValueError) as exc:
            report["error"] = str(exc)
        out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Offline grip evidence: {[event['state'] for event in report['events']]}; {out}")
        if report.get("error") or any(e["state"] != "ready_for_revalidation" for e in report["events"]):
            raise SystemExit(1)
        return
    if args.simulate_stop is not None or not args.bundle or not args.calibration:
        parser.error("SDK replay requires --bundle and --calibration; --simulate-stop only applies to --recheck")
    torch.set_num_threads(1)
    policy = LiftPolicy(args.bundle)
    mapping = json.loads(args.calibration.read_text())
    if mapping.get("joint_mapping_verified") is not True:
        parser.error("Expected verified arm joint mapping")
    sim = json.loads(args.simulation.read_text()) if args.simulation else None
    capture_path = Path(sim["capture"]) if sim is not None else args.capture
    capture = json.loads(capture_path.read_text())
    source = (
        measurement_contract(policy.contract, LiftPolicy(args.capture_bundle).contract)
        if args.capture_bundle
        else policy.contract
    )
    mapping = wrist_joint_mapping(mapping, capture.get("wrist_fk_correction"))
    recorder = LiftPolicy(args.recording_bundle).contract if args.recording_bundle else None
    check_wrist_recording(capture, policy.contract, source, recorder)
    kinds = {"streaming_wrist_readonly"}
    if sim is not None:
        kinds.add("stationary_wrist_readonly")
        rows = capture["samples"]
        if rows and capture.get("kind") == "stationary_wrist_readonly":
            sdk = np.array([row["sdk_angles"] for row in rows])
            model = np.rad2deg([row["arm_position_rad"] for row in rows])
            if not np.allclose((sdk - mapping["joint_zero_deg"]) * mapping["joint_sign"], model, atol=0.05, rtol=0):
                parser.error("Simulation capture and supplied SDK joint mapping disagree")
    if (
        capture.get("kind") not in kinds
        or capture.get("error")
        or (sim is None and recorder is None and capture.get("policy_sha256") != policy.contract["policy_sha256"])
        or not capture.get("j1_sector")
    ):
        parser.error("Expected a successful wrist capture bound to this policy and J1 sector")
    jaw_data = capture.get("jaw_preview_map")
    if args.jaw_preview_map:
        if (sim.get("start_arm_deg") is None or sim.get("proposed_initial_feedback_sdk") is None
                or jaw_data is not None):
            parser.error("Only a proposed arm and jaw start without a recorded map accepts --jaw-preview-map")
        jaw_data = json.loads(args.jaw_preview_map.read_text())
    if not jaw_data:
        parser.error("Missing recorded F100 map. For proposed simulations, supply the same --jaw-preview-map.")
    jaw = WristJawPreview(
        jaw_data,
        source,
        capture["camera_serial"],
        capture["cube_side_m"],
        tabletop_pinch=(sim if sim is not None else capture).get("tabletop_pinch") is True,
        policy_contract=policy.contract,
    )
    signs, zero = np.asarray(mapping["joint_sign"]), np.asarray(mapping["joint_zero_deg"])
    if signs[0] != capture["sdk_j1_sign"] or zero[0] != capture["sdk_j1_zero_deg"]:
        parser.error("SDK J1 mapping differs from the wrist capture")
    goal, frame = capture["preview_goal_base_m"], (capture["policy_yaw_rad"], capture["cube_edge_rotation_rad"])
    if sim is None:
        if "dynamic_grasp" in capture:
            plan = capture["dynamic_grasp"]
            region = region_reference(plan["region"]["reference"], policy, capture["camera_serial"], goal)
            check_recorded_grasp(capture, region)
            bind_grasp(policy, plan["region"], plan["approach"], plan["center_base_m"])
        inputs = camera_inputs(capture, signs, zero)
        initial_z = float(np.median([row["cube_position_m"][2] for row in capture["samples"][:8]]))
    else:
        if (
            sim.get("simulation_only") is not True
            or sim.get("integer_free_stroke_drive") is not True
            or sim.get("native_f100_closing", False) != jaw.native_closing
            or sim.get("center_pinch", False) is not jaw.center_pinch
            or sim.get("policy_sha256") != policy.contract["policy_sha256"]
            or not sim.get("j1_sector")
            or sim.get("jaw_preview_map") != jaw_data
            or sim.get("control_hz") != 30
        ):
            parser.error("Expected the same wrist policy, jaw mapping and scheduled 30 Hz simulation")
        goal = sim["goal_base_m"]
        frame = tuple(math.radians(sim[key]) for key in ("policy_yaw_deg", "cube_edge_rotation_deg"))
        with np.load(args.simulation.with_name("trajectory.npz"), allow_pickle=False) as trajectory:
            raw = trajectory["policy_input_base"]
            if "dynamic_grasp" in sim:
                initial = trajectory["physical_cube_pose_by_env"][0, :, :3]
                region = verify_grasp_plan(policy, sim, capture, initial)
                # This replay compares every SDK write of environment zero.
                bind_verified_center(policy, region, sim["dynamic_grasp"], initial[0])
            terminal_writes = terminal_write_ticks(sim, trajectory)
            sim_hold = sim.get("pinch_hold")
            polls = trajectory["tool_status_poll"][:, 0] if sim_hold else None
            carry_trace = None
            if "wrist_carry_feedback" in policy.contract:
                carry_trace = trajectory["qualified_rise_and_carry_correction_rad"][:len(raw), 0].copy()
                if carry_trace.shape != (len(raw), 8) or not np.isfinite(carry_trace).all():
                    raise ValueError("Missing per-tick simulated carry feedback evidence")
        if raw.shape != (sim["steps"][0], 34) or not np.isfinite(raw).all():
            parser.error("Incomplete env 0 trajectory")
        inputs = simulation_inputs(
            raw, jaw, signs, zero, sim["camera_delay_steps"], polls, sim_hold["status_latency_s"] if sim_hold else 0.075
        )
        initial_z = sim["initial_cube_center_base_z_m"]
    now = [0.0]

    def set_clock(stamp):
        now[0] = stamp

    ctrl = LiftHybridController(
        policy,
        dict(mapping, gripper_closing_bias_sdk=0),
        require_home=False,
        clock=lambda: now[0],
        control_hz=30,
        gripper_update_every=8,
        wrist_jaw=jaw,
    )
    transport = RecordedSDK()
    args.output_root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="wrist_sdk_", dir=args.output_root)) / "result.json"
    report = dict(
        kind="offline_wrist_sdk_replay",
        source=str((args.simulation or capture_path).resolve()),
        policy_sha256=policy.contract["policy_sha256"],
        measurement_policy_sha256=source["policy_sha256"],
        recording_policy_sha256=capture["policy_sha256"],
        motion_commands=0,
        acknowledgements="synthetic",
        proposed_start=bool(sim and sim.get("start_arm_deg") is not None),
        physical_acceptance=False,
        send_budget="full_simulated_period" if sim is not None else "recorded_after_inference",
        scope="env_0" if sim is not None else "recorded_camera",
        tabletop_pinch=jaw.contact_steps is not None,
        writes=transport.writes,
    )
    if sim is None and capture.get("timing", {}).get("gripper_status_requests"):
        report["recorded_f100"] = capture_grip_evidence(capture)
    try:
        schedule = dict(
            reserve_status=sim is None or sim["hardware_schedule"].get("arm_hold_ticks_after_status") == 2,
            held_start=sim is not None and bool(sim.get("grasp_source")),
        )
        report.update(
            replay(
                inputs,
                ctrl,
                transport,
                goal,
                frame,
                set_clock,
                **schedule,
                pinch_baseline=sim is None or sim["hardware_schedule"] == WRIST_SCHEDULE,
                initial_z=initial_z,
                terminal_stop_tick=terminal_writes["stop"][0] if sim is not None and terminal_writes else None,
            )
        )
        if sim is not None:
            if sim_hold:
                observed = report["pinch_hold"]
                if observed is None or any(observed[k] != sim_hold[k][0] for k in ("command_ack_tick", "resume_tick")):
                    raise ValueError("SDK replay pinch ACK or fresh exposure differs from the simulated schedule")
            comparison = compare_simulation(raw, ctrl, frame, transport.writes, **schedule, sim_hold=sim_hold,
                                            carry_trace=carry_trace, terminal_writes=terminal_writes)
            report["simulation_comparison"] = comparison
            if carry_trace is not None:
                error = np.rad2deg(np.abs(np.asarray(report["carry_correction_rad"]) - carry_trace[:, 2:])).max()
                comparison["max_carry_correction_error_deg"] = float(error)
                if error > 0.001:
                    raise ValueError("Independently replayed carry correction differs from the PhysX trajectory")
            if comparison["max_arm_error_deg"] > 0.01 or comparison["tool_mismatches"]:
                raise ValueError("Replayed SDK targets differ from the simulated policy by more than SDK resolution")
    except Exception as exc:
        report.update(failed_tick=transport.tick, error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"{len(transport.writes)} SDK writes recorded offline; {out}", flush=True)


if __name__ == "__main__":
    main()
