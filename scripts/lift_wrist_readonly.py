"""Read a stationary 450 and D435i, localize the top marker and preview Lift actions."""

import argparse
import json
import math
import socket
import tempfile
import time
from collections import Counter, deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from threading import Event

import cv2
import numpy as np
import pyrealsense2 as rs
import torch
from lift_wrist_trace import WristPolicyTrace
from pymycobot import Pro450Client
from scipy.spatial.transform import Rotation

from mycobot450_isaaclab.utils.lift_hybrid import WRIST_SCHEDULE, ExpiredSceneFeedback, LiftHybridController
from mycobot450_isaaclab.utils.lift_kinematics import CarryKinematics
from mycobot450_isaaclab.utils.lift_policy import LiftPolicy, measurement_contract
from mycobot450_isaaclab.utils.lift_vision import (
    OPEN_TABLETOP_SDK,
    WRIST_APRILTAG_ESTIMATOR,
    WRIST_FINE_ESTIMATOR,
    VisualSampleUnavailable,
    WristJawPreview,
    calibrated_wrist_frame,
    cube_velocity,
    joints_at_exposure,
    nominal_mount_camera,
    rgbd_id3_pose,
    table_from_depth,
    tabletop_frame,
    top_marker_corners,
    top_marker_detectors,
    transform,
    wrist_cube_pose,
    wrist_joint_mapping,
)
from mycobot450_isaaclab.utils.lift_wrist_grasp import (
    SAMPLES,
    approach_for,
    bind_grasp,
    bind_verified_center,
    check_center,
    lock_center,
    region_reference,
    verify_grasp_plan,
)
from mycobot450_isaaclab.utils.lift_wrist_return import is_observation_opening
from mycobot450_isaaclab.utils.robot_interface import _check_robot_status, read_encoder_reference

FINE_DEPTH_M = 0.0001


def check_depth_unit(unit):
    if not abs(unit - FINE_DEPTH_M) < 1e-9:
        raise RuntimeError(f"Expected 0.1 mm wrist depth units, got {unit} m")


def configure_fine_depth(sensor, report, cleanup):
    """Select the close-range Z16 step before streaming. Restore it after pipeline.stop()."""
    option = rs.option.depth_units
    before = report["depth_unit_before_m"] = sensor.get_option(option)

    def restore():
        if sensor.get_option(option) != before:
            sensor.set_option(option, before)
        after = report["depth_unit_after_m"] = sensor.get_option(option)
        if after != before:
            raise RuntimeError("Failed to restore original depth units")

    cleanup.callback(restore)
    if abs(before - FINE_DEPTH_M) >= 1e-9:
        sensor.set_option(option, FINE_DEPTH_M)
    check_depth_unit(sensor.get_option(option))


def joint_sample(client, sdk_limits):
    started = time.time()
    angles = np.asarray(client.get_angles(), dtype=float)
    finished = time.time()
    if angles.shape != (6,) or not np.isfinite(angles).all() or finished - started > 0.08:
        raise ValueError("Invalid or late joint feedback")
    for j, (angle, (lo, hi)) in enumerate(zip(angles, sdk_limits, strict=True), 1):
        if not lo <= angle <= hi:
            raise RuntimeError(f"J{j} feedback {angle:.2f} deg outside policy SDK range [{lo:.2f}, {hi:.2f}] deg")
    return (started + finished) / 2, angles


def exposure_time(frames):
    color = frames.get_color_frame()
    if color.get_frame_timestamp_domain() not in (rs.timestamp_domain.global_time, rs.timestamp_domain.system_time):
        raise ValueError("Color exposure uses an unsynchronized clock")
    return color.get_timestamp() * 0.001


def stationary_frame(client, pipeline, align, sdk_limits):
    before, q0 = joint_sample(client, sdk_limits)
    # A frame arriving now may have been exposed before the first joint read.
    for _ in range(10):
        frames = pipeline.wait_for_frames(1500)
        stamp = exposure_time(frames)
        if stamp >= before:
            break
    after, q1 = joint_sample(client, sdk_limits)
    if not before <= stamp <= after or not 0 < after - before < 0.15 or np.max(np.abs(q1 - q0)) > 0.15:
        raise ValueError("Exposure lacks a stationary bracketing pair of joint samples")
    aligned = align.process(frames)
    q = q0 + (q1 - q0) * ((stamp - before) / (after - before))
    return aligned, stamp, q, after - before


def frame_marker_pose(frames, detector, refiner, k, dist, *, fine_depth=False):
    gray = cv2.cvtColor(np.asanyarray(frames.get_color_frame().get_data()), cv2.COLOR_BGR2GRAY)
    uv = top_marker_corners(gray, detector, refiner)
    depth = frames.get_depth_frame()
    try:
        return rgbd_id3_pose(
            gray, uv, np.asanyarray(depth.get_data()), depth.get_units(), k, dist,
            refiner=refiner, denoise_refit=refiner is not None, fine_depth=fine_depth,
        )
    except ValueError as exc:
        raise VisualSampleUnavailable(str(exc)) from exc


def rejected_captures(history, report):
    """Name distinct RGB-D failures only after stopping. Keep the last file compatible with older runs."""
    captures = []
    for index, (meta, frame) in enumerate(history):
        name = "last_rejected_rgbd" if index == len(history) - 1 else f"rejected_tick_{meta['tick']}"
        report.setdefault("rejected_rgbd", []).append(dict(meta, file=f"{name}.npz"))
        captures.append((name, frame))
    return captures


def save_incident_frames(out, report, rejected_frames, trial, stream, optics):
    last_frame = stream.last_frame if stream and trial and trial.execute and trial.attempted else None
    # The last exposure can already be valid again while velocity history is rebuilding.
    incident = getattr(stream, "grip_reference_rgbd", None)
    captures = [("last_rgbd", last_frame), *rejected_captures(rejected_frames, report)]
    if incident:
        captures.append((f"grip_reference_{incident[0]['trigger_tick']}", incident[1]))
    candidate = getattr(optics, "incident", None)
    if candidate and (not incident or candidate[0] is not incident[0]):
        event, stamp, frames, aligned_depth = candidate
        name = f"grip_candidate_{event['trigger_tick']}"
        event["candidate_depth_aligned"] = aligned_depth
        captures.append((name, (frames, stamp, np.array([]), None)))
    for name, frame in captures:
        if frame is None:
            continue
        frames, stamp, sdk_q, _ = frame
        try:
            depth = frames.get_depth_frame()
            np.savez_compressed(
                out / f"{name}.npz",
                bgr=np.asanyarray(frames.get_color_frame().get_data()),
                depth=np.asanyarray(depth.get_data()),
                units=depth.get_units(),
                exposure_s=stamp,
                sdk_angles=sdk_q,
            )
            if incident and frame is incident[1]:
                incident[0]["reference_rgbd_file"] = f"{name}.npz"
            if name.startswith("grip_candidate_"):
                candidate[0]["unverified_rgbd_file"] = f"{name}.npz"
        except (OSError, RuntimeError) as exc:
            report[f"{name}_error"] = str(exc)


class WristOptics:
    """Process the latest RGB-D exposure independently of the robot's 30 Hz write slots."""

    def __init__(self, pipeline, align, detector, refiner, k, dist, *, fine_depth=False):
        self.latest = None
        self.recent = ()
        self.stop = Event()
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.job = self.worker.submit(self.run, pipeline, align, detector, refiner, k, dist, fine_depth)

    def run(self, pipeline, align, detector, refiner, k, dist, fine_depth):
        while not self.stop.is_set():
            frames = pipeline.wait_for_frames(250)
            stamp = exposure_time(frames)
            # Register receipt before decoding; an exposure received after STOP cannot fill a pre-STOP gap.
            acquired = time.time()
            ready = Future()
            pixels = [frames, False]
            self.recent = (*self.recent[-3:], (stamp, acquired, ready, pixels))
            aligned = align.process(frames)
            pixels[:] = [aligned, True]
            try:
                pose = frame_marker_pose(aligned, detector, refiner, k, dist, fine_depth=fine_depth)
            except VisualSampleUnavailable as exc:
                self.latest = (aligned, stamp, None, str(exc))
            else:
                self.latest = (aligned, stamp, pose, None)
            ready.set_result((*self.latest, time.time()))

    def pre_stop_packet(self, event, previous_stamp, *, deadline):
        """After STOP, finish only an already received exposure within this control slot."""
        recent = self.recent
        negative_received, stop_ack = event["received_s"], event["stop_ack_s"]
        event["worker_exposures_at_stop"] = [
            dict(exposure_s=stamp, acquired_s=acquired, pose_completed_s=ready.result()[-1] if ready.done() else None)
            for stamp, acquired, ready, _ in recent
            if acquired <= stop_ack
        ]
        for stamp, acquired, ready, pixels in reversed(recent):
            if stamp > negative_received or acquired > stop_ack:
                continue
            if stamp <= previous_stamp or stop_ack - stamp >= 0.1:
                return None
            self.incident = (event, stamp, *pixels)
            if not stamp <= acquired:
                raise RuntimeError("Pre-stop wrist exposure has invalid acquisition timing")
            # Only the decoder may still be working. Never wait for another image, or fall
            # back to an older pose if the newest eligible exposure fails its checks.
            started = time.monotonic()
            budget = min(deadline - started, stamp + 0.1 - time.time())
            event["decode_budget_ms"] = 1000 * max(0.0, budget)
            try:
                if not budget > 0:
                    raise TimeoutError
                aligned, decoded_stamp, pose, error, completed = ready.result(timeout=budget)
            except TimeoutError as exc:
                raise RuntimeError("Pre-stop wrist exposure missed its decode deadline") from exc
            finally:
                event["decode_wait_ms"] = 1000 * (time.monotonic() - started)
            if decoded_stamp != stamp or time.monotonic() >= deadline or time.time() - stamp >= 0.1:
                raise RuntimeError("Invalid or expired pre-stop wrist exposure after decoding")
            self.incident = (event, stamp, aligned, True)
            if error or pose is None:
                raise RuntimeError(f"Invalid pre-stop wrist exposure: {error}")
            return aligned, stamp, acquired, completed, pose
        return None

    def read(self):
        if self.job.done():
            self.job.result()
            raise RuntimeError("Wrist camera worker stopped")
        packet = self.latest
        if packet is None or not 0 <= time.time() - packet[1] < 0.1:
            raise VisualSampleUnavailable("No fresh processed RGB-D frame on this tick")
        return packet

    def close(self):
        self.stop.set()
        self.worker.shutdown(wait=True)


class StationaryLockOptics(WristOptics):
    """Keep consecutive exposures for a motion-free regional survey, even across an F100 read."""

    previous_stamp = None

    def read(self):
        packet = super().read()
        # Polling the F100 can cross a frame boundary. Consume the intervening
        # exposure first, including its optical error. Never wait or reuse an expired frame.
        if self.previous_stamp is not None:
            for stamp, _, ready, _ in self.recent:
                if self.previous_stamp < stamp < packet[1] and ready.done() and 0 <= time.time() - stamp < 0.1:
                    packet = ready.result()[:4]
                    break
        self.previous_stamp = packet[1]
        return packet



def measured_cube_pose(q_camera, fk, mount_cam, tag):
    raw = torch.zeros(1, 34)
    raw[0, :6] = q_camera
    pos, quat, _ = fk.mount(raw)
    base_mount = transform(Rotation.from_quat(quat[0].numpy()).as_matrix(), pos[0].numpy())
    cube = wrist_cube_pose(base_mount @ mount_cam, tag, cube_side_m=0.030)
    return base_mount, cube[:3, 3], Rotation.from_matrix(cube[:3, :3]).as_quat()


def buffered_grip_reference(optics, stream, event, previous_stamp, *, fk, mount_cam, zero, signs, limits):
    stop_ack = event["stop_ack_s"]
    packet = optics.pre_stop_packet(event, previous_stamp, deadline=stream.next_tick)
    if packet is None:
        return None
    frames, stamp, acquired, completed, pose = packet
    sdk_q, span, times, angles = joints_at_exposure(stream.joints, stamp, return_bracket=True)
    if times[1] > stop_ack or not 0 <= stop_ack - stream.grip_time <= 0.3:
        raise RuntimeError("Pre-stop wrist exposure lacks contemporaneous arm or F100 feedback")
    q = torch.tensor(np.deg2rad((sdk_q - zero) * signs), dtype=torch.float32)
    if not ((q >= limits[:, 0]) & (q <= limits[:, 1])).all():
        raise RuntimeError("Pre-stop exposure-time joints exceed model limits")
    tag, rms, residual, _, depths, method = pose
    mount, xyz, quat = measured_cube_pose(q, fk, mount_cam, tag)
    selected = time.time()
    if (
        not acquired <= completed <= selected or not 0 <= selected - stamp < 0.1
        or selected - stream.grip_time > 0.3 or time.monotonic() >= stream.next_tick
    ):
        raise RuntimeError("Pre-stop wrist exposure expired before its pose was verified")
    row = dict(
        exposure_s=stamp,
        acquired_s=acquired,
        pose_completed_s=completed,
        selected_s=selected,
        sdk_angles=sdk_q.tolist(),
        joint_bracket_s=list(times),
        joint_bracket_sdk_deg=np.asarray(angles).tolist(),
        joint_bracket_ms=span * 1000,
        base_from_mount=mount.tolist(),
        camera_from_marker=tag.tolist(),
        cube_position_m=xyz.tolist(),
        cube_quaternion_xyzw=quat.tolist(),
        sdk_opening=stream.sdk,
        gripper_opening_received_s=stream.grip_time,
        reused_exposure=False,
        marker_pose_method=method,
        marker_reprojection_px=rms,
        marker_depth_residual_m=residual,
        marker_depth_m=float(np.median(depths)),
    )
    # Keep the last incident's raw RGB-D alive. Encode it after the physical stop, outside the control loop.
    stream.grip_reference_rgbd = (event, (frames, stamp, sdk_q, span))
    return row


STREAM_VELOCITY_WINDOW_S = 0.16
EXPIRED_RGBD = "RGB-D exposure expired before wrist policy inference"


def check_stream_feedback(now, stamp, received, grip_time, *, inference_gripper_max_age=0.35):
    age = now - stamp
    expired_image = math.isfinite(age) and age >= 0.1
    # A dropped image must not mask a robot timeout that would have stopped inference.
    grip_limit = min(0.35, inference_gripper_max_age) if expired_image else 0.35
    if not (0 <= now - received < 0.1 and 0 <= now - grip_time <= grip_limit):
        raise ValueError("Stale robot feedback at inference")
    if not math.isfinite(age) or age < 0:
        raise ValueError("Invalid RGB-D timestamp at inference")
    if expired_image:
        raise VisualSampleUnavailable(EXPIRED_RGBD)


def continuous_feedback(previous, stamp, received, grip_time, streaming):
    last_exposure, _, _, last_grip, last_arm = previous
    image_dt, arm_dt = stamp - last_exposure, received - last_arm
    if streaming:
        # Only the velocity fit spans five exposures. Arm feedback and current-image age each have a 100 ms bound.
        return 0 <= image_dt <= STREAM_VELOCITY_WINDOW_S and 0 < arm_dt <= 0.1 and grip_time >= last_grip
    return 0 < image_dt <= 0.35 and arm_dt > 0 and grip_time >= last_grip


class StreamingFeedback:
    """One SDK connection; align a camera exposure against a rolling 30 Hz joint history."""

    def __init__(self, *, gripper_status=False, wrist_schedule=False):
        self.joints = deque(maxlen=12)
        self.next_tick = time.monotonic()
        self.skipped = self.gripper_reads = 0
        self.slot = self.next_tool_slot = 0
        self.opening_hold = None
        self.grip_time, self.sdk = 0.0, None
        self.status, self.status_time, self.status_reads = None, None, 0
        self.status_received = self.status_tick = None
        self.grip_confirmed = False
        self.schedule = WRIST_SCHEDULE if gripper_status or wrist_schedule else None
        self.read_status = gripper_status
        self.last_frame = None
        self.measured = None
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.pending_status = None
        self.last_status_tick = -8
        self.status_transaction = None

    def request_status(self, client, *, pre_pinch=False):
        if self.pending_status is not None:
            raise RuntimeError("Previous F100 status transaction still pending")
        self.status_started = time.time()
        self.last_status_tick = self.slot - 1
        started = time.monotonic()
        self.status_deadline = started + WRIST_SCHEDULE["status_to_next_tool_ticks"] / 30
        transaction = self.status_transaction = dict(
            tick=self.last_status_tick, requested_s=self.status_started,
            opening_sdk=self.sdk, opening_received_s=self.grip_time, pre_pinch=pre_pinch,
        )

        def read_status():
            sdk_started = time.monotonic()
            transaction["sdk_started_s"] = time.time()
            try:
                value = client.get_pro_gripper_status(14)
                transaction["value"] = value
                return value, time.time()
            except Exception as exc:
                transaction["error"] = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                ended = time.monotonic()
                transaction.update(
                    received_s=time.time(), elapsed_ms=(ended - started) * 1000, sdk_ms=(ended - sdk_started) * 1000
                )

        self.pending_status = self.worker.submit(read_status)
        self.status_reads += 1

    def collect_status(self):
        """Return true only for a newly completed, unexpected contact before grasp."""
        pending = self.pending_status
        transaction = self.status_transaction
        if pending is not None and transaction is not None:
            duration = transaction.get("elapsed_ms")
            if duration is None:
                late = (
                    time.monotonic() >= self.status_deadline
                    or self.slot - 1 >= self.last_status_tick + WRIST_SCHEDULE["status_to_next_tool_ticks"]
                )
            else:
                late = duration > 1000 * WRIST_SCHEDULE["status_to_next_tool_ticks"] / 30
            if late:
                transaction["deadline_exceeded_tick"] = self.slot - 1
                raise RuntimeError("F100 status exceeded the next tool slot")
        if pending is not None and pending.done():
            self.pending_status = None
            self.status = None
            value, self.status_received = pending.result()
            if type(value) is not int or value not in range(4):
                raise RuntimeError(f"Invalid F100 grasp status: {value!r}")
            self.status, self.status_time = value, self.status_started
            self.status_tick = self.last_status_tick
            # Use the opening at request time, including for automatic polls during a STOP.
            opening = transaction.get("opening_sdk", self.sdk) if transaction else self.sdk
            if value == 2 and opening is not None and opening >= OPEN_TABLETOP_SDK:
                return True
            if value == 2:
                if transaction and transaction.get("pre_pinch"):
                    raise RuntimeError("Unexpected F100 contact outside verified tabletop closure")
                self.grip_confirmed = True
        return False

    def _read_opening(self, client, controller, slot):
        """Keep the read due until a valid reply, then rejoin the original cadence."""
        if self.pending_status is not None:
            raise RuntimeError("F100 status exceeded the next tool slot")
        late_slot = slot > self.next_tool_slot and self.sdk is not None
        ready = controller is None or controller.tool_window_ready()
        deadline = None
        if controller is not None and (late_slot or not ready):
            deadline = self.grip_time + controller.gripper_feedback_max_age
            if not ready:
                # A slightly late arm ACK needn't cost a whole 30 Hz tick.
                # Only wait if the slot and feedback deadline still leave 17 ms for F100 I/O.
                now = time.time()
                quiet_until = controller.last_arm_ack_s + controller.schedule["tool_quiet_s"]
                delay = math.nextafter(quiet_until, math.inf) - now
                budget = min(self.next_tick - time.monotonic(), deadline - now)
                if 0 < delay <= budget - 0.017:
                    time.sleep(delay)
            if time.time() > deadline:
                raise TimeoutError(f"F100 opening expired before catch-up at tick {slot}")
            if not controller.tool_window_ready():
                return "waiting_for_f100_opening"

        opening = client.get_pro_gripper_angle(14)
        stamp = time.time()
        if type(opening) is not int or not 0 <= opening <= 100:
            raise RuntimeError(f"Invalid F100 opening reply: {opening!r}")
        if deadline is not None and not self.grip_time < stamp <= deadline:
            raise TimeoutError(f"Late or non-advancing F100 catch-up reply at tick {slot}")
        self.sdk, self.grip_time = opening, stamp
        self.gripper_reads += 1
        phase = self.schedule["gripper_read_phase"] if self.schedule else 0
        self.next_tool_slot = phase + 8 * ((slot - phase) // 8 + 1)
        if late_slot and controller is not None:
            return "f100_opening_recovered"

    def read(self, client, pipeline, align, sdk_limits, *, controller=None, require_grip=False, optics=None,
             on_grip_disagreement=None):
        now = time.monotonic()
        missed = max(0, int((now - self.next_tick) * 30))
        self.skipped += missed
        self.next_tick += missed / 30
        time.sleep(max(0.0, self.next_tick - now))
        self.next_tick += 1 / 30
        slot = self.slot + missed
        self.slot = slot + 1
        received, current = joint_sample(client, sdk_limits)
        self.joints.append((received, current))
        open_contact = self.collect_status()
        if open_contact and (controller is not None or require_grip or on_grip_disagreement is not None):
            if on_grip_disagreement is None:
                raise RuntimeError("Unexpected F100 contact with open jaws and no stopped recheck available")
            on_grip_disagreement(self)
        elif require_grip and self.status in (0, 1, 3):
            if on_grip_disagreement is not None:
                on_grip_disagreement(self)
            elif self.status in (1, 3):
                raise RuntimeError(f"F100 reported loss of grip during loaded transfer: {self.status}")
        self.opening_hold = None
        opening_due = slot >= self.next_tool_slot
        if opening_due:
            self.opening_hold = self._read_opening(client, controller, slot)
        if require_grip and self.sdk is not None and self.sdk >= OPEN_TABLETOP_SDK:
            raise RuntimeError("F100 opened to 35 or more while grip confirmation was required")
        if not opening_due and self.read_status and slot % 8 == self.schedule["gripper_write_phase"]:
            # Read-only streams and acknowledged stops have no motor writes in this slot.
            # Poll before inspecting RGB-D so a rejected image cannot skip a grip check.
            if on_grip_disagreement is not None and not require_grip:
                self.request_status(client, pre_pinch=True)
            else:
                self.request_status(client)
        if controller is not None:
            # A rejected RGB-D observation must not discard a fresh joint sample.
            self.measured = controller.measure(current, received, self.sdk, self.grip_time)
        if optics is not None:
            aligned, stamp, self.optical_pose, self.optical_error = optics.read()
            try:
                q, span = joints_at_exposure(self.joints, stamp)
            except ValueError as exc:
                raise VisualSampleUnavailable(str(exc)) from exc
            self.last_frame = (aligned, stamp, q, span)
            return *self.last_frame, received, current, self.grip_time, self.sdk
        frames = pipeline.poll_for_frames()
        if frames:
            stamp = exposure_time(frames)
            try:
                q, span = joints_at_exposure(self.joints, stamp)
            except ValueError as exc:
                raise VisualSampleUnavailable(str(exc)) from exc
            self.last_frame = (align.process(frames), stamp, q, span)
        elif self.last_frame is None or not 0 <= time.time() - self.last_frame[1] < 0.1:
            raise VisualSampleUnavailable("No fresh RGB-D frame on this tick")
        return *self.last_frame, received, current, self.grip_time, self.sdk


def rgb_arguments(parser):
    parser.add_argument(
        "--rgb-manual", nargs=2, type=int, metavar=("EXPOSURE", "GAIN"),
        help="Temporary RealSense RGB option values. Omit to leave camera controls untouched.",
    )


def configure_rgb(sensor, manual, report, cleanup):
    """Set the color sensor before warm-up. Stop the servo loop before restoring camera options."""
    auto, exposure, gain = rs.option.enable_auto_exposure, rs.option.exposure, rs.option.gain

    def read():
        return [sensor.get_option(option) for option in (auto, exposure, gain)]

    for option, value in zip((exposure, gain), manual, strict=True):
        limits = sensor.get_option_range(option)
        if not limits.min <= value <= limits.max:
            raise ValueError(f"RGB {option} outside camera range")
    before = report["rgb_before"] = read()

    def restore():
        try:
            sensor.set_option(exposure, before[1])
            sensor.set_option(gain, before[2])
        finally:
            sensor.set_option(auto, before[0])
        after = report["rgb_after"] = read()
        if after[0] != before[0] or (not before[0] and after != before):
            raise RuntimeError("Failed to restore original RGB controls")

    cleanup.callback(restore)
    sensor.set_option(auto, 0)
    sensor.set_option(exposure, manual[0])
    sensor.set_option(gain, manual[1])
    if read() != [0, *manual]:
        raise ValueError("Color camera did not accept the requested exposure and gain")
    report["rgb_manual"] = list(manual)


def capture_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    rgb_arguments(parser)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--capture-bundle", type=Path, help="Model bundle used to calibrate the F100 map")
    parser.add_argument("--calibration", type=Path, required=True, help="Existing 450 joint and F100 SDK mapping")
    parser.add_argument("--camera-calibration", type=Path, help="Measured 4x4 F100-base-from-RGB-optical matrix JSON")
    parser.add_argument(
        "--jaw-preview-map", type=Path, help="Use sampled SDK and simulated openings for read-only previews"
    )
    parser.add_argument("--tabletop-pinch", action="store_true", help="Preview the measured loaded target when closing")
    parser.add_argument("--after-observation-return", action="store_true",
                        help="Use the empty observation opening tolerance for the initial F100 readings")
    parser.add_argument("--goal-base-m", type=float, nargs=3, metavar=("X", "Y", "Z"), help="Preview cube-center goal")
    parser.add_argument("--ip", default="192.168.0.232")
    parser.add_argument(
        "--j1-sector", action="store_true", help="Require SDK J1 in 90–110 degrees and limit preview targets"
    )
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--region-reference", type=Path, help="Capture of the original ID 3 mark for dynamic centering")
    parser.add_argument(
        "--tag-corners",
        choices=("subpix", "apriltag"),
        default="subpix",
        help="OpenCV corner refinement for the same ArUco ID 3",
    )
    parser.add_argument(
        "--gripper-status", action="store_true", help="Read the F100 status on a separate tool slot in --stream mode"
    )
    parser.add_argument(
        "--near-depth", action="store_true", help="Use 424x240 stereo depth for close-up viewing; RGB stays at 1280x720"
    )
    parser.add_argument(
        "--fine-depth", action="store_true", help="Capture at 0.1 mm per depth code and use that unit during deployment"
    )
    parser.add_argument(
        "--stream", action="store_true", help="Poll joint feedback at 30 Hz and interpolate at exposure"
    )
    parser.add_argument("--output-root", type=Path, default=Path("outputs/lift"))
    return parser


def main():
    run_capture(capture_parser().parse_args())


def run_capture(args, trial=None):
    manual = args.rgb_manual
    if trial and manual != trial.reference.get("rgb_manual"):
        raise ValueError("RGB controls must match the capture used by the wrist simulation")
    if trial and trial.reference["depth_profile"].get("unit_um", 100) != 100:
        raise ValueError("Unsupported wrist depth unit in simulation reference")
    fine_depth = "unit_um" in trial.reference["depth_profile"] if trial else args.fine_depth
    if fine_depth and not args.near_depth:
        raise ValueError("--fine-depth requires --near-depth")
    if args.frames < 3:
        raise ValueError("--frames must be at least 3")
    if args.gripper_status and not args.stream:
        raise ValueError("--gripper-status requires --stream")
    if args.tabletop_pinch and args.jaw_preview_map is None and trial is None:
        raise ValueError("--tabletop-pinch requires --jaw-preview-map")
    after_observation_return = getattr(args, "after_observation_return", False)
    if after_observation_return and not args.tabletop_pinch:
        raise ValueError("--after-observation-return requires --tabletop-pinch")
    if args.goal_base_m is not None and not np.isfinite(args.goal_base_m).all():
        raise ValueError("Preview goal must be finite")
    args.output_root.mkdir(exist_ok=True, parents=True)
    out = Path(tempfile.mkdtemp(prefix=trial.kind + "_" if trial else "wrist_readonly_", dir=args.output_root))
    torch.set_num_threads(1)
    policy = LiftPolicy(args.bundle)
    region = None
    if trial and "dynamic_grasp" in trial.sim:
        if getattr(trial, "direct_policy", False):
            from lift_wrist_profile import bind_direct_grasp

            region = bind_direct_grasp(policy, trial.profile, trial.reference)
        else:
            region = verify_grasp_plan(policy, trial.sim, trial.reference, trial.initial_centers)
    elif getattr(args, "region_reference", None):
        if not all((args.stream, args.tabletop_pinch, args.j1_sector, args.goal_base_m, args.camera_calibration)):
            raise ValueError("Dynamic centering requires a calibrated tabletop stream, J1 sector and fixed goal")
        serial = json.loads(args.camera_calibration.read_bytes())["camera_serial"]
        region = region_reference(args.region_reference, policy, serial, args.goal_base_m)
    fk = CarryKinematics("free").eval()
    parent = getattr(args, "capture_bundle", None)
    source = measurement_contract(policy.contract, LiftPolicy(parent).contract) if parent else policy.contract
    camera_cal = json.loads(args.camera_calibration.read_text()) if args.camera_calibration else None
    correction = camera_cal.get("wrist_fk_correction") if isinstance(camera_cal, dict) else None
    mapping = wrist_joint_mapping(json.loads(args.calibration.read_text()), correction)
    jaw_data = (
        trial.sim["jaw_preview_map"]
        if trial
        else (json.loads(args.jaw_preview_map.read_text()) if args.jaw_preview_map else None)
    )
    if not mapping.get("joint_mapping_verified") or not mapping.get("gripper_sdk_mapping_verified"):
        raise ValueError("Require verified joint and SDK opening mappings for preview")
    signs = np.asarray(mapping["joint_sign"])
    zero = np.asarray(mapping["joint_zero_deg"])
    pinch, opened = mapping["gripper_pinch_sdk"], mapping["gripper_open_sdk"]
    if (
        signs.shape != (6,)
        or not np.all(np.abs(signs) == 1)
        or zero.shape != (6,)
        or not np.isfinite(zero).all()
        or not 0 <= pinch < opened <= 100
    ):
        raise ValueError("Invalid SDK mapping")
    # Preview real-object commands. The empty-hand closing bias only models following a virtual contact.
    preview_mapping = dict(mapping, gripper_closing_bias_sdk=0, sdk_speed=mapping.get("sdk_speed", 1))
    controller = LiftHybridController(policy, preview_mapping, clock=time.time, control_hz=30, gripper_update_every=8)
    bound_camera = isinstance(camera_cal, dict)
    mount_cam = (
        nominal_mount_camera()
        if camera_cal is None
        else np.asarray(camera_cal["mount_from_camera"] if bound_camera else camera_cal, dtype=float)
    )
    if (
        mount_cam.shape != (4, 4)
        or not np.isfinite(mount_cam).all()
        or not np.allclose(mount_cam[3], [0, 0, 0, 1])
        or not np.allclose(mount_cam[:3, :3].T @ mount_cam[:3, :3], np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(mount_cam[:3, :3]), 1.0)
    ):
        raise ValueError("Expected a rigid F100-base-from-RGB-optical transform in metres")
    tag_corners = trial.reference.get("tag_corners", "subpix") if trial else args.tag_corners
    if fine_depth and tag_corners != "apriltag":
        raise ValueError("--fine-depth requires --tag-corners apriltag")
    estimator = WRIST_FINE_ESTIMATOR if fine_depth else WRIST_APRILTAG_ESTIMATOR
    if fine_depth and trial and trial.reference.get("pose_estimator") != estimator:
        raise ValueError("Fine depth needs a matching pose estimator in the simulated capture")
    detector, refiner = top_marker_detectors(tag_corners)
    config = rs.config()
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    depth_size = (424, 240) if args.near_depth else (1280, 720)
    config.enable_stream(rs.stream.depth, *depth_size, rs.format.z16, 30)
    align = rs.align(rs.stream.color)
    report = dict(
        kind=trial.kind if trial else "streaming_wrist_readonly" if args.stream else "stationary_wrist_readonly",
        motion_commands=0,
        command_source="LiftHybridController.infer",
        gripper_closing_bias_sdk=controller.gripper_closing_bias,
        policy_sha256=policy.contract["policy_sha256"],
        measurement_policy_sha256=source["policy_sha256"],
        wrist_fk_correction=correction,
        tag_corners=tag_corners,
        pose_estimator="ippe_stereo_plane_refit_v4" if tag_corners == "subpix" else estimator,
        physical_jaw_mapping_verified=mapping.get("gripper_mapping_verified") is True,
        tabletop_pinch=args.tabletop_pinch,
        mount_from_camera=mount_cam.tolist(),
        extrinsic_source=(
            camera_cal.get("stage", "measured")
            if bound_camera
            else "supplied_matrix"
            if camera_cal is not None
            else "nominal_CAD"
        ),
        sdk_j1_sign=float(signs[0]),
        sdk_j1_zero_deg=float(zero[0]),
        j1_sector=bool(args.j1_sector),
        marker_id=3,
        marker_m=0.022,
        cube_side_m=0.030,
        rejected=Counter(),
        samples=[],
    )
    limits = controller.limits
    sdk_limits = np.sort(np.rad2deg(limits.numpy()) * signs[:, None] + zero[:, None], axis=1)
    if args.j1_sector:
        sdk_limits[0] = [max(sdk_limits[0, 0], 90.0), min(sdk_limits[0, 1], 110.0)]
    client = pipeline = profile = stream = optics = None
    camera_cleanup = ExitStack()
    # At 30 Hz the 100 ms watchdog can cover three distinct rejected exposures.
    rejected_frames = deque(maxlen=3)
    try:
        if args.stream:
            trace = WristPolicyTrace(policy, args.bundle, report)
            camera_cleanup.callback(trace.close)
        client = trial.connect(args.ip) if trial else Pro450Client(args.ip, 4500)
        if args.stream:
            client.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        report["encoder_start"] = read_encoder_reference(client)
        report["robot_status_at_start"] = client.get_robot_status()
        start_stamp, start_angles = joint_sample(client, sdk_limits)
        report["encoder_start_joint_s"] = start_stamp
        report["encoder_start_sdk_deg"] = start_angles.tolist()
        _check_robot_status(report["robot_status_at_start"])
        pipeline = rs.pipeline()
        if fine_depth:
            if bound_camera:
                config.enable_device(camera_cal["camera_serial"])
            device = config.resolve(rs.pipeline_wrapper(pipeline)).get_device()
            config.enable_device(device.get_info(rs.camera_info.serial_number))
            configure_fine_depth(device.first_depth_sensor(), report, camera_cleanup)
        profile = pipeline.start(config)
        camera_cleanup.callback(pipeline.stop)
        report["camera_serial"] = profile.get_device().get_info(rs.camera_info.serial_number)
        if policy.contract.get("adaptation") == "wrist_table_retarget":
            ref = policy.contract["wrist_grasp_finetune"]["table_reference"]
            if (
                ref["camera_serial"] != report["camera_serial"]
                or ref["mount_from_camera"] != report["mount_from_camera"]
                or report["extrinsic_source"] != "validated"
            ):
                raise ValueError("Tabletop policy and measured camera calibration do not match")
        jaw = None
        if jaw_data is not None:
            jaw = WristJawPreview(
                jaw_data,
                source,
                report["camera_serial"],
                report["cube_side_m"],
                tabletop_pinch=args.tabletop_pinch,
                policy_contract=policy.contract,
                after_observation_return=after_observation_return,
            )
            report["jaw_preview_map"] = jaw_data
            report["native_f100_closing"] = jaw.native_closing
            report["center_pinch"] = jaw.center_pinch
            report["physical_jaw_mapping_verified"] = False
        if trial:
            controller = LiftHybridController(
                policy,
                preview_mapping,
                clock=time.time,
                control_hz=30,
                gripper_update_every=8,
                wrist_jaw=jaw,
                require_home=False,
            )
        if bound_camera and camera_cal.get("camera_serial") != report["camera_serial"]:
            raise ValueError("Hand-eye calibration belongs to a different camera")
        i = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        if any(i.coeffs) and i.model != rs.distortion.brown_conrady:
            raise ValueError("RGB distortion requires rectification before OpenCV PnP")
        k = np.array([[i.fx, 0.0, i.ppx], [0.0, i.fy, i.ppy], [0.0, 0.0, 1.0]])
        dist = np.asarray(i.coeffs)
        report["rgb_intrinsics"] = dict(
            K=k.tolist(), distortion=str(i.model), coeffs=list(i.coeffs), resolution=[i.width, i.height]
        )
        dp = profile.get_stream(rs.stream.depth).as_video_stream_profile()
        report["depth_profile"] = dict(width=dp.width(), height=dp.height(), hz=dp.fps())
        if fine_depth:
            report["depth_profile"]["unit_um"] = round(FINE_DEPTH_M * 1e6)
        if trial:
            if (
                report["depth_profile"] != trial.reference["depth_profile"]
                or report["rgb_intrinsics"] != trial.reference["rgb_intrinsics"]
                or (trial.execute and report["pose_estimator"] != trial.reference.get("pose_estimator"))
            ):
                raise ValueError("Camera profile, intrinsics or pose estimator differ from the simulated capture")
            trial.prepare(controller, report, camera_cal)
        if manual is not None:
            configure_rgb(profile.get_device().first_color_sensor(), manual, report, camera_cleanup)
        for _ in range(35):
            warmup = pipeline.wait_for_frames(1500)
        if fine_depth:
            check_depth_unit(warmup.get_depth_frame().get_units())
        if manual is not None:
            color = warmup.get_color_frame()
            field = rs.frame_metadata_value.auto_exposure
            if color.supports_frame_metadata(field) and color.get_frame_metadata(field):
                raise RuntimeError("RGB frames still report auto exposure after manual setup")
            del color
        del warmup
        if args.stream and refiner is not None:
            # All shadow and execution trials must continue to take the latest packet.
            reader = StationaryLockOptics if trial is None and region is not None else WristOptics
            optics = reader(pipeline, align, detector, refiner, k, dist, fine_depth=fine_depth)
            camera_cleanup.callback(optics.close)
            if trial and trial.recheck_enabled:
                trial.optical_reference = lambda feedback, event, previous_stamp: buffered_grip_reference(
                    optics, feedback, event, previous_stamp, fk=fk, mount_cam=mount_cam, zero=zero,
                    signs=signs, limits=limits,
                )
        history = deque(maxlen=5)
        startup = deque(maxlen=SAMPLES)
        previous = goal = yaw = edge = None
        stream = (
            StreamingFeedback(gripper_status=args.gripper_status, wrist_schedule=jaw is not None)
            if args.stream
            else None
        )
        began = time.monotonic()
        opening_velocity = 0.0
        for _attempt in range(1, args.frames + 1):
            optical_frame = None
            try:
                if trial:
                    trial.check_watchdog()
                if stream:
                    frames, stamp, sdk_q, span, received, current, grip_time, sdk = stream.read(
                        client,
                        pipeline,
                        align,
                        sdk_limits,
                        controller=controller if trial else None,
                        require_grip=bool(trial and trial.requires_grip(stream)),
                        optics=optics,
                        on_grip_disagreement=trial.stop_to_recheck if trial and trial.recheck_enabled else None,
                    )
                else:
                    sdk = client.get_pro_gripper_angle(14)
                    grip_time = time.time()
                    frames, stamp, sdk_q, span = stationary_frame(client, pipeline, align, sdk_limits)
                    received, current = stamp, sdk_q
                if (after_observation_return and not (trial and trial.execute and trial.started)
                        and not is_observation_opening(sdk)):
                    raise RuntimeError(f"F100 left the observation opening range before grasp: {sdk!r}")
                if jaw is not None:
                    opening = jaw.measured_opening(sdk, grip_time)
                elif type(sdk) not in (int, float) or not pinch <= sdk <= opened:
                    raise ValueError("Invalid gripper feedback")
                else:
                    opening = (sdk - pinch) / (opened - pinch)
                bgr = np.asanyarray(frames.get_color_frame().get_data())
                if stream:
                    optical_frame = stream.last_frame
                d = frames.get_depth_frame()
                if fine_depth:
                    check_depth_unit(d.get_units())
                depth_image = np.asanyarray(d.get_data())
                if optics is None:
                    pose = frame_marker_pose(frames, detector, refiner, k, dist, fine_depth=fine_depth)
                else:
                    if stream.optical_error:
                        raise VisualSampleUnavailable(stream.optical_error)
                    pose = stream.optical_pose
                tag, rms, residual, uv, depths, pose_method = pose
                min_row = getattr(trial, "min_marker_row", None)
                if min_row is not None and not (
                    np.shape(uv) == (4, 2) and np.isfinite(uv).all()
                    and np.all((uv[:, 0] >= 0) & (uv[:, 0] < 1280))
                    and np.all((uv[:, 1] >= min_row) & (uv[:, 1] < 720))
                ):
                    raise RuntimeError("Top marker outside the verified wrist view")
                depth = float(np.median(depths))
                q = torch.tensor(np.deg2rad((current - zero) * signs), dtype=torch.float32)
                q_camera = torch.tensor(np.deg2rad((sdk_q - zero) * signs), dtype=torch.float32)
                if not all(((a >= limits[:, 0]) & (a <= limits[:, 1])).all() for a in (q, q_camera)):
                    raise ValueError("Joint feedback outside model limits")
                base_mount, xyz, quaternion = measured_cube_pose(q_camera, fk, mount_cam, tag)
                if goal is None:
                    if trial and trial.policy_frame:
                        yaw, edge = trial.policy_frame
                        expected = calibrated_wrist_frame(policy, report["camera_serial"])
                        if expected and not np.allclose(expected, [yaw, edge], rtol=0, atol=1e-7):
                            raise ValueError("Loaded observation frame differs from the calibrated policy frame")
                    else:
                        yaw, edge = tabletop_frame(
                            xyz, quaternion, policy=policy, camera_serial=report["camera_serial"]
                        )
                    goal = args.goal_base_m or [float(xyz[0]), float(xyz[1]), 0.12]
                sample = dict(
                    exposure_s=stamp,
                    joint_bracket_ms=span * 1000,
                    sdk_angles=sdk_q.tolist(),
                    current_sdk_angles=np.asarray(current).tolist(),
                    joint_feedback_s=received,
                    arm_position_rad=q.tolist(),
                    sdk_opening=sdk,
                    opening=opening,
                    marker_depth_m=depth,
                    used_inner_corners=pose_method != "outline",
                    marker_pose_method=pose_method,
                    marker_reprojection_px=rms,
                    marker_depth_residual_m=residual,
                    base_from_mount=base_mount.tolist(),
                    camera_from_marker=tag.tolist(),
                    cube_position_m=xyz.tolist(),
                    cube_quaternion_xyzw=quaternion.tolist(),
                )
                reused = stream is not None and previous is not None and stamp == previous[0]
                sample["reused_exposure"] = reused
                if min_row is not None:
                    sample["marker_top_px"] = float(np.min(uv[:, 1]))
                if stream:
                    sample["control_tick"] = stream.slot - 1
                if args.gripper_status:
                    sample.update(
                        gripper_status=stream.status,
                        gripper_status_requested_s=stream.status_time,
                        gripper_status_received_s=stream.status_received,
                    )
                cycle_time = time.time()
                if stream:
                    check_stream_feedback(
                        cycle_time, stamp, received, grip_time,
                        inference_gripper_max_age=controller.gripper_feedback_max_age,
                    )
                if previous is not None and not continuous_feedback(previous, stamp, received, grip_time, bool(stream)):
                    history.clear()
                    previous = None
                    opening_velocity = 0.0
                # Commit the velocity sample only once this exposure passes the final inference guard.
                next_history = history.copy()
                velocity = cube_velocity(next_history, stamp, xyz, STREAM_VELOCITY_WINDOW_S if stream else 1.0)
                # Keep all eight exposures in the report before the first inference.
                ready = region is None or "dynamic_grasp" in report
                if not ready and not reused:
                    startup.append(sample)
                    if len(startup) == SAMPLES:
                        center = lock_center(startup, report.get("table_depth", {}))
                        check_center(center, region)
                        if trial:
                            if np.max(np.abs(center[:2] - trial.start_xyz[:2])) > trial.sim["placement_jitter_m"]:
                                raise RuntimeError("Measured center differs from this run's stationary wrist capture")
                            plan = trial.sim["dynamic_grasp"]
                            route = plan["approach"]
                            anchor = bind_verified_center(policy, region, plan, center)[0]
                        else:
                            route = approach_for(region, center, sample["arm_position_rad"])
                            anchor = bind_grasp(policy, region, route, center)[0]
                        report["dynamic_grasp"] = dict(
                            region=region, approach=route, center_base_m=center.tolist(), anchor_xy_policy_m=anchor,
                            exposure_s=[s["exposure_s"] for s in startup],
                        )
                if previous is not None and velocity is not None and ready:
                    if grip_time > previous[3]:
                        opening_velocity = (opening - previous[2]) / (grip_time - previous[3])
                    state = dict(
                        cube_position_m=xyz,
                        cube_quaternion_xyzw=sample["cube_quaternion_xyzw"],
                        cube_velocity_m_s=velocity,
                        goal_position_m=goal,
                    )
                    tensors = {key: torch.as_tensor(value, dtype=torch.float32)[None] for key, value in state.items()}
                    measured = dict(
                        q_rad=q,
                        dq_rad_s=(q - previous[1]) / (received - previous[4]),
                        opening=opening,
                        opening_velocity_s=opening_velocity,
                        received=received,
                        gripper_received=grip_time,
                    )
                    if trial:
                        measured = stream.measured
                    try:
                        command = controller.infer(
                            tensors,
                            stamp,
                            measured,
                            policy_frame=(yaw, edge),
                            wrist_sector=args.j1_sector,
                            jaw_preview=None if trial else jaw,
                            carry_baseline_z=trial.carry_baseline(stream, report, stamp, cycle_time) if trial else None,
                        )
                    except TimeoutError as exc:
                        if stream and isinstance(exc, ExpiredSceneFeedback):
                            raise VisualSampleUnavailable(EXPIRED_RGBD) from exc
                        raise ValueError("Stale feedback at inference") from exc
                    sample.update(
                        action=command["action"][0].tolist(),
                        sdk_angle_preview=command["sdk_angles"],
                        sdk_gripper_preview=command["sdk_gripper"],
                        arm_velocity_rad_s=measured["dq_rad_s"].tolist(),
                        opening_velocity_s=measured["opening_velocity_s"],
                        gripper_feedback_s=grip_time,
                        cube_velocity_m_s=velocity.tolist(),
                        exposure_to_action_ms=(time.time() - stamp) * 1000,
                    )
                    if "carry_correction_rad" in command:
                        sample["carry_correction_rad"] = command["carry_correction_rad"][0].tolist()
                    if stream:
                        sample["send_budget_s"] = stream.next_tick - time.monotonic()
                    if jaw is not None:
                        sample["gripper_target_opening"] = command["gripper_target_before_round"]
                        sample["same_opening_step"] = command["same_opening_step"]
                        sample["target_sdk_opening_equivalent"] = command["target_sdk_opening_equivalent"]
                        sample["calibrated_motor_preview"] = command["calibrated_motor_preview"]
                    if trial:
                        trial.step(sample, command, measured, stream, report)
                    if stream:
                        trace.observe(sample, command)
                history = next_history
                previous = (stamp, q, opening, grip_time, received)
                report["samples"].append(sample)
                if "inliers" not in report.get("table_depth", {}):
                    base_camera = base_mount @ mount_cam
                    try:
                        center_ray = cv2.undistortPoints(uv.mean(axis=0).reshape(1, 2), k, dist).ravel()
                        depth_tag = (base_camera @ np.r_[center_ray * depth, depth, 1])[:3]
                        report["table_depth"] = table_from_depth(
                            depth_image, d.get_units(), uv, k, dist, base_camera, depth_tag
                        )
                    except ValueError as exc:
                        report["table_depth"] = {"error": str(exc)}
                if len(report["samples"]) == 1:
                    annotated = cv2.aruco.drawDetectedMarkers(bgr.copy(), [uv[None]], np.array([[3]], dtype=np.int32))
                    if not cv2.imwrite(str(out / "color.png"), annotated):
                        raise OSError("Could not save the first accepted camera frame")
                if trial and trial.success:
                    break
            except ValueError as exc:
                if region is not None and "dynamic_grasp" not in report:
                    startup.clear()
                if isinstance(exc, VisualSampleUnavailable) and optical_frame is not None:
                    stamp = optical_frame[1]
                    if not rejected_frames or stamp != rejected_frames[-1][0]["exposure_s"]:
                        meta = dict(exposure_s=stamp, tick=stream.slot - 1, reason=str(exc))
                        report["last_rejected_rgbd"] = meta
                        rejected_frames.append((meta, optical_frame))
                if trial and trial.started:
                    if not isinstance(exc, VisualSampleUnavailable):
                        raise
                    trial.milestones.interrupt()
                    trial.check_watchdog()
                report["rejected"][str(exc)] += 1
                if stream:
                    stream.last_frame = None
                else:
                    history.clear()
                    previous = None
                    opening_velocity = 0.0
        if jaw is not None:
            report["unmapped_motor_targets"] = sum(
                s["calibrated_motor_preview"] is None for s in report["samples"] if "action" in s
            )
        if trial:
            trial.finish()
        report.update(policy_yaw_rad=yaw, cube_edge_rotation_rad=edge, preview_goal_base_m=goal)
        if stream:
            elapsed = time.monotonic() - began
            report["timing"] = dict(
                seconds=elapsed,
                requested_hz=30,
                attempted_hz=_attempt / elapsed,
                skipped_slots=stream.skipped,
                gripper_requests=stream.gripper_reads,
                gripper_status_requests=stream.status_reads,
                distinct_accepted_exposures=sum(not s["reused_exposure"] for s in report["samples"]),
                reused_exposures=sum(s["reused_exposure"] for s in report["samples"]),
            )
    except (Exception, KeyboardInterrupt) as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        print(f"Capture report: {out / 'result.json'}", flush=True)
        raise
    finally:
        try:
            if client is not None:
                try:
                    try:
                        if trial:
                            trial.stop(report, stream)
                    finally:
                        if stream is not None:
                            stream.worker.shutdown(wait=True)
                            if stream.status_transaction is not None:
                                report["last_f100_transaction"] = stream.status_transaction
                        report["encoder_end"] = read_encoder_reference(client)
                        if trial:
                            trial.confirm_end(report)
                except (Exception, KeyboardInterrupt) as exc:
                    report["end_check_error"] = f"{type(exc).__name__}: {exc}"
                    raise
                finally:
                    client.close()
        finally:
            try:
                save_incident_frames(out, report, rejected_frames, trial, stream, optics)
            finally:
                try:
                    camera_cleanup.close()
                except Exception as exc:
                    report["camera_cleanup_error"] = str(exc)
                    raise
                finally:
                    (out / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    samples = report["samples"]
    calls = sum("action" in s for s in samples)
    print(
        json.dumps(
            dict(
                output=str(out),
                frames=args.frames,
                accepted=len(samples),
                inferences=calls,
                unmapped_motor_targets=report.get("unmapped_motor_targets"),
                rejected=report["rejected"],
                motion_commands=report["motion_commands"],
            )
        )
    )
    if not calls:
        raise SystemExit("No valid inference in this capture")
    return report


if __name__ == "__main__":
    main()
