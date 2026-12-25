"""Lift-State observations from a top-mounted ArUco and the wrist RGB optical frame."""

import json
import math
from collections import deque
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .lift_hybrid import PINCH_CONFIRM_TIMEOUT_S, WRIST_SCHEDULE
from .lift_policy import quat_mul, rotate
from .lift_wrist_return import (
    OBSERVATION_OPEN_COMMAND,
    OBSERVATION_OPEN_FEEDBACK,
    is_observation_opening,
)

WRIST_APRILTAG_ESTIMATOR = "apriltag_roi_stereo_plane_refit_v6"
WRIST_FINE_ESTIMATOR = "apriltag_roi_stereo_linear_v12"
# Include approach targets above the measured 30 mm contact band (SDK 27).
CENTER_CHECK_SDK = 33
# The centered policy can issue its final pinch from this measured F100 opening.
CENTERED_CLOSE_OPENING_SDK = 30
# At SDK 35 the measured free gap is at least 36.4 mm. A centered 30 mm
# cube spans at most 33.6 mm within the allowed five degrees of skew.
OPEN_TABLETOP_SDK = 35
PINCH_MIDPLANE_LIMIT_MM = 2.5


def at_tabletop_start(row, start_xyz, placement_jitter_m):
    delta = np.abs(np.subtract(row["cube_position_m"], start_xyz))
    return delta[:2].max() <= placement_jitter_m and delta[2] <= 0.003


def centered_pinch(local_m, local_rotation, base_rotation):
    """Check both 30 mm cube face centers in the F100 mount frame at closure.

    At a 30 mm gap the common inner pad spans X=128.11..162.65 mm,
    |Z| <= 6.4 mm and the jaw midplane is Y=-1.2 mm. Keep both centers
    inside the pad, allowing for the small motion of the four-bar linkage.
    The sign of the nearly parallel cube axis is immaterial for a square.
    """
    xyz = np.atleast_2d(np.asarray(local_m, dtype=float)) * 1000
    axes = local_rotation.as_matrix().reshape(-1, 3, 3)
    base = base_rotation.as_matrix().reshape(-1, 3, 3)
    if (not len(xyz) or xyz.shape != (len(axes), 3) or len(base) != len(axes)
            or not np.isfinite(xyz).all() or not np.isfinite(axes).all() or not np.isfinite(base).all()):
        raise ValueError("Expected synchronized cube and F100 poses")
    side = np.argmax(np.abs(axes[:, 1, :2]), axis=1)
    normal = axes[np.arange(len(axes)), :, side]
    centers = xyz[:, None, :] + np.array([-15, 15])[None, :, None] * normal[:, None, :]
    mid = float(np.abs(xyz[:, 1] + 1.2).max())
    offset = float(np.abs(centers[:, :, 2]).max())
    near, far = float(centers[:, :, 0].min()), float(centers[:, :, 0].max())
    skew = math.degrees(math.acos(min(1.0, float(np.abs(normal[:, 1]).min()))))
    tilt = math.degrees(math.acos(float(np.clip(-base[:, 2, 2].max(), -1, 1))))
    return dict(
        samples=len(xyz), face_x_mm=[near, far], max_abs_face_z_mm=offset, max_midplane_error_mm=mid,
        max_skew_deg=skew, max_tilt_deg=tilt,
        passed=153 <= near <= far <= 160.5 and offset <= 4.5 and mid <= PINCH_MIDPLANE_LIMIT_MM
        and skew <= 5 and tilt <= 4,
    )


class WristHold:
    def __init__(self, seconds):
        self.seconds = seconds
        self.history = deque(maxlen=9)
        self.since = None

    def update(self, stamp, xyz, quat, velocity, goal, rest_z, grasp):
        if self.history:
            dt = stamp - self.history[-1][0]
            if dt == 0:
                if not grasp:
                    self.since = None
                return False
            if not 0 < dt <= 0.1:
                self.history.clear()
                self.since = None
        while self.history and stamp - self.history[0][0] > 0.25:
            self.history.popleft()
        self.history.append((stamp, quat))
        if len(self.history) < 3:
            return False
        times = np.array([t - stamp for t, _ in self.history])
        times -= times.mean()
        rotations = Rotation.from_quat([q for _, q in self.history])
        # Regress distinct exposures: single-frame RGB-D tilt noise dominates a 30 Hz difference.
        angular_velocity = times @ (rotations * rotations[-1].inv()).as_rotvec() / (times @ times)
        stable = (
            grasp
            and xyz[2] - rest_z >= 0.06
            and np.linalg.norm(np.subtract(xyz, goal)) < 0.03
            and np.linalg.norm(velocity) < 0.02
            and np.linalg.norm(angular_velocity) < 0.2
        )
        self.since = (stamp if self.since is None else self.since) if stable else None
        return self.since is not None and stamp - self.since >= self.seconds


class VisualSampleUnavailable(ValueError):
    """This control tick has no usable optical measurement."""


def top_marker_detectors(tag_corners):
    detector_params = cv2.aruco.DetectorParameters()
    detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(dictionary, detector_params)
    refiner = None
    if tag_corners == "apriltag":
        detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
        refiner = cv2.aruco.ArucoDetector(dictionary, detector_params)
    elif tag_corners != "subpix":
        raise ValueError(f"Unknown tag corner method: {tag_corners}")
    return detector, refiner


def top_marker_corners(gray, detector, refiner=None):
    corners, ids, _ = detector.detectMarkers(gray)
    indices = [] if ids is None else np.flatnonzero(ids.flatten() == 3)
    if len(indices) != 1:
        raise VisualSampleUnavailable("Expected exactly one top marker ID 3")
    uv = corners[indices[0]][0]
    if refiner is None:
        return uv
    # Decode the whole exposure once. Limit the slower line fit to this tag and its quiet zone.
    patch, origin = _marker_patch(gray, uv)
    return top_marker_corners(patch, refiner) + origin


def _marker_patch(gray, uv):
    pad = max(8, int(np.ceil(np.ptp(uv, axis=0).max() / 4)))
    x, y = np.maximum(0, np.floor(uv.min(axis=0)).astype(int) - pad)
    right, bottom = np.ceil(uv.max(axis=0)).astype(int) + pad + 1
    return gray[y:bottom, x:right], np.float32([x, y])


class _StoppedGripCheck:
    """Evaluate continuous feedback after an acknowledged stop. Never issue a command."""

    EXPECTED_STATUS = 2
    MAX_SHIFT_MM = 3.0
    MAX_TURN_DEG = 3.0
    MAX_TERMINAL_TURN_DEG = 3.5
    terminal_stationary_s = None
    waiting_for_first_status = False

    def __init__(self, trigger_status, stopped_s, reference_row, *, trigger_received_s, anchor_row):
        stamp = reference_row["exposure_s"]
        if (
            type(trigger_status) is not int
            or trigger_status not in (0, 1, 3)
            or not stamp <= trigger_received_s <= stopped_s
            or not 0 <= stopped_s - stamp < 0.1
            or reference_row.get("reused_exposure")
        ):
            raise ValueError("Grip recheck needs a recent pre-stop reference and an actual negative reply")
        self._begin(trigger_status, stopped_s, reference_row, anchor_row)

    def _begin(self, trigger_status, stopped_s, reference_row, anchor_row):
        stamp = reference_row["exposure_s"]
        self.anchor_pose = self.local_cube(anchor_row)
        self.reference_pose = self.local_cube(reference_row)
        for opening in (reference_row["sdk_opening"], anchor_row["sdk_opening"]):
            if type(opening) is not int or not 0 <= opening <= 100:
                raise ValueError(f"Invalid F100 opening in grip reference: {opening!r}")
        if anchor_row.get("reused_exposure") or not anchor_row["exposure_s"] <= stamp:
            raise ValueError("Grip recheck needs an independent anchor exposure at or before the reference")
        self.check_relative_pose(reference_row)
        self._start_observations(trigger_status, stopped_s, reference_row["sdk_opening"], stamp)

    def _start_observations(self, trigger_status, stopped_s, opening, stamp):
        self.stopped_s = self.checked_s = stopped_s
        self.deadline_s = stopped_s + 2
        self.opening = opening
        self.opening_range = (self.opening, self.opening)
        self.trigger = trigger_status
        self.exposure_s = stamp
        self.request = self.received = None
        self.positives = []
        self.replies = []
        self.joints = []
        self.opening_reads = set()
        self.state, self.reason = "observing", None

    @staticmethod
    def local_cube(row):
        mount = np.asarray(row["base_from_mount"], dtype=float)
        xyz = np.asarray(row["cube_position_m"], dtype=float)
        quat = np.asarray(row["cube_quaternion_xyzw"], dtype=float)
        if (
            mount.shape != (4, 4)
            or not np.isfinite(mount).all()
            or xyz.shape != (3,)
            or not np.isfinite(xyz).all()
            or quat.shape != (4,)
            or not np.isclose(np.linalg.norm(quat), 1)
        ):
            raise ValueError("Invalid synchronized wrist pose")
        inv = Rotation.from_matrix(mount[:3, :3]).inv()
        return inv.apply(xyz - mount[:3, 3]), inv * Rotation.from_quat(quat)

    @classmethod
    def relative_motion(cls, reference, current, *, exposure_s=None, terminal_stationary_s=None):
        """Peak movement of one pose or a trace relative to a fixed grip in the finger frame."""
        origin, rotation = reference
        xyz, quat = current
        shift = float(np.max(np.linalg.norm(xyz - origin, axis=-1)))
        turn = float(np.max((rotation.inv() * quat).magnitude()))
        # An image delivered after settling can still have been exposed while braking.
        limit = cls.MAX_TURN_DEG
        if terminal_stationary_s is not None and exposure_s is not None and exposure_s > terminal_stationary_s:
            limit = cls.MAX_TERMINAL_TURN_DEG
        return dict(shift_mm=shift * 1000, turn_deg=math.degrees(turn), turn_limit_deg=limit,
                    within_limits=shift <= cls.MAX_SHIFT_MM / 1000 and turn <= math.radians(limit))

    def pose_motion(self, reference, current, stamp):
        return self.relative_motion(
            reference, current, exposure_s=stamp, terminal_stationary_s=self.terminal_stationary_s
        )

    def check_relative_pose(self, row):
        current = self.local_cube(row)
        for pose in (self.anchor_pose, self.reference_pose):
            if not self.pose_motion(pose, current, row["exposure_s"])["within_limits"]:
                raise ValueError("Cube moved relative to the gripper")

    def observe_pose(self, row, new_image, stationary):
        if new_image:
            self.check_relative_pose(row)
        return True

    @staticmethod
    def timely_poll(row, last, now):
        pending = row.get("gripper_status_pending_s")
        deadline = WRIST_SCHEDULE["status_to_next_tool_ticks"] / 30
        return pending is not None and last < pending <= last + 0.3 and 0 <= now - pending <= deadline

    def update(self, row, now):
        if self.state == "failed":
            return self.state
        try:
            if not self.checked_s <= now:
                raise ValueError("Grip recheck clock moved backwards or is invalid")
            if not now < self.deadline_s:
                raise ValueError("Grip confirmation exceeded two seconds")
            self.checked_s = now
            stamp = row["exposure_s"]
            if not 0 <= now - stamp <= 0.1 or (
                self.exposure_s is not None and not 0 <= stamp - self.exposure_s <= 0.1
            ):
                raise ValueError("Discontinuous or stale wrist exposure")
            new_image = (self.exposure_s is None or stamp > self.exposure_s) and not row.get("reused_exposure")
            if new_image:
                self.exposure_s = stamp
            q_time, q, jaw_time = (
                row["joint_feedback_s"],
                np.asarray(row["current_sdk_angles"]),
                row["gripper_opening_received_s"],
            )
            if (
                not 0 <= now - q_time <= 0.1
                or q.shape != (6,)
                or not np.isfinite(q).all()
                or not 0 <= now - jaw_time <= 0.3
                or type(row["sdk_opening"]) is not int
                or abs(row["sdk_opening"] - self.opening) > 1
            ):
                raise ValueError("Invalid arm feedback or unstable F100 opening")
            if jaw_time > self.stopped_s:
                lo, hi = self.opening_range
                self.opening_range = min(lo, row["sdk_opening"]), max(hi, row["sdk_opening"])
                if self.opening_range[1] - self.opening_range[0] > 1:
                    raise ValueError("F100 opening varied by more than one SDK step")
                self.opening_reads.add(jaw_time)
            if q_time > self.stopped_s:
                if self.joints and not 0 <= q_time - self.joints[-1][0] <= 0.1:
                    raise ValueError("Discontinuous arm feedback during stop")
                if not self.joints or q_time > self.joints[-1][0]:
                    self.joints.append((q_time, q.copy()))
                    while np.ptp([sample for _, sample in self.joints], axis=0).max() > 0.02 + 1e-9:
                        self.joints.pop(0)
            request, received = row.get("gripper_status_requested_s"), row.get("gripper_status_received_s")
            status = row.get("gripper_status")
            deadline = WRIST_SCHEDULE["status_to_next_tool_ticks"] / 30
            # An optical STOP during the final close can precede the very first F100 poll.
            # Keep checking joints, aperture, camera and the poll deadline while it is in flight.
            waiting = self.waiting_for_first_status and status is None and request is None and received is None
            if not waiting and (
                type(status) is not int
                or status not in (0, 1, 2, 3)
                or not request <= received <= now
                or not 0 <= received - request <= deadline
            ):
                raise ValueError("F100 reply or transaction timestamp missing during recheck")
            self.waiting_for_first_status = waiting
            if self.request is not None and request < self.request:
                raise ValueError("Received an older F100 transaction during recheck")
            if not waiting and request > self.stopped_s:
                if self.request != request:
                    previous = self.stopped_s if self.request is None else self.request
                    if not 0 < request - previous <= 0.3 or (self.received is not None and request < self.received):
                        raise ValueError("Discontinuous or overlapping F100 polls")
                    self.replies.append(dict(requested_s=request, received_s=received, status=status))
                    if status == self.EXPECTED_STATUS:
                        self.positives.append(request)
                    else:
                        self.positives.clear()
                    self.request, self.received = request, received
                elif self.received != received or status != self.replies[-1]["status"]:
                    raise ValueError("F100 reply changed for a previously counted request")
            last = self.stopped_s if self.request is None else self.request
            if now - last > 0.3 and not self.timely_poll(row, last, now):
                raise ValueError("Stale F100 status without a timely query in flight")
            stationary = len(self.joints) >= 6 and self.joints[-1][0] - self.joints[0][0] >= 0.3
            pose_confirmed = self.observe_pose(row, new_image, stationary)
            if (
                stationary
                and pose_confirmed
                and len(self.positives) >= 3
                and self.positives[-3] >= self.joints[0][0]
                and len(self.opening_reads) >= 2
                and now - last <= 0.3
                and row.get("gripper_status_pending_s") is None
                and new_image
                and stamp >= self.received
            ):
                self.state = "ready_for_revalidation"
            else:
                self.state = "observing"
        except (KeyError, TypeError, ValueError) as exc:
            self.state, self.reason = "failed", str(exc)
        return self.state

    def report(self):
        return dict(
            state=self.state,
            reason=self.reason,
            trigger_status=self.trigger,
            stop_ack_s=self.stopped_s,
            last_update_s=self.checked_s,
            independent_positive_requests=self.positives.copy(),
            post_stop_replies=self.replies.copy(),
            independent_opening_reads=len(self.opening_reads),
            stationary_joint_samples=len(self.joints),
            stationary_window_s=self.joints[-1][0] - self.joints[0][0] if self.joints else 0.0,
        )


class WristOpenContactRecheck(_StoppedGripCheck):
    """An unexpected contact with open jaws must clear before resuming approach."""

    EXPECTED_STATUS = 1

    def __init__(self, event):
        opening = event["opening_sdk"]
        stop, request = event["stop_ack_s"], event["requested_s"]
        if (
            event["status"] != 2 or type(opening) is not int or not OPEN_TABLETOP_SDK <= opening <= 100
            or not OPEN_TABLETOP_SDK <= event["command_sdk"] <= 100
            or not event["opening_received_s"] <= request <= event["received_s"] <= stop
            or not 0 <= stop - event["opening_received_s"] <= 0.3
        ):
            raise ValueError("Open F100 contact needs a fresh opening and status 2 before STOP")
        self.start_xyz = event["table_center_m"]
        self.placement_jitter_m = event["placement_jitter_m"]
        self.centered_frames = 0
        self.center = None
        # The cube should still be on the table. There is no grasp pose to anchor.
        self._start_observations(2, stop, opening, None)

    def observe_pose(self, row, new_image, stationary):
        if row["gripper_status"] == 3:
            raise ValueError("F100 reported a dropped object during open contact recheck")
        if row["sdk_opening"] < OPEN_TABLETOP_SDK:
            raise ValueError("F100 entered the closing range during open contact recheck")
        if not at_tabletop_start(row, self.start_xyz, self.placement_jitter_m):
            raise ValueError("Cube left the measured tabletop position during open contact recheck")
        if not stationary or row["exposure_s"] <= self.stopped_s:
            self.centered_frames = 0
        elif new_image:
            local, orientation = self.local_cube(row)
            self.center = centered_pinch(local, orientation, Rotation.from_quat(row["cube_quaternion_xyzw"]))
            self.centered_frames = self.centered_frames + 1 if self.center["passed"] else 0
        return self.centered_frames >= 2

    def report(self):
        return dict(super().report(), expected_status=self.EXPECTED_STATUS,
                    centered_frames=self.centered_frames, last_center_check=self.center)


class WristGripRecheck(_StoppedGripCheck):
    """A loaded transfer must use the original, independently confirmed grasp."""

    @staticmethod
    def require_anchor(anchor_row):
        if (
            anchor_row.get("gripper_status") != 2
            or not anchor_row["gripper_status_requested_s"]
            <= anchor_row["gripper_status_received_s"]
            <= anchor_row["exposure_s"]
            or anchor_row["exposure_s"] - anchor_row["gripper_status_requested_s"] > 0.3
        ):
            raise ValueError("Grip recheck needs a measured baseline from confirmed grasp")

    def __init__(self, trigger_status, stopped_s, reference_row, *, trigger_received_s, anchor_row,
                 terminal_stationary_s=None):
        self.require_anchor(anchor_row)
        self.terminal_stationary_s = terminal_stationary_s
        super().__init__(trigger_status, stopped_s, reference_row,
                         trigger_received_s=trigger_received_s, anchor_row=anchor_row)
        if abs(self.opening - anchor_row["sdk_opening"]) > 1:
            raise ValueError("F100 opening changed by more than one SDK step after confirmed grip")


class WristTurnRecheck(_StoppedGripCheck):
    """Recheck optical tilt only after STOP. Never adopt the suspect pose as a reference."""

    REQUIRED_FRAMES = 5

    def __init__(self, started_s, trigger, reference, *, anchor_row, terminal=False, terminal_stationary_s=None):
        WristGripRecheck.require_anchor(anchor_row)
        stamp = trigger["exposure_s"]
        request = trigger["gripper_status_requested_s"]
        if (
            trigger.get("reused_exposure") or trigger.get("gripper_status") != 2
            or not request <= trigger["gripper_status_received_s"] <= started_s
            or (started_s - request > 0.3 and not self.timely_poll(trigger, request, started_s))
            or not 0 <= started_s - stamp < 0.1
            or not 0 < stamp - reference["exposure_s"] <= 0.1
        ):
            raise ValueError("Turn recheck needs fresh, distinct wrist images and confirmed F100 grip")
        self.terminal = terminal
        self.terminal_stationary_s = terminal_stationary_s if terminal else None
        self._begin(2, started_s, reference, anchor_row)
        motion = self.pose_motion(self.anchor_pose, self.local_cube(trigger), stamp)
        if motion["shift_mm"] > self.MAX_SHIFT_MM or motion["within_limits"]:
            raise ValueError("Expected an isolated turn limit violation")
        openings = (self.opening, trigger["sdk_opening"], anchor_row["sdk_opening"])
        if max(openings) - min(openings) > 1:
            raise ValueError("F100 opening changed during the turn")
        self.opening_range = min(openings), max(openings)
        self.exposure_s = stamp
        self.stationary_s = self.stationary_start = None
        self.frames = []

    def observe_pose(self, row, new_image, stationary):
        if row["gripper_status"] != 2:
            raise ValueError("F100 lost grip during turn recheck")
        if self.stationary_s is None:
            if stationary:
                self.stationary_start, self.stationary_s = self.joints[0][0], self.joints[-1][0]
                if self.terminal and self.terminal_stationary_s is None:
                    self.terminal_stationary_s = self.stationary_s
        elif self.joints[0][0] != self.stationary_start:
            raise ValueError("A joint moved during the stationary turn recheck")
        if not new_image:
            return False
        current = self.local_cube(row)
        motion = self.pose_motion(self.anchor_pose, current, row["exposure_s"])
        previous = self.pose_motion(self.reference_pose, current, row["exposure_s"])
        if max(motion["shift_mm"], previous["shift_mm"]) > self.MAX_SHIFT_MM:
            raise ValueError("Cube shifted relative to the gripper during turn recheck")
        if self.stationary_s is None or row["exposure_s"] <= self.stationary_s:
            return False
        self.frames.append(dict(exposure_s=row["exposure_s"], **motion, reference_turn_deg=previous["turn_deg"]))
        if len(self.frames) < self.REQUIRED_FRAMES:
            return False
        if any(not f["within_limits"] or f["reference_turn_deg"] > f["turn_limit_deg"] for f in self.frames):
            raise ValueError(f"Cube turn exceeded {motion['turn_limit_deg']:g} degrees in the stationary wrist images")
        return True

    def report(self):
        evidence = super().report()
        evidence["started_s"] = evidence.pop("stop_ack_s")
        return dict(evidence, stationary_s=self.stationary_s, stationary_frames=self.frames.copy())


class WristPinchRecheck(_StoppedGripCheck):
    """Verify a tabletop pinch under STOP, always relative to the original closing exposure."""

    REQUIRED_FRAMES = 6
    MIN_STABLE_VIEW_S = 0.2

    def __init__(self, event, reference, closing, *, ack_s, contact, centered=False):
        optical = event.get("phase") == "tabletop_turn"
        self.table_center = event["table_center_z_m"]
        self.contact_openings = contact["feedback_sdk"]
        self.ack_s = ack_s
        self.centered = centered
        self.before = closing["sdk_opening"]
        self.turn_trigger = self.last_motion = None
        self.check_reference_turn = True
        self.stationary_start = self.stable_since = None
        self.first_contact_read = self.second_contact_read = None
        self.frames = []
        if (
            not 0 <= ack_s - closing["exposure_s"] < 0.1
            or not ack_s < reference["exposure_s"]
            or contact["grip_status"] != 2
            or event["command_sdk"] != contact["command_sdk"]
        ):
            raise ValueError("Expected an acknowledged calibrated tabletop pinch")
        self.check_height(closing)
        stop = event["stop_ack_s"]
        if optical:
            if (not centered or event["status"] not in (None, 2)
                    or reference.get("reused_exposure") or not 0 <= stop - reference["exposure_s"] < 0.1
                    or not closing["control_tick"] < event["trigger_tick"] == reference["control_tick"]):
                raise ValueError("Pinch turn needs a fresh post-ACK exposure and a confirmed stop")
            self._begin(event["status"], stop, reference, closing)
            if self.turn_trigger is None:
                raise ValueError("Missing tabletop turn limit violation")
            self.waiting_for_first_status = event["status"] is None
        else:
            if (event["status"] not in (0, 1) or event["poll_tick"] != closing["control_tick"] + 8
                    or not 0 < event["requested_s"] - ack_s <= 0.3
                    or not event["requested_s"] <= event["received_s"]):
                raise ValueError("Expected the first unconfirmed poll of a calibrated tabletop pinch")
            super().__init__(event["status"], stop, reference,
                             trigger_received_s=event["received_s"], anchor_row=closing)
        # Never require the cube to stay within 3 degrees of a suspect pre-stop tilt.
        self.check_reference_turn = self.turn_trigger is None
        # Braking and subsequent polls all consume the original close-ACK budget.
        self.deadline_s = ack_s + PINCH_CONFIRM_TIMEOUT_S
        before_s = closing.get("gripper_feedback_s", closing.get("gripper_opening_received_s"))
        after_s = reference.get("gripper_opening_received_s", reference.get("gripper_feedback_s"))
        # A turn can be seen before the next scheduled angle read. The cached
        # pre-close aperture must not count as evidence of contact or stability.
        self.waiting_for_opening = optical and after_s == before_s and self.opening == self.before
        latest = stop if optical else event["received_s"]
        if (type(before_s) not in (int, float) or type(after_s) not in (int, float)
                or not 0 < ack_s - before_s <= 0.3 or not 0 <= stop - after_s <= 0.3
                or (self.waiting_for_opening and event["status"] is not None)
                or (not self.waiting_for_opening and not ack_s < after_s <= latest)):
            raise ValueError("Tabletop pinch needs fresh F100 readings on both sides of the close acknowledgement")
        if not self.waiting_for_opening:
            self.check_travel(self.opening)

    def check_travel(self, opening):
        if type(opening) is not int or min(abs(opening - v) for v in self.contact_openings) > 1:
            raise ValueError("F100 opening outside the calibrated tabletop pinch")
        if abs(self.before - opening) > 1 and not (
            self.centered is True and opening < self.before <= CENTERED_CLOSE_OPENING_SDK
        ):
            raise ValueError(f"Unexpected F100 travel during final tabletop closure: {self.before} to {opening}")

    def check_height(self, row):
        if not abs(row["cube_position_m"][2] - self.table_center) <= 0.003:
            raise ValueError("Cube left the tabletop before pinch confirmation")

    def check_relative_pose(self, row):
        self.check_height(row)
        current = self.local_cube(row)
        motion = self.relative_motion(self.anchor_pose, current)
        previous = self.relative_motion(self.reference_pose, current)
        if max(motion["shift_mm"], previous["shift_mm"]) > self.MAX_SHIFT_MM:
            raise ValueError("Cube shifted relative to the gripper during tabletop pinch")
        within = motion["within_limits"] and (not self.check_reference_turn or previous["within_limits"])
        self.last_motion = dict(exposure_s=row["exposure_s"], reference_turn_deg=previous["turn_deg"], **motion)
        if not within and self.turn_trigger is None:
            if not self.centered:
                raise ValueError("Cube moved relative to the gripper")
            self.turn_trigger = self.last_motion
        if self.turn_trigger:
            center = centered_pinch(*current, Rotation.from_quat(row["cube_quaternion_xyzw"]))
            if center["max_midplane_error_mm"] > PINCH_MIDPLANE_LIMIT_MM:
                raise ValueError("Cube outside the calibrated 2.5 mm pinch midplane")
            within = within and center["passed"]
            self.last_motion.update(within_limits=within, centered=center["passed"])
        return within

    def observe_pose(self, row, new_image, stationary):
        within = self.check_relative_pose(row) if new_image else False
        if self.turn_trigger is None:
            return True
        # Only count distinct calibrated aperture replies after STOP. A moving
        # or empty response, or another tilt, breaks the streak without buying time.
        jaw_time = row["gripper_opening_received_s"]
        if row["sdk_opening"] not in self.contact_openings or row.get("gripper_status") != 2:
            self.first_contact_read = self.second_contact_read = None
        elif jaw_time > self.stopped_s:
            if self.first_contact_read is None:
                self.first_contact_read = jaw_time
            elif jaw_time > self.first_contact_read and self.second_contact_read is None:
                self.second_contact_read = jaw_time
        if not stationary or self.second_contact_read is None or not self.positives:
            self.stable_since = None
            self.frames.clear()
            return False
        if self.stable_since is None or self.joints[0][0] != self.stationary_start:
            self.stationary_start = self.joints[0][0]
            self.stable_since = max(self.joints[-1][0], self.second_contact_read, self.received)
            self.frames.clear()
        if not new_image or row["exposure_s"] <= self.stable_since:
            return False
        if not within:
            self.frames.clear()
            return False
        self.frames.append(self.last_motion)
        return (len(self.frames) >= self.REQUIRED_FRAMES
                and self.frames[-1]["exposure_s"] - self.frames[0]["exposure_s"] >= self.MIN_STABLE_VIEW_S)

    def report(self):
        evidence = super().report()
        if self.turn_trigger:
            evidence.update(turn_trigger=self.turn_trigger, last_motion=self.last_motion,
                            stable_since_s=self.stable_since, consecutive_frames=self.frames.copy())
        return evidence

    def update(self, row, now):
        if self.waiting_for_opening and self.state != "failed":
            try:
                if row["gripper_opening_received_s"] > self.ack_s:
                    self.check_travel(row["sdk_opening"])
                    self.opening = row["sdk_opening"]
                    self.opening_range = self.opening, self.opening
                    self.waiting_for_opening = False
                elif row.get("gripper_status") is not None or row["sdk_opening"] != self.before:
                    raise ValueError("Missing fresh F100 opening after the final pinch ACK")
            except (KeyError, TypeError, ValueError) as exc:
                self.state, self.reason = "failed", str(exc)
                return self.state
        super().update(row, now)
        # Moving (0) and empty (1) break the consecutive grip streak in the
        # base check. Neither allows motion nor restarts the deadline.
        if self.state != "failed" and row.get("gripper_status") == 3:
            self.state, self.reason = "failed", "F100 reported a dropped object during pinch confirmation"
        if self.state == "ready_for_revalidation" and row["sdk_opening"] not in self.contact_openings:
            self.state, self.reason = "failed", "F100 did not settle at the calibrated contact opening"
        return self.state


def wrist_joint_mapping(mapping, correction):
    """Use the fitted FK offset with its source SDK convention, in both directions."""
    if correction is None:
        return mapping
    signs, zero = (np.asarray(mapping[key]) for key in ("joint_sign", "joint_zero_deg"))
    offset = np.asarray(correction["model_add_deg"], dtype=float)
    if (
        signs.shape != (6,)
        or not np.all(np.abs(signs) == 1)
        or not np.array_equal(signs, correction["source_joint_sign"])
        or zero.shape != (6,)
        or not np.array_equal(zero, correction["source_joint_zero_deg"])
        or offset.shape != (6,)
        or not np.isfinite(offset).all()
    ):
        raise ValueError("Wrist FK correction conflicts with the source SDK joint mapping")
    return dict(mapping, joint_zero_deg=(zero - signs * offset).tolist())


def loaded_drive_sdk(grasp):
    if not grasp or not grasp.get("initial_frame_source"):
        return None
    run = json.loads(Path(grasp["initial_frame_source"]).read_text())
    writes = [w for w in run["writes"] if w.get("opening") is not None]
    if (
        run["kind"] != "wrist_execute"
        or run["policy_sha256"] != grasp["policy_sha256"]
        or run["camera_serial"] != grasp["camera_serial"]
        or not run["stop"]["post_stop_stationary"]
        or not writes
        or writes[-1].get("gripper_acknowledged") is not True
        or type(writes[-1]["opening"]) is not int
    ):
        raise ValueError("Loaded F100 target lacks a confirmed last hardware write")
    return writes[-1]["opening"]


class WristJawPreview:
    """Bounded SDK to simulated F100 feedback, for camera previews and simulation replay."""

    def __init__(self, data, contract, camera_serial, cube_side_m, *, tabletop_pinch=False, policy_contract=None,
                 after_observation_return=False):
        if (
            not isinstance(data, dict)
            or data.get("kind") != "wrist_jaw_preview"
            or not camera_serial
            or data.get("camera_serial") != camera_serial
            or data.get("policy_sha256") != contract["policy_sha256"]
            or data.get("cube_side_m") != cube_side_m
            or data.get("feedback_steps") != contract["gripper_feedback_steps"]
        ):
            raise ValueError("Jaw preview belongs to a different camera, model, feedback resolution or cube")
        self.steps = data["feedback_steps"]
        self.pinch_rad = data.get("pinch_rad")
        self.sdk = np.asarray(data.get("sdk"))
        self.bins = np.asarray(data.get("policy_step"))
        if (
            type(self.steps) is not int
            or not 2 <= self.steps <= 100
            or type(self.pinch_rad) not in (int, float)
            or not -math.pi <= self.pinch_rad <= 0
            or self.sdk.ndim != 1
            or self.sdk.size < 2
            or self.bins.shape != self.sdk.shape
            or self.sdk.dtype.kind != "i"
            or self.bins.dtype.kind != "i"
            or not np.all(np.diff(self.sdk) > 0)
            or not np.all(np.diff(self.bins) > 0)
            or not 0 <= self.sdk[0] < self.sdk[-1] <= 100
            or not 0 <= self.bins[0] < self.bins[-1] <= self.steps
        ):
            raise ValueError("Expected increasing SDK and policy opening samples")
        self.motor_sdk = np.full(self.sdk.shape, np.nan)
        self.motor_steps = self.bins.copy()
        free_curve = "free_motor_samples" in data
        if free_curve and "motor_samples" in data:
            raise ValueError("Choose either free-stroke drive samples or the legacy motor preview")
        samples = data.get("free_motor_samples" if free_curve else "motor_samples", [])
        if not isinstance(samples, list):
            raise ValueError("Expected a list of measured F100 commands")
        if free_curve and len(samples) < 2:
            raise ValueError("A free-stroke drive curve requires at least two measured commands")
        if samples:
            settings = data.get("motor_settings")
            if not isinstance(settings, dict) or any(
                type(settings.get(k)) is not int or not 1 <= settings[k] <= 100 for k in ("speed", "torque")
            ):
                raise ValueError("Motor previews require the measured speed and torque settings")
        for sample in samples:
            if not isinstance(sample, dict):
                raise ValueError("Invalid F100 command sample")
            values, command = sample.get("feedback_sdk"), sample.get("command_sdk")
            if (
                not isinstance(values, list)
                or len(values) < 3
                or any(type(v) is not int or not 0 <= v <= 100 for v in values)
                or max(values) - min(values) > 1
                or type(command) is not int
                or not 0 <= command <= 100
            ):
                raise ValueError("F100 command requires settled SDK feedback")
            index = np.flatnonzero(self.sdk == np.median(values))
            if len(index) != 1:
                raise ValueError("Measured F100 feedback differs from optical opening samples")
            i = int(index[0])
            status = sample.get("grip_status")
            expected_status = 2 if not free_curve and i == 0 else 1
            if np.isfinite(self.motor_sdk[i]) or type(status) is not int or status != expected_status:
                raise ValueError("Unexpected grasp status or duplicate F100 motor sample")
            if free_curve:
                step = sample.get("drive_step")
                if type(step) is not int or not 0 <= step <= self.steps:
                    raise ValueError("Invalid simulated free-stroke drive step")
                self.motor_steps[i] = step
            self.motor_sdk[i] = command
        known = np.isfinite(self.motor_sdk)
        if free_curve:
            # Contact observations do not define additional motor setpoints.
            self.motor_steps, self.motor_sdk = self.motor_steps[known], self.motor_sdk[known]
        self._at_observation_opening = after_observation_return
        self._last_open_sample_s = None
        if after_observation_return and not (
            free_curve and known[-1] and self.sdk[-1] == OBSERVATION_OPEN_FEEDBACK
            and self.motor_sdk[-1] == OBSERVATION_OPEN_COMMAND
        ):
            raise ValueError("Observation return requires the measured F100 command 87 / feedback 88 endpoint")
        if not np.all(np.diff(self.motor_steps) > 0) or not np.all(
            np.diff(self.motor_sdk[~np.isnan(self.motor_sdk)]) > 0
        ):
            raise ValueError("Measured F100 commands must increase with aperture")
        self.free_drive_steps = None
        if free_curve:
            # Replay the integer SDK write and its inverse along the same unloaded motor curve.
            commands = np.rint(np.interp(np.arange(self.steps + 1), self.motor_steps, self.motor_sdk))
            self.free_drive_steps = np.interp(commands, self.motor_sdk, self.motor_steps)
        self.contact_steps = None
        self.contact_command_sdk = None
        if tabletop_pinch:
            contact = data.get("source", {}).get("loaded_30mm", {})
            values, cmd = contact.get("feedback_sdk"), contact.get("command_sdk")
            if (
                not free_curve
                or cube_side_m != 0.030
                or contact.get("grip_status") != 2
                or type(cmd) is not int
                or not isinstance(values, list)
                or len(values) < 3
                or any(type(v) is not int or not self.sdk[0] <= v <= self.sdk[-1] for v in values)
                or max(values) - min(values) > 1
                or cmd not in self.motor_sdk
            ):
                raise ValueError("Tabletop pinch requires a settled 30 mm contact and measured free motor command")
            stopped = self.target_step(self.opening(float(np.median(values))))
            drive = int(self.motor_steps[np.flatnonzero(self.motor_sdk == cmd)[0]])
            if drive >= stopped:
                raise ValueError("Loaded contact must stop the fingers before the free motor target")
            self.contact_steps = (drive, stopped)
            self.contact_command_sdk = cmd
        grasp = (policy_contract or contract).get("wrist_grasp_finetune", {})
        self.native_closing = grasp.get("native_f100_closing", False)
        if (type(self.native_closing) is not bool and self.native_closing != "measured_feedback") or (
            self.native_closing and self.contact_steps is None
        ):
            raise ValueError("Native F100 closing requires the measured free-stroke and loaded pinch curves")
        self.center_pinch = grasp.get("center_pinch", False)
        if type(self.center_pinch) is not bool or (self.center_pinch and not (
            self.native_closing == "measured_feedback"
            and self.contact_steps == (2, 5) and self.contact_command_sdk == 25
            and self.steps == 70 and self.target_step(self.opening(CENTERED_CLOSE_OPENING_SDK)) == 7
            and "face_pitch_deg" in grasp.get("table_reference", {})
        )):
            raise ValueError("Centered closure needs the face-aligned policy and calibrated 30 mm pinch")
        if self.native_closing:
            self.step_to_sdk = torch.from_numpy(np.interp(np.arange(self.steps + 1), self.motor_steps, self.motor_sdk))
            self.sdk_to_step = torch.from_numpy(np.interp(np.arange(101), self.motor_sdk, self.motor_steps))
        if self.native_closing == "measured_feedback":
            # Predict the integer readback on the same grid used by opening(), including its contact knot.
            commands = np.arange(int(self.motor_sdk[0]), int(self.motor_sdk[-1]) + 1)
            feedback = np.rint(np.interp(commands, self.motor_sdk, self.sdk[known]))
            feedback_steps = np.rint(np.interp(feedback, self.sdk, self.bins))
            last = np.searchsorted(feedback_steps, np.arange(self.steps + 1), side="right") - 1
            self.last_command_at_step = torch.from_numpy(commands[last.clip(min=0)])
            # Simulation measures a physical finger step. Convert the free stroke through
            # the SDK sensor scale before using it as policy feedback (drive 6 -> SDK 30 -> step 7).
            grid = np.arange(self.steps + 1)
            free = (self.motor_steps[0] <= grid) & (grid <= self.motor_steps[-1])
            sdk = np.rint(np.interp(grid[free], self.motor_steps, self.sdk[known]))
            grid[free] = np.rint(np.interp(sdk, self.sdk, self.bins)).astype(int)
            self.sim_free_feedback_steps = torch.from_numpy(grid)

    def drive_step(self, requested, measured):
        """At the final closing aperture use the confirmed loaded target; let opening follow the free curve."""
        if self.contact_steps is None:
            return requested
        drive, stopped = self.contact_steps
        use_contact = (requested >= drive) & (requested <= stopped) & (requested <= measured)
        return torch.where(use_contact, drive, requested)

    def native_drive(self, target, measured):
        """Round free closing once on the motor grid. Keep the calibrated contact and opening commands."""
        self.step_to_sdk = self.step_to_sdk.to(target.device)
        self.sdk_to_step = self.sdk_to_step.to(target.device)
        raw = target * self.steps
        step = raw.round()
        free_closing = (
            (target < measured)
            & (step > self.contact_steps[1])
            & (raw >= int(self.motor_steps[0]))
            & (raw <= int(self.motor_steps[-1]))
        )
        selected = torch.where(free_closing, raw, self.drive_step(step, (measured * self.steps).round()))
        lower = selected.floor().long()
        upper = (lower + 1).clamp_max(self.steps)
        interpolated = torch.lerp(self.step_to_sdk[lower], self.step_to_sdk[upper], (selected - lower).double())
        command = interpolated.round().long()
        if self.native_closing == "measured_feedback":
            self.last_command_at_step = self.last_command_at_step.to(target.device)
            advancing = free_closing & (step < (measured * self.steps).round())
            command = torch.where(advancing, command.minimum(self.last_command_at_step[step.long()]), command)
            if self.center_pinch:
                # With full pad contact, feedback can stay at 7 even after requesting
                # 5.6 -> 6 (SDK 29). Only the final full closing action at this bin
                # selects the calibrated motor target. Never convert feedback to "held".
                final_close = (measured * self.steps - 7).abs() < 1e-5
                final_close &= (step == 6) & (raw <= 5.6 + 1e-5)
                command = torch.where(final_close, self.contact_command_sdk, command)
        return command, self.sdk_to_step[command].to(target.dtype)

    def motor_target(self, target, measured):
        step = self.target_step(target)
        if self.native_closing:
            if not self.motor_steps[0] <= step <= self.motor_steps[-1]:
                return None, None
            command, drive = self.native_drive(torch.tensor(target, dtype=torch.float32), torch.tensor(measured))
            return int(command), float(drive)
        selected = int(self.drive_step(torch.tensor(step), self.target_step(measured)))
        drive = self.free_drive_steps[selected] if self.free_drive_steps is not None else selected
        return self.motor_command_preview(selected / self.steps), drive

    def opening(self, sdk):
        if type(sdk) not in (int, float) or not self.sdk[0] <= sdk <= self.sdk[-1]:
            raise ValueError(f"F100 feedback {sdk!r} outside jaw preview samples")
        return float(np.rint(np.interp(sdk, self.sdk, self.bins)) / self.steps)

    def begin_closing(self, last_open_sample_s):
        # The controller can reuse the last open sample until the next F100 poll.
        if self._at_observation_opening and self._last_open_sample_s is None:
            self._last_open_sample_s = last_open_sample_s

    def measured_opening(self, sdk, received_s=None):
        """Only the empty observation can saturate at the calibrated upper endpoint."""
        if self._last_open_sample_s is not None and received_s != self._last_open_sample_s:
            self._at_observation_opening = False
        if self._at_observation_opening and is_observation_opening(sdk):
            return self.opening(min(sdk, OBSERVATION_OPEN_FEEDBACK))
        opening = self.opening(sdk)
        self._at_observation_opening = False
        return opening

    def target_step(self, opening):
        if not math.isfinite(opening) or not 0 <= opening <= 1:
            raise ValueError("Invalid normalized F100 target")
        # Match SampledGripperAction's float32 multiply before ties-to-even rounding.
        return int(torch.round(torch.tensor(opening, dtype=torch.float32) * self.steps))

    def equivalent_sdk_feedback(self, opening):
        """SDK reading at the requested aperture. A loaded motor can need a different command."""
        step = self.target_step(opening)
        if not self.bins[0] <= step <= self.bins[-1]:
            return None
        return round(float(np.interp(step, self.bins, self.sdk)))

    def motor_command_preview(self, opening):
        """Interpolate measured motor targets within their calibrated range."""
        step = self.target_step(opening)
        if not self.motor_steps[0] <= step <= self.motor_steps[-1]:
            return None
        command = np.interp(step, self.motor_steps, self.motor_sdk)
        return round(float(command)) if np.isfinite(command) else None


def transform(rotation, translation):
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = np.asarray(translation).reshape(3)
    return pose


def joints_at_exposure(history, stamp, *, return_bracket=False):
    """Interpolate adjacent timestamped SDK joint readings in degrees at image exposure."""
    for (before, q0), (after, q1) in pairwise(history):
        if before <= stamp <= after and 0 < after - before <= 0.1:
            if np.max(np.abs(q1 - q0)) > math.degrees(0.75) * (after - before) + 0.05:
                raise ValueError("Excessive motion between joint samples")
            q = q0 + (q1 - q0) * ((stamp - before) / (after - before))
            if return_bracket:
                return q, after - before, (before, after), (q0, q1)
            return q, after - before
    raise ValueError("No fresh joint samples bracketing RGB exposure")


def cube_velocity(history, stamp, position, window_s):
    """Fit a base-frame velocity to distinct accepted exposures within a bounded time window."""
    if history and stamp < history[-1][0]:
        history.clear()
    while history and stamp - history[0][0] > window_s:
        history.popleft()
    if not history or stamp != history[-1][0]:
        history.append((stamp, position.copy()))
    if len(history) < 3:
        return None
    elapsed = np.array([t - stamp for t, _ in history])
    elapsed -= elapsed.mean()
    return elapsed @ np.stack([xyz for _, xyz in history]) / (elapsed @ elapsed)


def nominal_mount_camera():
    """Design pose of the RGB lens on the 11° CameraBracket.step, in F100 coordinates."""
    tilt = cv2.Rodrigues(np.array([0.0, math.radians(-11), 0.0]))[0]
    # The CAD clearance projection uses -Y for image right and -Z for image down.
    optical = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    lens_m = np.array([0.029, -0.03368924, -0.046]) + tilt @ [0.02075, 0.0325, 0.0]
    return transform(tilt @ optical, lens_m)


def fit_hand_eye(base_mount, camera_tag):
    """Estimate mount-from-camera from static views of one fixed tag (OpenCV PARK)."""
    if len(base_mount) != len(camera_tag) or len(base_mount) < 3:
        raise ValueError("Need at least three paired poses")
    first = base_mount[0][:3, :3]
    turns = np.stack([cv2.Rodrigues(first.T @ p[:3, :3])[0].ravel() for p in base_mount[1:]])
    if np.linalg.svd(turns, compute_uv=False)[1] < math.radians(8):
        raise ValueError("Need distinct wrist rotations around at least two axes")
    rotation, position = cv2.calibrateHandEye(
        [p[:3, :3] for p in base_mount],
        [p[:3, 3] for p in base_mount],
        [p[:3, :3] for p in camera_tag],
        [p[:3, 3] for p in camera_tag],
        method=cv2.CALIB_HAND_EYE_PARK,
    )
    if not np.isfinite(position).all() or not np.isclose(np.linalg.det(rotation), 1.0):
        raise ValueError("Degenerate hand-eye fit")
    return transform(rotation, position)


class _InconsistentJunctions(ValueError):
    """The decoded tag has visible junctions but no consistent interior grid."""


def _id3_features(gray, detected, *, denoise=False):
    """Match the junctions of an already decoded 4x4_50 ID 3 to the current exposure."""
    # Grid coordinates include the tag's one-cell black border. Only two-dimensional corners contribute.
    grid = np.float32(
        [(1, 1), (2, 1), (4, 1), (5, 1), (1, 3), (2, 3), (3, 3), (4, 3), (5, 3), (3, 4), (4, 4), (2, 5), (4, 5)]
    )
    outline = np.float32([(0, 0), (6, 0), (6, 6), (0, 6)])
    detected = np.asarray(detected, np.float32).reshape(4, 2)
    cell = np.linalg.norm(detected - np.roll(detected, 1, axis=0), axis=1).min() / 6
    if cell < 8:
        raise ValueError("Marker too small for independent inner-corner refinement")
    warp = cv2.getPerspectiveTransform(outline, detected)
    seeds = cv2.perspectiveTransform(grid[None], warp)[0]
    window = min(14, int(cell * 0.45))
    height, width = gray.shape
    if not ((seeds >= window + 1) & (seeds < [width - window - 1, height - window - 1])).all():
        raise ValueError("Clipped inner marker features")
    # On the second fit, suppress pixel noise in this exposure's subpixel gradients.
    # Keep the contrast test below on raw pixels and the original detected border.
    image, origin = gray, np.zeros(2, np.float32)
    if denoise:
        patch, origin = _marker_patch(gray, detected)
        image = cv2.GaussianBlur(patch, (3, 3), 0)
    measured = cv2.cornerSubPix(
        image, seeds - origin, (window, window), (-1, -1), (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.02)
    ) + origin
    # A blank patch can return its input seed unchanged. Require a visible junction in both directions.
    x, y = np.rint(measured).astype(int).T
    if x.min() < 0 or y.min() < 0 or x.max() >= width or y.max() >= height:
        raise ValueError("Refined marker junction outside image")
    left, top = max(0, x.min() - window), max(0, y.min() - window)
    patch = gray[top : y.max() + window + 1, left : x.max() + window + 1]
    strength = cv2.cornerMinEigenVal(patch, 5)[y - top, x - left]
    valid = (strength > 0.00008) & (np.linalg.norm(measured - seeds, axis=1) < 0.47 * cell)
    if valid.sum() < 9:
        raise ValueError("Insufficient visible inner marker features")
    warp, mask = cv2.findHomography(grid[valid], measured[valid], cv2.RANSAC, 1.3)
    if warp is None or mask.sum() < 9:
        raise _InconsistentJunctions("Inconsistent inner marker geometry")
    interior = np.flatnonzero(valid)[mask.ravel().astype(bool)]
    projected = cv2.perspectiveTransform(outline[None], warp)[0]
    deviations = np.linalg.norm(projected - detected, axis=1)
    return grid[interior], measured[interior], outline, projected, deviations, cell


def _consistent_outline(deviations, cell):
    outer = deviations <= 3
    if outer.sum() < 3 or deviations.max() > 0.7 * cell:
        raise ValueError("Interior disagrees with decoded marker outline")
    return outer


def _refined_outline(grid, measured, outline, detected, deviations, cell):
    outer = _consistent_outline(deviations, cell)
    warp, _ = cv2.findHomography(np.vstack((grid, outline[outer])), np.vstack((measured, detected[outer])))
    return cv2.perspectiveTransform(outline[None], warp)[0]


def refine_id3_corners(gray, detected):
    """Recover the outline when three detected corners agree with the printed interior."""
    grid, measured, outline, _, deviations, cell = _id3_features(gray, detected)
    return _refined_outline(grid, measured, outline, detected, deviations, cell)


def marker_pose(pixels, marker_m, k, distortion, depth_pixels, depths, *, grid=None):
    """Choose the RGB planar pose whose depth gradient matches the measured tag surface."""
    depths = np.asarray(depths, dtype=float)
    if len(depths) == 0 or not np.all(np.isfinite(depths) & (depths > 0)) or not 0 < marker_m < math.inf:
        raise ValueError("Missing depth or invalid marker size")
    xy = cv2.undistortPoints(np.asarray(depth_pixels, dtype=float), k, distortion).reshape(-1, 2)
    if len(xy) != len(depths):
        raise ValueError("Expected one depth per sampled pixel")
    rays = np.column_stack((xy, np.ones(len(xy))))
    depth_m = np.median(depths)
    if grid is None:
        corners = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], dtype=np.float64) * (marker_m / 2)
        method = cv2.SOLVEPNP_IPPE_SQUARE
    else:
        corners = np.column_stack(((grid - [3, 3]) * [marker_m / 6, -marker_m / 6], np.zeros(len(grid))))
        method = cv2.SOLVEPNP_IPPE
    uv = np.asarray(pixels, np.float64).reshape(len(corners), 2)
    _, rotations, translations, _ = cv2.solvePnPGeneric(corners, uv, k, distortion, flags=method)
    candidates = []
    for rotation, translation in zip(rotations, translations, strict=True):
        pose = transform(cv2.Rodrigues(rotation)[0], translation)
        xyz = corners @ pose[:3, :3].T + pose[:3, 3]
        if not ((xyz[:, 2] > 0).all() and pose[2, 2] < 0 and abs(pose[2, 3] - depth_m) <= 0.012):
            continue
        normal = pose[:3, 2]
        denominators = rays @ normal
        if np.any(denominators >= -1e-6):
            continue
        rgb_offset = pose[:3, 3] @ normal
        errors = rgb_offset / denominators - depths
        # A common depth offset does not distinguish the two possible plane tilts.
        residual = float(np.median(np.abs(errors - np.median(errors))))
        # Intersect the RGB centre ray with the plane located by stereo depth.
        pose[:3, 3] *= np.median(depths * denominators) / rgb_offset
        projected = cv2.projectPoints(corners, rotation, pose[:3, 3], k, distortion)[0].reshape(-1, 2)
        rms = float(np.sqrt(np.mean(np.sum((projected - uv) ** 2, axis=1))))
        if residual <= 0.001 and rms <= 1.5:
            candidates.append((pose, rms, residual))
    if not candidates:
        raise ValueError("Marker reprojection or independent depth check failed")
    return min(candidates, key=lambda candidate: (candidate[2], candidate[1]))


def _linear_outline(gray, detected, refiner, *, original_grid=False):
    """Re-measure blurred edges on the same exposure with an inverse sRGB curve."""
    patch, origin = _marker_patch(gray, detected)
    levels = np.arange(256) / 255
    curve = np.where(levels <= 0.04045, levels / 12.92, ((levels + 0.055) / 1.055) ** 2.4)
    patch = cv2.LUT(patch, np.rint(curve * 255).astype(np.uint8))
    if original_grid:
        patch = cv2.GaussianBlur(patch, (3, 3), 0)
    corners = top_marker_corners(patch, refiner)
    if np.linalg.norm(corners + origin - detected, axis=1).max() > 3:
        raise ValueError("Linear and original marker outlines disagree")
    # Require the measured interior grid as independent support for the new outline.
    if original_grid:
        # Linearization recovers the edge but can erase low-contrast interior junctions.
        _, _, _, _, deviations, cell = _id3_features(gray, corners + origin, denoise=True)
    else:
        _, _, _, _, deviations, cell = _id3_features(patch, corners)
    _consistent_outline(deviations, cell)
    return corners + origin


def rgbd_id3_pose(
    gray, detected, depth_image, depth_units, k, distortion, *, refiner=None, denoise_refit=False,
    fine_depth=False, linear_stereo=True, robust_plane=True,
):
    """Prefer a depth-supported orientation when the 22 mm tag is nearly front-facing."""
    try:
        result = _checked_id3_pose(gray, detected, depth_image, depth_units, k, distortion, refiner, denoise_refit)
    except ValueError:
        if not (fine_depth and linear_stereo and refiner is not None):
            raise
        return _linear_stereo_pose(gray, detected, depth_image, depth_units, k, distortion, refiner, robust_plane)
    if not fine_depth:
        return result
    candidate = _stereo_outline_pose(result, gray, detected, depth_image, depth_units, k, distortion, robust_plane)
    if candidate is not result or not linear_stereo or refiner is None:
        return candidate
    # A valid IPPE pose can still have ambiguous tilt. Keep it only if the same
    # exposure cannot supply a better independently checked plane.
    try:
        alternative = _linear_stereo_pose(
            gray, detected, depth_image, depth_units, k, distortion, refiner, robust_plane
        )
    except ValueError:
        return result
    # Both candidates passed the same metric limits. Sub-quantum changes in
    # median depth alone cannot reliably discriminate two nearly frontal poses.
    return min((result, alternative), key=lambda value: math.hypot(value[1] / 1.5, value[2] / 0.001))


def _linear_stereo_pose(gray, detected, depth_image, depth_units, k, distortion, refiner, robust_plane=True):
    uv = _linear_outline(gray, detected, refiner, original_grid=True)
    xy, depths = tag_depth_samples(depth_image, uv, depth_units)
    pose = marker_pose(uv, 0.022, k, distortion, xy, depths)
    measured = (*pose, uv, depths, "linear_outline")
    candidate = _stereo_normal_pose(measured, depth_image, depth_units, k, distortion, robust_plane)
    if candidate is None or candidate is measured:
        raise ValueError("Linear outline lacks independent stereo support")
    return candidate


def _stereo_outline_pose(result, gray, detected, depth_image, depth_units, k, distortion, robust_plane=True):
    if result[-1] in ("outline", "refined_outline"):
        candidate = _stereo_normal_pose(result, depth_image, depth_units, k, distortion, robust_plane)
        if candidate is not None:
            return candidate
        # The stereo plane fits the range better but the RGB outline disagrees.
        # Re-measure the outline from this exposure's independently decoded interior.
        try:
            grid, measured, outline, _, deviations, cell = _id3_features(gray, detected, denoise=True)
            uv = _refined_outline(grid, measured, outline, detected, deviations, cell)
            _, depths = tag_depth_samples(depth_image, uv, depth_units)
        except ValueError:
            return result
        refined = (*result[:3], uv, depths, "refined_outline")
        candidate = _stereo_normal_pose(refined, depth_image, depth_units, k, distortion, robust_plane)
        # A rejected alternative cannot invalidate this frame's checked pose.
        # Never pair its transform with the corners from the second fit.
        return result if candidate is None or candidate is refined else candidate
    return result


def _stereo_normal_pose(result, depth_image, depth_units, k, distortion, robust_plane=True):
    """Resolve near-frontal tilt from the same frame. Reserve alternate samples for a depth check."""
    _, _, original_residual, uv, depths, method = result
    if not abs(depth_units - 0.0001) < 1e-9 or len(depths) < 96:
        return result
    xy, _ = tag_depth_samples(depth_image, uv, depth_units)
    rays = np.column_stack((cv2.undistortPoints(xy.astype(float), k, distortion).reshape(-1, 2), np.ones(len(xy))))
    xyz = rays[::2] * depths[::2, None]
    if robust_plane:
        # The central half of a 22 mm tag spans only 15.6 mm diagonally.
        # Background pixels can dominate PCA. Keep the independent check below intact.
        fit = np.abs(xyz[:, 2] - np.median(xyz[:, 2])) <= 0.022
        if fit.sum() < max(48, 0.95 * len(xyz)):
            raise ValueError("Too many inconsistent depth samples on the tag")
        xyz = xyz[fit]
    centered = xyz - xyz.mean(axis=0)
    variance, axes = np.linalg.eigh(centered.T @ centered / len(xyz))
    if variance[1] < 1e-6:
        return result
    normal = axes[:, 0]
    if normal[2] > 0:
        normal = -normal
    offset = np.median(xyz @ normal)
    corners = np.column_stack((cv2.undistortPoints(uv.astype(float), k, distortion).reshape(4, 2), np.ones(4)))
    if offset >= 0 or np.any(corners @ normal >= -1e-6) or np.any(rays @ normal >= -1e-6):
        return result
    errors = np.abs(offset / (rays @ normal) - depths)
    residual = float(max(np.median(errors), np.median(errors[1::2])))
    if not (residual < original_residual and np.percentile(errors[1::2], 95) <= 0.001):
        return result
    # Intersect the four RGB rays with the plane and use both pairs of opposite edges for yaw.
    a, b, c, d = corners * (offset / (corners @ normal))[:, None]
    x = (b - a + c - d) + np.cross(a + b - c - d, normal)
    if np.linalg.norm(x) < 1e-6:
        return result
    x /= np.linalg.norm(x)
    rotation = np.column_stack((x, np.cross(normal, x), normal))
    translation = (a + b + c + d) / 4
    square = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]]) * 0.011
    if np.any((square @ rotation.T + translation)[:, 2] <= 0):
        return result
    predicted = cv2.projectPoints(square, cv2.Rodrigues(rotation)[0], translation, k, distortion)[0][:, 0]
    rms = float(np.sqrt(np.mean(np.sum((predicted - uv) ** 2, axis=1))))
    # As in marker_pose, rank poses meeting the same pixel limit by depth agreement.
    if not rms <= 1.5:
        return None
    return transform(rotation, translation), rms, residual, uv, depths, "stereo_" + method


def _checked_id3_pose(gray, detected, depth_image, depth_units, k, distortion, refiner, denoise_refit):
    uv = detected
    xy, depths = tag_depth_samples(depth_image, uv, depth_units)
    try:
        pose = marker_pose(uv, 0.022, k, distortion, xy, depths)
        return *pose, uv, depths, "outline"
    except ValueError:
        pass
    try:
        features = _id3_features(gray, detected)
    except _InconsistentJunctions:
        if refiner is None:
            raise
        uv = _linear_outline(gray, detected, refiner)
        xy, depths = tag_depth_samples(depth_image, uv, depth_units)
        pose = marker_pose(uv, 0.022, k, distortion, xy, depths)
        return *pose, uv, depths, "linear_outline"
    try:
        return _rgbd_from_junctions(features, detected, depth_image, depth_units, k, distortion)
    except ValueError:
        # A partly hidden border biases the first search windows. Recenter them on this frame's measured grid.
        features = _id3_features(gray, features[3], denoise=denoise_refit)
        try:
            return _rgbd_from_junctions(features, detected, depth_image, depth_units, k, distortion)
        except ValueError:
            return _depth_refit(features, detected, depth_image, depth_units, k, distortion)


def _depth_refit(features, detected, depth_image, units, k, distortion):
    """Refit the tag tilt and image position while fixing its plane range from stereo."""
    grid, measured, outline, projected, _, _ = features
    outer = np.linalg.norm(projected - detected, axis=1) <= 3
    withheld = (grid[:, 0] + grid[:, 1]) % 3 == 0
    if outer.sum() < 3 or withheld.sum() < 3 or (~withheld).sum() < 6:
        raise ValueError("Depth refit lacks independent marker features")
    coords = np.vstack((outline, grid))
    points = np.column_stack(((coords - [3, 3]) * [0.022 / 6, -0.022 / 6], np.zeros(len(coords))))
    pixels = np.vstack((detected, measured))
    fit = np.r_[outer, ~withheld]
    xy, depths = tag_depth_samples(depth_image, projected, units)
    rays = np.column_stack((cv2.undistortPoints(xy.astype(float), k, distortion).reshape(-1, 2), np.ones(len(xy))))
    _, rotations, translations, _ = cv2.solvePnPGeneric(
        points[fit], pixels[fit].astype(float), k, distortion, flags=cv2.SOLVEPNP_IPPE
    )
    seeds = []
    for r, t in zip(rotations, translations, strict=True):
        normal = cv2.Rodrigues(r)[0][:, 2]
        den = rays @ normal
        if normal[2] < 0 and np.all(den < -1e-6) and abs(t[2, 0] - np.median(depths)) <= 0.012:
            err = np.median(depths * den) / den - depths
            seeds.append((np.median(abs(err)), np.r_[r.ravel(), t[:2, 0]]))
    if not seeds:
        raise ValueError("Depth refit lacks a front-facing metric pose")
    # Estimate range across the patch. A small regular sample can overrepresent a single depth code.
    range_depth, range_rays = depths[::2], rays[::2]
    sample = slice(None, None, max(1, len(range_depth) // 48))
    fit_depth, fit_rays = range_depth[sample], range_rays[sample]
    # Give the measured outline and the more numerous interior points equal weight in the fit.
    outer_count = int(outer.sum())
    inner_count = int(fit.sum()) - outer_count
    counts = np.r_[np.full(outer_count, outer_count), np.full(inner_count, inner_count)]
    pixel_weights = np.sqrt(fit.sum() / (2 * counts))

    def plane(x):
        normal = cv2.Rodrigues(x[:3])[0][:, 2]
        offset = np.median(range_depth * (range_rays @ normal))
        t = np.r_[x[3:], (offset - x[3:] @ normal[:2]) / normal[2]]
        return normal, offset, t

    def errors(x):
        normal, offset, t = plane(x)
        prediction = cv2.projectPoints(points[fit], x[:3], t, k, distortion)[0][:, 0]
        dz = offset / (fit_rays @ normal) - fit_depth
        rgb = (prediction - pixels[fit]) * pixel_weights[:, None]
        return np.r_[rgb.ravel() / 1.5, dz / 0.001 * math.sqrt(fit.sum() / len(dz))]

    x = least_squares(errors, min(seeds, key=lambda item: item[0])[1], max_nfev=10).x
    normal, offset, t = plane(x)
    uv = cv2.projectPoints(points, x[:3], t, k, distortion)[0][:, 0]
    distances = np.linalg.norm(uv - pixels, axis=1)
    rms = max(float(np.sqrt(np.mean(distances[idx] ** 2))) for idx in (np.flatnonzero(fit), np.flatnonzero(outer)))
    errors_m = abs(offset / (rays @ normal) - depths)
    residual = float(max(np.median(errors_m), np.median(errors_m[1::2])))
    rotation = cv2.Rodrigues(x[:3])[0]
    if not (
        np.all((points @ rotation.T + t)[:, 2] > 0)
        and np.all(rays @ normal < -1e-6)
        and rms <= 1.5
        and residual <= 0.001
        and distances[4:][withheld].max() <= 1.5
    ):
        raise ValueError("Joint fit failed independent RGB-D pose checks")
    return transform(rotation, t), rms, residual, uv[:4].astype(np.float32), depths, "depth_refit"


def _rgbd_from_junctions(features, detected, depth_image, depth_units, k, distortion):
    grid, measured, outline, projected, _, cell = features
    deviations = np.linalg.norm(projected - detected, axis=1)
    outer = deviations <= 3
    if outer.sum() >= 3:
        uv = _refined_outline(grid, measured, outline, detected, deviations, cell)
        xy, depths = tag_depth_samples(depth_image, uv, depth_units)
        pose = marker_pose(uv, 0.022, k, distortion, xy, depths)
        return *pose, uv, depths, "refined_outline"
    if outer.sum() != 2 or np.any(np.ptp(grid, axis=0) < [3, 4]):
        raise ValueError("Insufficient visible geometry for interior RGB-D pose")
    # Fit measured junctions directly. The two surviving outer corners are independent checks.
    xy, depths = tag_depth_samples(depth_image, detected, depth_units)
    # Reserve junctions across the decoded pattern for an out-of-fit reprojection check.
    withheld = (grid[:, 0] + grid[:, 1]) % 3 == 0
    if withheld.sum() < 3 or (~withheld).sum() < 6:
        raise ValueError("Insufficient independent junctions for RGB-D pose")
    tag, rms, residual = marker_pose(measured[~withheld], 0.022, k, distortion, xy, depths, grid=grid[~withheld])
    reserved = np.column_stack(((grid[withheld] - [3, 3]) * [0.022 / 6, -0.022 / 6], np.zeros(withheld.sum())))
    rv = cv2.Rodrigues(tag[:3, :3])[0]
    predicted = cv2.projectPoints(reserved, rv, tag[:3, 3], k, distortion)[0].reshape(-1, 2)
    if np.max(np.linalg.norm(predicted - measured[withheld], axis=1)) > 1.5:
        raise ValueError("Depth-scaled pose disagrees with withheld marker junctions")
    corners = np.column_stack(((outline - [3, 3]) * [0.022 / 6, -0.022 / 6], np.zeros(4)))
    uv = cv2.projectPoints(corners, rv, tag[:3, 3], k, distortion)[0].reshape(4, 2)
    if np.max(np.linalg.norm(uv[outer] - detected[outer], axis=1)) > 3.0:
        raise ValueError("Depth-scaled pose disagrees with visible outer corners")
    return tag, rms, residual, uv.astype(np.float32), depths, "interior_rgbd"


def tag_depth_samples(image, corners, units):
    """Subsample aligned depth pixels inside the central half of the printed tag."""
    center = corners.mean(axis=0)
    polygon = np.rint(center + 0.5 * (corners - center)).astype(np.int32)
    x, y, w, h = cv2.boundingRect(polygon)
    if x < 0 or y < 0 or x + w > image.shape[1] or y + h > image.shape[0]:
        raise ValueError("Clipped marker depth region")
    mask = cv2.fillConvexPoly(np.zeros((h, w), dtype=np.uint8), polygon - [x, y], 1)
    patch = image[y : y + h, x : x + w]
    valid = (patch > 0) & mask.astype(bool)
    if valid.sum() < max(15, mask.sum() / 2):
        raise ValueError("Insufficient aligned marker depth")
    v, u = np.nonzero(valid[::3, ::3])
    if len(u) < 15:
        raise ValueError("Insufficient distinct marker depth samples")
    v, u = v * 3, u * 3
    return np.column_stack((u + x, v + y)), patch[v, u] * units


def wrist_cube_pose(base_camera, camera_marker, *, cube_side_m):
    if not math.isfinite(cube_side_m) or cube_side_m <= 0:
        raise ValueError("Invalid cube side")
    # The trained tabletop cube starts at Rx(pi). Tag +Z points out of the top.
    marker_cube = transform(np.diag([1.0, -1.0, -1.0]), [0.0, 0.0, -cube_side_m / 2])
    return base_camera @ camera_marker @ marker_cube


def tabletop_lift_evidence(cube_pose, held, side_m, table_z):
    """Summarize sampled motion of the physical cube and consecutive bilateral holds."""
    xyz = np.asarray(cube_pose[:, :3], dtype=float)
    vertical_axes = Rotation.from_quat(cube_pose[:, 3:7]).as_matrix()[:, 2, :]
    corner_gap = xyz[:, 2] - 0.5 * side_m * np.abs(vertical_axes).sum(axis=1) - table_z
    clear = np.flatnonzero(corner_gap >= 0.001)
    first_clear = int(clear[0]) if len(clear) else None
    slide = np.linalg.norm(xyz[:, :2] - xyz[0, :2], axis=1)
    transitions = np.flatnonzero(np.diff(np.r_[False, np.asarray(held, dtype=bool), False]))
    first_hold = int(transitions[0]) if len(transitions) else None
    lift = None
    for start, end in transitions.reshape(-1, 2):
        sufficient_rise = np.flatnonzero(xyz[start:end, 2] - xyz[start, 2] >= 0.020)
        if len(sufficient_rise):
            at = start + sufficient_rise[0]
            drift = np.linalg.norm(xyz[start : at + 1, :2] - xyz[start, :2], axis=1)
            lift = dict(
                start_sample=int(start),
                reached_sample=int(at),
                rise_m=float(xyz[at, 2] - xyz[start, 2]),
                max_xy_from_grasp_m=float(drift.max()),
                lowest_corner_gap_at_20mm_m=float(corner_gap[at]),
            )
            break
    return dict(
        first_corner_clear_1mm_sample=first_clear,
        max_xy_before_corner_clear_1mm_m=float(slide[:first_clear].max(initial=0.0)),
        xy_at_first_corner_clear_1mm_m=float(slide[first_clear]) if first_clear is not None else None,
        first_held_sample=first_hold,
        first_held_segment_last_sample=int(transitions[1] - 1) if first_hold is not None else None,
        first_hold_reached_20mm=lift is not None and lift["start_sample"] == first_hold,
        first_continuous_lift_20mm=lift,
    )


def table_from_depth(image, units, corners, k, distortion, base_camera, tag_base):
    """Fit the dominant tabletop in a depth ring outside the cube. Distances are metres."""
    center = corners.mean(axis=0)
    edge_px = np.median(np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1))
    height, width = image.shape
    u, v = np.meshgrid(
        np.arange(max(0, int(center[0] - 2 * edge_px)), min(width, int(center[0] + 2 * edge_px)), 4),
        np.arange(max(0, int(center[1] - 2 * edge_px)), min(height, int(center[1] + 2 * edge_px)), 4),
    )
    depths = image[v, u] * units
    ring = np.hypot(u - center[0], v - center[1]) > edge_px * 1.1
    mask = (depths > 0) & ring
    if mask.sum() < max(100, 0.4 * ring.sum()):
        raise ValueError(f"Insufficient tabletop depth coverage ({int(mask.sum())}/{int(ring.sum())} samples)")
    uv = np.column_stack((u[mask], v[mask])).astype(float)
    xy = cv2.undistortPoints(uv, k, distortion).reshape(-1, 2)
    camera_xyz = np.column_stack((xy, np.ones(len(xy)))) * depths[mask, None]
    points = camera_xyz @ base_camera[:3, :3].T + base_camera[:3, 3]
    triples = points[np.random.default_rng(0).integers(len(points), size=(64, 3))]
    normals = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    valid = np.abs(normals[:, 2]) > math.cos(math.radians(25)) * lengths
    if not valid.any():
        raise ValueError("No near-horizontal plane in surrounding depth")
    normals = normals[valid] / lengths[valid, None]
    offsets = (normals * triples[valid, 0]).sum(axis=1)
    inliers = np.abs(points @ normals.T - offsets) < 0.0025
    selected = inliers[:, inliers.sum(axis=0).argmax()]
    if selected.mean() < 0.6:
        raise ValueError("Tabletop has insufficient depth support")
    sample = points[selected]
    mean = sample.mean(axis=0)
    normal = np.linalg.svd(sample - mean, full_matrices=False)[2][-1]
    normal *= 1 if normal[2] > 0 else -1
    above = float((tag_base - mean) @ normal)
    return dict(
        table_z_at_tag_m=float(tag_base[2] - above / normal[2]),
        tag_height_m=above,
        normal_base=normal.tolist(),
        tilt_deg=math.degrees(math.acos(np.clip(normal[2], -1, 1))),
        inliers=len(sample),
        points=len(points),
        ring_pixels=int(ring.sum()),
        rms_m=float(np.sqrt(np.mean(((sample - mean) @ normal) ** 2))),
    )


# Printed bracket edge reached row 172 in two 1280x720 captures on this wrist.
WRIST_BRACKET_CLEAR_ROW = 180


def project_top_marker(base_camera, base_cube, cube_side, marker_side, k, resolution, *, min_row=0):
    """Geometric RGB visibility of a centered top tag. Does not model occlusion or stereo depth."""
    camera_cube = np.linalg.solve(base_camera, base_cube)
    half = marker_side / 2
    corners = np.array([[x, y, -cube_side / 2, 1.0] for x in (-half, half) for y in (-half, half)]).T
    xyz = (camera_cube @ corners)[:, :3, :]
    center = xyz.mean(axis=2)
    facing = (camera_cube[:, :3, 2] * center).sum(axis=1) > 0
    pixels = k @ xyz
    uv = pixels[:, :2] / np.maximum(pixels[:, 2:3], 1e-9)
    inside = ((uv >= 0) & (uv < np.asarray(resolution)[None, :, None])).all(axis=(1, 2))
    return facing & (xyz[:, 2, :] > 0).all(axis=1) & inside & (uv[:, 1] >= min_row).all(axis=1), center[:, 2]


def calibrated_wrist_frame(policy, camera_serial):
    binding = policy.contract.get("wrist_grasp_finetune", {}).get("fixed_observation_frame")
    frame = getattr(policy.model, "wrist_observation_frame", None)
    if binding is None and frame is None:
        return None
    if not binding or frame is None:
        raise ValueError("Wrist frame binding missing from policy or contract")
    yaw, edge, serial, digest = frame()
    fields = ("yaw_rad", "edge_rad", "camera_serial", "source_capture_sha256")
    if (
        serial != camera_serial
        or (yaw, edge, serial, digest) != tuple(binding.get(key) for key in fields)
        or not math.isfinite(yaw)
        or not math.isfinite(edge)
        or not math.isclose(edge / (math.pi / 2), round(edge / (math.pi / 2)), abs_tol=1e-8)
    ):
        raise ValueError("Wrist policy frame conflicts with the calibration or camera")
    return yaw, edge


def tabletop_frame(position, quaternion, *, policy=None, camera_serial=None):
    """Use the calibrated policy frame, or the nearest radial cube edge at rest."""
    position, quaternion = np.asarray(position, dtype=float), np.asarray(quaternion, dtype=float)
    if position.shape != (3,) or not np.isfinite(position).all() or np.linalg.norm(position[:2]) < 1e-4:
        raise ValueError("Need a finite tabletop cube position away from the base axis")
    if quaternion.shape != (4,) or not np.isclose(np.linalg.norm(quaternion), 1.0, atol=1e-4):
        raise ValueError("Expected a unit cube quaternion")
    axes = Rotation.from_quat(quaternion).as_matrix()
    if axes[2, 2] > -math.cos(math.radians(25)):
        raise ValueError("Initial cube must be resting top-up on the table")
    if policy is not None and (frame := calibrated_wrist_frame(policy, camera_serial)) is not None:
        return frame
    heading = math.atan2(axes[1, 0], axes[0, 0])
    radial = math.atan2(position[1], position[0])
    quarter_turn = math.pi / 2
    turns = round((radial - heading) / quarter_turn)
    return heading + turns * quarter_turn, -turns * quarter_turn


def side_observation(raw, yaw, cube_edge=0.0):
    """Express a base-frame observation in the yaw-rotated policy frame; actions are joint deltas."""
    if raw.ndim != 2 or raw.shape[1] != 34 or not math.isfinite(yaw) or not math.isfinite(cube_edge):
        raise ValueError("Expected a Lift-State observation and finite workspace yaw")
    result = raw.clone()
    inverse = raw.new_tensor([0.0, 0.0, -math.sin(yaw / 2), math.cos(yaw / 2)]).expand(len(raw), -1)
    result[:, 0] -= yaw
    for field in (slice(14, 17), slice(21, 24), slice(24, 27)):
        result[:, field] = rotate(inverse, raw[:, field])
    quaternion = quat_mul(inverse, raw[:, 17:21])
    if cube_edge:
        edge = raw.new_tensor([0.0, 0.0, math.sin(cube_edge / 2), math.cos(cube_edge / 2)]).expand(len(raw), -1)
        quaternion = quat_mul(quaternion, edge)
    result[:, 17:21] = torch.where(quaternion[:, 3:] < 0, -quaternion, quaternion)
    return result
