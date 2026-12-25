"""Bind a free tabletop grasp to one stationary ID 3 observation in base_link."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .lift_vision import calibrated_wrist_frame

HALF_WIDTH_M = 0.050
GOAL_M = (0.119, 0.303, 0.115)
SAMPLES = 8
# A 30 mm window still applies to the entire hold. Leave room for optical delay and braking.
BRAKE_DISTANCE_M = 0.022

# Nominal physical model angles for the two cross-face starts.
_SITES_DEG = {
    "near": (100, -21, -125, 65, 18, 142),
    "far": (99, -35, -108, 56, 18, 141),
}


class UnstableTabletopPose(ValueError):
    """The camera could not establish a flat, stationary cube on the measured table."""


def stationary_center(samples, table, *, readonly_lock=(), diagnostics=None):
    """Require independent exposures. A slipping cube must never move a locked reference."""
    unique = [s for s in samples if not s.get("reused_exposure")]
    stamps = np.array([s["exposure_s"] for s in unique])
    xyz = np.array([s["cube_position_m"] for s in unique], dtype=float)
    q = np.array([s["sdk_angles"] for s in unique], dtype=float)
    if (
        len(unique) < SAMPLES
        or xyz.shape != (len(unique), 3)
        or q.shape != (len(unique), 6)
        or not np.isfinite(stamps).all()
        or not np.all(np.diff(stamps) > 0)
        or not np.isfinite(xyz).all()
        or not np.isfinite(q).all()
        or np.ptp(xyz, axis=0).max() > 0.003
        or np.ptp(q, axis=0).max() > 0.15
    ):
        raise ValueError("Need stationary arm and cube across eight distinct wrist exposures")
    center = np.median(xyz, axis=0)
    rotations = Rotation.from_quat([s["cube_quaternion_xyzw"] for s in unique])
    mean = rotations.mean()
    height = table.get("tag_height_m", math.nan)
    above = center[2] - table.get("table_z_at_tag_m", math.nan)
    if not abs(height - 0.030) <= 0.003 or not abs(above - 0.015) <= 0.003:
        raise UnstableTabletopPose(
            f"Measured tag/center heights above table {height * 1000:.2f}/{above * 1000:.2f} mm, "
            "expected 30/15 mm within 3 mm"
        )
    if mean.as_matrix()[2, 2] > -math.cos(math.radians(4)):
        tilt = math.degrees(math.acos(np.clip(-mean.as_matrix()[2, 2], -1, 1)))
        raise UnstableTabletopPose(f"Mean cube tilt {tilt:.2f} deg exceeds 4 deg")
    deviation = (rotations * mean.inv()).magnitude()
    spikes = np.flatnonzero(deviation > math.radians(3))
    if spikes.size:
        ticks = [unique[i].get("control_tick", int(i)) for i in spikes]
        message = f"Cube rotation spread {math.degrees(deviation.max()):.3f} deg exceeds 3 deg at ticks {ticks}"
        if not readonly_lock or deviation.max() > math.radians(4) or not _confirmed_after_tilt_spikes(
            unique, table, readonly_lock, spikes, stamps, xyz, rotations, mean
        ):
            raise UnstableTabletopPose(message)
        if diagnostics is not None:
            diagnostics.append(f"{message}. Confirmed by two fresh stationary windows of {SAMPLES} exposures.")
    return center


def capture_center(capture, *, diagnostics=None):
    """Only a motion-free ID 3 survey may recheck early tilt noise. Live locks stay strict."""
    lock = ()
    if (capture.get("kind") == "streaming_wrist_readonly" and capture.get("motion_commands") == 0
            and capture.get("marker_id") == 3 and capture.get("cube_side_m") == 0.030
            and capture.get("marker_m") == 0.022 and capture.get("depth_profile", {}).get("unit_um") == 100
            and not any(capture.get(k) for k in ("error", "end_check_error", "camera_cleanup_error"))):
        lock = capture.get("dynamic_grasp", {}).get("exposure_s", ())
    return stationary_center(capture["samples"], capture["table_depth"], readonly_lock=lock, diagnostics=diagnostics)


def _confirmed_after_tilt_spikes(rows, table, lock, spikes, stamps, xyz, rotations, mean):
    """Require an unchanged top tag and two later disjoint locks. Never search for a convenient window."""
    tail = len(rows) - 2 * SAMPLES
    locked = [s for s in rows[:tail] if s["exposure_s"] in lock]
    if (len(lock) != SAMPLES or [s["exposure_s"] for s in locked] != list(lock)
            or len(spikes) > 2 or spikes[0] == 0 or spikes[-1] >= tail
            or np.any(np.diff(spikes) <= 1) or np.any(np.diff(stamps) >= 0.1)
            or any(stamps[i] in lock or rows[i].get("marker_pose_method") != "stereo_outline" for i in spikes)):
        return False
    # A noisy plane normal shifts the inferred center by the 15 mm lever arm.
    # The measured tag itself and the in-plane rotation must remain stationary.
    tag = xyz - 0.015 * rotations.as_matrix()[:, :, 2]
    if (np.ptp(tag[:, :2], axis=0).max() > 0.0002 or np.ptp(tag[:, 2]) > 0.0006
            or np.abs((rotations * mean.inv()).as_rotvec()[:, 2]).max() > math.radians(1)
            or np.any(stamps[spikes + 1] - stamps[spikes - 1] >= 0.1)
            or (rotations[spikes + 1] * rotations[spikes - 1].inv()).magnitude().max() > math.radians(3)):
        return False
    # Reapply the original limits without bridging a gap or changing the recorded samples.
    clean = [row for i, row in enumerate(rows) if i not in spikes]
    stationary_center(clean, table)
    stationary_center(rows[tail:], table)
    initial = lock_center(locked, table)
    locked_rotation = Rotation.from_quat([s["cube_quaternion_xyzw"] for s in locked]).mean()
    for window in (rows[tail:-SAMPLES], rows[-SAMPLES:]):
        orientation = Rotation.from_quat([s["cube_quaternion_xyzw"] for s in window]).mean()
        if (np.max(np.abs(lock_center(window, table) - initial)) > 0.001
                or (orientation * locked_rotation.inv()).magnitude() > math.radians(3)):
            return False
    return True


def lock_center(samples, table):
    """Only consecutive, fresh views may establish or confirm a live grasp."""
    if len(samples) != SAMPLES or np.any(np.diff([s["exposure_s"] for s in samples]) >= 0.1):
        raise ValueError("Need eight wrist exposures without a 100 ms gap")
    return stationary_center(samples, table)


def region_reference(path, policy, serial, goal):
    """The old mark defines the allowed square only. It is never used as a pinch target."""
    path = Path(path).resolve()
    data = path.read_bytes()
    ref = json.loads(data)
    frame = calibrated_wrist_frame(policy, serial)
    table = policy.contract.get("wrist_grasp_finetune", {}).get("table_reference", {})
    if (
        not frame
        or not policy.contract.get("wrist_grasp_finetune", {}).get("center_pinch")
        or ref.get("kind") != "streaming_wrist_readonly"
        or ref.get("motion_commands") != 0
        or ref.get("error")
        or ref.get("end_check_error")
        or ref.get("extrinsic_source") != "validated"
        or ref.get("camera_cleanup_error")
        or table.get("camera_serial") != serial
        or not table.get("mount_from_camera")
        or ref.get("mount_from_camera") != table["mount_from_camera"]
        or ref.get("camera_serial") != serial
        or ref.get("policy_sha256") != policy.contract["policy_sha256"]
        or ref.get("cube_side_m") != 0.030
        or ref.get("marker_id") != 3
        or ref.get("marker_m") != 0.022
        or ref.get("preview_goal_base_m") != list(GOAL_M)
        or table.get("goal_base_m") != list(GOAL_M)
        or np.shape(goal) != (3,)
        or list(goal) != list(GOAL_M)
        or frame != (ref.get("policy_yaw_rad"), ref.get("cube_edge_rotation_rad"))
    ):
        raise ValueError("Region reference must match the calibrated wrist, policy, ID 3 and fixed Lift goal")
    center = stationary_center(ref["samples"], ref["table_depth"])
    # Reusing today's offset capture as the reference would silently move the
    # permitted square. Only the calibrated mark may define its origin.
    original = np.asarray(table.get("cube_base_m"), dtype=float)
    if original.shape != (3,) or not np.all(np.abs(original[:2] - center[:2]) <= 0.002):
        raise ValueError("Region reference is not at the original calibrated mark")
    # Align the other pair of pads with the measured square. A few degrees of
    # skew can turn the first squeeze into a pivot about one bottom edge.
    tag = Rotation.from_quat([s["cube_quaternion_xyzw"] for s in ref["samples"]]).mean()
    wrist = Rotation.from_euler("z", frame[0]) * Rotation.from_quat(table["desired_xyzw"])

    def heading(r):
        y_axis = r.as_matrix()[:, 1]
        return math.atan2(y_axis[1], y_axis[0])

    skew = math.remainder(heading(tag) - heading(wrist), math.pi / 2)
    return dict(
        reference=str(path),
        sha256=hashlib.sha256(data).hexdigest(),
        origin_m=center.tolist(),
        half_width_m=HALF_WIDTH_M,
        yaw_rad=frame[0],
        goal_m=list(GOAL_M),
        face_yaw_rad=skew,
    )


def check_center(xyz, region):
    xyz = np.asarray(xyz, dtype=float)
    if xyz.shape != (3,):
        raise ValueError("Expected one measured XYZ")
    offset = xyz - np.asarray(region["origin_m"])
    if not np.isfinite(offset).all() or np.max(np.abs(offset[:2])) > HALF_WIDTH_M + 1e-9:
        raise ValueError("ID 3 cube center is outside the measured +/-50 mm square")
    return offset


def approach_for(region, center, q):
    """Select one approach before simulation. Do not switch faces while closing."""
    offset = check_center(center, region)
    if np.shape(q) != (6,) or not np.isfinite(q).all():
        raise ValueError("Expected six finite pregrasp joint angles")
    if np.deg2rad(40) <= q[5] <= np.deg2rad(80):
        return "original"
    if not np.deg2rad(125) <= q[5] <= np.deg2rad(155):
        raise ValueError("Need an aligned, measured pregrasp pose before the wrist trial")
    return "near" if offset[1] <= 0 else "far"


def check_recorded_grasp(capture, region):
    """Recover the original stationary exposures before replaying a dynamic capture."""
    plan = capture.get("dynamic_grasp")
    if plan is None:
        return
    if plan["region"] != region:
        raise ValueError("The region differs from the one used for wrist capture")
    stamps = plan["exposure_s"]
    rows = [s for s in capture["samples"] if not s.get("reused_exposure") and s["exposure_s"] in stamps]
    if len(stamps) != SAMPLES or [s["exposure_s"] for s in rows] != stamps:
        raise ValueError("Missing the original eight wrist exposures")
    center = lock_center(rows, capture["table_depth"])
    route = approach_for(region, center, rows[-1]["arm_position_rad"])
    anchor = Rotation.from_euler("z", -region["yaw_rad"]).apply(center)[:2]
    if (
        route != plan["approach"]
        or np.shape(plan["center_base_m"]) != (3,)
        or np.shape(plan["anchor_xy_policy_m"]) != (2,)
        or not np.allclose(center, plan["center_base_m"], atol=1e-7, rtol=0)
        or not np.allclose(anchor, plan["anchor_xy_policy_m"], atol=1e-7, rtol=0)
    ):
        raise ValueError("Stored grasp differs from the measured wrist exposures")


def cross_face_rotation(policy, region, centers):
    """Use the other pair of parallel faces to keep J1 in its 90–110 degree sector."""
    reference = policy.contract["wrist_grasp_finetune"]["table_reference"]
    dx, dy = (np.atleast_2d(centers)[:, :2] - region["origin_m"][:2]).T
    # Keep the top tag in view while closing around the mark. At the two
    # outer edges taper the pitch to stay inside the J1 sector with the 11° mount.
    pitch = np.interp(dx, [-0.050, -0.025, 0.025, 0.050], [21.4, 19.0, 19.0, 15.6])
    # At the near edge the fully aligned wrist can reach the J1 stop before
    # transport. Blend in the measured yaw over the far half of the square.
    azimuth = np.clip(dy / HALF_WIDTH_M, 0.0, 1.0) * region["face_yaw_rad"] - math.pi / 2
    return (
        Rotation.from_euler("z", azimuth[:, None])
        * Rotation.from_quat(reference["desired_xyzw"])
        * Rotation.from_euler("y", (pitch - reference["face_pitch_deg"])[:, None], degrees=True)
    )


def aligned_pinch_rotation(policy, region, cube_rotation):
    """Yaw the nominal wrist about base Z onto the nearest parallel faces of a square."""
    table = policy.contract["wrist_grasp_finetune"]["table_reference"]
    nominal = Rotation.from_quat(table["desired_xyzw"])
    wrist = Rotation.from_euler("z", region["yaw_rad"]) * nominal
    cube = cube_rotation.as_matrix()
    if cube.shape != (3, 3) or not cube[2, 2] <= -math.cos(math.radians(4)):
        raise ValueError("Yaw alignment needs one flat tabletop cube")
    x, y = wrist.as_matrix()[:2, 1]
    yaw = math.remainder(math.atan2(cube[1, 1], cube[0, 1]) - math.atan2(y, x), math.pi / 2)
    return (Rotation.from_euler("z", yaw) * nominal).as_quat()


def _observation_support(body, capture):
    """Activate the existing tabletop approach from the surveyed, open observation pose."""
    rows = capture["samples"]
    q = np.asarray([s["sdk_angles"] for s in rows])
    pose = [109.0, 8.0, -108.41, 14.79, -1.31, 58.18]
    if (
        len(rows) < SAMPLES
        or q.shape != (len(rows), 6)
        or not np.all(np.abs(q - pose) <= 0.2)
        or any(s.get("sdk_opening") != 88 for s in rows)
        or capture.get("motion_commands") != 0
        or capture.get("kind") != "streaming_wrist_readonly"
    ):
        raise ValueError("Observation start requires a measured open F100 at the high observation pose")
    widths = body.support.clone()
    if not torch.equal(widths, widths.new_tensor([0.26, 0.22, 0.23, 0.25, 0.22, 0.24, 0.055, 0.042])):
        raise ValueError("Unexpected original tabletop approach support")
    # The scripted actor mixes in its tabletop controller at |q-site|/width < 2
    # and uses it fully below 1.5. At this pose J2 is 43 degrees above the site.
    # Keep the pinch site, height transition, task limits and network unchanged.
    widths[1:3] = widths.new_tensor([0.52, 0.26])
    return widths


def _tabletop_handoff(policy, enabled):
    """Match the carry blend to the point where TableApproach starts fading its vertical lift."""
    if hasattr(policy, "_wrist_carry"):
        carry = policy._wrist_carry
        carry.handoff_start, carry.handoff_end = policy.contract["carry_handoff_height_m"]
        del policy._wrist_carry
    if not enabled:
        return
    body = policy.model.approach
    stages = [m for m in body.modules() if getattr(m, "original_name", "") == "KinematicCarryBaseline"]
    if len(stages) != 1 or getattr(body, "original_name", "") != "TableApproach":
        raise ValueError("Expected a single kinematic carry stage in the tabletop policy")
    carry = stages[0]
    table = policy.contract["wrist_grasp_finetune"]["table_reference"]
    if (
        policy.contract.get("carry_handoff_height_m") != [0.04, 0.06]
        or (carry.handoff_start, carry.handoff_end) != (0.04, 0.06)
        or not math.isclose(body.z0, table["table_z_m"] + 0.015, abs_tol=1e-7)
    ):
        raise ValueError("Unexpected tabletop height or original carry blend")
    # These are the scripted actor's blend heights in base_link. The physical
    # lift and hold tests still use independent camera and F100 evidence.
    carry.handoff_start, carry.handoff_end = body.z0 + 0.020, body.z0 + 0.030
    policy._wrist_carry = carry


def bind_grasp(policy, region, approach, centers, *, desired_xyzw=None, observation=None, tabletop_handoff=False):
    """Share one retargeting calculation across Isaac, SDK replay and camera inference."""
    body = policy.model.approach
    yaw = region["yaw_rad"]
    if type(tabletop_handoff) is not bool or (tabletop_handoff and (approach != "original" or desired_xyzw is None)):
        raise ValueError("Tabletop handoff requires the yaw-aligned wrist approach")
    _tabletop_handoff(policy, tabletop_handoff)
    if hasattr(policy, "_original_support"):
        body.support = policy._original_support.to(body.site)
        del policy._original_support
    if observation is not None:
        if approach != "original" or desired_xyzw is None:
            raise ValueError("Observation start requires the aligned original approach")
        widths = _observation_support(body, observation)
        policy._original_support = body.support
        body.support = widths
    if desired_xyzw is not None and approach != "original":
        raise ValueError("Yaw alignment only applies to the original wrist branch")
    if (approach != "original" or desired_xyzw is not None) and not hasattr(policy, "_original_grasp"):
        policy._original_grasp = (body.site, body.desired_rotation)
    if approach == "original":
        if hasattr(policy, "_original_grasp"):
            body.site, body.desired_rotation = (t.to(body.site) for t in policy._original_grasp)
        if desired_xyzw is not None:
            body.desired_rotation = body.desired_rotation.new_tensor(desired_xyzw)
    else:
        if approach not in _SITES_DEG:
            raise ValueError("Unknown tabletop approach")
        q = np.deg2rad(_SITES_DEG[approach])
        q[0] -= yaw
        site = np.array(region["origin_m"])
        site[1] += -0.025 if approach == "near" else 0.025
        center = Rotation.from_euler("z", -yaw).apply(site)
        body.site = body.site.new_tensor(np.r_[q, center[:2]])
        rotations = cross_face_rotation(policy, region, centers).as_quat()
        body.desired_rotation = body.desired_rotation.new_tensor(rotations[0] if len(rotations) == 1 else rotations)
    return bind_center(policy.model, centers, yaw)


def bind_verified_center(policy, region, plan, center):
    """Retain the verified orientation when rebinding a single live or replay center."""
    if plan.get("align_grasp_yaw"):
        if plan["approach"] != "original" or approach_settings(policy) != plan["approach_settings"]:
            raise ValueError("The qualified pinch orientation changed before inference")
        return bind_center(policy.model, center, region["yaw_rad"])
    return bind_grasp(policy, region, plan["approach"], center)


def approach_settings(policy):
    """Record runtime parameters that can change without changing policy.pt or its hash."""
    body = policy.model.approach
    settings = {
        "site": body.site.detach().cpu().tolist(),
        "desired_xyzw": body.desired_rotation.detach().cpu().tolist(),
    }
    if hasattr(policy, "_original_support"):
        settings["support"] = body.support.detach().cpu().tolist()
    if hasattr(policy, "_wrist_carry"):
        carry = policy._wrist_carry
        settings["carry_handoff_height_m"] = [carry.handoff_start, carry.handoff_end]
    return settings


def verify_grasp_plan(policy, sim, capture, initial):
    """Rebuild per-environment centers from the physics recording before any real connection."""
    plan = sim["dynamic_grasp"]
    region = region_reference(plan["region"]["reference"], policy, capture["camera_serial"], sim["goal_base_m"])
    if (
        region != plan["region"]
        or plan["brake_distance_m"] != BRAKE_DISTANCE_M
        or plan["capture_sha256"] != hashlib.sha256(Path(sim["capture"]).read_bytes()).hexdigest()
        or sim["policy_sha256"] != policy.contract["policy_sha256"]
        or not sim.get("terminal_stop")
        or not sim.get("center_pinch")
        or sim.get("cube_side_m") != 0.030
        or sim["control_hz"] != 30
    ):
        raise ValueError("Dynamic grasp, camera capture or policy differs from simulation")
    starts = np.asarray(initial, dtype=float)
    claimed = np.asarray(plan["initial_cube_base_m"])
    if (
        starts.shape != (sim["num_envs"], 3)
        or claimed.shape != starts.shape
        or not np.allclose(starts, claimed, rtol=0, atol=2e-6)
    ):
        raise ValueError("Regional centers disagree with the physical cube trajectory")
    if plan["survey"] is None:
        check_recorded_grasp(capture, region)
        measured = capture_center(capture)
        if sim["start"] == "specified_joints_and_jaw" and sim.get("proposed_initial_feedback_sdk") is not None:
            q = np.deg2rad(sim["start_arm_deg"])
        elif sim["start"] == "capture":
            q = np.median([s["arm_position_rad"] for s in capture["samples"]], axis=0)
        else:
            raise ValueError("Unexpected regional starting condition")
        if (
            sim["placement_jitter_m"] != 0.002
            or plan["approach"] != approach_for(region, measured, q)
            or np.max(np.abs(starts[:, :2] - measured[:2])) > 0.00201
        ):
            raise ValueError("Dynamic pregrasp does not correspond to the measured start")
    elif sim["start"] != "region_survey":
        raise ValueError("Regional survey is offline only")
    desired = None
    if plan.get("align_grasp_yaw") is True:
        if plan["survey"] == "preview" and sim.get("forecast_only") and sim.get("physical_acceptance") is False:
            rotation = Rotation.from_quat(sim["preview_pose"][3:])
        elif plan["survey"] is None:
            rotation = Rotation.from_quat([s["cube_quaternion_xyzw"] for s in capture["samples"]]).mean()
        else:
            raise ValueError("Yaw alignment requires a single tabletop pose")
        desired = aligned_pinch_rotation(policy, region, rotation)
    elif plan.get("align_grasp_yaw", False) is not False:
        raise ValueError("Invalid yaw alignment mode")
    high = plan.get("observation_start", False)
    if type(high) is not bool or (high and (sim["start"] != "capture" or plan["survey"] is not None)):
        raise ValueError("Observation start requires a measured free tabletop capture")
    expected = np.asarray(bind_grasp(
        policy, region, plan["approach"], starts, desired_xyzw=desired, observation=capture if high else None,
        tabletop_handoff=plan.get("tabletop_handoff", False),
    ))
    recorded = np.asarray(plan["anchors_xy_policy_m"])
    if recorded.shape != expected.shape or not np.allclose(expected, recorded, rtol=0, atol=1e-6):
        raise ValueError("Regional pinch centers differ from the measured policy frame")
    settings = approach_settings(policy)
    if settings.keys() != plan["approach_settings"].keys():
        raise ValueError("Unexpected regional approach settings")
    for key, value in settings.items():
        saved = plan.get("approach_settings", {}).get(key)
        if np.shape(saved) != np.shape(value) or not np.allclose(saved, value, rtol=0, atol=1e-6):
            raise ValueError(f"Regional approach {key} differs from simulation")
    return region


def pregrasp_poses(policy, region, centers, seed_q, *, original=False, desired_xyzw=None):
    """Model joints for a stationary, open F100, 18 mm above the measured pinch.

    Produces proposed starts only. Each physical start needs a new camera capture and
    independent simulation of its measured angles, finger gap and cube position.
    """
    # Captures store XYZ as a JSON list. Add the approach height numerically.
    centers = np.atleast_2d(np.asarray(centers, dtype=float))
    seed_q = np.asarray(seed_q, dtype=float)
    if centers.ndim != 2 or centers.shape[1] != 3 or not len(centers) or not np.isfinite(centers).all():
        raise ValueError("Expected one or more finite XYZ centers")
    if seed_q.shape != (6,) or not np.isfinite(seed_q).all():
        raise ValueError("Expected six finite starting joint angles")
    body = policy.model.approach
    offsets = body.fk.offsets.detach().cpu().numpy()
    frames = Rotation.from_quat(body.fk.rotations.detach().cpu().numpy()).as_matrix()
    pad = body.anchor.detach().cpu().numpy()
    limits = np.array(policy.contract["joint_limits_rad"], dtype=float)
    # Keep the J1 tracking margin inside the IK solve. Clipping just J1
    # afterwards moves the open fingers sideways relative to the measured cube.
    lo, hi = np.deg2rad([90.6, 109.3])
    limits[0] = max(lo, limits[0, 0]), min(hi, limits[0, 1])
    if desired_xyzw is not None and not original:
        raise ValueError("Yaw alignment only applies to the original wrist branch")
    if original:
        nominal = policy.contract["wrist_grasp_finetune"]["table_reference"]["desired_xyzw"]
        rotation = nominal if desired_xyzw is None else desired_xyzw
        local = Rotation.from_quat([rotation] * len(centers))
    else:
        local = cross_face_rotation(policy, region, centers)
    desired = Rotation.from_euler("z", region["yaw_rad"]) * local

    def residual(q, target, inverse):
        p, rot = np.zeros(3), np.eye(3)
        for i, angle in enumerate(q):
            p += rot @ offsets[i]
            c, s = math.cos(angle), math.sin(angle)
            rot = rot @ frames[i] @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        p += rot @ offsets[6]
        rot = rot @ frames[6]
        return np.r_[p + rot @ pad - target, 0.095 * (inverse * Rotation.from_matrix(rot)).as_rotvec()]

    starts = []
    for center, inv in zip(centers, desired.inv(), strict=True):
        q = np.clip(seed_q, *limits.T)
        for height in (0, 0.018):
            result = least_squares(
                residual,
                q,
                bounds=limits.T,
                args=(center + [0, 0, height], inv),
                gtol=1e-11,
                ftol=1e-10,
            )
            if not result.success or not np.isfinite(result.fun).all():
                raise ValueError("No finite pregrasp solution")
            q = result.x
        starts.append(q)
    return np.array(starts)


def bind_center(actor, xyz, yaw):
    """Set only a runtime buffer. A single row broadcasts for a whole recorded SDK replay."""
    body = actor.approach
    if "table_anchor" not in dict(body.named_buffers(recurse=False)):
        raise ValueError("Expected a tabletop policy with a table_anchor buffer")
    points = torch.as_tensor(xyz, dtype=body.table_anchor.dtype, device=body.table_anchor.device)
    if points.ndim == 1:
        points = points[None]
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not torch.isfinite(points).all():
        raise ValueError("Invalid per-episode tabletop cube coordinates")
    c, s = math.cos(yaw), math.sin(yaw)
    # Same base_link -> policy rotation as side_observation. Rebind rather than
    # writing into tensors possibly shared with a nested fallback policy.
    anchors = points[:, :2] @ points.new_tensor([[c, -s], [s, c]])
    body.table_anchor = anchors[0] if len(anchors) == 1 else anchors
    return anchors.detach().cpu().tolist()
