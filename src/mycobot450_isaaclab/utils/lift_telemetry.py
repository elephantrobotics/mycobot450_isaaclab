"""Local two-way Lift state exchange; SDK commands never travel through the viewer."""

import math

ROBOT_PORT = 14560
SCENE_PORT = 14561


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _base(packet, kind):
    if (
        not isinstance(packet, dict)
        or type(packet.get("schema")) is not int
        or packet["schema"] != 1
        or packet.get("type") != kind
    ):
        raise ValueError("Invalid Lift packet type/version")
    if type(packet.get("seq")) is not int or packet["seq"] < 0:
        raise ValueError("Invalid Lift packet sequence")
    if not isinstance(packet.get("run_id"), str) or not 1 <= len(packet["run_id"]) <= 128:
        raise ValueError("Invalid Lift run identifier")
    stamp = packet.get("monotonic_s")
    if not _number(stamp) or stamp < 0:
        raise ValueError("Invalid Lift measurement time")
    if "published_monotonic_s" in packet:
        published = packet["published_monotonic_s"]
        if not _number(published) or published < stamp:
            raise ValueError("Invalid Lift publication time")
    if packet.get("state") not in ("running", "read_only", "stopped", "fault"):
        raise ValueError("Invalid Lift state")
    digest = packet.get("policy_sha256")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Invalid Lift policy identifier")
    if packet.get("frame") != "base_link":
        raise ValueError("Lift state must be expressed relative to base_link")
    if "control_hz" in packet and (not _number(packet["control_hz"]) or packet["control_hz"] not in (15, 30)):
        raise ValueError("Invalid Lift control frequency")


def _vector(packet, name, length):
    value = packet.get(name)
    if not isinstance(value, list) or len(value) != length or not all(_number(x) for x in value):
        raise ValueError(f"Invalid Lift {name}")


def io_pause_within_target(old_q, new_q, target, dt, *, max_step=0.05, previous_velocity=None, period=1 / 15):
    """Check measured pause endpoints against the last acknowledged arm target.

    This bounds endpoint interpolation; it does not reconstruct the intervening
    hardware trajectory. Without an acknowledged target only encoder jitter is
    accepted. Add at most one control period of previously measured motion in
    its original direction for braking, capped at 0.005 rad per joint. This is a
    bounded tracking allowance, not an estimate of unmeasured intermediate poses.
    """
    vectors = (old_q, new_q) if target is None else (old_q, new_q, target)
    if any(len(v) != 6 or not all(_number(x) for x in v) for v in vectors):
        return False
    if not _number(dt) or not 0 < dt <= 0.45 or not _number(max_step) or not 0 < max_step <= 0.05:
        return False
    velocity = [0.0] * 6 if previous_velocity is None else previous_velocity
    if (
        len(velocity) != 6
        or not all(_number(v) and abs(v) <= 0.75 for v in velocity)
        or not _number(period)
        or not 0.02 <= period <= 0.1
    ):
        return False
    tolerance = 0.001
    displacement = max(abs(b - a) for a, b in zip(old_q, new_q, strict=True))
    if displacement / dt > 0.75 or displacement > max_step + tolerance:
        return False
    if target is None:
        return displacement <= tolerance
    return max(abs(t - a) for a, t in zip(old_q, target, strict=True)) <= max_step + tolerance and all(
        min(a, t) - tolerance - min(max(-v, 0) * period, 0.005)
        <= b
        <= max(a, t) + tolerance + min(max(v, 0) * period, 0.005)
        for a, b, t, v in zip(old_q, new_q, target, velocity, strict=True)
    )


def validate_robot_state(packet):
    _base(packet, "lift_robot_state")
    if "start_stream" in packet and type(packet["start_stream"]) is not bool:
        raise ValueError("Invalid Lift stream initialization flag")
    if "io_pause" in packet and type(packet["io_pause"]) is not bool:
        raise ValueError("Invalid Lift I/O pause flag")
    if "homing" in packet and type(packet["homing"]) is not bool:
        raise ValueError("Invalid Lift homing flag")
    reset_id = packet.get("scene_reset_id")
    if reset_id is not None and (not isinstance(reset_id, str) or not 1 <= len(reset_id) <= 128):
        raise ValueError("Invalid Lift scene reset identifier")
    if (packet.get("homing", False) or reset_id is not None) and (
        packet["state"] != "read_only"
        or packet.get("sent") is not False
        or packet.get("start_stream", False)
        or packet.get("io_pause", False)
    ):
        raise ValueError("Lift transitions require command-free read-only feedback")
    for name in ("q_rad", "dq_rad_s", "target_rad"):
        _vector(packet, name, 6)
    if not _number(packet.get("opening")) or not -0.05 <= packet["opening"] <= 1.05:
        raise ValueError("Invalid Lift F100 opening")
    if not _number(packet.get("opening_velocity_s")):
        raise ValueError("Invalid Lift F100 velocity")
    if type(packet.get("sent")) is not bool:
        raise ValueError("Invalid Lift send status")
    if "virtual_gripper_target" in packet:
        value = packet["virtual_gripper_target"]
        if not _number(value) or not 0 <= value <= 1:
            raise ValueError("Invalid virtual gripper drive target")
    return packet


def validate_scene_state(packet):
    _base(packet, "lift_scene_state")
    if "session_phase" in packet and packet["session_phase"] not in (
        "idle",
        "policy",
        "stopped",
        "fault",
        "homing",
        "ready",
    ):
        raise ValueError("Invalid Lift scene session phase")
    reset_id = packet.get("scene_reset_id")
    if reset_id is not None and (not isinstance(reset_id, str) or not 1 <= len(reset_id) <= 128):
        raise ValueError("Invalid Lift scene reset acknowledgement")
    device = packet.get("physics_device")
    if device is not None and (
        not isinstance(device, str) or not (device == "cpu" or (device.startswith("cuda:") and device[5:].isdigit()))
    ):
        raise ValueError("Invalid Lift physics device")
    if "solver_position_iterations" in packet and (
        type(packet["solver_position_iterations"]) is not int or packet["solver_position_iterations"] not in (8, 16)
    ):
        raise ValueError("Invalid Lift position solver iterations")
    if type(packet.get("physics_continuous")) is not bool:
        raise ValueError("Missing virtual contact continuity status")
    for name, count in (
        ("cube_position_m", 3),
        ("cube_quaternion_xyzw", 4),
        ("cube_velocity_m_s", 3),
        ("goal_position_m", 3),
        ("mirrored_q_rad", 6),
    ):
        _vector(packet, name, count)
    if not math.isclose(math.hypot(*packet["cube_quaternion_xyzw"]), 1, abs_tol=1e-3):
        raise ValueError("Invalid Lift cube quaternion")
    run = packet.get("robot_run_id")
    if run is not None and (not isinstance(run, str) or not 1 <= len(run) <= 128):
        raise ValueError("Invalid mirrored robot identifier")
    seq = packet.get("robot_seq")
    if type(seq) is not int or seq < -1 or ((run is None) != (seq == -1)):
        raise ValueError("Invalid mirrored robot sequence")
    if not _number(packet.get("robot_sample_s")) or not 0 <= packet["robot_sample_s"] <= packet["monotonic_s"]:
        raise ValueError("Invalid mirrored robot time")
    if "gripper_mode" in packet:
        if packet["gripper_mode"] not in ("measured", "empty_hand"):
            raise ValueError("Invalid virtual gripper mode")
        if not _number(packet.get("virtual_opening")) or not 0 <= packet["virtual_opening"] <= 1:
            raise ValueError("Invalid virtual gripper opening")
        measured = packet.get("measured_opening")
        if (run is None and measured is not None) or (
            run is not None and (not _number(measured) or not -0.05 <= measured <= 1.05)
        ):
            raise ValueError("Invalid separately reported measured gripper opening")
    return packet
