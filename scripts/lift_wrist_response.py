"""Fit a 30 Hz wrist response from two empty-arm recordings and verify it on a third.

The standalone fit is offline. The setup wizard separately gates each empty-arm recording.
"""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from mycobot450_isaaclab.utils.lift_arm_response import load_arm_response


def source(path):
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def fit(trials, firmware, calibration, output):
    first = json.loads(trials[0].read_bytes())
    if first["kind"] != "wrist_response_calibration":
        raise ValueError("Expected measured empty-arm trials in acquisition order")
    spec = dict(
        kind="wrist_sdk_arm_response_v1",
        control_hz=30,
        sdk_speed=3,
        camera_serial=first["camera_serial"],
        zero_pos=first["encoder_start"]["get_zero_pos"]["result"],
        firmware_record=source(firmware),
        speed_calibration=source(calibration),
        fit_recordings=[source(p) for p in trials[:2]],
        validation_recording=source(trials[2]),
    )
    raw = json.dumps(spec, indent=2, allow_nan=False) + "\n"
    # A failed fit must not leave an apparently deployable manifest on disk.
    with TemporaryDirectory() as tmp:
        candidate = Path(tmp) / "response.json"
        candidate.write_text(raw)
        result = load_arm_response(candidate, first)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        stream.write(raw)
    return result["assessment"]


def _stationary_reference(state):
    q = np.asarray(state["get_angles"], dtype=float)
    encoder = np.asarray(state["get_servo_encoders"])
    zero = np.asarray(state["get_zero_pos"])
    if q.shape != (6,) or not np.all(np.abs(q) > 0.4):
        raise ValueError("Need an off-zero six-axis encoder reference")
    ratio = (encoder - zero) / q
    if not np.all((abs(ratio) > 140000) & (abs(ratio) < 150000)):
        raise ValueError("Encoder scale is inconsistent with the current joint angles")
    return q, np.sign(ratio) * np.median(abs(ratio))


def check_pose(robot, spec, anchor, fw, scale):
    from lift_wrist_setup import same_device, snapshot

    from mycobot450_isaaclab.utils.lift_wrist_return import check_return_idle

    state = snapshot(robot)
    same_device(spec, state)
    check_return_idle(robot.client)
    if (
        not 83 <= state["get_pro_gripper_angle"] <= 93
        or state["get_pro_gripper_status"] != 1
        or state["get_pro_gripper_angle"] != fw["get_pro_gripper_angle"]
        or state["is_power_on"] != 1
        or state["get_fresh_mode"] != 1
        or (state["get_pro_gripper_speed"], state["get_pro_gripper_torque"]) != (15, 20)
        or any(state[k] != fw[k] for k in ("get_zero_pos", "get_system_version", "get_modified_version"))
        or robot.client.get_free_move_mode() != 0
        or robot.client.get_collision_mode() != 1
        or robot.client.get_error_information() != 0
        or np.max(abs(state["get_angles"] - anchor)) > 0.15
    ):
        raise ValueError("Need the original open, stationary, unpaused observation pose in fresh mode 1")
    enc = np.subtract(state["get_servo_encoders"], fw["get_servo_encoders"]) / scale
    if not np.all(abs(enc - (state["get_angles"] - anchor)) <= 0.4):
        raise ValueError("Encoder disagrees with observation pose")
    return state


def _record_response(robot, targets, fw, scale, record, *, measure):
    """A fixed, non-repeating 8 s identification. Never resume a paused drive or command the tool."""
    import time

    from mycobot450_isaaclab.utils.lift_arm_response import response_write_slot
    from mycobot450_isaaclab.utils.robot_interface import encode_sdk_angles

    c = robot.client
    started, last_write = time.monotonic(), None
    opened = fw["get_pro_gripper_angle"]
    for tick, target in enumerate(targets):
        due = started + tick / 30
        time.sleep(max(0, due - time.monotonic()))
        if time.monotonic() - due > 0.010:
            raise TimeoutError("Late arm identification tick")
        angles, stamp, latency = robot.read()
        q = np.asarray(angles)
        if not 0 <= latency < 0.033 or not np.all(abs(q - targets[0]) <= 0.92) or not np.all(abs(q - target) <= 1.5):
            raise RuntimeError("Stale feedback or arm outside the identification envelope")
        row = dict(control_tick=tick, current_sdk_angles=angles, joint_feedback_s=stamp)
        record["samples"].append(row)
        if tick % 8 in (0, 2, 4):
            robot.check_fault()
        if tick % 8 == 5:
            row["servo_encoders"] = c.get_servo_encoders()
            delta = np.subtract(row["servo_encoders"], fw["get_servo_encoders"]) / scale
            if not np.all(abs(delta - (q - targets[0])) <= 0.4):
                raise RuntimeError("In-motion encoder disagreement")
        if tick % 8 == 6 and c.get_pro_gripper_angle(14) != opened:
            raise RuntimeError("Empty F100 moved")
        if tick % 16 == 7 and (c.get_zero_pos() != fw["get_zero_pos"] or c.get_servo_status() != [0] * 6):
            raise RuntimeError("Changed encoder zero or servo fault")
        if tick % 16 == 11 and c.get_pro_gripper_status(14) != 1:
            raise RuntimeError("Empty jaw unconfirmed")
        if response_write_slot(tick):
            now = time.monotonic()
            budget = due + 1 / 30 - now
            if budget < 0.012 or now - stamp > 0.033 or (last_write is not None and now - last_write >= 0.45):
                raise TimeoutError("No safe arm write slot")
            if measure:
                write = dict(tick=tick, arm=target.tolist(), opening=None, arm_acknowledged=False)
                record["writes"].append(write)
                robot.send(encode_sdk_angles(write["arm"]), 3, timeout=budget)
                write["arm_acknowledged"] = True
            last_write = time.monotonic()
        if time.monotonic() > due + 1 / 30:
            raise TimeoutError("Late identification feedback or acknowledgement")


def collect(site, spec, table, index, bracket, measure):
    import signal
    import sys
    import termios
    import time

    from lift_send_angles import OBSERVE
    from lift_wrist_clearance import trajectory_clearance, uses_step_11, verify_step_11_audit
    from lift_wrist_setup import digest, exclusive, load, save, snapshot

    from mycobot450_isaaclab.utils.lift_arm_response import _check_identification, response_targets
    from mycobot450_isaaclab.utils.lift_hybrid import WRIST_SCHEDULE
    from mycobot450_isaaclab.utils.robot_interface import NativePro450Interface, read_encoder_reference

    def interrupt(*_):
        raise KeyboardInterrupt

    folder = site / "response"
    fw_path = folder / "firmware.json"
    path = folder / f"trial{index}.json"
    if path.exists() or (index and not load(folder / f"trial{index - 1}.json")["completed"]):
        raise ValueError("Record three distinct successful measurements in order")
    if not bracket.is_file() or not uses_step_11(bracket):
        raise ValueError("Require the 11-degree wrist bracket")
    if measure and not sys.stdin.isatty():
        raise ValueError("Interactive operator confirmation is required")
    with exclusive(spec["ip"]), NativePro450Interface(spec["ip"]) as robot:
        if not fw_path.exists():
            if measure:
                raise ValueError("Run the no-write response check first")
            fw = snapshot(robot)
        else:
            fw = load(fw_path)
        anchor, scale = _stationary_reference(fw)
        targets = response_targets(anchor, index)
        observed = np.median([s["sdk_angles"] for s in table["samples"]], axis=0)
        if (
            np.max(abs(observed - anchor)) > 0.15
            or not np.all(abs(anchor - OBSERVE) <= 0.2)
            or np.max(abs(targets - anchor)) > 0.721
        ):
            raise ValueError("Identification requires the surveyed observation pose")
        for j in range(6):
            lo = robot.client.get_joint_min_angle(j + 1)
            hi = robot.client.get_joint_max_angle(j + 1)
            if not lo < anchor[j] - 0.92 < anchor[j] + 0.92 < hi:
                raise ValueError("Identification would touch a joint limit")
        audit = trajectory_clearance(
            np.deg2rad(targets[:, None]), [len(targets)], table["table_depth"]["table_z_at_tag_m"], bracket
        )
        verify_step_11_audit(dict(num_envs=1, steps=[len(targets)]), audit)
        state = check_pose(robot, spec, anchor, fw, scale)
        if not fw_path.exists():
            save(fw_path, fw)
        binding = dict(
            trial=index,
            table=digest(site / "table.json"),
            firmware=digest(fw_path),
            calibration=digest(site / "calibration.json"),
            bracket=digest(bracket),
            target_sha256=hashlib.sha256(targets.tobytes()).hexdigest(),
        )
        shadow = folder / f"shadow{index}.json"
        if measure:
            proof = load(shadow)
            if (
                proof["inputs"] != binding
                or proof["motion_commands"] != 0
                or not 0 <= time.time() - proof["finished_s"] <= 600
            ):
                raise ValueError("Run a new read-only arm response check")
            print("REAL empty-arm motion for eight seconds. Clear the sweep and guard the E-stop.", flush=True)
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
            if input(f"Type MEASURE {index} for one trial, Enter cancels > ") != f"MEASURE {index}":
                raise SystemExit("Cancelled without motion")
            if not 0 <= time.time() - proof["finished_s"] <= 600:
                raise ValueError("Read-only proof expired")
            state = check_pose(robot, spec, anchor, fw, scale)
        record = dict(
            kind="wrist_response_calibration",
            trial=index,
            inputs=binding,
            completed=False,
            camera_serial=spec["camera_serial"],
            controller_sdk_speed=3,
            sdk_schedule=WRIST_SCHEDULE,
            control_hz=30,
            mode_readback={k: state[k] for k in ("is_power_on", "get_control_mode", "get_fresh_mode")},
            arm_firmware=[state["get_system_version"], state["get_modified_version"]],
            f100_firmware=[
                state["get_pro_gripper_firmware_version"],
                state["get_pro_gripper_firmware_modified_version"],
            ],
            encoder_start_sdk_deg=state["get_angles"],
            encoder_start=read_encoder_reference(robot.client),
            external_encoder_reference=dict(source(fw_path), counts_per_deg=scale.tolist()),
            samples=[],
            writes=[],
        )
        if not measure:
            _record_response(robot, targets, fw, scale, record, measure=False)
            check_pose(robot, spec, anchor, fw, scale)
            shadow.write_text(json.dumps(dict(inputs=binding, finished_s=time.time(), motion_commands=0)))
            print("Arm response schedule and stationary feedback passed. No commands sent.")
            return
        old_sigint = signal.getsignal(signal.SIGINT)
        previous = signal.signal(signal.SIGTERM, interrupt)
        try:
            robot.client.set_limit_switch(2, 0)
            robot.writable = True
            try:
                _record_response(robot, targets, fw, scale, record, measure=True)
            finally:
                signal.signal(signal.SIGINT, signal.SIG_IGN)
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                record["stop"] = robot.stop_and_observe()
            record["encoder_end"] = read_encoder_reference(robot.client)
            robot.check_fault()
            if robot.client.get_zero_pos() != fw["get_zero_pos"]:
                raise RuntimeError("Zero changed during identification")
            _check_identification(dict(record, completed=True), index, fw["get_zero_pos"], source(fw_path))
            record["completed"] = True
            save(path, record)
        except BaseException as e:
            record.update(error=repr(e), completed=False)
            save(folder / f"failed-{time.time_ns()}.json", record)
            raise
        finally:
            signal.signal(signal.SIGTERM, previous)
            signal.signal(signal.SIGINT, old_sigint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, nargs=3, required=True)
    parser.add_argument("--firmware", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(fit(**vars(args)), indent=2, allow_nan=False))
