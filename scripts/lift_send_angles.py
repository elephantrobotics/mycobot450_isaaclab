# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["pymycobot==4.0.7", "numpy==2.3.1"]
# ///
"""Qualify an operator-confirmed empty return from the measured stationary pose."""

import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import termios
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from lift_wrist_home import NativePro450Interface, _checked, check_arm, load_plan, supervise

from mycobot450_isaaclab.utils.lift_wrist_return import (
    OBSERVATION_OPEN_COMMAND,
    OBSERVATION_OPENINGS,
    check_return_idle,
    is_observation_opening,
)
from mycobot450_isaaclab.utils.robot_interface import encode_sdk_angles

HOST = "192.168.0.232"
OBSERVE = [109.0, -17.5, -89.0, 9.8, -1.31, 58.18]
PLAN = Path("outputs/lift/wrist_region50_20261217.8cCtwBOt/return20261221_final/homeView19.json")
SHA256 = "90844824361c18568cfc04d4c77e4528f00164442315168dfd232fd08d2d8310"
JAW_RECHECK_S = 0.30
# These identify two valid STOP records only. Always calculate the direct route anew.
STOP_REPORT_SHA = "5e2d47636efbc72c56d3b6d9af24ff67e14c5663e122630cb56343e94c0fceb0"
TRAJECTORY_STOP_SHA = "2963c8a20412c61e0dfcb95b13da3e08018e3aeceb18fd501c1a3ddcd838791c"


def check_port():
    if subprocess.check_output(["ss", "-Hnt", "state", "established", f"( dst {HOST} and dport = :4500 )"]):
        raise SystemExit("Robot port 4500 is busy. Close the other controller first.")


def return_opening(client, *, allow_closed=False):
    """Any valid opening may be a candidate before HOME. The operator still verifies an empty jaw."""
    opening = client.get_pro_gripper_angle(14)
    status = client.get_pro_gripper_status(14)
    if (type(opening) is int and 0 <= opening <= 100 and type(status) is int and status in (1, 3)
            and (allow_closed or opening in (88, 100))):
        return opening
    raise RuntimeError(f"Cannot confirm an empty F100 for return: opening={opening!r}, status={status!r}")


def stationary(robot, start, seconds, *, trace=None):
    began = time.monotonic()
    samples = []
    while True:
        q, stamp, latency = robot.read()
        samples.append(q)
        if trace is not None:
            trace.append(dict(q_deg=list(q), received_monotonic_s=stamp, latency_s=latency))
        if not 0 <= latency < 0.08 or np.max(abs(q - start)) > 0.05:
            raise RuntimeError(f"Arm outside the stationary return start: {q}")
        if stamp - began >= seconds:
            if np.ptp(samples, axis=0).max() > 0.020001:
                raise RuntimeError("Return start is not stationary")
            return
        time.sleep(0.01)


def write_motion_report(path, report):
    path.write_text(json.dumps(report, allow_nan=False))


def resume_at_rest(robot, start, path, report):
    """Resume once and verify six-joint stability against the pre-resume pose."""
    report["resume_attempted"] = True
    resume = report["resume"] = dict(started_monotonic_s=time.monotonic(), stationary_after=False)
    write_motion_report(path, report)
    try:
        result = robot.client.resume()
        resume["result"] = result if type(result) is int else repr(result)
    finally:
        resume["returned_monotonic_s"] = time.monotonic()
    if type(result) is not int or result != 1:
        raise RuntimeError(f"Drive resume was not acknowledged: {result!r}")
    resume["stationary_samples"] = []
    stationary(robot, start, 0.6, trace=resume["stationary_samples"])
    resume.update(stationary_after=True, stationary_finished_monotonic_s=time.monotonic())


def _direct_modes(client):
    """Record controller state without changing any controller mode."""
    result = {"started_monotonic_s": time.monotonic()}
    for name in ("get_control_mode", "get_free_move_mode", "get_fresh_mode", "get_vr_mode"):
        value = getattr(client, name)()
        result[name] = value if type(value) in (int, bool, str) or value is None else repr(value)
    result["finished_monotonic_s"] = time.monotonic()
    return result


def _check_direct_idle(client, report, phase):
    """Label the existing flag reads so a refusal can be placed relative to resume and send."""
    stage = report["stage"] = f"checking_idle_{phase}"
    check = dict(stage=stage, started_monotonic_s=time.monotonic())
    report.setdefault("idle_checks", []).append(check)
    try:
        check["flags"] = check_return_idle(client, context=f"Return {phase.replace('_', ' ')}")
    except RuntimeError as exc:
        check["error"] = str(exc)
        raise
    finally:
        check["finished_monotonic_s"] = time.monotonic()


def stop_after_failure(robot, path, report):
    """Preserve the first error and finish the stop attempt despite terminal signals."""
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    for sig in previous:
        signal.signal(sig, signal.SIG_IGN)
    try:
        stop = report["stop"] = dict(
            attempted=True, cleanup_started_monotonic_s=time.monotonic(),
            stop_acknowledged=False, post_stop_stationary=False, samples=[], error=None,
        )
        # Persist intent before a potentially blocking SDK call. A missing reply
        # must not leave an apparently unattempted stop in the saved evidence.
        try:
            write_motion_report(path, report)
        except Exception as exc:
            stop["report_write_error"] = f"{type(exc).__name__}: {exc}"
        try:
            result = robot.stop_and_observe()
            if not isinstance(result, dict):
                raise TypeError(f"Invalid stop result: {result!r}")
            stop.update(result)
        except BaseException as exc:
            stop["error"] = f"{type(exc).__name__}: {exc}"
        stop["cleanup_finished_monotonic_s"] = time.monotonic()
        try:
            write_motion_report(path, report)
        except Exception as exc:
            stop["report_write_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def direct_return(run):
    """Operator-supervised option 2. Open the empty jaw, send one target, confirm arrival."""
    check_port()
    path = run / "return.json"
    report = dict(mode="direct_observation_return", sdk_speed=10, goal=OBSERVE,
                  attempts=0, gripper_attempts=0, arrived=False, stage="reading_start")
    with NativePro450Interface(HOST) as robot:
        client = robot.client
        try:
            start = np.asarray(robot.read()[0])
            report["start"] = start.tolist()
            robot.check_fault()
            modes = report["modes_at_start"] = _direct_modes(client)
            if modes["get_control_mode"] != 0 or modes["get_free_move_mode"] != 0:
                raise RuntimeError("Position control with FreeMove disabled is required")
            moving = client.is_moving()
            report["initial_is_moving"] = moving if type(moving) is int else repr(moving)
            if type(moving) is not int or moving != 0:
                raise RuntimeError(f"Return start inhibited by is_moving()={moving!r}")
            # Native joint limits still apply. No scene geometry or path proof is loaded.
            bounds = np.array([[client.get_joint_min_angle(j), client.get_joint_max_angle(j)]
                               for j in range(1, 7)], dtype=float)
            if (not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1])
                    or np.any(np.minimum(start, OBSERVE) < bounds[:, 0])
                    or np.any(np.maximum(start, OBSERVE) > bounds[:, 1])):
                raise RuntimeError("Invalid joint limits or return target outside joint limits")
            stationary(robot, start, 0.3)
            opening = client.get_pro_gripper_angle(14)
            print(f"[F100] initial angle={opening!r} status=not queried", flush=True)
            if type(opening) is not int or not 0 <= opening <= 100:
                raise RuntimeError(f"Invalid F100 opening {opening!r}")
            report["opening"] = opening
            client.set_limit_switch(2, 0)  # SDK ACK mode keeps the call interruptible.
            robot.writable, robot.gripper_range = True, (OBSERVATION_OPEN_COMMAND, OBSERVATION_OPEN_COMMAND)
            report["stage"] = "opening"
            if not is_observation_opening(opening):
                report.update(gripper_attempts=1, gripper_command_sdk=OBSERVATION_OPEN_COMMAND)
                reply = robot.call("set_pro_gripper_angle", OBSERVATION_OPEN_COMMAND, 14)
                print(f"[F100] set_pro_gripper_angle({OBSERVATION_OPEN_COMMAND}, 14) -> {reply!r}", flush=True)
                if reply != 1:
                    raise RuntimeError("F100 opening was not acknowledged")
            report["settled_opening"] = _wait_direct_opening(robot, start, opening, report)
            report["stage"] = "checking_drive"
            paused = client.is_motor_pause()
            report["motor_pause_before_resume"] = paused
            if type(paused) is not int or paused not in (0, 1):
                raise RuntimeError("Invalid motor pause feedback")
            if paused:
                resume_at_rest(robot, start, path, report)
            _check_direct_idle(client, report, "after_resume" if paused else "before_send")
            report["stage"] = "checking_before_send"
            robot.check_fault()
            stationary(robot, start, 0.1)
            opening = client.get_pro_gripper_angle(14)
            print(f"[F100] before return angle={opening!r} status=not queried", flush=True)
            if not is_observation_opening(opening):
                raise RuntimeError("F100 opening changed before send_angles")
            report["modes_before_send"] = _direct_modes(client)
            report.update(stage="returning", attempts=1)
            # Latch the attempt before the call. Never repeat a failed movement command.
            target = encode_sdk_angles(OBSERVE)
            sent = report["send_angles"] = dict(target=target, sdk_speed=10, acknowledged=False)
            write_motion_report(path, report)
            started = sent["started_monotonic_s"] = time.monotonic()
            try:
                robot.send(target, 10, timeout=0.2)
                # Native.send returns only after the SDK's reply equals 1.
                sent.update(acknowledged=True, acknowledged_monotonic_s=time.monotonic())
            finally:
                sent["returned_monotonic_s"] = time.monotonic()
            if sent["returned_monotonic_s"] - started >= 0.2:
                raise TimeoutError("Late send_angles acknowledgement")
            _wait_direct_arrival(robot, bounds, report, target=target)
            report.update(stage="arrived", arrived=True)
        except BaseException as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
            if robot.writable:
                stop_after_failure(robot, path, report)
            raise
        finally:
            write_motion_report(path, report)
    print(f"Arrived {report['final_sdk_deg']}. send_angles calls: 1, SDK speed: 10.", flush=True)
    return True


def _wait_direct_opening(robot, start, initial, report):
    """Wait for a stable aperture before counting consecutive F100 status replies."""
    samples = report["jaw_reset"] = []
    low, high = OBSERVATION_OPENINGS[0], OBSERVATION_OPENINGS[-1]
    began = time.monotonic()
    deadline = began + 12
    previous, progress_at = initial, began
    contact_since = None
    while time.monotonic() < deadline:
        stationary(robot, start, 0.075)
        angle = robot.client.get_pro_gripper_angle(14)
        in_band = is_observation_opening(angle)
        readings = [row["angle"] for row in samples[-2:]] + [angle]
        stable = (len(readings) == 3 and all(is_observation_opening(v) for v in readings)
                  and max(readings) - min(readings) <= 2)
        status = robot.client.get_pro_gripper_status(14) if stable else None
        robot.check_fault()
        now = time.monotonic()
        samples.append(dict(angle=angle, stable=stable, status=status, elapsed_s=now - began))
        status_text = repr(status) if stable else "not queried"
        print(f"[F100] reset #{len(samples)} angle={angle!r} status={status_text}", flush=True)
        if type(angle) is not int or not 0 <= angle <= 100:
            raise RuntimeError("Invalid F100 reset feedback")
        # Require travel toward the band until feedback is inside it.
        bounds = (min(previous, low), high) if initial <= high else (low, max(previous, high))
        if not bounds[0] <= angle <= bounds[1]:
            raise RuntimeError("F100 reversed or exceeded the opening target")
        if angle != previous and not is_observation_opening(previous):
            progress_at = now
        previous = angle
        if not in_band:
            if now - progress_at > JAW_RECHECK_S:
                raise RuntimeError(f"F100 opening stalled at {angle}: no progress toward {low}–{high} "
                                   f"for {now - progress_at:.3f} s")
            continue
        if not stable:
            contact_since = None
            continue
        if type(status) is not int or status not in (0, 1, 2, 3):
            raise RuntimeError(f"Invalid F100 status at opening {angle}: {status!r}")
        # Time only an uninterrupted run of contact replies, never the opening travel.
        window = samples[-3:]
        if status == 2:
            if contact_since is None:
                contact_since = now
            elif now - contact_since >= JAW_RECHECK_S and all(s["status"] == 2 for s in window):
                raise RuntimeError(f"F100 reports contact (status 2) at opening {angle}: "
                                   f"within target range {low}–{high}, empty jaw unconfirmed "
                                   f"after {now - contact_since:.3f} s of consecutive contact replies")
            continue
        contact_since = None
        # Moving (0), contact (2) and skipped queries all break the free-jaw window.
        if all(s["status"] in (1, 3) for s in window) and now < deadline:
            return angle
    last = samples[-1] if samples else None
    raise TimeoutError(f"F100 did not settle at opening {low}–{high} (last feedback {last})")


def _arrival_flag(row, name, value):
    """Keep invalid SDK replies in the report without treating a truthy error as success."""
    row[name] = value if type(value) is int else repr(value)
    if type(value) is not int or value not in (0, 1):
        raise RuntimeError(f"Invalid return feedback: {name}()={value!r}")
    return value


def _wait_direct_arrival(robot, bounds, report, *, target):
    """Require the controller's joint-position and stopped flags throughout the settling window."""
    samples = report["feedback"] = []
    deadline = time.monotonic() + 60
    settled_at = last = None
    in_position = moving = None
    while time.monotonic() < deadline:
        time.sleep(0.04)
        row = dict(q=None, received_s=None, latency_s=None, read_started_monotonic_s=time.monotonic())
        samples.append(row)
        try:
            values, stamp, latency = robot.read()
        except BaseException as exc:
            row.update(read_error=f"{type(exc).__name__}: {exc}",
                       read_failed_monotonic_s=time.monotonic())
            raise
        try:
            q = np.asarray(values, dtype=float)
        except (TypeError, ValueError) as exc:
            row["raw_q"] = repr(values)
            raise RuntimeError("Invalid joint feedback during return") from exc
        # Keep rejected samples JSON-safe so an invalid value cannot overwrite
        # the original failure when direct_return saves its report.
        row["q"] = np.where(np.isfinite(q), q, None).tolist()
        for name, value in (("received_s", stamp), ("latency_s", latency)):
            if isinstance(value, (int, float, np.floating)) and not isinstance(value, bool) and np.isfinite(value):
                row[name] = float(value)
            else:
                row[f"raw_{name}"] = repr(value)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise RuntimeError("Invalid joint feedback during return")
        if (row["received_s"] is None or row["latency_s"] is None
                or not 0 <= latency < 0.2 or not 0 <= time.monotonic() - stamp < 0.3):
            raise TimeoutError("Invalid or stale joint feedback time during return")
        row["error_deg"] = float(max(abs(q - OBSERVE)))  # Diagnostic only.
        robot.check_fault()
        if np.any(q < bounds[:, 0]) or np.any(q > bounds[:, 1]):
            raise RuntimeError("Joint limit exceeded during return")
        if last is not None:
            old, old_stamp = last
            dt = stamp - old_stamp
            if not 0 < dt < 0.3 or max(abs(q - old)) > 30 * dt + 0.05:
                raise RuntimeError("Discontinuous or excessive joint speed during return")
        last = q.copy(), stamp
        opening = robot.client.get_pro_gripper_angle(14)
        print(f"[F100] return #{len(samples)} angle={opening!r} status=not queried", flush=True)
        if not is_observation_opening(opening):
            raise RuntimeError("F100 opening changed during return")
        in_position = _arrival_flag(row, "is_in_position", robot.client.is_in_position(target, 0))
        moving = _arrival_flag(row, "is_moving", robot.client.is_moving())
        if time.monotonic() - stamp >= 0.3:
            raise TimeoutError("Stale joint feedback during observation arrival checks")
        if in_position != 1 or moving != 0:
            settled_at = None
            continue
        if settled_at is None or max(abs(q - settled_at[1])) > 0.02:
            settled_at = stamp, q.copy()
        if stamp - settled_at[0] >= 0.3:
            _check_direct_idle(robot.client, report, "at_arrival")
            now = time.monotonic()
            if now >= deadline or now - stamp >= 0.3:
                raise TimeoutError("Late observation arrival confirmation")
            report["final_sdk_deg"] = values
            return
    raise TimeoutError(
        "Observation return did not arrive and settle within 60 seconds "
        f"(last is_in_position={in_position}, is_moving={moving})"
    )


def preflight(robot, line, ref, fresh, previous):
    client = robot.client
    paused = client.is_motor_pause()
    if type(paused) is not int or paused not in (0, 1):
        raise RuntimeError("Unknown motor pause state")
    if paused and not previous:
        raise RuntimeError("Motor paused with no matching stopped target. Cannot safely resume.")
    check_arm(client, line, ref, fresh, stopped_drive=bool(paused))
    robot.check_fault()
    stationary(robot, line.start, 0.3)
    enc = client.get_servo_encoders()
    if not isinstance(enc, list) or len(enc) != 6 or any(type(x) is not int for x in enc):
        raise RuntimeError("Missing encoder feedback at the return start")
    if previous and np.max(abs(np.subtract(enc, previous["encoder_end"]["get_servo_encoders"]["result"]))) > 7200:
        raise RuntimeError("Encoders differ from the stopped Lift trial")
    if not previous:
        # An independently positioned, idle arm has no previous endpoint to compare with.
        raw, anchor = np.asarray(ref["get_servo_encoders"]), np.asarray(ref["get_angles"])
        ratio = (raw - ref["get_zero_pos"]) / anchor
        scale = np.sign(ratio) * np.median(abs(ratio))
        if (not np.all(np.isfinite(scale) & (abs(ratio - scale) < 100))
                or not np.all(abs((enc - raw) / scale - (line.start - anchor)) <= 0.4)):
            raise RuntimeError("Encoders disagree with the measured return start")
    if paused or previous.get("trajectory_rejection"):
        last = next((w["arm"] for w in reversed(previous["writes"]) if w["arm_acknowledged"]), None)
        if last is None:
            raise RuntimeError("Missing acknowledged target for resume")
        target_deg = (np.trunc(np.array(last) * 100) / 100).tolist()
        in_position = client.is_in_position(encode_sdk_angles(target_deg), 0)
        if type(in_position) is not int or in_position != 1:
            raise RuntimeError("Previous target is not at rest")
    opening = return_opening(client, allow_closed=True)
    if opening == 25 and (previous.get("terminal_stop") or previous.get("grip_motion_rejection")
                          or previous.get("trajectory_rejection")):
        if previous.get("grip_motion_rejection"):
            held = previous["grip_motion_rejection"]["sample"]["sdk_opening"]
            status = previous["last_f100_status"]["value"]
        elif previous.get("trajectory_rejection"):
            held = previous["trajectory_rejection"]["observation"]["sdk_opening"]
            status = previous["last_f100_status"]["value"]
        else:
            held = previous["terminal_stop"]["opening_sdk"]
            status = previous["f100_status_after_stop"]
        target = next((w["opening"] for w in reversed(previous["writes"]) if w["gripper_acknowledged"]), None)
        if held != 27 or target != 25 or status != 2:
            raise RuntimeError("Closed F100 does not match the last verified 30 mm grip")
    # A fresh run can find the jaw already open after an interrupted reset.
    # Confirm it again on this connection before any possible drive resume.
    for _ in range(2):
        stationary(robot, line.start, 0.075)
        if return_opening(client, allow_closed=True) != opening:
            raise RuntimeError("F100 changed during the empty-jaw check")
    return paused, opening


def reset_jaw(robot, start, opening, report):
    """With the arm stationary, send one calibrated target and wait for settled feedback."""
    client = robot.client
    if type(opening) is not int or return_opening(client, allow_closed=True) != opening:
        raise RuntimeError("F100 changed before adjusting the empty jaw")
    if opening == 88:
        return
    opening_wider = opening < 88
    samples = report["jaw_reset"] = []
    if robot.call("set_pro_gripper_angle", 87, 14) != 1:
        raise RuntimeError("F100 opening was not acknowledged")
    deadline = time.monotonic() + 12
    settled, previous = 0, opening
    recheck = None
    while time.monotonic() < deadline:
        stationary(robot, start, 0.075)
        sampled = time.monotonic()
        angle = client.get_pro_gripper_angle(14)
        status = client.get_pro_gripper_status(14)
        samples.append(dict(angle=angle, status=status))
        robot.check_fault()
        if type(status) is not int or status not in (0, 1, 2, 3):
            raise RuntimeError(f"Unexpected F100 status during reset: {status!r}")
        # The calibrated command is 87, with settled feedback at 88.
        lo, hi = (previous, 88) if opening_wider else (87, max(previous, 88))
        if type(angle) is not int or not lo <= angle <= hi:
            raise RuntimeError(f"Unexpected F100 travel during reset: {angle!r}")
        # Recheck at most one contact indication while opening. At the first
        # arrival at 88, require observed travel before it and a stable jaw after it.
        if status == 2:
            arrived = angle == 88 and opening < previous < 88
            if len(samples) >= 2 and samples[-2]["status"] == 2:
                raise RuntimeError(
                    f"F100 reset stopped: consecutive status 2 at openings {previous} and {angle}. "
                    "Stable opening 88 not confirmed. No send_angles call."
                )
            if not opening_wider or recheck is not None or not (previous < angle < 88 or arrived):
                raise RuntimeError(f"F100 reported contact during reset at opening {angle}")
            recheck = report["jaw_recheck"] = dict(
                sample=len(samples), before=previous, flagged=angle, started_s=sampled, settled=False,
                at_target=arrived,
            )
        elif recheck is not None and recheck["at_target"]:
            now = time.monotonic()
            elapsed = now - recheck.get("confirmed_s", recheck["started_s"])
            if angle != 88 or status not in (1, 3) or not 0 < elapsed <= JAW_RECHECK_S:
                raise RuntimeError(f"F100 contact at 88 not cleared: {angle=}, {status=}, gap={elapsed:.3f}s")
            recheck.update(after=angle, confirmed_s=now, confirmations=settled + 1)
        elif recheck is not None and "after" not in recheck:
            elapsed = time.monotonic() - recheck["started_s"]
            recheck.update(after=angle, elapsed_s=elapsed)
            if not 0 < elapsed <= JAW_RECHECK_S or angle <= previous:
                raise RuntimeError("F100 contact report not cleared by fresh opening travel")
        previous = angle
        settled = settled + 1 if angle == 88 and status in (1, 3) else 0
        if settled >= 3 and time.monotonic() < deadline:
            if recheck is not None:
                recheck["settled"] = True
            return
    raise TimeoutError("F100 did not settle at 88")


def move(robot, line, ref, fresh, paused, opening, report, *, parked=None, previous=None):
    client = robot.client
    try:
        if opening != 88:
            if parked is None and previous is None:
                raise RuntimeError("Missing verified return start")
            reset_jaw(robot, line.start if parked is None else parked, opening, report)
            if parked is None and preflight(robot, line, ref, fresh, previous) != (paused, 88):
                raise RuntimeError("Arm or F100 state changed during reset")
        if paused:
            if client.resume() != 1 or client.is_motor_pause() != 0:
                raise RuntimeError("Drive did not resume")
            stationary(robot, line.start, 0.6)
        check_arm(client, line, ref, fresh)
        if parked is not None:
            check_observation(robot, line, ref, fresh, parked, expected=88)
            report.update(arrived=True, attempts=0, final_sdk_deg=robot.read()[0])
            return
        supervise(robot, line, ref, fresh, report, execute=True)
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["stop"] = robot.stop_and_observe()
        print("STOP", report["stop"])
        raise


def check_observation(robot, line, ref, fresh, q, *, expected):
    """Allow a no-op only at the stopped observation pose, with no pending resume."""
    check_arm(robot.client, line, ref, fresh)
    robot.check_fault()
    stationary(robot, q, 0.3)
    if max(abs(q - line.goal)) > 0.15 or max(abs(robot.read()[0] - line.goal)) > 0.15:
        raise RuntimeError("Observation pose changed")
    if return_opening(robot.client, allow_closed=True) != expected:
        raise RuntimeError("F100 changed at the observation pose")


def verified_stop(trial, reference):
    """Evidence for a stopped drive only. A new route still needs CAD and PhysX."""
    try:
        stop = trial["stop"]
        positions = np.asarray([sample["q_deg"] for sample in stop["samples"]], dtype=float)
        end = trial["encoder_end"]
        enc = end["get_servo_encoders"]["result"]
        sent = [w for w in trial["writes"] if w.get("arm") is not None and not w.get("send_budget_held")]
        last = np.asarray(sent[-1]["arm"], dtype=float)
        return (
            trial["kind"] == "wrist_execute" and trial["motion_commands"] > 0
            and not any(trial.get(k) for k in ("physical_start_checks", "end_check_error", "camera_cleanup_error"))
            and all(trial[key] == reference[key] for key in (
                "policy_sha256", "arm_firmware", "f100_firmware", "wrist_fk_correction", "camera_serial", "control_hz"
            ))
            and end["get_zero_pos"]["result"] == reference["encoder_end"]["get_zero_pos"]["result"]
            and len(enc) == 6 and all(type(x) is int for x in enc)
            and stop["stop_acknowledged"] is True and stop["post_stop_stationary"] is True and stop["error"] is None
            and positions.shape == (6, 6) and np.isfinite(positions).all()
            and np.ptp(positions, axis=0).max() <= 0.020001
            and all(w["arm_acknowledged"] is True for w in sent)
            and last.shape == (6,) and np.max(abs(last - positions[-1])) <= 0.05
        )
    except (IndexError, KeyError, TypeError, ValueError):
        return False


def completed_trial(run, plan):
    """Never fall back to an older success after an interrupted/failed real run."""
    old = json.loads(_checked(plan["completed_trial"], plan["completed_sha256"]))
    latest = max(run.parent.glob("trial_*/wrist_execute_*"), key=lambda p: p.stat().st_mtime_ns, default=None)
    if latest is None:
        raise ValueError("No manual lift recorded")
    source = latest / "result.json"
    data = source.read_bytes()
    trial = json.loads(data)
    # A later return may have replaced the controller's pending target.
    for record in run.parent.glob("trial_*/return.json"):
        if record.stat().st_mtime_ns > source.stat().st_mtime_ns:
            returned = json.loads(record.read_bytes())
            if returned.get("attempts") or returned.get("error"):
                raise ValueError("A later return superseded the Lift stop")
    digest = hashlib.sha256(data).hexdigest()
    if trial.get("error") and verified_stop(trial, old):
        return source, digest, trial
    if trial.get("grip_motion_rejection") or trial.get("trajectory_rejection"):
        reviewed = STOP_REPORT_SHA if trial.get("grip_motion_rejection") else TRAJECTORY_STOP_SHA
        if (digest == reviewed and trial["stop"]["stop_acknowledged"]
                and trial["stop"]["post_stop_stationary"] and trial["stop"]["error"] is None):
            return source, digest, trial
        raise ValueError(f"No empty return from an interrupted lift using unverified stop evidence at {source}")
    if not (
        trial["kind"] == "wrist_execute" and trial["motion_commands"] > 0
        and not any(trial.get(k) for k in ("error", "end_check_error", "camera_cleanup_error", "physical_start_checks"))
        and trial["real_lift_20mm_verified"] and trial["real_goal_hold_verified"]
        and trial["f100_status_after_stop"] == 2
        and trial["goal_hold_evidence"]["seconds"] >= 2 and trial["terminal_stop"]["physical"]
        and trial["stop"]["stop_acknowledged"] and trial["stop"]["post_stop_stationary"]
        and trial["stop"]["error"] is None
        and trial["goal_hold_evidence"]["goal_base_m"] == old["goal_hold_evidence"]["goal_base_m"]
        and all(trial[key] == old[key] for key in (
            "policy_sha256", "arm_firmware", "f100_firmware", "wrist_fk_correction", "camera_serial", "control_hz"
        ))
        and trial["encoder_end"]["get_zero_pos"]["result"] == old["encoder_end"]["get_zero_pos"]["result"]
    ):
        raise ValueError(f"Last real trial lacks a confirmed stopped endpoint: {source}")
    return source, digest, trial


def return_inputs():
    """Files that define the PhysX empty-jaw scene, including its measured arm response."""
    from lift_wrist_manual import LIFT, ROOT, common_simulation_inputs

    yield from common_simulation_inputs()
    yield Path(__file__).resolve()
    yield LIFT / "wrist_region50_20261217.8cCtwBOt/singleView19.npz"
    yield ROOT / "scripts/lift_wrist_home.py"
    yield ROOT / "scripts/lift_wrist_return_cad.py"
    yield ROOT / "scripts/lift_wrist_return_sim.py"


def return_key(start, opening=None):
    files = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in return_inputs()}
    inputs = [np.asarray(start, dtype=float).tolist(), OBSERVE, opening, SHA256, files]
    return hashlib.sha256(json.dumps(inputs, sort_keys=True, allow_nan=False).encode()).hexdigest()


def cached_simulation(folder, key):
    """Only the old simulation and its trace may be reused. Always bind them to fresh CAD."""
    for stamp in folder.parent.parent.glob(f"trial_*/{folder.name}/physx-{key}.sha256"):
        sim = stamp.parent / "approach_audit.json"
        try:
            plan = json.loads(_checked(stamp.parent / "home.json", stamp.read_text().strip()))
            if plan["simulation_key"] != key:
                continue
            _checked(sim, plan["simulation_sha256"])
            _checked(sim.with_suffix(".npz"), plan["trace_sha256"])
        except (OSError, ValueError, TypeError, KeyError):
            continue
        return sim, plan["simulation_sha256"], plan["trace_sha256"]
    return None


class ClearanceError(ValueError):
    """The direct path failed the geometric checks before any motion."""


def clearance_details(data):
    """Show why a route failed without treating a diagnostic sample as a proof."""
    reasons = []
    for part, gap in data["opening"]["gaps"].items():
        if gap[0] <= 0:
            group = part.replace("/cube", "/cube region (+/-50 mm)")
            reasons.append(f"jaw adjustment {group} {1000 * gap[0]:+.2f} mm")
    for key, label in (
        ("synchronized_table_sample", "synchronized line sample"),
        ("start_table_check", "start with +/-0.2 deg"),
        ("independent_table_check", "independent joint extremes"),
    ):
        case = data.get(key)
        if case and case["clearance_mm"] <= 0:
            reasons.append(f"SDK 88 {label}, {case['link']}/table {case['clearance_mm']:+.2f} mm")
    return "\n".join(reasons) or "Direct path not certified."


def qualify_return(folder, start, template, source, digest, *, opening):
    """Require a direct path and audit the adjustment from the measured F100 opening."""
    folder.mkdir()
    args = ["--start", *map(str, start), "--output", folder]
    key = return_key(start, opening)

    def run_stage(stage, *extra):
        log = folder / f"{stage}.log"
        print(f"Validating the empty return ({stage}). See {log}", flush=True)
        with log.open("x") as stream:
            cmd = ["uv", "run", "--offline", "--no-sync", "python", f"scripts/lift_wrist_return_{stage}.py"]
            try:
                subprocess.run([*cmd, *args, *extra], check=True, stdout=stream, stderr=subprocess.STDOUT,
                               env={**os.environ, "OMP_NUM_THREADS": "4"})
            except subprocess.CalledProcessError as exc:
                route = folder / "route.json"
                if stage == "cad" and route.exists():
                    data = json.loads(route.read_bytes())
                    raise ClearanceError(
                        f"CAD clearance relative to safety margins, not measured contact:\n{clearance_details(data)}\n"
                        f"No jaw or arm command sent. See {route}"
                    ) from exc
                raise ValueError(f"Return {stage} validation failed. See {log}") from exc

    run_stage("cad", "--opening-sdk", str(opening))
    cached = cached_simulation(folder, key)
    if cached is None:
        run_stage("sim", "physics=isaacsim_physx")
        sim = folder / "approach_audit.json"
        sim_sha = hashlib.sha256(sim.read_bytes()).hexdigest()
        trace_sha = hashlib.sha256(sim.with_suffix(".npz").read_bytes()).hexdigest()
    else:
        sim, sim_sha, trace_sha = cached
        print(f"Rechecking the matching PhysX return against fresh CAD. See {sim}", flush=True)
    proof = folder / "proof.json"
    plan = dict(
        template, route=str(folder / "route.json"), proof=str(proof), simulation=str(sim),
        proof_sha256=hashlib.sha256(proof.read_bytes()).hexdigest(),
        simulation_sha256=sim_sha, trace_sha256=trace_sha,
        simulation_key=key, start_opening_sdk=opening,
    )
    if source.name == "measured_start.json":
        plan.pop("completed_trial", None)
        plan.pop("completed_sha256", None)
        plan.update(measured_start=str(source), measured_start_sha256=digest)
    else:
        plan.update(completed_trial=str(source), completed_sha256=digest)
    path = folder / "home.json"
    data = json.dumps(plan, indent=2).encode()
    path.write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    result = load_plan(path, sha)
    if return_key(start, opening) != key:
        raise ValueError("Return simulation inputs changed during validation")
    if cached is None:
        (folder / f"physx-{key}.sha256").write_text(sha)
    return result


def read_start(line, ref, fresh, previous=None):
    with NativePro450Interface(HOST) as robot:
        if previous is not None:
            return preflight(robot, line, ref, fresh, previous)
        q = np.asarray(robot.read()[0])
        parked = max(abs(q - line.goal)) <= 0.15
        opening = return_opening(robot.client, allow_closed=True)
        if parked:
            check_observation(robot, line, ref, fresh, q, expected=opening)
        return q, opening


def isolated_read(*args):
    # Pro450Client 4.0.7 keeps a daemon recv loop alive after close(). End the
    # whole read-only session before the next port check or writable connection.
    check_port()
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as worker:
        return worker.submit(read_start, *args).result()


def return_start(run, q):
    """The last STOP can authorize a pause check, never a cached path to a different start."""
    if q.shape != (6,) or not np.isfinite(q).all() or np.max(abs(q - q.round(2))) > 1e-8:
        raise RuntimeError("Expected six measured SDK joint angles at 0.01 degree resolution")
    q = q.round(2)
    if not 90.2 <= q[0] <= 109.8:
        raise RuntimeError(f"J1 {q[0]} outside the checked return sector 90.2 to 109.8 deg")
    plan = json.loads(_checked(PLAN, SHA256))
    try:
        source, digest, previous = completed_trial(run, plan)
    except (ValueError, KeyError, OSError) as exc:
        # No prior command can be resumed in this case. preflight enforces idle drives.
        print(f"No usable prior stop ({exc}). Only an independently verified idle start is eligible.")
        previous = {}
    if previous:
        stop = previous.get("stop", {}).get("samples")
        start = np.asarray(stop[-1]["q_deg"] if stop else previous["samples"][-1]["current_sdk_angles"])
        if start.shape != (6,) or not np.isfinite(start).all() or np.max(abs(start - q)) > 0.05:
            previous = {}
    if not previous:
        start = q.copy()
        source = run / "measured_start.json"
        source.write_text(json.dumps({"sdk_deg": start.tolist(), "resume_allowed": False}))
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
    interrupted = bool(previous.get("error") or previous.get("grip_motion_rejection")
                       or previous.get("trajectory_rejection"))
    evidence = {"interrupted_trial": str(source), "interrupted_sha256": digest} if interrupted else {}
    return start, plan, source, digest, previous, evidence


def plan_return(run, q, ref, fresh, opening):
    start, plan, source, digest, previous, evidence = return_start(run, q)
    line, baseline, mode = qualify_return(run / "home", start, plan, source, digest, opening=opening)
    if baseline != ref or mode != fresh:
        raise ValueError("Return reference changed")
    if not np.array_equal(line.start, start) or not np.array_equal(line.goal, OBSERVE):
        raise ValueError("Unexpected direct return route")
    return line, previous, evidence


def return_to_observation(run=None, *, check_only=False):
    """Return True only if camera acquisition may start. No grasp is started here."""
    if not check_only and not sys.stdin.isatty():
        raise SystemExit("An interactive terminal is required")
    if run is None:
        root = Path("outputs/lift/wrist_manual").resolve()
        root.mkdir(parents=True, exist_ok=True)
        run = Path(tempfile.mkdtemp(prefix="trial_", dir=root))
    print("Empty return: joint and F100 feedback only. No camera.", flush=True)
    line, ref, fresh = load_plan(PLAN, SHA256)
    if not np.array_equal(line.goal, OBSERVE):
        raise ValueError("Unexpected observation pose")
    q, opening = isolated_read(line, ref, fresh)
    print(f"Measured SDK angles {q.tolist()}, F100 {opening}.", flush=True)
    parked = q if max(abs(q - line.goal)) <= 0.15 else None
    if parked is not None and opening == 88:
        report = dict(arrived=True, attempts=0, final_sdk_deg=q.tolist(), opening=opening, already_at_pose=True)
        (run / "return.json").write_text(json.dumps(report))
        print("Already at observation pose, F100 88. No return command needed.", flush=True)
        return True
    previous = None
    report = {}
    if parked is None:
        line, previous, report = plan_return(run, q, ref, fresh, opening)
        state = isolated_read(line, ref, fresh, previous)
        if state[1] != opening:
            raise RuntimeError("F100 changed during return validation")
        if not check_only and "interrupted_trial" in report:
            print("The last grasp was interrupted. HOME confirms the cube is back on the table and the jaw is empty.")
        print(f"Planned direct target: send_angles({OBSERVE}, 1)")
    else:
        state = (0, opening)
        print(f"Already at observation pose. Only the empty F100 will adjust from {opening} to 88.")
    if check_only:
        print("Read-only checks passed. No motion commands sent.")
        return False
    if parked is None:
        print(f"Motor pause {state[0]}. Confirm the cube is on the marked table area and both fingers are clear.")
        print("HOME first verifies or adjusts the empty jaw to 88, then resumes if paused and returns at speed 1.")
    termios.tcflush(sys.stdin, termios.TCIFLUSH)
    if input("Empty jaw, clear sweep, E-stop ready? Type HOME to move, Enter to cancel > ") != "HOME":
        print("Cancelled. No motion commands sent.")
        return False
    check_port()
    try:
        with NativePro450Interface(HOST, writable=True, gripper_range=(25, 87)) as robot:
            if parked is None:
                if preflight(robot, line, ref, fresh, previous) != state:
                    raise RuntimeError("Robot changed while waiting for operator")
            else:
                check_observation(robot, line, ref, fresh, parked, expected=opening)
            move(robot, line, ref, fresh, *state, report, parked=parked, previous=previous)
        if not report.get("arrived") or line.attempted != (parked is None):
            raise RuntimeError("Return did not confirm a stationary arrival")
    finally:
        report["attempts"] = int(line.attempted)
        (run / "return.json").write_text(json.dumps(report))
    print("Arrived", report["final_sdk_deg"])
    return True


def standalone_return(*, check_only=False):
    """Re-read only after an operator-requested recheck of a blocked preflight."""
    root = Path("outputs/lift/wrist_manual")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another manual lift or return is already running.") from None
        while True:
            try:
                return return_to_observation(check_only=check_only)
            except ClearanceError as exc:
                if check_only:
                    raise
                print(f"Return BLOCKED. {exc}", file=sys.stderr)
                termios.tcflush(sys.stdin, termios.TCIFLUSH)
                if input("After approved on-site recovery to a different stationary empty pose, "
                         "type RECHECK for a fresh check, Enter to exit > ") != "RECHECK":
                    print("Cancelled. No motion commands sent.")
                    return False


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Report direct return feasibility without motion")
    args = parser.parse_args()
    try:
        standalone_return(check_only=args.check_only)
    except ClearanceError as exc:
        print(f"Return BLOCKED. {exc}", file=sys.stderr)
        sys.exit(2)
    except (RuntimeError, ValueError, TimeoutError) as exc:
        sys.exit(f"Return blocked: {exc}")
