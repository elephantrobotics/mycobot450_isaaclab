# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["pymycobot==4.0.7", "numpy==2.3.1"]
# ///
"""Return an empty F100 to the reviewed observation pose. No policy or camera is started."""

import argparse
import json
import signal
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mycobot450_isaaclab.utils.lift_wrist_return import (  # noqa: E402
    ObservationReturn,
    _checked,
    check_return_idle,
)
from mycobot450_isaaclab.utils.robot_interface import NativePro450Interface  # noqa: E402


def load_plan(path, sha):
    plan = json.loads(_checked(path, sha))
    line = ObservationReturn(plan["route"], plan["proof"], plan["proof_sha256"])
    ref = json.loads(_checked(plan["reference"], plan["reference_sha256"]))
    sim = json.loads(_checked(plan["simulation"], plan["simulation_sha256"]))
    traces = Path(plan["simulation"]).with_suffix(".npz")
    _checked(traces, plan["trace_sha256"])
    if not (
        sim["motion_commands"] == 0
        and sim["num_envs"] == len(sim["lost_after_high"]) > 0
        and not any(sim["lost_after_high"])
        and 0 <= sim["force"] <= 0.05
        and 0 <= sim["max_shift"] <= 0.002
        and 0 <= sim["end_open_error"] <= 1
        and 0 <= sim["final_deg"] <= 0.2
        and 0 <= sim["span"] <= 0.15
        and plan["fresh_mode"] in (0, 1)
    ):
        raise ValueError("Observation return simulation or drive configuration rejected")
    with np.load(traces, allow_pickle=False) as data:
        poses = np.rad2deg(data["qlog"].astype(float)) - np.asarray(plan["model_zero_deg"])
    if poses.shape != (sim["ticks"], sim["num_envs"], 6) or not np.isfinite(poses).all():
        raise ValueError("Invalid simulation feedback")
    for trace in poses.transpose(1, 0, 2):
        if abs(trace[0] - line.start).max() > 0.05 or abs(trace[-1] - line.goal).max() > 0.15:
            raise ValueError("Simulation endpoints do not match the reviewed route")
        for i, q in enumerate(trace):
            line.observe(q, i / 30)
        line.previous = line.speed_sample = None
        line.progress = 0.0
    return line, ref, plan["fresh_mode"]


def check_arm(client, line, ref, fresh, *, stopped_drive=False):
    if stopped_drive:
        # For the operator's preflight only. The actual send always requires idle drives.
        if (client.is_moving(), client.is_paused(), client.is_motor_pause()) != (0, 0, 1):
            raise RuntimeError("Expected a stationary drive after terminal STOP")
    else:
        check_return_idle(client)
    for method, value in (
        ("is_power_on", 1),
        ("get_control_mode", 0),
        ("get_fresh_mode", fresh),
        ("get_collision_mode", 1),
        ("get_free_move_mode", 0),
        ("get_error_information", 0),
        ("get_servo_status", [0] * 6),
        ("get_motors_run_err", [0] * 6),
        ("get_system_version", 2.0),
        ("get_modified_version", 0),
        ("get_zero_pos", ref["get_zero_pos"]),
    ):
        actual = getattr(client, method)()
        if actual != value:
            raise RuntimeError(f"{method} returned {actual!r}, expected {value!r}")
    for method in ("get_joint_min_angle", "get_joint_max_angle"):
        if [getattr(client, method)(i) for i in range(1, 7)] != ref[method]:
            raise RuntimeError(f"{method} changed since validation")
    if not (
        np.all(line.low > np.array(ref["get_joint_min_angle"]) + 1)
        and np.all(line.high < np.array(ref["get_joint_max_angle"]) - 1)
    ):
        raise RuntimeError("Reviewed path outside robot limits")
    version = client.get_pro_gripper_firmware_version(14), client.get_pro_gripper_firmware_modified_version(14)
    config = client.get_pro_gripper_speed(14), client.get_pro_gripper_torque(14)
    if version != (1.4, 1) or config != (15, 20):
        raise RuntimeError(f"Unexpected F100 firmware {version} or parameters {config}")


def supervise(robot, line, ref, fresh, report, *, execute=False, clock=time.monotonic, sleep=time.sleep):
    """Monitor one move. The operator separately verifies that the jaw and sweep are clear."""
    client = robot.client
    check_arm(client, line, ref, fresh)
    raw = np.asarray(ref["get_servo_encoders"])
    anchor = np.asarray(ref["get_angles"])
    ratio = (raw - ref["get_zero_pos"]) / anchor
    scale = np.sign(ratio) * np.median(abs(ratio))
    if scale.shape != (6,) or not np.all(np.isfinite(scale) & (abs(ratio - scale) < 100)):
        raise ValueError("Invalid encoder reference")
    samples = report["feedback"] = []
    report.update(target_sdk_deg=line.goal.tolist(), attempts=0, arrived=False)
    recent, stamps = deque(), {}
    started = last_progress = clock()
    best = 0.0
    while True:
        begin = clock()
        values, end, latency = robot.read()
        q, stamp = np.asarray(values), end - latency / 2
        row = dict(s=stamp, q=values)
        samples.append(row)
        if not 0 <= latency < 0.08:
            raise TimeoutError("Slow joint feedback")
        row["cell"] = line.observe(q, stamp)
        phase = (len(samples) - 1) % 4
        if phase == 0:
            opening = row["opening"] = client.get_pro_gripper_angle(14)
            if type(opening) is not int or opening != line.travel_opening:
                raise RuntimeError(f"Open jaw changed: {opening!r}")
        elif phase == 1:
            enc = row["encoders"] = client.get_servo_encoders()
            if not isinstance(enc, list) or len(enc) != 6 or any(type(v) is not int for v in enc):
                raise RuntimeError(f"Invalid encoders: {enc!r}")
            if max(abs((enc - raw) / scale - (q - anchor))) > 0.4:
                raise RuntimeError("Encoder and joint feedback disagree")
        elif phase == 2:
            status = row["grip_status"] = client.get_pro_gripper_status(14)
            if type(status) is not int or status not in (1, 3):
                raise RuntimeError(f"Empty-hand status changed: {status!r}")
        else:
            if client.get_zero_pos() != ref["get_zero_pos"]:
                raise RuntimeError("Saved zero changed")
            robot.check_fault()
        now = stamps[phase] = clock()
        if now - begin >= 0.1 or now - min(stamps.values()) >= 0.1:
            raise TimeoutError("Stale joint, F100 or encoder feedback")
        recent.append((stamp, q))
        while len(recent) > 6 and stamp - recent[1][0] >= 0.3:
            recent.popleft()
        target = line.goal if line.attempted else line.start
        error = max(abs(q - target))
        stable = (
            len(recent) >= 6
            and stamp - recent[0][0] >= 0.3
            and np.ptp([v for _, v in recent], axis=0).max() <= 0.020001
            and max(abs(v - target).max() for _, v in recent) <= 0.15
        )
        if not line.attempted:
            if error > 0.05 or now - started >= 3:
                raise RuntimeError("Unstable or changed observation return start")
            if stable and phase == 3:
                if not execute:
                    check_return_idle(client)
                    if clock() - min(stamps.values()) >= 0.1:
                        raise TimeoutError("Stale observation return preflight")
                    report["preflight"] = True
                    return
                started = last_progress = clock()
                report["request_time"] = time.time()
                line.send_once(robot, opening_stamp=stamps[0], opening=opening, clock=clock)
                report["acknowledged"] = True
                recent.clear()
        else:
            if line.progress - best > 0.005:
                best, last_progress = line.progress, now
            if now - started >= 30 or (error > 0.15 and now - last_progress >= 1.2):
                raise TimeoutError("Observation return stalled or expired")
            if stable and phase == 3:
                check_return_idle(client)
                report.update(arrived=True, elapsed_s=clock() - started, final_sdk_deg=values)
                return
        sleep(max(0, 0.009 - (clock() - begin)))


def run(robot, line, ref, fresh, report, **options):
    try:
        supervise(robot, line, ref, fresh, report, **options)
    except BaseException:
        if line.attempted:
            report["stop"] = robot.stop_and_observe()
        raise
    finally:
        report["attempts"] = int(line.attempted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--execute", action="store_true", help="One real speed-1 move with a verified empty, clear jaw")
    args = parser.parse_args()
    line, ref, fresh = load_plan(args.plan, args.sha256)

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    report = dict(execute=args.execute, plan_sha256=args.sha256, error=None)
    with args.report.open("x") as stream:
        try:
            with NativePro450Interface("192.168.0.232", writable=args.execute) as robot:
                run(robot, line, ref, fresh, report, execute=args.execute)
        except BaseException as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            json.dump(report, stream)
            print(json.dumps({k: v for k, v in report.items() if k != "feedback"}))


if __name__ == "__main__":
    main()
