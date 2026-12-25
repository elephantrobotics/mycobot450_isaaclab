"""Continuous Lift orchestration; scene resets never contain SDK motion commands."""

import json
import math
import time
import uuid
from pathlib import Path


class GoalHold:
    """Require fresh, distinct observations of a lifted cube held near its goal."""

    def __init__(self, seconds=2.0):
        self.seconds, self.elapsed, self.previous = seconds, 0.0, None
        self.was_good = False
        self.anchor = self.goal = None

    def update(self, scene, max_gap):
        stamp = scene["robot_sample_s"]
        if self.previous is not None and stamp <= self.previous:
            return self.elapsed >= self.seconds
        good = (
            scene["cube_position_m"][2] > 0.08 and math.dist(scene["cube_position_m"], scene["goal_position_m"]) < 0.03
        )
        dt = 0.0 if self.previous is None else stamp - self.previous
        # Contact-solver velocity can oscillate while the cube stays still. Use
        # displacement over the whole hold window, not an instantaneous velocity.
        continuous = (
            good
            and self.was_good
            and 0 < dt <= max_gap
            and self.goal == scene["goal_position_m"]
            and math.dist(self.anchor, scene["cube_position_m"]) <= 0.005
        )
        self.elapsed = self.elapsed + dt if continuous else 0.0
        if not continuous:
            self.anchor = list(scene["cube_position_m"]) if good else None
            self.goal = list(scene["goal_position_m"])
        self.was_good = good
        self.previous = stamp
        return self.elapsed >= self.seconds


def transition_packet(contract, calibration, hz, run_id, seq, angles, stamp, *, reset_id=None):
    q = [
        math.radians(a - zero) * sign
        for a, zero, sign in zip(angles, calibration["joint_zero_deg"], calibration["joint_sign"], strict=True)
    ]
    packet = dict(
        schema=1,
        type="lift_robot_state",
        run_id=run_id,
        seq=seq,
        monotonic_s=stamp,
        state="read_only",
        frame="base_link",
        policy_sha256=contract["policy_sha256"],
        control_hz=hz,
        q_rad=q,
        dq_rad_s=[0.0] * 6,
        target_rad=q,
        opening=1.0,
        opening_velocity_s=0.0,
        sent=False,
        homing=True,
    )
    if reset_id is not None:
        packet["scene_reset_id"] = reset_id
    return packet


def run_cycles(
    robot,
    receiver,
    publisher,
    *,
    contract,
    calibration,
    control_hz,
    home,
    episode,
    report_path,
    max_episodes=0,
    clock=time.monotonic,
    sleep=time.sleep,
    progress=None,
):
    """Home -> acknowledged random scene reset -> grasp/hold -> verified stop.

    `home(feedback)` and `episode()` own their motion and stop handling. This
    coordinator never restarts a failed round. Detailed reports rotate in place;
    the append-only journal contains only one compact record per completed round.
    """
    if type(max_episodes) is not int or max_episodes < 0:
        raise ValueError("max_episodes must be a nonnegative integer")
    path = Path(report_path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    last_path = path.with_name(path.stem + "_last_episode.json")
    journal = path.with_name(path.stem + "_episodes.jsonl")
    result = dict(
        mode="continuous",
        completed_episodes=0,
        error=None,
        interrupted=False,
        stage="waiting_for_scene",
        journal=str(journal),
        last_episode_report=str(last_path),
    )
    transition = None
    motion_started = False

    def save(stage):
        result["stage"] = stage
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        temporary.replace(path)
        if progress:
            progress(dict(event="lift_cycle", **result))

    def wait_scene(predicate, timeout, resend=None):
        until, next_send = clock() + timeout, clock()
        while clock() < until:
            scene = receiver.poll()
            if scene is not None and predicate(scene):
                return scene
            if resend is not None and clock() >= next_send:
                resend()
                next_send = clock() + 0.1
            sleep(0.01)
        raise TimeoutError("Scene transition acknowledgement timed out")

    try:
        save("waiting_for_scene")
        ready = wait_scene(lambda p: p["policy_sha256"] == contract["policy_sha256"], 10)
        if (
            "scene_reset_id" not in ready
            or ready["state"] not in ("read_only", "stopped")
            or ready.get("session_phase") not in ("idle", "stopped")
        ):
            raise RuntimeError("Start an idle current-version lift_live.py before continuous deployment")
        if ready.get("control_hz") != control_hz:
            raise RuntimeError("Scene/control frequencies differ")
        scene_id = ready["run_id"]
        while not max_episodes or result["completed_episodes"] < max_episodes:
            save("homing")
            motion_started = True
            home_id, sequence = uuid.uuid4().hex, 0

            def feedback(row, home_id=home_id):
                nonlocal sequence, transition
                transition = transition_packet(
                    contract, calibration, control_hz, home_id, sequence, row["q_deg"], row["received_monotonic_s"]
                )
                publisher.publish(transition)
                sequence += 1

            homed = home(feedback)
            result["last_home"] = {k: v for k, v in homed.items() if k not in ("samples", "stop")}
            if homed.get("interrupted"):
                raise KeyboardInterrupt
            if not homed.get("passed"):
                raise RuntimeError(f"Home failed: {homed.get('error')}")
            if homed.get("initial_gripper_sdk") != 100:
                raise RuntimeError("Home did not verify initial F100 opening 100")
            save("resetting_scene")
            reset_id = uuid.uuid4().hex

            def reset_request(home_id=home_id, reset_id=reset_id):
                nonlocal sequence, transition
                angles, stamp, _ = robot.read_state(timeout=0.1)
                transition = transition_packet(
                    contract, calibration, control_hz, home_id, sequence, angles, stamp, reset_id=reset_id
                )
                if max(abs(a - b) for a, b in zip(transition["q_rad"], contract["home_rad"], strict=True)) > 0.0025:
                    raise RuntimeError("Real arm left home before scene reset")
                publisher.publish(transition)
                sequence += 1

            scene = wait_scene(lambda p, reset_id=reset_id: p.get("scene_reset_id") == reset_id, 10, reset_request)
            if scene["run_id"] != scene_id or not scene["physics_continuous"]:
                raise RuntimeError("Scene restarted or failed during reset")
            result["initial_cube_position_m"] = scene["cube_position_m"]
            result["goal_position_m"] = scene["goal_position_m"]
            save("grasping")
            trial = episode()
            last_path.write_text(json.dumps(trial, indent=2) + "\n")
            result["last_episode"] = {
                k: trial.get(k)
                for k in (
                    "run_id",
                    "success",
                    "end_reason",
                    "error",
                    "commands_sent",
                    "gripper_invalid_reads",
                    "gripper_recoveries",
                    "io_pause_cycles",
                    "success_hold_s",
                )
            }
            if trial.get("end_reason") == "interrupted":
                raise KeyboardInterrupt
            if trial.get("error") or not trial.get("success"):
                raise RuntimeError(f"Episode did not complete: {trial.get('error') or trial.get('end_reason')}")
            if not (trial.get("stop") or {}).get("post_stop_stationary") or not (trial.get("gripper_hold") or {}).get(
                "acknowledged"
            ):
                raise RuntimeError("Episode stop/hold was not verified")
            terminal = trial["terminal_packet"]

            def resend_stop(terminal=terminal):
                terminal["seq"] += 1
                terminal["published_monotonic_s"] = clock()
                publisher.publish(terminal)

            save("waiting_for_stop_echo")
            wait_scene(
                lambda p, trial_id=trial["run_id"]: (
                    p["run_id"] == scene_id and p["robot_run_id"] == trial_id and p["state"] == "stopped"
                ),
                5,
                resend_stop,
            )
            result["completed_episodes"] += 1
            with journal.open("a") as stream:
                stream.write(
                    json.dumps(
                        dict(
                            episode=result["completed_episodes"],
                            cube_position_m=result["initial_cube_position_m"],
                            goal_position_m=result["goal_position_m"],
                            **result["last_episode"],
                        )
                    )
                    + "\n"
                )
            save("episode_complete")
    except KeyboardInterrupt:
        result["interrupted"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if motion_started and (result["interrupted"] or result["error"]):
            # Also covers interruption between callbacks/while opening F100.
            try:
                result["stop"] = robot.stop_and_observe(clock=clock, sleep=sleep)
                if not result["stop"].get("post_stop_stationary"):
                    result["error"] = result["error"] or "Exit stop was not verified"
            except Exception as exc:
                result["error"] = result["error"] or f"Exit stop failed: {exc}"
            opening = None
            try:
                opening = robot.call("get_pro_gripper_angle", 14, timeout=0.2)
                if type(opening) not in (int, float) or not math.isfinite(opening) or not 0 <= opening <= 100:
                    raise RuntimeError("Invalid F100 feedback during exit hold")
                result["gripper_hold_acknowledged"] = (
                    robot.call("set_pro_gripper_angle", round(opening), 14, timeout=0.2) == 1
                )
                if not result["gripper_hold_acknowledged"]:
                    raise RuntimeError("F100 exit hold was not acknowledged")
            except Exception as exc:
                result["exit_hold_error"] = str(exc)
                result["error"] = result["error"] or f"Exit gripper hold failed: {exc}"
            if transition is not None and result["stage"] in ("homing", "resetting_scene"):
                terminal = {k: v for k, v in transition.items() if k not in ("homing", "scene_reset_id")}
                stop = result.get("stop") or {}
                if stop.get("samples") and "stop_request_monotonic_s" in stop:
                    last = stop["samples"][-1]
                    q = [
                        math.radians(a - zero) * sign
                        for a, zero, sign in zip(
                            last["q_deg"], calibration["joint_zero_deg"], calibration["joint_sign"], strict=True
                        )
                    ]
                    terminal.update(
                        q_rad=q,
                        target_rad=q,
                        dq_rad_s=[0.0] * 6,
                        monotonic_s=stop["stop_request_monotonic_s"] + last["received_after_stop_s"],
                    )
                if type(opening) in (int, float) and math.isfinite(opening) and 0 <= opening <= 100:
                    terminal["opening"] = (opening - calibration["gripper_pinch_sdk"]) / (
                        calibration["gripper_open_sdk"] - calibration["gripper_pinch_sdk"]
                    )
                    terminal["opening_velocity_s"] = 0.0
                terminal.update(
                    state="fault" if result["error"] else "stopped",
                    seq=terminal["seq"] + 1,
                    published_monotonic_s=clock(),
                )
                publisher.publish(terminal)
        save("interrupted" if result["interrupted"] else "failed" if result["error"] else "completed")
    return result
