# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch==2.11.0", "pymycobot==4.0.7"]
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# ///
"""Hybrid Lift: real proprioception, simulated cube, local TorchScript inference.

Read-only by default. Execution requires an independently evaluated model and
explicit hardware calibration. Continuous mode explicitly homes and resets
between successful rounds; neither mode powers on the robot.
"""

import argparse
import json
import math
import signal
import sys
import time
import uuid
from contextlib import nullcontext
from pathlib import Path

import torch

# The uv script environment contains only CPU torch and the robot SDK.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mycobot450_isaaclab.utils.lift_cycles import GoalHold, run_cycles  # noqa: E402
from mycobot450_isaaclab.utils.lift_hybrid import (  # noqa: E402
    QUIET_ARM_WRITE_TICKS,
    LiftHybridController,
    control_schedule,
)
from mycobot450_isaaclab.utils.lift_policy import LiftPolicy, policy_period  # noqa: E402
from mycobot450_isaaclab.utils.lift_telemetry import (  # noqa: E402
    ROBOT_PORT,
    SCENE_PORT,
    validate_robot_state,
    validate_scene_state,
)
from mycobot450_isaaclab.utils.reach_telemetry import TelemetryPublisher, TelemetryReceiver  # noqa: E402
from mycobot450_isaaclab.utils.robot_interface import (  # noqa: E402
    NativePro450Interface,
    Pro450Interface,
    prepare_stream,
)


def check_action_mapping(contract, report, *, control_hz=None):
    """A faster rollout must explicitly qualify its unchanged position-offset mapping."""
    faster = policy_period(contract, control_hz) < contract["policy_dt_s"] - 1e-9
    for key, expected in (
        ("trained_policy_dt_s", contract["policy_dt_s"]),
        ("arm_action_scale_rad", contract.get("arm_action_scale_rad", 0.02)),
        ("gripper_opening_delta", contract.get("gripper_opening_delta", 0.02)),
    ):
        value = report.get(key)
        if value is None and not faster:
            continue  # Older same/slower-rate reports predate these explicit fields.
        if type(value) not in (int, float) or not math.isclose(value, expected, abs_tol=1e-9):
            raise ValueError(f"Validation {key} does not qualify the requested action mapping")


def check_validation(contract, report, calibration=None, *, control_hz=None):
    """Reject assisted rollouts and mismatched/unfinished model evaluations."""
    if report.get("scene_profile", "legacy_dex") != contract.get("scene_profile", "legacy_dex") or report.get(
        "hold_playback", False
    ):
        raise ValueError("Validation must use the bundle's scene and completed episodes")
    check_action_mapping(contract, report, control_hz=control_hz)
    expected_period = policy_period(contract, control_hz)
    if not math.isclose(report.get("policy_dt_s", contract["policy_dt_s"]), expected_period, abs_tol=1e-9):
        raise ValueError("Validation control frequency differs from requested deployment")
    if (
        contract.get("arm_velocity_estimator", "instantaneous") != "finite_difference"
        or report.get("arm_velocity_estimator") != "finite_difference"
    ):
        raise ValueError("Live deployment requires validation with the same finite-difference joint velocity feedback")
    if (
        report.get("mode") != "play"
        or report.get("policy_sha256") != contract["policy_sha256"]
        or report.get("evaluation_complete") is not True
        or report.get("stage") != 2
        or type(report.get("episodes")) is not int
        or report["episodes"] < 64
        or type(report.get("successes")) is not int
        or not 0.9 * report["episodes"] <= report["successes"] <= report["episodes"]
        or report.get("teacher_probability") is not None
    ):
        raise ValueError("Execution requires >=90% independent full-range success over >=64 episodes for this model")
    if calibration is not None:
        span = abs(calibration["gripper_open_sdk"] - calibration["gripper_pinch_sdk"])
        if report.get("synthetic_sdk_gripper_span") != span:
            raise ValueError("Validation must include the calibrated F100 integer feedback and command resolution")


def check_empty_hand_validation(contract, report, calibration, *, control_hz=None, gripper_update_every=1):
    """Require unassisted contact-preserving deployment-loop evidence for this export."""
    check_action_mapping(contract, report, control_hz=control_hz)
    schedule = control_schedule(policy_period(contract, control_hz), gripper_update_every)
    records = report.get("records", [])
    if (
        report.get("kind") != "synthetic_empty_hand_closed_loop"
        or report.get("controller_source") != "policy.pt"
        or report.get("expert_blend") is not None
        or report.get("policy_sha256") != contract["policy_sha256"]
        or report.get("control_hz") != 1 / policy_period(contract, control_hz)
        or report.get("gripper_update_every", 1) != gripper_update_every
        or report.get("gripper_write_phase", 0) != schedule["gripper_write_phase"]
        or (gripper_update_every == 4 and report.get("gripper_write_schedule") != "deferred_fresh")
        or (gripper_update_every == 8 and any(report.get(key) != value for key, value in schedule.items()))
        or report.get("gripper_closing_bias_sdk", 0) != calibration.get("gripper_closing_bias_sdk", 0)
        or report.get("synthetic_sdk_span") != calibration["gripper_open_sdk"] - calibration["gripper_pinch_sdk"]
        or report.get("virtual_gripper") != "physical_contact_response"
        or len(records) < 4
        or report.get("episodes") != len(records)
        or report.get("successes") != len(records)
        or any(
            row.get("success") is not True or row.get("error") is not None or row.get("physics_continuous") is not True
            for row in records
        )
    ):
        raise ValueError(
            "Empty-hand execution requires >=4 successful physical-contact trials matching the policy, "
            "control rate and F100 read/write phase; regenerate --hybrid-validation for the current schedule"
        )


def check_mapping(calibration, *, empty_hand):
    if calibration.get("joint_mapping_verified") is not True:
        raise ValueError("Arm mapping must be verified")
    if empty_hand:
        if calibration.get("gripper_sdk_mapping_verified") is not True:
            raise ValueError("Empty-hand F100 SDK endpoint response must be verified")
    elif calibration.get("gripper_mapping_verified") is not True:
        raise ValueError("Physical F100 opening mapping must be measured for real-object contact")


def robot_packet(controller, measured, run_id, seq, *, sent=False, state="read_only", start_stream=False):
    target = controller.previous_target
    packet = dict(
        schema=1,
        type="lift_robot_state",
        run_id=run_id,
        seq=seq,
        monotonic_s=measured["received"],
        state=state,
        frame="base_link",
        policy_sha256=controller.policy.contract["policy_sha256"],
        control_hz=1 / controller.period,
        q_rad=measured["q_rad"].tolist(),
        dq_rad_s=measured["dq_rad_s"].tolist(),
        target_rad=(measured["q_rad"] if target is None else target).tolist(),
        opening=measured["opening"],
        opening_velocity_s=measured["opening_velocity_s"],
        sent=sent,
        start_stream=start_stream,
    )
    if controller.empty_hand:
        packet["virtual_gripper_target"] = (
            measured["opening"] if controller.virtual_gripper_target is None else controller.virtual_gripper_target
        )
    return packet


def synchronized_scene(packet, robot_state, *, now, max_age_s=0.1):
    """Only use cube physics after it has processed this exact measured pose."""
    validate_scene_state(packet)
    if not packet["physics_continuous"] or packet["state"] in ("fault", "stopped"):
        raise RuntimeError("Virtual cube contact history is invalid; restart the scene")
    if packet["policy_sha256"] != robot_state["policy_sha256"]:
        raise ValueError("Policy and scene bundles differ")
    if packet.get("control_hz", 30) != robot_state.get("control_hz", 30):
        raise ValueError("Controller and scene control frequencies differ")
    if packet["robot_run_id"] != robot_state["run_id"] or packet["robot_seq"] != robot_state["seq"]:
        return None
    if not 0 <= now - packet["monotonic_s"] <= max_age_s or not 0 <= now - packet["robot_sample_s"] <= max_age_s:
        raise TimeoutError("Stale synchronized scene")
    if abs(packet["robot_sample_s"] - robot_state["monotonic_s"]) > 1e-6:
        raise ValueError("Scene echo has a mismatched measurement timestamp")
    if max(abs(a - b) for a, b in zip(packet["mirrored_q_rad"], robot_state["q_rad"], strict=True)) > 1e-5:
        raise ValueError("Scene joints do not match real measured joints")
    return {
        key: torch.tensor([packet[key]], dtype=torch.float32)
        for key in ("cube_position_m", "cube_quaternion_xyzw", "cube_velocity_m_s", "goal_position_m")
    }


def hold_gripper(robot, controller):
    """Hold fresh opening, reconnecting after a cancelled SDK worker if necessary."""
    reconnect = hasattr(robot, "process") and (robot.process is None or not robot.process.is_alive())
    peer = (
        Pro450Interface(
            robot.host,
            robot.port,
            writable=True,
            gripper_range=(controller.pinch, controller.open),
            connect_timeout=2,
            validate_f100_replies=False,
        )
        if reconnect
        else nullcontext(robot)
    )
    with peer as active:
        opening = active.call("get_pro_gripper_angle", 14, timeout=0.2)
        if type(opening) not in (int, float) or not controller.pinch <= opening <= controller.open:
            raise ValueError("Invalid post-stop gripper feedback")
        ack = active.call("set_pro_gripper_angle", round(opening), 14, timeout=0.2)
        return dict(acknowledged=ack == 1, sdk_opening=opening, stationary_verified=False, reconnected=reconnect)


def run(
    controller,
    robot,
    receiver,
    publisher,
    *,
    seconds,
    execute=False,
    clock=time.monotonic,
    sleep=time.sleep,
    progress=None,
    gripper_update_every=1,
    expected_solver_iterations=None,
    expected_physics_device=None,
    stop_on_success=False,
):
    period = controller.period
    if not math.isfinite(period) or not 0.02 <= period <= 0.1 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Invalid Lift period or duration")
    schedule = control_schedule(period, gripper_update_every)
    quiet_tools = gripper_update_every == 8
    if quiet_tools and controller.gripper_update_every != 8:
        raise ValueError("The controller must use the eight-tick feedback age and tool schedule")
    if execute:
        robot.check_ready()
    else:
        robot.check_fault()
    run_id = uuid.uuid4().hex
    start = next_tick = clock()
    result = dict(
        run_id=run_id,
        execute=execute,
        policy_sha256=controller.policy.contract["policy_sha256"],
        empty_hand=controller.empty_hand,
        policy_hz=1 / period,
        sdk_speed=controller.speed,
        carry_action_gain=controller.policy.contract.get("carry_action_gain", 1.0),
        gripper_hz=1 / (period * gripper_update_every),
        gripper_update_every=gripper_update_every,
        **schedule,
        solver_position_iterations=expected_solver_iterations,
        physics_device=expected_physics_device,
        trained_policy_hz=1 / controller.policy.contract["policy_dt_s"],
        trained_policy_dt_s=controller.policy.contract["policy_dt_s"],
        arm_action_scale_rad=controller.scale,
        gripper_opening_delta=controller.gripper_delta,
        gripper_feedback_max_age_s=controller.gripper_feedback_max_age,
        gripper_recovery_max_age_s=controller.gripper_recovery_max_age,
        feedback_max_age_s=controller.feedback_max_age,
        commands_sent=0,
        arm_commands_acknowledged=0,
        gripper_commands_acknowledged=0,
        gripper_read_retries=0,
        gripper_invalid_reads=0,
        gripper_recoveries=0,
        io_pause_cycles=0,
        late_ack_cycles=0,
        held_events=[],
        f100_reply_backend="validated" if getattr(robot, "validate_f100_replies", False) else "native_sdk",
        transport_backend="direct_sdk" if isinstance(robot, NativePro450Interface) else "worker",
        gripper_read_transport="main_connection",
        gripper_write_retries=0,
        gripper_write_recoveries=0,
        send_budget_held_cycles=0,
        scheduled_arm_hold_cycles=0,
        tool_quiet_held_cycles=0,
        gripper_read_requests=0,
        held_control_cycles=0,
        scene_held_cycles=0,
        measurements=0,
        startup_f100_reads=getattr(robot, "startup_f100_reads", []),
        error=None,
        stop=None,
        gripper_hold=None,
        samples=[],
        timings=[],
        success=False,
        success_hold_s=0.0,
        end_reason="timeout",
    )
    latest = None
    recent_robot_states = {}
    last_scene_packet = None
    scene_run_id = None
    attempted_motion = False
    phase = None
    phase_started = clock()
    tick_timing = None
    last_progress = start - 1
    gripper = gripper_received = None
    gripper_pending = False
    write_pause_pending = False
    tool_read_pending = tool_write_pending = False
    next_gripper_write_tick = gripper_update_every // 2
    scene_pending_since = None
    success_hold = GoalHold()

    def mark_phase(name):
        nonlocal phase, phase_started
        now = clock()
        if phase is not None and tick_timing is not None:
            tick_timing[phase + "_ms"] = (now - phase_started) * 1000
        phase, phase_started = name, now

    try:
        while clock() - start < seconds:
            sleep(max(0.0, next_tick - clock()))
            # Do not start a partial final tick and misreport the requested stop
            # time as an I/O deadline failure. Every started regular tick gets
            # its full original period, without extending the run duration.
            if clock() >= start + seconds or next_tick + period > start + seconds:
                break
            bootstrapping = result["measurements"] < 2
            regular_tick = result["measurements"] - 2
            gripper_phase = regular_tick % gripper_update_every
            if quiet_tools:
                tool_read_pending |= not bootstrapping and gripper_phase == schedule["gripper_read_phase"]
                tool_write_pending |= not bootstrapping and gripper_phase == schedule["gripper_write_phase"]
                wants_read = bootstrapping or gripper_pending or write_pause_pending or tool_read_pending
                tool_ready = controller.tool_window_ready()
                read_gripper = wants_read and tool_ready
                write_gripper = not bootstrapping and tool_write_pending and not wants_read and tool_ready
                update_arm = gripper_phase < QUIET_ARM_WRITE_TICKS and not (wants_read or tool_write_pending)
                result["tool_quiet_held_cycles"] += int((wants_read or tool_write_pending) and not tool_ready)
                result["scheduled_arm_hold_cycles"] += int(execute and not bootstrapping and not update_arm)
            else:
                read_gripper = bootstrapping or gripper_pending or write_pause_pending or gripper_phase == 0
                # Missed writes stay due, but only a fresh inference may supply their target.
                write_gripper = not bootstrapping and (
                    gripper_update_every == 1 or (regular_tick >= next_gripper_write_tick and not read_gripper)
                )
                update_arm = True
            # Startup allows synchronization, but later ticks retain the trained period.
            deadline = min(start + seconds, next_tick + (0.1 if bootstrapping else period))
            tick_timing = dict(seq=result["measurements"], bootstrapping=bootstrapping)
            result["timings"].append(tick_timing)

            def remaining(deadline=deadline):
                budget = deadline - clock()
                if budget <= 0:
                    raise TimeoutError("Lift feedback/inference/send exceeded its control period")
                return budget

            mark_phase("gripper_read")
            gripper_started = clock()
            recovered_gripper_read = False
            invalid_gripper_read = False
            if read_gripper:
                result["gripper_read_requests"] += 1
                raw_gripper = robot.call("get_pro_gripper_angle", 14, timeout=remaining())
                raw_received = clock()
                invalid_gripper_read = (
                    type(raw_gripper) not in (int, float)
                    or not math.isfinite(raw_gripper)
                    or not 0 <= raw_gripper <= 100
                )
                if invalid_gripper_read:
                    result["gripper_invalid_reads"] += 1
                    if gripper is None or gripper_pending:
                        raise ValueError("F100 has no valid baseline or consecutive invalid reads")
                    # Preserve the last measured opening AND timestamp. Do not
                    # resend a command or retry immediately; read on the next tick.
                    gripper_pending = True
                else:
                    recovered_gripper_read = gripper_pending
                    result["gripper_recoveries"] += int(gripper_pending)
                    gripper_pending = False
                    tool_read_pending = False
                    gripper, gripper_received = raw_gripper, raw_received
            gripper_read_s = clock() - gripper_started
            io_pause = write_pause_pending or (not bootstrapping and clock() >= deadline)
            if io_pause and gripper_read_s > 0.35:
                raise TimeoutError("Native F100 read exceeded the 350 ms recovery budget")
            # Every-tick F100 updates still separate their read/write with arm I/O.
            mark_phase("arm_read")
            angles, received, arm_read_s = robot.read_state(timeout=0.05 if io_pause else remaining())
            # Two valid reads can jointly overrun a tick even when neither does alone.
            io_pause = write_pause_pending or (not bootstrapping and clock() >= deadline)
            result["last_raw_feedback"] = dict(
                angles_deg=angles,
                gripper_sdk=raw_gripper if read_gripper else gripper,
                last_valid_gripper_sdk=gripper,
            )
            mark_phase("observation")
            measured = controller.measure(
                angles,
                received,
                gripper,
                gripper_received,
                holding_gripper=invalid_gripper_read,
                io_pause=io_pause,
            )
            latest = robot_packet(
                controller,
                measured,
                run_id,
                result["measurements"],
                sent=result["commands_sent"] > 0,
                state="running" if execute and not bootstrapping else "read_only",
                start_stream=result["measurements"] == 1,
            )
            mark_phase("publish")
            if io_pause:
                latest["io_pause"] = True
            publisher.publish(latest)
            mark_phase("scene_wait")
            recent_robot_states[latest["seq"]] = latest
            now = clock()
            recent_robot_states = {
                seq: state
                for seq, state in recent_robot_states.items()
                if 0 <= now - state["monotonic_s"] <= controller.feedback_max_age
            }
            result["measurements"] += 1
            if io_pause:
                # The original SDK call blocked this tick. Send no target and
                # let the viewer integrate the bounded measured endpoint gap.
                # The next action still needs entirely fresh robot/cube inputs.
                result["io_pause_cycles"] += 1
                result["held_control_cycles"] += int(execute)
                result["held_events"].append(
                    dict(
                        time_s=clock() - start,
                        seq=latest["seq"],
                        reason="native_write_pause" if write_pause_pending else "native_read_pause",
                        opening_sdk=gripper,
                        feedback_age_s=clock() - gripper_received,
                    )
                )
                write_pause_pending = False
                mark_phase(None)
                tick_timing["loop_ms"] = (clock() - next_tick) * 1000
                next_tick = clock() + period
                continue
            scene = None
            wait_reserve_s = (
                (0.017 if quiet_tools else 0.021)
                if execute and write_gripper
                else 0.010
                if execute and update_arm
                else 0.005
            )
            while scene is None:
                remaining()
                incoming = receiver.poll()
                if incoming is not None:
                    last_scene_packet = incoming
                packet = last_scene_packet
                if packet is not None:
                    if scene_run_id is not None and packet["run_id"] != scene_run_id:
                        raise RuntimeError("Hybrid scene restarted during control")
                    echoed = recent_robot_states.get(packet["robot_seq"])
                    current_bootstrap = not bootstrapping or packet["robot_seq"] == latest["seq"]
                    if echoed is not None and packet["robot_run_id"] == run_id and current_bootstrap:
                        try:
                            scene = synchronized_scene(
                                packet, echoed, now=clock(), max_age_s=controller.feedback_max_age
                            )
                        except TimeoutError:
                            scene = None  # A fresh packet can still arrive before this tick's deadline.
                        if scene is not None:
                            scene_run_id = packet["run_id"]
                if scene is None:
                    # Reserve time before waiting, not before consuming an already
                    # synchronized scene. All inference/send deadlines still apply.
                    if not bootstrapping and deadline - clock() <= wait_reserve_s:
                        if scene_pending_since is not None and clock() - scene_pending_since >= 0.75:
                            raise TimeoutError("Synchronized scene unavailable for 0.75 seconds")
                        break
                    sleep(min(0.001, remaining()))
            if scene is None:
                # A late visualization/physics reply is not a new policy action.
                # Keep feeding measured joints to the mirror; do not infer from
                # an old cube or enqueue any target while waiting for recovery.
                if scene_pending_since is None:
                    scene_pending_since = clock()
                result["scene_held_cycles"] += 1
                result["held_control_cycles"] += int(execute)
                tick_timing["scene_held"] = True
                mark_phase(None)
                tick_timing["loop_ms"] = (clock() - next_tick) * 1000
                next_tick = max(next_tick + period, clock())
                continue
            scene_pending_since = None
            if invalid_gripper_read:
                # Continue mirroring real joints but never infer or send new
                # targets while F100 feedback is invalid.
                result["held_control_cycles"] += int(execute and not bootstrapping)
                result["held_events"].append(
                    dict(
                        time_s=clock() - start,
                        seq=latest["seq"],
                        reason="gripper_invalid",
                        opening_sdk=gripper,
                        feedback_age_s=clock() - gripper_received,
                    )
                )
                mark_phase(None)
                tick_timing["loop_ms"] = (clock() - next_tick) * 1000
                next_tick = max(next_tick + period, clock())
                continue
            # Physics and SDK I/O run concurrently. Use the newest confirmed cube
            # state within the source-age budget, together with current real
            # proprioception. Age is measured from its source feedback, not its
            # later publication time; the skew is recorded for deployment tests.
            if controller.empty_hand and packet.get("gripper_mode") != "empty_hand":
                raise ValueError("Empty-hand control requires an empty_hand virtual scene")
            if (
                expected_solver_iterations is not None
                and packet.get("solver_position_iterations") != expected_solver_iterations
            ):
                raise ValueError("Live scene solver iterations differ from the validated contact configuration")
            if expected_physics_device is not None and packet.get("physics_device") != expected_physics_device:
                raise ValueError("Live scene physics device differs from the validated contact configuration")
            if stop_on_success and not bootstrapping:
                reached = success_hold.update(packet, controller.feedback_max_age)
                result["success_hold_s"] = success_hold.elapsed
                if reached:
                    result["success"], result["end_reason"] = True, "success"
                    mark_phase(None)
                    break
            mark_phase("inference")
            command = controller.infer(
                scene,
                packet["robot_sample_s"],
                measured,
                virtual_opening=packet.get("virtual_opening") if controller.empty_hand else None,
            )
            remaining()
            mark_phase("send")
            gripper_updated = False
            arm_sent = False
            if execute and not bootstrapping and (update_arm or write_gripper):
                attempted_motion = True
                try:
                    controller.send(
                        robot, command, deadline=deadline, update_gripper=write_gripper, update_arm=update_arm
                    )
                finally:
                    status = controller.last_send_status
                    result["arm_commands_acknowledged"] += int(status["arm_acknowledged"])
                    result["gripper_commands_acknowledged"] += int(status["gripper_acknowledged"])
                    result["gripper_write_retries"] += status.get("gripper_write_retries", 0)
                    gripper_updated = status["gripper_acknowledged"]
                    arm_sent = status["arm_acknowledged"]
                if gripper_updated:
                    tool_write_pending = False
                if status.get("gripper_io_pause"):
                    result["gripper_write_recoveries"] += int(status.get("gripper_write_retries", 0) > 0)
                    result["send_budget_held_cycles"] += int(status.get("send_budget_held", False))
                    write_pause_pending = True
                    next_gripper_write_tick = regular_tick + gripper_update_every
                    mark_phase(None)
                    tick_timing["loop_ms"] = (clock() - next_tick) * 1000
                    next_tick = clock()
                    continue
                if status.get("send_budget_held") or status.get("tool_quiet_held"):
                    result["send_budget_held_cycles"] += int(status.get("send_budget_held", False))
                    result["tool_quiet_held_cycles"] += int(status.get("tool_quiet_held", False))
                    result["held_control_cycles"] += 1
                    mark_phase(None)
                    tick_timing["send_budget_held"] = True
                    tick_timing["loop_ms"] = (clock() - next_tick) * 1000
                    next_tick = max(next_tick + period, clock())
                    continue
                result["commands_sent"] += int(arm_sent)
                if write_gripper:
                    # An unchanged acknowledged target also services this slot.
                    next_gripper_write_tick = regular_tick + gripper_update_every
                    tool_write_pending = False
            mark_phase(None)
            tick_timing["loop_ms"] = (clock() - next_tick) * 1000
            result["samples"].append(
                dict(
                    time_s=clock() - start,
                    q_rad=latest["q_rad"],
                    action=command["action"][0].tolist(),
                    sdk_angles=command["sdk_angles"],
                    sdk_gripper=command["sdk_gripper"],
                    nominal_sdk_gripper=command["nominal_sdk_gripper"],
                    gripper_opening_measured=command["opening"],
                    gripper_read=read_gripper,
                    gripper_write_scheduled=write_gripper,
                    gripper_updated=gripper_updated,
                    arm_send_scheduled=update_arm and not bootstrapping,
                    arm_sent=arm_sent,
                    recovered_gripper_read=recovered_gripper_read,
                    invalid_gripper_read=invalid_gripper_read,
                    raw_gripper_sdk=raw_gripper if read_gripper else None,
                    gripper_feedback_age_s=clock() - gripper_received,
                    gripper_target_before_round=command["gripper_target_before_round"],
                    gripper_target_after_round=command["gripper_target_after_round"],
                    cube_position_m=packet["cube_position_m"],
                    cube_quaternion_xyzw=packet["cube_quaternion_xyzw"],
                    cube_velocity_m_s=packet["cube_velocity_m_s"],
                    virtual_opening=packet.get("virtual_opening"),
                    virtual_gripper_target=command["virtual_gripper_target"],
                    goal_position_m=packet["goal_position_m"],
                    scene_robot_seq=packet["robot_seq"],
                    cube_feedback_skew_s=received - packet["robot_sample_s"],
                    loop_ms=(clock() - next_tick) * 1000,
                    arm_read_ms=arm_read_s * 1000,
                    gripper_read_ms=gripper_read_s * 1000,
                )
            )
            if progress is not None and clock() - last_progress >= 1:
                progress(
                    dict(
                        event="lift_feedback",
                        seconds=clock() - start,
                        commands_sent=result["commands_sent"],
                        angles_deg=angles,
                        gripper_sdk=gripper,
                        cube_position_m=packet["cube_position_m"],
                        goal_distance_m=math.dist(packet["cube_position_m"], packet["goal_position_m"]),
                    )
                )
                last_progress = clock()
            if bootstrapping:
                # Initial scene acknowledgement is a read-only synchronization
                # step. Start the regular cadence now; waiting another period
                # would create a long first physics segment and a backlog.
                next_tick = clock()
            else:
                next_tick += period
            if not bootstrapping and clock() > next_tick:
                # An acknowledged command arriving slightly late must not be
                # repeated. Rebase the cadence instead of issuing catch-up goals.
                # Larger overruns still stop; observations keep their source ages.
                if clock() - next_tick > min(0.005, 0.1 * period):
                    raise TimeoutError("Missed Lift control deadline")
                result["late_ack_cycles"] += 1
                next_tick = clock()
    except (Exception, KeyboardInterrupt) as exc:
        result["end_reason"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "error"
        result["error_phase"] = phase
        mark_phase(None)
        if tick_timing is not None:
            tick_timing.setdefault("loop_ms", (clock() - next_tick) * 1000)
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        result["control_elapsed_s"] = clock() - start
        result["actual_arm_send_hz"] = result["commands_sent"] / max(result["control_elapsed_s"], 1e-9)
        result["actual_gripper_read_hz"] = result["gripper_read_requests"] / max(result["control_elapsed_s"], 1e-9)
        result["motion_attempted"] = attempted_motion
        result["tool_uart_trace"] = getattr(robot, "tool_uart_trace", [])
        result["last_send_status"] = getattr(controller, "last_send_status", None)
        if attempted_motion:
            try:
                result["stop"] = robot.stop_and_observe(clock=clock, sleep=sleep)
                if not result["stop"].get("post_stop_stationary"):
                    result["error"] = result["error"] or "Arm stop was not verified; use the hardware emergency stop"
            except Exception as exc:
                result["stop"] = dict(error=str(exc), post_stop_stationary=False)
                result["error"] = result["error"] or "Arm stop failed; use the hardware emergency stop"
            # Pro450Client 4.0.7 has no F100 stop method. Hold its fresh measured
            # opening through the ordinary bounded setter; report this separately.
            try:
                result["gripper_hold"] = hold_gripper(robot, controller)
            except Exception as exc:
                result["gripper_hold"] = dict(acknowledged=False, error=str(exc), stationary_verified=False)
            if not result["gripper_hold"]["acknowledged"]:
                result["error"] = result["error"] or "F100 hold was not acknowledged"
        if latest is not None:
            stop_samples = (result["stop"] or {}).get("samples", [])
            if stop_samples:
                last = stop_samples[-1]
                stamp = result["stop"]["stop_request_monotonic_s"] + last["received_after_stop_s"]
                q = (torch.tensor(last["q_deg"]) - controller.zero) * controller.signs * (math.pi / 180)
                latest = dict(latest, q_rad=q.tolist(), dq_rad_s=[0.0] * 6, monotonic_s=stamp)
            hold = result["gripper_hold"] or {}
            if "sdk_opening" in hold:
                latest = dict(
                    latest,
                    opening=(hold["sdk_opening"] - controller.pinch) / (controller.open - controller.pinch),
                    opening_velocity_s=0.0,
                )
            terminal = dict(
                latest,
                seq=latest["seq"] + 1,
                published_monotonic_s=clock(),
                state="fault" if result["error"] else "stopped",
                start_stream=False,
            )
            publisher.publish(terminal)
            result["terminal_packet"] = terminal
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--hybrid-validation", type=Path, help="Independent empty-hand deployment-loop result")
    parser.add_argument("--ip", default="192.168.0.232")
    parser.add_argument("--port", type=int, default=4500)
    parser.add_argument(
        "--seconds", type=float, help="Run duration; with --continuous, per-round timeout (default 120s)"
    )
    parser.add_argument(
        "--continuous", action="store_true", help="Repeat successful grasp/home/reset cycles until Ctrl+C"
    )
    parser.add_argument(
        "--home-plan", type=Path, help="Approved motion bounds for automatic return to observation pose"
    )
    parser.add_argument("--home-speed", type=int, choices=range(1, 11), default=10)
    parser.add_argument("--max-episodes", type=int, default=0, help="With --continuous: 0 means unlimited")
    parser.add_argument("--live", action="store_true", help="Print measured progress once per second")
    parser.add_argument("--control-hz", type=int, choices=(15, 30), help="Execution rate; default follows the bundle")
    parser.add_argument(
        "--gripper-update-every",
        type=int,
        choices=(1, 2, 4, 8),
        default=2,
        help="F100 interval; 8 uses 30 Hz feedback, <=15 Hz arm sends, 3.75 Hz tools and two quiet ticks",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument(
        "--prepare-stream", action="store_true", help="Select fresh-target mode without sending motion targets"
    )
    parser.add_argument("--empty-hand", action="store_true", help="Follow physical virtual-finger contact opening")
    parser.add_argument("--robot-port", type=int, default=ROBOT_PORT)
    parser.add_argument("--scene-port", type=int, default=SCENE_PORT)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.seconds is None:
        args.seconds = 120.0 if args.continuous else 10.0
    if args.report.exists() or not math.isfinite(args.seconds) or not 0 < args.seconds <= 300:
        parser.error("Use a new report path and a duration of 0..300 seconds")
    if args.continuous and (not args.execute or not args.empty_hand or args.home_plan is None or args.prepare_stream):
        parser.error("--continuous requires --execute --empty-hand --home-plan")
    if args.max_episodes < 0 or (args.max_episodes and not args.continuous):
        parser.error("--max-episodes requires --continuous and a nonnegative count")
    torch.set_num_threads(1)
    policy = LiftPolicy(args.bundle)
    calibration = json.loads(args.calibration.read_text())
    expected_solver_iterations = None
    expected_physics_device = None
    if args.prepare_stream:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x") as report:
            try:
                with NativePro450Interface(args.ip, args.port, writable=True) as robot:
                    result = prepare_stream(robot, low_latency=True)
            except Exception as exc:
                result = dict(error=f"{type(exc).__name__}: {exc}", arm_motion_commands=0, gripper_motion_commands=0)
            json.dump(result, report, indent=2)
        print(json.dumps(result), flush=True)
        if result.get("error"):
            raise SystemExit(1)
        return
    if args.execute:
        if args.validation is None:
            parser.error("--execute requires an independent simulation --validation report")
        check_validation(
            policy.contract, json.loads(args.validation.read_text()), calibration, control_hz=args.control_hz
        )
        if args.empty_hand:
            if args.hybrid_validation is None:
                parser.error("--empty-hand --execute requires --hybrid-validation")
            hybrid_validation = json.loads(args.hybrid_validation.read_text())
            check_empty_hand_validation(
                policy.contract,
                hybrid_validation,
                calibration,
                control_hz=args.control_hz,
                gripper_update_every=args.gripper_update_every,
            )
            expected_solver_iterations = hybrid_validation.get("solver_position_iterations", 16)
            expected_physics_device = hybrid_validation.get("physics_device")
        check_mapping(calibration, empty_hand=args.empty_hand)
    controller = LiftHybridController(
        policy,
        calibration,
        require_home=args.execute,
        empty_hand=args.empty_hand,
        control_hz=args.control_hz,
        gripper_update_every=args.gripper_update_every,
    )

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.continuous:
        from lift_home import run_home

        from mycobot450_isaaclab.utils.reach_home import HomeMotionBounds

        bounds = HomeMotionBounds(
            policy.contract,
            json.loads(args.home_plan.read_text()),
            extra_workspaces=calibration.get("home_motion_workspaces_m", ()),
        )
        progress = (lambda row: print(json.dumps(row), flush=True)) if args.live else None
        with (
            TelemetryReceiver(
                args.scene_port, max_age_s=controller.feedback_max_age, validator=validate_scene_state
            ) as receiver,
            TelemetryPublisher(args.robot_port, validator=validate_robot_state) as publisher,
            NativePro450Interface(
                args.ip, args.port, writable=True, gripper_range=(controller.pinch, controller.open)
            ) as robot,
        ):

            def home(feedback):
                return run_home(
                    robot,
                    policy.contract,
                    bounds,
                    execute=True,
                    sdk_speed=args.home_speed,
                    open_gripper=True,
                    progress=feedback,
                    progress_interval=0.0,
                )

            def episode():
                fresh = LiftHybridController(
                    policy,
                    calibration,
                    require_home=True,
                    empty_hand=True,
                    control_hz=args.control_hz,
                    gripper_update_every=args.gripper_update_every,
                )
                return run(
                    fresh,
                    robot,
                    receiver,
                    publisher,
                    seconds=args.seconds,
                    execute=True,
                    progress=progress,
                    gripper_update_every=args.gripper_update_every,
                    expected_solver_iterations=expected_solver_iterations,
                    expected_physics_device=expected_physics_device,
                    stop_on_success=True,
                )

            result = run_cycles(
                robot,
                receiver,
                publisher,
                contract=policy.contract,
                calibration=calibration,
                control_hz=1 / controller.period,
                home=home,
                episode=episode,
                report_path=args.report,
                max_episodes=args.max_episodes,
                progress=progress,
            )
        print(json.dumps(result), flush=True)
        if result.get("error"):
            raise SystemExit(1)
        return
    with args.report.open("x") as report:
        try:
            with (
                TelemetryReceiver(
                    args.scene_port, max_age_s=controller.feedback_max_age, validator=validate_scene_state
                ) as receiver,
                TelemetryPublisher(args.robot_port, validator=validate_robot_state) as publisher,
                NativePro450Interface(
                    args.ip,
                    args.port,
                    writable=args.execute,
                    gripper_range=(controller.pinch, controller.open) if args.execute else None,
                ) as robot,
            ):
                result = run(
                    controller,
                    robot,
                    receiver,
                    publisher,
                    seconds=args.seconds,
                    execute=args.execute,
                    progress=(lambda row: print(json.dumps(row), flush=True)) if args.live else None,
                    gripper_update_every=args.gripper_update_every,
                    expected_solver_iterations=expected_solver_iterations,
                    expected_physics_device=expected_physics_device,
                )
        except Exception as exc:
            result = dict(
                error=f"{type(exc).__name__}: {exc}",
                commands_sent=None,
                last_send_status=getattr(controller, "last_send_status", None),
            )
        json.dump(result, report, indent=2)
        print(
            json.dumps({key: value for key, value in result.items() if key not in ("samples", "timings")}), flush=True
        )
    if result.get("error"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
