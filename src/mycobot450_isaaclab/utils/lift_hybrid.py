"""Hardware side of the Lift hybrid experiment; simulation owns cube state only.

No connection is made on import. Callers own scheduling and must stop/close the
robot on any exception. F100 endpoint calibration is explicitly supplied.
"""

import math
import time

import torch

from .lift_policy import (
    gripper_target,
    hybrid_observation,
    joint_targets,
    policy_period,
    sdk_joint_targets,
    sdk_targets,
    wrist_sector_action,
)
from .lift_telemetry import io_pause_within_target

QUIET_ARM_WRITE_TICKS = 4
ARM_ACK_BUDGET_S = 0.012
WRIST_ARM_WATCHDOG_S = 0.450
PINCH_CONFIRM_TIMEOUT_S = 2.0


class ExpiredSceneFeedback(TimeoutError):
    """The scene aged out while the robot feedback was still valid."""


def control_schedule(period, gripper_update_every):
    """Describe the output cadence separately from the feedback/policy cadence."""
    if type(gripper_update_every) is not int or gripper_update_every not in (1, 2, 4, 8):
        raise ValueError("F100 update interval must be one, two, four or eight control ticks")
    quiet = gripper_update_every == 8
    if quiet and not math.isclose(period, 1 / 30, abs_tol=1e-9):
        raise ValueError("The eight-tick tool schedule requires 30 Hz feedback/control")
    return dict(
        gripper_read_phase=6 if quiet else 0,
        gripper_write_phase=7 if quiet else gripper_update_every // 2,
        gripper_write_schedule="arm4_quiet2_read_write"
        if quiet
        else "deferred_fresh"
        if gripper_update_every > 1
        else "every_tick",
        arm_send_hz_limit=(0.5 if quiet else 1.0) / period,
        tool_quiet_s=0.06 if quiet else 0.0,
    )


WRIST_SCHEDULE = dict(
    control_schedule(1 / 30, 8),
    arm_hold_ticks_after_status=2,
    status_to_next_tool_ticks=7,
    pinch_hold_until_confirmed_baseline=True,
)


def wrist_arm_write_due(tick, last_status_tick):
    """Leave two full arm slots for the native tool-status response; aperture writes are synchronous."""
    return tick % 8 < QUIET_ARM_WRITE_TICKS and tick - last_status_tick > WRIST_SCHEDULE["arm_hold_ticks_after_status"]


def wrist_arm_ack_options(tick, last_ack_tick, deadline, exposure, joint, grip, watchdog):
    """Reserve ACK time on the last arm slot only if this cycle has no acknowledged arm command."""
    if tick % 8 != QUIET_ARM_WRITE_TICKS - 1 or (last_ack_tick is not None and last_ack_tick // 8 == tick // 8):
        return {}
    # At 30 Hz only 6.67 ms out of the two remaining ticks precedes the mandatory 60 ms of silence.
    read_at = deadline + (WRIST_SCHEDULE["gripper_read_phase"] - QUIET_ARM_WRITE_TICKS) / 30
    feedback_deadline = min(exposure + 0.1, joint + 0.1, grip + 9 / 30)
    return dict(arm_ack_deadline=min(read_at - WRIST_SCHEDULE["tool_quiet_s"], feedback_deadline, watchdog))


class WristPinchHold:
    """Hold the joints measured at the first calibrated pinch ACK until a post-ACK grasp baseline exists."""

    def __init__(self, pinch_sdk):
        self.pinch_sdk = pinch_sdk
        self.ack_s = self.anchor = None

    @property
    def phase(self):
        """Only the final close ACK and a post-ACK grasp baseline advance the free-start phase."""
        if self.ack_s is None:
            return "closing"
        return "confirming" if self.anchor is not None else "carrying"

    def ack(self, target, q, stamp):
        if self.pinch_sdk is None or target != self.pinch_sdk or self.ack_s is not None:
            return False
        self.ack_s, self.anchor = stamp, q.clone()
        return True

    def release(self, status, request, received, baseline_stamp, now):
        if self.anchor is not None and not self.ack_s <= now < self.ack_s + PINCH_CONFIRM_TIMEOUT_S:
            raise TimeoutError("F100 pinch was not confirmed within two seconds of the close ACK")
        if (
            self.anchor is not None
            and status == 2
            and request is not None
            and received is not None
            and baseline_stamp is not None
            and self.ack_s < request <= received <= baseline_stamp <= now
            and now - request <= 9 / 30
        ):
            self.anchor = None
            return True
        return False

    def command(self, command, measured_q, controller):
        if self.anchor is None:
            return command
        delta = (self.anchor - measured_q) / controller.scale
        if delta.abs().max() > 1:
            raise RuntimeError("Wrist moved beyond one policy step while holding for grip confirmation")
        action = command["action"].clone()
        action[0, :6] = delta
        return dict(
            command,
            action=action,
            target_rad=self.anchor,
            sdk_angles=sdk_joint_targets(self.anchor, signs=controller.signs, zero_deg=controller.zero),
        )


class LiftHybridController:
    def __init__(
        self,
        policy,
        calibration,
        *,
        clock=time.monotonic,
        require_home=True,
        empty_hand=False,
        control_hz=None,
        gripper_update_every=1,
        wrist_jaw=None,
    ):
        self.policy, self.clock = policy, clock
        self.period = policy_period(policy.contract, control_hz)
        self.feedback_max_age = max(0.1, 3 * self.period)
        self.schedule = control_schedule(self.period, gripper_update_every)
        self.gripper_update_every = gripper_update_every
        self.gripper_feedback_max_age = max(self.feedback_max_age, (gripper_update_every + 1) * self.period)
        self.gripper_recovery_max_age = 8 * self.period + 0.35 if gripper_update_every == 8 else 0.5
        self.require_home = require_home
        self.empty_hand = empty_hand
        self.wrist_jaw = wrist_jaw
        if wrist_jaw is not None and (empty_hand or wrist_jaw.free_drive_steps is None or gripper_update_every != 8):
            raise ValueError("Wrist control requires a free-stroke motor curve and the 30 Hz wrist schedule")
        self.virtual_gripper_target = None
        self.scale = policy.contract.get("arm_action_scale_rad", 0.02)
        if not isinstance(self.scale, (int, float)) or not 0 < self.scale <= 0.05:
            raise ValueError("Unsupported Lift action scale")
        self.signs = torch.tensor(calibration["joint_sign"], dtype=torch.float32)
        self.zero = torch.tensor(calibration["joint_zero_deg"], dtype=torch.float32)
        self.pinch, self.open = calibration["gripper_pinch_sdk"], calibration["gripper_open_sdk"]
        self.gripper_closing_bias = calibration.get("gripper_closing_bias_sdk", 0)
        if type(self.gripper_closing_bias) is not int or not 0 <= self.gripper_closing_bias <= 3:
            raise ValueError("F100 closing bias must be 0..3 SDK units")
        if self.gripper_closing_bias and not empty_hand:
            raise ValueError("Closing bias is qualified only for empty-hand virtual-contact following")
        sdk_targets(torch.zeros(6), 0.0, signs=self.signs, zero_deg=self.zero, pinch_sdk=self.pinch, open_sdk=self.open)
        steps = policy.contract.get("gripper_feedback_steps", 0)
        if type(steps) is not int or steps < 0 or steps == 1 or steps > 100:
            raise ValueError("Invalid model F100 feedback resolution")
        self.speed = calibration["sdk_speed"]
        if type(self.speed) is not int or not 1 <= self.speed <= 15:
            raise ValueError("Lift commissioning SDK speed must be 1..15")
        self.limits = torch.tensor(policy.contract["joint_limits_rad"], dtype=torch.float32)
        if self.limits.shape != (6, 2) or not torch.isfinite(self.limits).all():
            raise ValueError("Invalid Lift joint limits")
        self.home = torch.tensor(policy.contract["home_rad"], dtype=torch.float32)
        self.previous = None
        self.previous_joint_velocity = torch.zeros(6)
        self.previous_gripper_velocity = 0.0
        self.previous_action = torch.zeros(1, 7)
        self.carry_method = getattr(getattr(policy, "model", None), "correct_carry", None)
        if (self.carry_method is not None) != ("wrist_carry_feedback" in policy.contract):
            raise ValueError("Wrist carry method and policy contract disagree")
        self.carry_exposure = None
        self.carry_correction = torch.zeros(1, 6)
        if self.carry_method is not None:
            # Specialize the CPU JIT method before the first loaded control slot.
            with torch.inference_mode():
                for _ in range(4):
                    self.carry_method(
                        torch.zeros(1, 7), torch.zeros(1, 6), torch.tensor([0.02]),
                        torch.tensor([True]), torch.zeros(1, 6), torch.tensor([self.period]),
                    )
        self.previous_target = None
        self.gripper_target_opening = None
        self.last_gripper_sdk = None
        self.last_arm_ack_s = None
        kind = policy.contract.get("gripper_action_type", "absolute_opening")
        if kind not in ("absolute_opening", "relative_opening"):
            raise ValueError("Unsupported F100 model action")
        self.relative_gripper = kind == "relative_opening"
        self.gripper_delta = policy.contract.get("gripper_opening_delta", 0.02)
        gripper_target(torch.tensor(0.0), torch.tensor(0.0), relative=self.relative_gripper, delta=self.gripper_delta)

    def tool_window_ready(self):
        return self.last_arm_ack_s is None or self.clock() - self.last_arm_ack_s >= self.schedule["tool_quiet_s"]

    def prepare(self, sim_state, sim_timestamp, angles_deg, received, gripper_sdk, gripper_received):
        """Build a command from fresh real feedback, without sending anything."""
        measured = self.measure(angles_deg, received, gripper_sdk, gripper_received)
        return self.infer(sim_state, sim_timestamp, measured)

    def measure(self, angles_deg, received, gripper_sdk, gripper_received, *, holding_gripper=False, io_pause=False):
        """Validate real feedback independently, so it can be mirrored before inference."""
        if type(io_pause) is not bool:
            raise ValueError("Lift I/O pause flag must be boolean")
        now = self.clock()
        for stamp, max_age in (
            (received, self.feedback_max_age),
            (gripper_received, self.gripper_recovery_max_age if holding_gripper else self.gripper_feedback_max_age),
        ):
            if not math.isfinite(stamp) or not 0 <= now - stamp <= max_age:
                raise TimeoutError("Stale simulation or robot feedback")
        q = (torch.tensor(angles_deg, dtype=torch.float32) - self.zero) * self.signs * (math.pi / 180)
        if q.shape != (6,) or not torch.isfinite(q).all():
            raise ValueError("Invalid measured joints")
        if ((q < self.limits[:, 0]) | (q > self.limits[:, 1])).any():
            raise ValueError("Measured joints exceed Lift limits")
        if type(gripper_sdk) not in (int, float) or not math.isfinite(gripper_sdk):
            raise ValueError("Invalid F100 feedback")
        opening = (
            self.wrist_jaw.measured_opening(gripper_sdk, gripper_received)
            if self.wrist_jaw is not None
            else (gripper_sdk - self.pinch) / (self.open - self.pinch)
        )
        if not -0.05 <= opening <= 1.05:
            raise ValueError(
                f"F100 feedback exceeds calibrated range: SDK={gripper_sdk!r}, endpoints={self.pinch}..{self.open}"
            )
        dq, opening_velocity = torch.zeros(6), 0.0
        if self.previous is None:
            if self.require_home and (q - self.home).abs().max() > 0.1:
                raise ValueError("Lift must start near its own training pose; no implicit homing")
        else:
            old_q, old_t, old_open, old_grip_t = self.previous
            dt, grip_dt = received - old_t, gripper_received - old_grip_t
            # A newly received sample can span the normal F100 decimation plus
            # one held tick. Its source-age check above remains unchanged.
            if not 0 < dt <= (0.45 if io_pause else self.feedback_max_age) or not (
                0 <= grip_dt <= self.gripper_recovery_max_age + self.period
            ):
                raise TimeoutError(f"Invalid feedback interval: arm={dt * 1000:.1f} ms, F100={grip_dt * 1000:.1f} ms")
            if io_pause and not io_pause_within_target(
                old_q.tolist(),
                q.tolist(),
                None if self.previous_target is None else self.previous_target.tolist(),
                dt,
                max_step=self.scale,
                previous_velocity=self.previous_joint_velocity.tolist(),
                period=self.period,
            ):
                raise RuntimeError(
                    "Lift I/O pause left the last acknowledged target envelope "
                    f"(dt={dt:.4f}s, displacement={(q - old_q).abs().max().item():.5f}rad)"
                )
            dq = (q - old_q) / dt
            if grip_dt == 0:
                if opening != old_open:
                    raise ValueError("Cached gripper feedback changed without a new timestamp")
                opening_velocity = self.previous_gripper_velocity
            else:
                opening_velocity = (opening - old_open) / grip_dt
            if dq.abs().max() > 0.75:
                raise RuntimeError("Measured joint speed exceeds 0.75 rad/s")
        if self.previous_target is not None and (q - self.previous_target).abs().max() > 0.25:
            raise RuntimeError("Lift joint target tracking error exceeds 0.25 rad")
        self.previous = q.clone(), received, opening, gripper_received
        self.previous_joint_velocity = dq.clone()
        self.previous_gripper_velocity = opening_velocity
        return {
            "q_rad": q,
            "dq_rad_s": dq,
            "opening": opening,
            "opening_velocity_s": opening_velocity,
            "received": received,
            "gripper_received": gripper_received,
        }

    def infer(
        self,
        sim_state,
        sim_timestamp,
        measured,
        *,
        virtual_opening=None,
        policy_frame=None,
        wrist_sector=False,
        jaw_preview=None,
        carry_baseline_z=None,
    ):
        """Combine fresh scene and robot measurements, keeping actuator targets in the physical frame."""
        now = self.clock()
        if any(
            not math.isfinite(stamp) or not 0 <= now - stamp <= max_age
            for stamp, max_age in (
                (measured["received"], self.feedback_max_age),
                (measured["gripper_received"], self.gripper_feedback_max_age),
            )
        ):
            raise TimeoutError("Stale simulation or robot feedback")
        if not math.isfinite(sim_timestamp) or sim_timestamp > now:
            raise TimeoutError("Invalid scene timestamp at inference")
        if now - sim_timestamp > self.feedback_max_age:
            raise ExpiredSceneFeedback("Stale scene feedback at inference")
        q, dq, opening = measured["q_rad"], measured["dq_rad_s"], measured["opening"]
        if self.wrist_jaw is not None and (not wrist_sector or policy_frame is None or jaw_preview is not None):
            raise ValueError("Wrist motor targets require the wrist policy frame and J1 sector")
        observation = hybrid_observation(
            {key: value.detach().to("cpu") for key, value in sim_state.items()},
            q.unsqueeze(0),
            dq.unsqueeze(0),
            torch.tensor([[max(0.0, min(1.0, opening))]]),
            torch.tensor([[measured["opening_velocity_s"]]]),
            self.previous_action,
        )
        if policy_frame is not None:
            # The standalone simulator-fed SDK runner does not require the camera dependencies.
            from .lift_vision import side_observation

            observation = side_observation(observation, *policy_frame)
        started = time.perf_counter()
        policy_action = self.policy.infer(observation)
        policy_ms = (time.perf_counter() - started) * 1000
        action = policy_action
        if self.carry_method is not None:
            if not wrist_sector or policy_frame is None or not math.isclose(self.period, 1 / 30):
                raise ValueError("Confirmed carry feedback requires the calibrated 30 Hz wrist runner")
            valid = carry_baseline_z is not None
            if valid and not math.isfinite(carry_baseline_z):
                raise ValueError("Invalid measured pinch baseline")
            dt = self.period if self.carry_exposure is None else sim_timestamp - self.carry_exposure
            if not valid or not 0 <= dt <= self.feedback_max_age:
                self.carry_exposure = None
                self.carry_correction.zero_()
            else:
                rise = sim_state["cube_position_m"][:, 2].cpu() - carry_baseline_z
                adjusted, correction = self.carry_method(
                    action, q[None], rise, torch.tensor([True]), self.carry_correction, torch.tensor([dt])
                )
                if (
                    adjusted.shape != action.shape or correction.shape != (1, 6)
                    or not torch.isfinite(correction).all() or not torch.isfinite(adjusted).all()
                    or correction.abs().max() > math.radians(0.55) + 1e-7
                    or not torch.equal(adjusted[:, 6:], action[:, 6:])
                    or not torch.allclose(adjusted[:, :6], (action[:, :6] + correction / self.scale).clamp(-1, 1),
                                          rtol=0, atol=1e-6)
                ):
                    raise ValueError("Carry feedback exceeded its qualified six-axis correction")
                action, self.carry_correction, self.carry_exposure = adjusted, correction, sim_timestamp
        elif carry_baseline_z is not None:
            raise ValueError("Policy lacks the requested wrist carry method")
        if wrist_sector:
            action = wrist_sector_action(action, q[0], self.scale, self.signs[0].item(), self.zero[0].item())
        target = joint_targets(q.unsqueeze(0), action, self.limits, self.scale)[0]
        # Match SlewGripperAction (2 rad/s over the 0.732-rad calibrated span).
        # Do not send a full-close jump when the simulation applies a gradual target.
        old_grip = opening if self.gripper_target_opening is None else self.gripper_target_opening
        grip_delta = 2.0 / 0.732 * self.period
        desired_grip = float(
            gripper_target(
                torch.tensor(opening), action[0, -1], relative=self.relative_gripper, delta=self.gripper_delta
            )
        )
        grip_target = max(0.0, min(1.0, old_grip + max(-grip_delta, min(grip_delta, desired_grip - old_grip))))
        result = dict(
            observation=observation,
            policy_action=policy_action,
            policy_ms=policy_ms,
            action=action,
            target_rad=target,
            q_rad=q,
            dq_rad_s=dq,
            opening=opening,
            opening_velocity_s=measured["opening_velocity_s"],
        )
        if self.carry_method is not None:
            result["carry_correction_rad"] = self.carry_correction.clone()
        jaw = self.wrist_jaw if self.wrist_jaw is not None else jaw_preview
        if jaw is not None:
            if self.empty_hand:
                raise ValueError("Wrist jaw preview requires physical opening feedback")
            step = jaw.target_step(grip_target)
            motor, drive = jaw.motor_target(grip_target, opening)
            if self.wrist_jaw is not None and motor is None:
                raise ValueError(f"Requested wrist motor step {step} outside measured free-stroke range")
            return dict(
                result,
                sdk_angles=sdk_joint_targets(target, signs=self.signs, zero_deg=self.zero),
                sdk_gripper=motor if self.wrist_jaw is not None else None,
                nominal_sdk_gripper=motor if self.wrist_jaw is not None else None,
                virtual_gripper_target=None,
                gripper_target_before_round=grip_target,
                gripper_target_after_round=float((drive if self.wrist_jaw is not None else step) / jaw.steps),
                same_opening_step=step == jaw.target_step(opening),
                target_sdk_opening_equivalent=jaw.equivalent_sdk_feedback(grip_target),
                calibrated_motor_preview=motor,
            )
        # The virtual actuator must receive the same integer SDK resolution as
        # SampledGripperAction. Otherwise sub-count closing errors accumulate in
        # virtual fingers while the measured hardware opening remains unchanged.
        virtual_sdk = round(self.pinch + grip_target * (self.open - self.pinch))
        virtual_target = (virtual_sdk - self.pinch) / (self.open - self.pinch)
        if self.empty_hand:
            if (
                type(virtual_opening) not in (int, float)
                or not math.isfinite(virtual_opening)
                or not 0 <= virtual_opening <= 1
            ):
                raise ValueError("Empty-hand control requires a fresh physical virtual-gripper opening")
            # The policy still observes real F100 feedback. The empty hardware
            # follows the contact-limited virtual finger, while the virtual drive
            # receives the policy's unconstrained opening target on the next echo.
            grip_target = max(0.0, min(1.0, opening + max(-grip_delta, min(grip_delta, virtual_opening - opening))))
        angles, sdk_grip = sdk_targets(
            target, 2 * grip_target - 1, signs=self.signs, zero_deg=self.zero, pinch_sdk=self.pinch, open_sdk=self.open
        )
        nominal_sdk_grip = sdk_grip
        measured_sdk = self.pinch + opening * (self.open - self.pinch)
        if self.empty_hand and sdk_grip < measured_sdk - 0.5:
            # Small closing targets fall inside the measured F100 deadband.
            # Bias only empty-hand closing; normal opening targets avoid
            # oscillating across a contact-limited virtual grasp opening.
            sdk_grip = max(self.pinch, sdk_grip - self.gripper_closing_bias)
        return {
            **result,
            "sdk_angles": angles,
            "sdk_gripper": sdk_grip,
            "nominal_sdk_gripper": nominal_sdk_grip,
            "gripper_target_before_round": grip_target,
            "gripper_target_after_round": (sdk_grip - self.pinch) / (self.open - self.pinch),
            "virtual_gripper_target": virtual_target,
        }

    def send(self, robot, command, *, deadline, update_gripper=True, update_arm=True, arm_ack_deadline=None):
        """Send targets; a recovered native write requires a fresh feedback cycle."""
        self.last_send_status = {"arm_acknowledged": False, "gripper_acknowledged": False}
        if command["sdk_gripper"] is None:
            raise ValueError("Cannot send a feedback-only F100 preview")
        remaining = deadline - self.clock()
        if remaining <= 0:
            raise TimeoutError("Lift command deadline expired")
        writing_gripper = update_gripper and command["sdk_gripper"] != self.last_gripper_sdk
        if writing_gripper and not self.tool_window_ready():
            self.last_send_status["tool_quiet_held"] = True
            return
        # Tool-only slots reserve their own ACK budget without reserving an arm send.
        budget = ARM_ACK_BUDGET_S if update_arm else 0.017 if writing_gripper else 0.0
        short_arm_slot = update_arm and not update_gripper and arm_ack_deadline is not None
        if remaining < budget and not short_arm_slot:
            self.last_send_status["send_budget_held"] = True
            return
        # Require the F100 acknowledgement before advancing the arm target.
        # Read/compute work separates F100 reads from this write, but ordering
        # alone does not eliminate the observed tool-UART short replies.
        if writing_gripper:
            write_started = self.clock()
            ack = robot.call("set_pro_gripper_angle", command["sdk_gripper"], 14, timeout=remaining)
            trace = getattr(robot, "tool_uart_trace", [])
            native_retry = ack == -1 and not trace
            if ack == -1 and (native_retry or trace[-1].get("failure_kind") == "invalid_reply"):
                remaining = (write_started + 0.35 if native_retry else deadline) - self.clock()
                if remaining <= 0:
                    raise TimeoutError("F100 retry deadline expired")
                # Repeat only the same absolute opening, never a newer policy action.
                self.last_send_status["gripper_write_retries"] = 1
                ack = robot.call("set_pro_gripper_angle", command["sdk_gripper"], 14, timeout=remaining)
            if ack != 1:
                raise RuntimeError(f"F100 target was not acknowledged: {ack!r}")
            self.last_send_status["gripper_acknowledged"] = True
            self.last_gripper_sdk = command["sdk_gripper"]
            self.gripper_target_opening = command.get(
                "gripper_target_after_round", (command["sdk_gripper"] - self.pinch) / (self.open - self.pinch)
            )
            if not trace:
                # Native SDK waits cannot be cancelled; check recovery eligibility on return.
                if self.clock() - write_started > 0.35:
                    raise TimeoutError("Native F100 write exceeded the 350 ms recovery budget")
                if native_retry or self.clock() >= deadline:
                    self.last_send_status["gripper_io_pause"] = True
                    return
        if not update_arm:
            return
        started = self.clock()
        remaining = deadline - started
        if short_arm_slot:
            # Keep the original start deadline and the full SDK budget.
            self.last_send_status.update(arm_slot_budget_s=remaining, arm_ack_budget_s=arm_ack_deadline - started)
            if remaining <= 0 or arm_ack_deadline - started < ARM_ACK_BUDGET_S:
                self.last_send_status["send_budget_held"] = True
                return
            remaining = ARM_ACK_BUDGET_S
        if remaining < ARM_ACK_BUDGET_S and self.last_send_status["gripper_acknowledged"]:
            self.last_send_status["send_budget_held"] = True
            self.last_send_status["gripper_io_pause"] = True
            return
        if remaining <= 0:
            raise TimeoutError("Arm command deadline expired")
        robot.send(command["sdk_angles"], self.speed, timeout=remaining)
        self.last_send_status["arm_acknowledged"] = True
        self.last_arm_ack_s = self.clock()
        if short_arm_slot:
            self.last_send_status.update(
                arm_ack_elapsed_s=self.last_arm_ack_s - started,
                arm_ack_overrun_s=max(0.0, self.last_arm_ack_s - deadline),
            )
        self.previous_action = command["action"].clone()
        self.previous_target = command["target_rad"].clone()
        self.virtual_gripper_target = command["virtual_gripper_target"]
