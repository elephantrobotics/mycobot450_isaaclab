"""Sample the wrist policy and SDK receipts without issuing commands or running another forward pass."""

import math
import sys
from queue import Queue
from threading import Thread

from mycobot450_isaaclab.utils.lift_policy import OBSERVATION_DIM

# Only this export's TableApproach and KinematicCarryBaseline have been checked against these blends.
TABLE_POLICY = "e529846cbfc9712f1190c8053fc204bbaa4cdb98417d9e157cc4b01fc7814447"


def table_weight(body, obs):
    """Estimate the outer geometry blend from the bound site and the actual policy-frame input."""

    def unit(value):
        return max(0.0, min(1.0, value))

    key = obs[:6] + obs[14:16]
    distance = max(abs(x - y) / w for x, y, w in zip(key, body.site.tolist(), body.support.tolist(), strict=True))
    goal_error = max(abs(x - y) for x, y in zip(obs[24:27], body.goal.tolist(), strict=True))
    height = obs[16] - body.z0
    return unit((2 - distance) * 2) * unit((0.04 - goal_error) / 0.02) * unit((0.047 - height) / 0.027)


def mlp_summary(model):
    # named_parameters deduplicates shared actors in the scripted forward and carry branches.
    widths = {}
    counts = {}
    for name, parameter in model.named_parameters():
        actor, sep, _ = name.rpartition(".mlp.")
        if sep:
            counts[actor] = counts.get(actor, 0) + parameter.numel()
            if parameter.ndim == 2:
                widths.setdefault(actor, [parameter.shape[1]]).append(parameter.shape[0])
    return ", ".join(
        f"{actor.split('.')[-1]} {'->'.join(map(str, sizes))} ({counts[actor]} params)"
        for actor, sizes in widths.items()
    )


def vector(values, precision=3):
    return "[" + ", ".join(f"{v:.{precision}f}" for v in values) + "]"


class WristPolicyTrace:
    """One sample per second per actuator, plus holds and stops. Keep terminal I/O off the SDK thread."""

    def __init__(self, policy, bundle, report):
        kind = report["kind"]
        self.live = kind == "wrist_execute"
        self.label = "EXECUTE" if self.live else "SHADOW preview" if kind == "wrist_shadow" else "CAPTURE preview"
        self.last = {}
        self.last_branch = None
        self.last_grip = None
        self.pending = Queue(maxsize=16)
        self.report = report
        digest = policy.contract["policy_sha256"]
        table = policy.contract.get("wrist_grasp_finetune", {}).get("method") == "table_geometry_v1"
        self.table = policy.model.approach if digest == TABLE_POLICY or table else None
        network = mlp_summary(policy.model)
        source = f"[{self.label}] {bundle}/policy.pt\n  sha256={digest[:12]} model={policy.model.original_name}"
        source += f" obs={OBSERVATION_DIM} action=[J1..J6,F100] normalized [-1,1]"
        if "arm_action_scale_rad" in policy.contract:
            source += f" arm_scale={math.degrees(policy.contract['arm_action_scale_rad']):.3f} deg/unit"
        if network:
            source += f"\n  MLP {network}"
        if self.table is not None:
            self.carry = next(m for m in self.table.modules() if m.original_name == "KinematicCarryBaseline")
            source += "\n  Estimated blends. TableApproach=1 or inner_carry=1 masks direct MLP arm output."
        self.pending.put_nowait(source)
        self.worker = Thread(target=self._print, daemon=True, name="wrist-policy-trace")
        self.worker.start()

    def observe(self, row, command):
        # The controller has already made its write decision for this tick.
        try:
            row.update(
                policy_input=command["observation"][0].tolist(),
                policy_action=command["policy_action"][0].tolist(),
                policy_ms=command["policy_ms"],
            )
            if "trace_error" not in self.report:
                self._sample(row)
        except (AttributeError, KeyError, TypeError, ValueError, IndexError, ArithmeticError, RuntimeError) as exc:
            self.report["trace_error"] = str(exc)

    def _sample(self, row):
        tick = row["control_tick"]
        report = self.report
        branch = None
        if self.table is not None:
            # Site and handoff heights can be rebound to the current capture after the model loads.
            table = table_weight(self.table, row["policy_input"])
            start, end = self.carry.handoff_start, self.carry.handoff_end
            carry = max(0.0, min(1.0, (row["policy_input"][16] - start) / (end - start)))
            branch = "table" if table == 1 else "carry" if carry == 1 else "mixed"
            row.update(estimated_table_weight=table, estimated_inner_carry_weight=carry)
        write = {}
        if self.live and report.get("writes") and report["writes"][-1]["tick"] == tick:
            write = report["writes"][-1]
        if not self.live:
            event = "preview"
        elif write.get("arm_acknowledged"):
            event = "pinch hold" if write.get("pinch_hold") else "arm"
        elif write.get("gripper_acknowledged"):
            event = "F100"
        elif write.get("send_budget_held") or write.get("tool_quiet_held"):
            event = "send_budget_held" if write.get("send_budget_held") else "tool_quiet_held"
        else:
            event = row.get("send_status", "no write")
        pinch = report.get("pinch_hold", {})
        transition = (tick in (pinch.get("command_ack_tick"), pinch.get("resume_tick"))
                      or "grip_turn_deg" in row or "stationary_turn_frames" in row or "arm_ack_elapsed_s" in write)
        if self.live and "grip_phase" in row:
            grip = row["grip_phase"], row.get("gripper_status")
            if grip != self.last_grip:
                self.last_grip = grip
                transition = True
        if branch != self.last_branch:
            # The entire handoff can be shorter than the print interval. Show its first arm ACK too.
            self.last_branch = branch
            self.last.pop("arm", None)
            transition = True
        if not transition:
            previous = self.last.get(event, -30)
            if event in ("no write", "waiting_for_f100_status"):
                previous = max(self.last.values(), default=-30)
            if tick - previous < 30:
                return
        self.last[event] = tick
        # Single producer. Keep one slot free for shutdown, even if stderr has stalled.
        if self.pending.qsize() >= self.pending.maxsize - 1:
            report["trace_dropped"] = report.get("trace_dropped", 0) + 1
            return
        self.pending.put_nowait((row, event, write, report.get("controller_sdk_speed")))

    def _format(self, row, event, write, speed):
        cube = vector((x * 1000 for x in row["cube_position_m"]), 1)
        line = f"[{self.label}] tick={row['control_tick']} cube_mm={cube}"
        if self.live and "grip_phase" in row:
            line += f" grip_phase={row['grip_phase']} F100={row['sdk_opening']}"
            if "gripper_status" in row:
                line += f" status={row['gripper_status']}"
                if row.get("gripper_status_tick") is not None:
                    line += f" poll_tick={row['gripper_status_tick']}"
        if "grip_turn_deg" in row:
            line += f" grip_turn={row['grip_turn_deg']:.3f}deg"
        if "stationary_turn_frames" in row:
            line += f" stationary_frames={row['stationary_turn_frames']}"
        if "arm_ack_elapsed_s" in write:
            line += (f" arm_slot={1000 * write['arm_slot_budget_s']:.2f}ms"
                     f" arm_ack={1000 * write['arm_ack_elapsed_s']:.2f}ms")
        if self.table is not None:
            table, carry = row["estimated_table_weight"], row["estimated_inner_carry_weight"]
            influence = "masked" if table == 1 or carry == 1 else "possible"
            line += f" TableApproach~{table:.3f} inner_carry~{carry:.3f} MLP_arm={influence}"
        line += f"\n  policy.pt={vector(row['policy_action'])} {row['policy_ms']:.2f}ms"
        if any(row.get("carry_correction_rad", [])):
            delta = [math.degrees(x) for x in row["carry_correction_rad"]]
            line += f"\n  carry_deg={vector(delta)}"
        if any(abs(x - y) > 1e-4 for x, y in zip(row["action"], row["policy_action"], strict=True)):
            line += f" adjusted={vector(row['action'])}"
        if event == "preview":
            motor = row.get("calibrated_motor_preview", row["sdk_gripper_preview"])
            return line + f"\n  no write | target_deg={vector(row['sdk_angle_preview'], 2)} F100={motor}"
        if write.get("arm_acknowledged"):
            line += f"\n  measured_deg={vector(row['current_sdk_angles'], 2)}"
            if write.get("pinch_hold"):
                line += f" policy_target_deg={vector(row['sdk_angle_preview'], 2)} -> pinch hold"
            return line + f" -> send_angles={vector(write['arm'], 2)} speed={speed} SDK ACK"
        if write.get("gripper_acknowledged"):
            return line + f"\n  measured_F100={row['sdk_opening']} -> set_pro_gripper_angle={write['opening']} SDK ACK"
        if event == "no write":
            return line + " | no policy target sent"
        return line + f"\n  {event} | no policy target sent"

    def _print(self):
        while (item := self.pending.get()) is not None:
            try:
                print(item if isinstance(item, str) else self._format(*item), file=sys.stderr, flush=True)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                self.report["trace_error"] = str(exc)
                return

    def close(self):
        # Called after STOP and device cleanup. Never wait indefinitely for a stalled terminal.
        self.pending.put_nowait(None)
        self.worker.join(timeout=0.5)
        if self.worker.is_alive():
            self.report.setdefault("trace_error", "Console queue stalled")
