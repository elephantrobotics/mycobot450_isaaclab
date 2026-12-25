"""Identify the 30 Hz wrist arm's causal position response from acknowledged SDK writes."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .lift_hybrid import WRIST_SCHEDULE, wrist_arm_write_due


def response_targets(anchor, trial):
    """Three distinct empty-arm inputs at the deployment cadence, in SDK degrees.

    These are identification inputs only. Clearance and live interlocks are
    checked by the caller before use. The final quiet interval measures settling.
    """
    q = np.asarray(anchor, dtype=float)
    if q.shape != (6,) or not np.isfinite(q).all() or not np.allclose(np.round(q, 2), q, rtol=0, atol=1e-8):
        raise ValueError("Need a stationary, centidegree SDK anchor")
    if type(trial) is not int or trial not in (0, 1, 2):
        raise ValueError("Expected two fit trials and one independent validation trial")
    t = np.arange(240)[:, None]
    axes = np.arange(6)[None, :]
    phase = ((axes * 5 + trial * 3) % 7) * np.pi / 7
    cycles = 2 + ((axes * 3 + trial * 2) % 5)
    window = np.sin(np.clip(np.minimum(t - 16, 208 - t) / 24, 0, 1) * np.pi / 2) ** 2
    wave = np.sin(2 * np.pi * cycles * (t - 16) / 192 + phase)
    offsets = window * (0.60 * wave + 0.12 * np.sin(2 * np.pi * (t - 16) / 29 - phase))
    return np.round(q + offsets, 2)


def response_write_slot(tick):
    # Alternate the two real arm patterns. A status poll at phase 7 reserves
    # the following two ticks, even when the SDK answers early.
    prior_poll = tick - tick % 8 - 1
    return 16 <= tick < 216 and wrist_arm_write_due(tick, prior_poll if prior_poll % 16 == 15 else -100)


def _check_identification(run, trial, zero, firmware_ref):
    """Accept a calibration-only recording without pretending it was a grasp."""
    reference, static = _record(Path(firmware_ref["path"]).parent, run["external_encoder_reference"])
    if (
        reference != firmware_ref
        or static["get_zero_pos"] != zero
        or run["trial"] != trial
        or run.get("error")
        or run.get("completed") is not True
        or run["control_hz"] != 30
        or run["sdk_schedule"] != WRIST_SCHEDULE
        or run["arm_firmware"] != [2.0, 0]
        or run["stop"].get("stop_acknowledged") is not True
        or run["stop"].get("post_stop_stationary") is not True
    ):
        raise ValueError("Incomplete or mismatched arm identification")
    q = np.asarray(static["get_angles"], dtype=float)
    raw = np.asarray(static["get_servo_encoders"], dtype=float)
    if q.shape != (6,) or raw.shape != (6,) or not np.all(np.abs(q) > 0.4):
        raise ValueError("Need an off-zero six-axis reference")
    ratio = (raw - zero) / q
    scale = np.sign(ratio) * np.median(abs(ratio))
    if not np.all((abs(ratio) > 140000) & (abs(ratio) < 150000)) or not np.allclose(
        scale, run["external_encoder_reference"]["counts_per_deg"], rtol=0, atol=1e-6
    ):
        raise ValueError("Arm identification encoder scale does not match its source")
    expected = response_targets(q, trial)
    samples = run["samples"]
    actual = np.asarray([s["current_sdk_angles"] for s in samples], dtype=float)
    stamps = np.asarray([s["joint_feedback_s"] for s in samples])
    if (
        [s["control_tick"] for s in samples] != list(range(len(expected)))
        or actual.shape != expected.shape
        or not np.isfinite(actual).all()
        or np.max(abs(actual - q)) > 0.92 + 1e-8
        or np.max(abs(actual[[0, -1]] - q)) > 0.15 + 1e-8
        or np.max(abs(actual[0] - run["encoder_start_sdk_deg"])) > 0.02 + 1e-8
        or np.max(np.diff(stamps)) > 0.1
        or np.min(np.ptp(actual, axis=0)) < 0.4
    ):
        raise ValueError("Incomplete or out-of-envelope measured arm trajectory")
    ids = [t for t in range(len(expected)) if response_write_slot(t)]
    if [w["tick"] for w in run["writes"]] != ids:
        raise ValueError("Missing or unscheduled calibration target")
    for w in run["writes"]:
        if (
            w.get("arm_acknowledged") is not True
            or w.get("opening") is not None
            or w["arm"] != expected[w["tick"]].tolist()
        ):
            raise ValueError("Unacknowledged or different calibration target")
    for index, key in ((0, "encoder_start"), (-1, "encoder_end")):
        values = np.asarray(run[key]["get_servo_encoders"]["result"])
        if values.shape != (6,) or not np.all(abs((values - raw) / scale - (actual[index] - q)) <= 0.4):
            raise ValueError("Encoder endpoint disagrees with joint feedback")
    for t in range(5, len(samples), 8):
        values = np.asarray(samples[t].get("servo_encoders"))
        if values.shape != (6,) or not np.all(abs((values - raw) / scale - (actual[t] - q)) <= 0.4):
            raise ValueError("Missing or inconsistent in-motion encoder observation")


def _record(manifest_dir, ref):
    path = (manifest_dir / ref["path"]).resolve()
    content = path.read_bytes()
    sha = hashlib.sha256(content).hexdigest()
    if sha != ref["sha256"]:
        raise ValueError(f"Arm response source checksum mismatch: {path}")
    return {"path": str(path), "sha256": sha}, json.loads(content)


def _samples(run, zero, serial):
    rows = run["samples"]
    if (
        run["kind"] not in ("wrist_execute", "wrist_response_calibration")
        or run["camera_serial"] != serial
        or run["mode_readback"] != {"is_power_on": 1, "get_control_mode": 0, "get_fresh_mode": 1}
        or any(run[key]["get_zero_pos"]["result"] != zero for key in ("encoder_start", "encoder_end"))
        or not run["stop"]["post_stop_stationary"]
    ):
        raise ValueError("Arm response needs a stopped real 450 position-mode trial with unchanged zero")
    ticks = np.asarray([s["control_tick"] for s in rows])
    stamps = np.asarray([s["joint_feedback_s"] for s in rows])
    angles = np.asarray([s["current_sdk_angles"] for s in rows], dtype=float)
    if (
        len(ticks) < 32
        or ticks.dtype.kind not in "iu"
        or min(ticks) < 0
        or max(ticks) > len(ticks) * 2
        or min(np.diff(ticks)) < 1
        or angles.shape != (len(ticks), 6)
        or not np.isfinite(angles).all()
        or not np.isfinite(stamps).all()
        or min(np.diff(stamps)) <= 0
        or not math.isclose((ticks[-1] - ticks[0]) / (stamps[-1] - stamps[0]), 30, rel_tol=0.05)
    ):
        raise ValueError("Need sequential, finite real 30 Hz joint samples")
    writes = [w for w in run["writes"] if w.get("arm_acknowledged") is True]
    write_ticks = np.asarray([w["tick"] for w in writes])
    targets = np.asarray([w["arm"] for w in writes], dtype=float)
    if (
        len(writes) < 2
        or write_ticks.dtype.kind not in "iu"
        or min(np.diff(write_ticks)) < 1
        or write_ticks[0] < ticks[0]
        or write_ticks[-1] > ticks[-1]
        or targets.shape != (len(writes), 6)
        or not np.isfinite(targets).all()
    ):
        raise ValueError("Need ordered, acknowledged six-axis position targets")
    t = np.arange(ticks[-1] + 1)
    command = np.vstack((angles[0], targets))[np.searchsorted(write_ticks, t, side="right")]
    feedback = np.full((len(t), 6), np.nan)
    feedback[ticks] = angles
    return command, feedback, int(write_ticks[0]), float(stamps[0]), float(stamps[-1])


def _history(row, length):
    target, measured, first, _, _ = row
    t = np.arange(len(target))
    x = target[np.maximum(0, t[:, None] - np.arange(length))].transpose(0, 2, 1)
    # Identify moving samples above the 0.01 degree SDK readback quantization.
    moving = np.max(abs(x - x[:, :, -1:]), axis=2) > 0.12
    return x, measured, moving & np.isfinite(measured) & (t[:, None] > first + 10)


def _weights(x, y):
    w = np.exp(-(((np.arange(x.shape[1]) - 5.5) / 3.5) ** 2))

    def loss(taps):
        residual = x @ taps - y
        return np.sqrt(residual**2 + 0.025**2).mean() + 0.06 * (np.diff(taps, n=2) ** 2).sum()

    result = minimize(
        loss,
        w / w.sum(),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(w),
        constraints=[{"type": "eq", "fun": lambda taps: taps.sum() - 1.0}],
        options={"ftol": 1e-9, "maxiter": 600},
    )
    if not result.success or not np.all(np.isfinite(result.x)) or not np.isclose(result.x.sum(), 1.0):
        raise ValueError("Could not identify a causal unit-gain arm response")
    return result.x


def _scores(errors, instant):
    return dict(
        active_axis_samples=len(errors),
        mean_abs_error_deg=float(abs(errors).mean()),
        p95_abs_error_deg=float(np.quantile(abs(errors), 0.95)),
        unfiltered_mean_abs_error_deg=float(abs(instant).mean()),
    )


def load_arm_response(calibration_path, capture):
    """Refit from two earlier trials. Verify on a disjoint subsequent real trajectory and its encoders."""
    path = Path(calibration_path).resolve()
    raw = path.read_bytes()
    spec = json.loads(raw)
    zero = capture["encoder_start"]["get_zero_pos"]["result"]
    serial = capture["camera_serial"]
    if (
        spec["kind"] != "wrist_sdk_arm_response_v1"
        or spec["control_hz"] != 30
        or not serial
        or spec["camera_serial"] != serial
        or spec["zero_pos"] != zero
        or len(zero) != 6
        or any(type(v) is not int for v in zero)
        or len(spec["fit_recordings"]) != 2
    ):
        raise ValueError("Arm response was not measured for this 450, camera, zero and 30 Hz schedule")
    speed_ref, calibration = _record(path.parent, spec["speed_calibration"])
    if (
        type(calibration["sdk_speed"]) is not int
        or calibration["sdk_speed"] != spec["sdk_speed"]
        or spec["sdk_speed"] != 3
    ):
        raise ValueError("Arm response requires the measured SDK speed 3 calibration")
    records = [_record(path.parent, r) for r in [*spec["fit_recordings"], spec["validation_recording"]]]
    if len({r["sha256"] for r, _ in records}) != len(records):
        raise ValueError("Fit and held-out arm trials must be distinct")
    firmware_ref, fw = _record(path.parent, spec["firmware_record"])
    arm_version = [fw["get_system_version"], fw["get_modified_version"]]
    jaw_version = [fw["get_pro_gripper_firmware_version"], fw["get_pro_gripper_firmware_modified_version"]]
    if (
        fw["get_zero_pos"] != zero
        or fw["motion_commands"] != 0
        or arm_version not in ([1.3, 3], [2.0, 0])
        or jaw_version != [1.4, 1]
        or records[-1][1]["f100_firmware"] != jaw_version
    ):
        raise ValueError("Arm response controller, zero or F100 firmware differs from measured hardware")
    # The 1.3.3 trials predate per-trial controller version logging. Never
    # transfer those traces to a different controller by replacing the manifest.
    expected = dict(arm_firmware=arm_version, f100_firmware=jaw_version, controller_sdk_speed=spec["sdk_speed"])
    if len({r["kind"] for _, r in records}) != 1:
        raise ValueError("Do not mix calibration and task recordings")
    for trial, (_, run) in enumerate(records):
        if arm_version == [1.3, 3]:
            matches = all(run.get(k, value) == value for k, value in expected.items())
        else:
            matches = (
                all(run.get(k) == value for k, value in expected.items())
                and run["stop"].get("stop_acknowledged") is True
            )
        if not matches:
            raise ValueError("Each arm response trial must match the measured firmware and SDK speed")
        if run["kind"] == "wrist_response_calibration":
            _check_identification(run, trial, zero, firmware_ref)
    data = [_samples(r, zero, serial) for _, r in records]
    if not data[0][4] < data[1][3] < data[1][4] < data[2][3]:
        raise ValueError("Fit trials must be non-overlapping and precede the held-out trial")
    cv = {}
    for length in (8, 12, 16, 20, 24):
        fits = []
        for trial in data[:2]:
            x, y, valid = _history(trial, length)
            if valid.sum() < 4 * length:
                raise ValueError("Insufficient moving arm samples for identification")
            fits.append((x[valid], y[valid]))
        cv[length] = float(np.mean([abs(fits[1 - i][0] @ _weights(*fits[i]) - fits[1 - i][1]).mean() for i in (0, 1)]))
    length = min(cv, key=cv.get)
    train_x, train_y = [], []
    for trial in data[:2]:
        x, y, mask = _history(trial, length)
        train_x.append(x[mask])
        train_y.append(y[mask])
    taps = _weights(np.vstack(train_x), np.concatenate(train_y))
    x, y, mask = _history(data[2], length)
    residual, instant = x @ taps - y, x[:, :, 0] - y
    if not np.all(mask.any(axis=0)):
        raise ValueError("Held-out motion did not exercise all six axes")
    held = _scores(residual[mask], instant[mask])
    held["by_joint"] = [_scores(residual[:, j][mask[:, j]], instant[:, j][mask[:, j]]) for j in range(6)]
    test = records[-1][1]
    enc = test["external_encoder_reference"]
    enc_file = Path(enc["path"])
    if hashlib.sha256(enc_file.read_bytes()).hexdigest() != enc["sha256"]:
        raise ValueError("Held-out encoder reference checksum mismatch")
    scale = np.asarray(enc["counts_per_deg"], dtype=float)
    if scale.shape != (6,) or not np.all(np.isfinite(scale) & (abs(scale) > 1)):
        raise ValueError("Invalid held-out joint encoder scales")
    origin = np.array(test["encoder_start"]["get_servo_encoders"]["result"])
    rows = [s for s in test["samples"] if "servo_encoders" in s]
    if len(rows) < 2:
        raise ValueError("Held-out trial lacks independent encoder observations")
    enc_deg = (np.array([s["servo_encoders"] for s in rows]) - origin) / scale + test["encoder_start_sdk_deg"]
    idx = [s["control_tick"] for s in rows]
    disagreement = np.abs(enc_deg - y[idx])
    held.update(
        encoder_samples=len(idx),
        encoder_feedback_max_error_deg=float(disagreement.max()),
        encoder_prediction_p95_deg=float(np.quantile(abs(x[idx] @ taps - enc_deg), 0.95)),
    )
    if (
        not np.isfinite(disagreement).all()
        or disagreement.max() > 0.4
        or held["mean_abs_error_deg"] >= held["unfiltered_mean_abs_error_deg"]
        or held["p95_abs_error_deg"] > math.degrees(0.05)
    ):
        raise ValueError("Held-out arm or encoder evidence does not qualify the response")
    return dict(
        kind=spec["kind"],
        calibration_path=str(path),
        calibration_sha256=hashlib.sha256(raw).hexdigest(),
        sdk_speed=spec["sdk_speed"],
        control_hz=30,
        camera_serial=serial,
        zero_pos=zero,
        fit_recordings=[r for r, _ in records[:2]],
        validation_recording=records[2][0],
        speed_calibration=speed_ref,
        firmware_record=firmware_ref,
        arm_firmware=arm_version,
        f100_firmware=jaw_version,
        weights=taps.tolist(),
        assessment=dict(fit_cross_validation_mae_deg={str(k): v for k, v in cv.items()}, held_out=held),
        drive=dict(stiffness_nm_rad=100000.0, damping_nm_s_rad=500.0, effort_limit_nm=60.0, gravity_compensation=True),
        sdk_schedule=dict(WRIST_SCHEDULE),
    )
