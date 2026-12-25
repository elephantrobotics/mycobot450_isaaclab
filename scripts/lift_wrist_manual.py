"""Run the existing policy from a fresh camera capture, with an optional empty return."""

import fcntl
import json
import os
import signal
import subprocess
import sys
import tempfile
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from lift_send_angles import (
    HOST,
    OBSERVE,
    PLAN,
    SHA256,
    check_observation,
    check_port,
    direct_return,
    move,
    preflight,
    resume_at_rest,
    return_opening,
    return_start,
    stationary,
    stop_after_failure,
    write_motion_report,
)
from lift_wrist_home import NativePro450Interface, _checked

from mycobot450_isaaclab.utils.lift_wrist_grasp import (
    UnstableTabletopPose,
    capture_center,
    check_center,
    check_recorded_grasp,
)
from mycobot450_isaaclab.utils.lift_wrist_return import (
    OBSERVATION_OPENINGS,
    EmptyReturn,
    check_return_idle,
    is_observation_opening,
    read_stopped_drive,
)
from mycobot450_isaaclab.utils.robot_interface import confirm_fresh_mode

ROOT = Path(__file__).resolve().parents[1]
LIFT = ROOT / "outputs/lift"
MEASURED = LIFT / "verify_20261216.9RQg4Lq2/measured"
SITE = MEASURED / "run_1638.J6982Y5W"
MODEL = SITE / "center16/pinch18"
CALIBRATION = LIFT / "goal_deploy_20261105/empty_hand_calibration.json"
# The original mark defines the allowed square. Every run measures its own pinch center.
MARK = SITE / "reboot17.DI9ak0ht/fresh17/wrist_readonly_yme6m2jk/result.json"
JAW = LIFT / "wrist_tabletop_contact/morning_iaq389oo/free_probe/free_jaw_preview.json"
POLICY = ["--bundle", MODEL / "candidate", "--capture-bundle", LIFT / "jitter_20261112/gain025"]
CAMERA = ["--calibration", CALIBRATION, "--camera-calibration", MEASURED / "camera_today.json",
          "--rgb-manual", "39", "120"]
SCENE = ["--region-reference", MARK, "--goal-base-m", "0.119", "0.303", "0.115", "--tabletop-pinch", "--j1-sector"]
UV = ["uv", "run", "--offline", "--no-sync"]
HARDWARE = ["taskset", "-c", "4,6,8,10,12,14", *UV, "--with", "pymycobot==4.0.7",
            "--with", "pyrealsense2==2.56.5.9235", "python"]
CAD = Path.home() / "450_wrist_camera"
# Read deployed settings from this existing qualification; never replay its trajectory
# or present it as a simulation of the newly measured cube position.
PROFILE_SOURCE = LIFT / "wrist_manual/trial_9r4tj_tj/seed9931/wrist_sim_0k7sbthb/result.json"


def return_once(run, *, read_only=True):
    """One native SDK connection. The receipt, bounds and feedback must agree before writing."""
    check_port()
    with NativePro450Interface(HOST) as robot:
        q = np.asarray(robot.read()[0])
        # A failed read-only check must not supersede the most recent real STOP evidence.
        check_path = run / "return_check.json"
        check = dict(start=q.tolist(), goal=OBSERVE, bounds=EmptyReturn.SHA256, attempts=0, arrived=False)
        try:
            opening = return_opening(robot.client, allow_closed=True)
            check["opening"] = opening
            line = EmptyReturn(q, opening=opening)
        except (RuntimeError, ValueError, OSError) as exc:
            check["error"] = str(exc)
            check_path.write_text(json.dumps(check))
            raise
        if not np.array_equal(line.goal, OBSERVE):
            raise ValueError("Unexpected observation pose")
        check["clearance"] = line.clearance
        metadata = json.loads(_checked(PLAN, SHA256))
        ref = json.loads(_checked(metadata["reference"], metadata["reference_sha256"]))
        fresh = metadata["fresh_mode"]
        previous, report = {}, {}
        parked = q if line.parked else None
        if parked is None:
            _, _, _, _, previous, report = return_start(run, q)
            paused, confirmed = preflight(robot, line, ref, fresh, previous)
        else:
            paused = 0
            confirmed = opening
            check_observation(robot, line, ref, fresh, q, expected=opening)
            print(f"Already at observation pose. No arm return needed. F100 {opening}.", flush=True)
        # An F100 "empty" reply alone cannot disprove a grip on the 30 mm cube.
        if 26 <= confirmed <= 29:
            raise RuntimeError(f"F100 {confirmed} is in the loaded contact range. No command sent.")
        if confirmed != opening:
            raise RuntimeError(f"F100 changed after clearance check ({opening} -> {confirmed}). No command sent.")
        report.update(check, already_at_pose=line.parked, travel_opening=line.travel_opening, read_only=read_only)
        if read_only is not False:
            check_path.write_text(json.dumps(report))
            return False
        try:
            if parked is not None and opening == 88:
                report.update(arrived=True, final_sdk_deg=q.tolist())
            else:
                # Enable the native client's ACK mode only after idle, empty and start checks.
                robot.client.set_limit_switch(2, 0)
                robot.gripper_range = (25, 87)
                robot.writable = True
                move(robot, line, ref, fresh, paused, opening, report, parked=parked, previous=previous)
            if not report["arrived"] or line.attempted != (parked is None):
                raise RuntimeError("Unconfirmed observation pose")
        finally:
            report["attempts"] = int(line.attempted)
            (run / "return.json").write_text(json.dumps(report))
    print(f"Arrived {report['final_sdk_deg']}. send_angles calls: {report['attempts']}.", flush=True)
    return True


def _return_worker(run, read_only, reply):
    # A second interrupt must not interrupt stop_and_observe.
    def interrupt(*_):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    with reply:
        try:
            arrived = return_once(run, read_only=True) if read_only else direct_return(run)
        except (KeyboardInterrupt, RuntimeError, ValueError, OSError) as exc:
            reply.send((False, str(exc) or type(exc).__name__))
        else:
            reply.send((arrived, None))


def return_to_observation(run, *, read_only=True):
    """Retire the SDK's persistent receiver thread before the camera controller connects."""
    ctx = get_context("spawn")
    result, reply = ctx.Pipe(duplex=False)
    worker = ctx.Process(target=_return_worker, args=(run, read_only, reply))
    with result, reply:
        old = signal.signal(signal.SIGTERM, signal.default_int_handler)
        try:
            worker.start()
            reply.close()
            worker.join()
        except BaseException:
            if worker.is_alive():
                worker.terminate()
                worker.join()
            raise
        finally:
            signal.signal(signal.SIGTERM, old)
        if worker.exitcode or not result.poll():
            raise RuntimeError("No confirmed return result")
        try:
            arrived, error = result.recv()
        except EOFError:
            raise RuntimeError("Return worker closed before confirming arrival") from None
        if error:
            raise RuntimeError(error)
        return arrived


def result(folder, prefix):
    paths = list(folder.glob(f"{prefix}_*/result.json"))
    if len(paths) != 1:
        raise RuntimeError(f"Expected one new {prefix} report in {folder}, found {len(paths)}")
    path = paths[0]
    data = json.loads(path.read_bytes())
    if data.get("error"):
        raise RuntimeError(f"{path}: {data['error']}")
    return path, data


def capture_scene(run, *, after_observation_return=False):
    check_port()
    print("[2/4] Measuring the stationary arm, F100 and cube. No motion.", flush=True)
    subprocess.run([
        *HARDWARE, "scripts/lift_wrist_readonly.py", *POLICY, *CAMERA, *SCENE,
        "--jaw-preview-map", JAW, "--stream", "--gripper-status", "--near-depth", "--fine-depth",
        "--tag-corners", "apriltag", "--frames", "60", "--output-root", run,
        *(["--after-observation-return"] if after_observation_return else []),
    ], check=True)
    capture, data = result(run, "wrist_readonly")
    if data["motion_commands"] or data.get("end_check_error") or data.get("camera_cleanup_error"):
        raise RuntimeError(f"Incomplete read-only capture in {capture}")
    diagnostics = []
    center = capture_center(data, diagnostics=diagnostics)
    for message in diagnostics:
        print(message, flush=True)
    print("Measured cube center (mm)", [round(float(x) * 1000, 1) for x in center], flush=True)
    return capture, data["table_depth"]["table_z_at_tag_m"]


def common_simulation_inputs():
    """Inputs hashed by the separate empty-return qualification tool."""
    response = MEASURED / "arm_response.json"
    spec = json.loads(response.read_bytes())
    yield from (ROOT / "uv.lock", MARK, MODEL / "candidate/contract.json", response,
                CAD / "models/CameraBracket.step")
    for record in (*spec["fit_recordings"], spec["validation_recording"], spec["firmware_record"],
                   spec["speed_calibration"]):
        yield response.parent / record["path"]
    for name in ("manual", "sim", "replay", "clearance"):
        yield ROOT / f"scripts/lift_wrist_{name}.py"
    for path in (ROOT / "src/mycobot450_isaaclab").rglob("*"):
        if path.suffix.lower() in (".py", ".usd", ".usda", ".usdc", ".urdf", ".obj", ".stl"):
            yield path


def check_open_start(data, *, in_place=True):
    """Confirm the measured opening and independent free-jaw replies before a grasp."""
    from lift_wrist_deploy import OPEN_TABLETOP_SDK

    rows = data["samples"]
    openings = [row["sdk_opening"] for row in rows]
    if in_place:
        if len(set(openings)) != 1 or any(type(v) is not int or not OPEN_TABLETOP_SDK <= v <= 100 for v in openings):
            raise ValueError("In-place start needs a stable open F100")
    elif not openings or not all(is_observation_opening(v) for v in openings):
        low, high = OBSERVATION_OPENINGS[0], OBSERVATION_OPENINGS[-1]
        raise ValueError(f"Observation capture needs F100 feedback in {low}–{high}")
    replies = [row for row in rows if row.get("gripper_status") is not None]
    polls = {row["gripper_status_requested_s"] for row in replies}
    if (len(polls) < 3 or any(type(t) not in (int, float) or not np.isfinite(t) for t in polls)
            or any(type(r["gripper_status"]) is not int or r["gripper_status"] not in (1, 3) for r in replies)):
        raise ValueError("Grasp start needs a stable open F100 and independent free-jaw readings")
    print(f"Stationary F100 {rows[-1]['sdk_opening']}, {len(polls)} independent free-jaw replies.", flush=True)


def check_direct_start(capture, table_z, *, in_place=False):
    """Check this capture before handing it to deployment; no physics or trajectory replay."""
    data = json.loads(capture.read_bytes())
    # A direct start still needs a complete record of the rig, policy and scene settings.
    required = {
        "policy_sha256", "measurement_policy_sha256", "wrist_fk_correction", "camera_serial", "mount_from_camera",
        "rgb_intrinsics", "rgb_manual", "depth_profile", "pose_estimator", "tag_corners", "marker_id", "marker_m",
        "cube_side_m", "j1_sector", "jaw_preview_map", "preview_goal_base_m", "center_pinch", "tabletop_pinch",
    }
    if missing := required.difference(data):
        raise ValueError(f"Incomplete wrist capture: missing {', '.join(sorted(missing))}")
    region = data["dynamic_grasp"]["region"]
    check_center(capture_center(data), region)
    check_recorded_grasp(data, region)
    zero = data["encoder_start"]["get_zero_pos"]["result"]
    if (data["motion_commands"] or data["unmapped_motor_targets"] or len(zero) != 6
            or zero != data["encoder_end"]["get_zero_pos"]["result"]
            or any(data.get(k) for k in ("error", "end_check_error", "camera_cleanup_error"))):
        raise ValueError("Unverified stationary wrist capture")
    measured_table_z = data["table_depth"]["table_z_at_tag_m"]
    if not np.isfinite(table_z) or not np.isclose(table_z, measured_table_z, rtol=0, atol=1e-9):
        raise ValueError("Measured table differs from the current capture")
    check_open_start(data, in_place=in_place)


def verify_here(command, run):
    """Use the deployment shadow only. Never prompt for, or transfer to, real motion."""
    from lift_wrist_deploy import check_shadow_feedback

    print("[4/4] Verifying 5 s of live feedback and policy inference at 30 Hz. No motion.", flush=True)
    subprocess.run([*command, "--frames", "150"], check=True)
    _, report = result(run, "wrist_shadow")
    check_shadow_feedback(report, require_coverage=True)
    print("Read-only checks passed. No motion commands sent.", flush=True)
    if report["physical_start_checks"]:
        print("Physical start blocked:", *report["physical_start_checks"], flush=True)


def check_in_place_drive():
    """Check drive flags before capture. Deployment rechecks them before any write."""
    with NativePro450Interface(HOST, writable=False) as robot:
        for name in ("is_paused", "is_motor_pause"):
            value = getattr(robot.client, name)()
            if type(value) is not int or value != 0:
                raise SystemExit(
                    f"Physical start blocked: {name}()={value!r}. No resume or motion sent. "
                    "Use --verify-here for read-only verification."
                )


def _require_position_control(robot):
    for name, expected in (("is_power_on", 1), ("get_control_mode", 0)):
        actual = robot.call(name)
        if type(actual) is not int or actual != expected:
            raise RuntimeError(f"Grasp requires {name}()={expected}, got {actual!r}")


def _resume_after_mode_switch(robot, start, path, report):
    """Recover only the new motor pause observed on the mode-setting connection."""
    _require_position_control(robot)
    robot.check_fault()
    free = robot.client.get_free_move_mode()
    if type(free) is not int or free != 0:
        raise RuntimeError(f"Grasp resume requires get_free_move_mode()=0, got {free!r}")
    stationary(robot, start, 0.1)
    print("[grasp] is_motor_pause 0 -> 1 after fresh mode switch. Calling resume() once.", flush=True)
    previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        resume_at_rest(robot, start, path, report)
        report["after_resume"] = check_return_idle(robot.client, context="Grasp after resume")
        robot.check_fault()
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        stop_after_failure(robot, path, report)
        raise
    finally:
        signal.signal(signal.SIGTERM, previous)
    print("[grasp] resume() returned 1, is_motor_pause=0, arm stationary for 0.6 s.", flush=True)


def prepare_grasp_fresh_mode(run, *, after_observation_return):
    """Configure the manual grasp before starting the read-only shadow."""
    with NativePro450Interface(HOST) as robot:
        _require_position_control(robot)
        fresh = robot.call("get_fresh_mode")
        if type(fresh) is not int or fresh not in (0, 1):
            raise RuntimeError(f"Invalid get_fresh_mode() readback: {fresh!r}")
        if fresh == 1:
            print("[grasp] control_mode=0, fresh_mode=1", flush=True)
            return
        robot.check_fault()
        start = np.asarray(robot.read()[0])
        before = check_return_idle(robot.client, context="Grasp fresh mode setup")
        robot.writable = True
        reply = confirm_fresh_mode(robot, fresh)
        print(f"[grasp] control_mode=0, fresh_mode=0 -> set_fresh_mode(1) returned {reply!r}, readback=1", flush=True)
        after = read_stopped_drive(robot.client, context="Grasp after fresh mode switch")
        if after["is_motor_pause"] == 0:
            return
        if not after_observation_return:
            raise RuntimeError("In-place grasp inhibited by is_motor_pause()=1")
        path = run / "grasp_mode.json"
        report = dict(start=start.tolist(), before_switch=before, after_switch=after)
        _resume_after_mode_switch(robot, start, path, report)
        write_motion_report(path, report)


def check_legacy_installation():
    """Keep a missing local profile from triggering a physical return on a clean checkout."""
    files = (MODEL / "candidate/policy.pt", MODEL / "candidate/contract.json", MODEL / "general64/result.json",
             POLICY[3] / "policy.pt", POLICY[3] / "contract.json", CALIBRATION, CAMERA[3], MARK, JAW, PROFILE_SOURCE)
    if not all(f.is_file() for f in files):
        raise SystemExit("Local station profile incomplete. Use a new Lift tutorial --run directory. No motion.")


def customer_run():
    return any(arg == "--run" or arg.startswith("--run=") for arg in sys.argv[1:])


def main():
    if customer_run():
        from lift_wrist_setup import manual_run

        try:
            return manual_run(sys.argv[1:])
        except (KeyError, TypeError, IndexError, OSError, RuntimeError, ValueError,
                subprocess.CalledProcessError) as exc:
            raise SystemExit(f"Lift deployment stopped: {exc}") from exc
    mode = sys.argv[1] if len(sys.argv) > 1 else "--empty-return"
    if len(sys.argv) > 2 or mode not in ("--check-only", "--empty-return", "--in-place", "--verify-here"):
        raise SystemExit("Use --run DIR [--inspect | --manual] or a local station mode.")
    if mode != "--verify-here" and not sys.stdin.isatty():
        raise SystemExit("Motion and return modes require an interactive terminal.")
    os.chdir(ROOT)
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if os.environ.get("LIFT_HARDWARE_ENV"):
        # The child uv invocations select their own project or hardware environment.
        os.environ.pop("VIRTUAL_ENV", None)
    output = LIFT / "wrist_manual"
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / ".lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another manual lift is already running.") from None
    if mode in ("--empty-return", "--in-place"):
        print("Real motion requires empty fingers, cube on the marked table, clear sweep and E-stop ready.", flush=True)
    run = Path(tempfile.mkdtemp(prefix="verify_" if mode == "--verify-here" else "trial_", dir=output))
    print(f"Reports: {run}", flush=True)
    check_port()
    in_place = mode in ("--in-place", "--verify-here")
    if in_place:
        print("[1/4] Using the current pose. No return, gripper adjustment or resume.", flush=True)
        if mode == "--in-place":
            check_in_place_drive()
    else:
        print("[1/4] Empty return to observation pose. Fixed SDK target, policy.pt inactive.", flush=True)
        try:
            if mode == "--check-only":
                return_to_observation(run, read_only=True)
                print("Read-only checks passed. No motion commands sent.")
                return
            if not return_to_observation(run, read_only=False):
                return
        except (RuntimeError, ValueError, OSError) as exc:
            raise SystemExit(f"Observation setup stopped: {exc} No grasp started.") from None
    for name in ("capture", "recapture"):
        try:
            capture, table_z = capture_scene(run / name, after_observation_return=not in_place)
            break
        except UnstableTabletopPose as exc:
            if name == "recapture":
                raise SystemExit(f"{exc}. No grasp. Check the top tag and table visibility.") from None
            print(f"{exc}. Taking one new, independent read-only capture.", flush=True)
    print("[3/4] Checking this capture for direct policy deployment. No simulation or trajectory replay.", flush=True)
    try:
        check_direct_start(capture, table_z, in_place=in_place)
    except (KeyError, TypeError, RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(f"Measured start check failed before grasp ({exc}). See {run}") from None
    check_port()
    command = [
        *HARDWARE, "scripts/lift_wrist_deploy.py", *POLICY, *CAMERA,
        "--capture", capture, "--profile-source", PROFILE_SOURCE, "--validation", MODEL / "general64/result.json",
        "--terminal-stop", "--output-root", run,
    ]
    if mode == "--empty-return":
        command.append("--after-observation-return")
    if mode == "--verify-here":
        try:
            return verify_here(command, run)
        except (subprocess.CalledProcessError, RuntimeError, ValueError, OSError) as exc:
            raise SystemExit(f"Read-only verification failed ({exc}). See {run}") from None
    print("[4/4] Rechecking the live start before grasp confirmation.", flush=True)
    try:
        prepare_grasp_fresh_mode(run, after_observation_return=not in_place)
    except (RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(f"Grasp mode setup stopped: {exc}. No grasp started.") from None
    os.set_inheritable(lock.fileno(), True)
    os.execvp(HARDWARE[0], [*command, "--frames", "1200", "--shadow-frames", "150", "--manual"])


if __name__ == "__main__":
    # The project virtualenv intentionally omits the hardware-only packages.
    from importlib.util import find_spec

    if "--inspect" in sys.argv[1:]:
        main()
        raise SystemExit(0)
    if not customer_run() and (len(sys.argv) == 1 or sys.argv[1] in ("--empty-return", "--in-place")):
        check_legacy_installation()
    if not find_spec("pymycobot") or not find_spec("pyrealsense2"):
        if os.environ.get("LIFT_HARDWARE_ENV"):
            raise SystemExit("Missing pymycobot or pyrealsense2 in the hardware environment")
        os.environ["LIFT_HARDWARE_ENV"] = "1"
        if customer_run():
            os.execvp("uv", ["uv", "run", "--locked", "--extra", "isaacsim", *HARDWARE[7:], *sys.argv])
        os.execvp("uv", [*HARDWARE[3:], *sys.argv])
    main()
