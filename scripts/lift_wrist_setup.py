"""Prepare a Lift run from a verified fixed wrist assembly. Setup never commands motion."""

import argparse
import gzip
import hashlib
import ipaddress
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from mycobot450_isaaclab.utils.lift_policy import LiftPolicy, measurement_contract
from mycobot450_isaaclab.utils.lift_vision import WristJawPreview
from mycobot450_isaaclab.utils.lift_wrist_grasp import GOAL_M, UnstableTabletopPose, capture_center
from mycobot450_isaaclab.utils.robot_interface import NativePro450Interface, read_encoder_reference

ROOT = Path(__file__).resolve().parents[1]
RGB = ["--rgb-manual", "39", "120", "--tag-corners", "apriltag", "--near-depth", "--fine-depth"]
SCENE = ["--goal-base-m", *map(str, GOAL_M), "--j1-sector", "--stream", "--gripper-status"]
FW = (
    "get_system_version",
    "get_modified_version",
    "get_pro_gripper_firmware_version",
    "get_pro_gripper_firmware_modified_version",
)


def load(path):
    return json.loads(path.read_bytes())


def save(path, data):
    raw = json.dumps(data, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as out:
        out.write(raw)
    print(f"Saved {path}", flush=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_tutorial(run):
    """The 16-episode tutorial check never qualifies a policy for motion."""
    policy = LiftPolicy(run / "bundle")
    c = policy.contract
    if (
        policy.model.original_name != "KinematicCarryBaseline"
        or c["scene_profile"] != "yellow_cube_hold_v1"
        or c["arm_action_scale_rad"] != 0.05
        or c["gripper_feedback_steps"] != 70
        or c["carry_handoff_height_m"] != [0.04, 0.06]
        or c["learned_source_sha256"] != digest(run / "train/exported/policy.pt")
    ):
        raise ValueError("Expected the unmodified Lift-State tutorial export from this run")
    for stage, count in (("eval", 16), ("view", 1)):
        r = load(run / stage / "result.json")
        if (
            r.get("mode") != "play"
            or r.get("policy_sha256") != c["policy_sha256"]
            or r.get("scene_profile") != c["scene_profile"]
            or r.get("scene_matches_policy") is not True
            or r.get("control_hz") != 30
            or r.get("teacher_probability") is not None
            or r.get("interrupted") is not False
            or r.get("evaluation_complete") is not True
            or r.get("successes") != count
            or r.get("episodes") != count
            or r.get("completed_episode_grasp_lift_target_hold") != [count] * 4
        ):
            raise ValueError(f"{stage} does not document {count} completed Lift holds for this policy")
    print(f"Tutorial model {c['policy_sha256'][:12]} | eval 16/16 | view 1/1 | no physical qualification")
    return policy


def camera_id():
    import pyrealsense2 as rs

    devices = [
        d.get_info(rs.camera_info.serial_number)
        for d in rs.context().query_devices()
        if "D435I" in d.get_info(rs.camera_info.name).upper()
    ]
    if len(devices) != 1:
        raise ValueError("Connect one D435i wrist camera")
    return devices[0]


@contextmanager
def exclusive(host):
    import fcntl

    lock = ROOT / "outputs/lift/wrist_manual/.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if subprocess.check_output(["ss", "-Hnt", "state", "established", f"( dst {host} and dport = :4500 )"]):
            raise RuntimeError("Close the other Pro450 controller first")
        yield file


def snapshot(robot):
    from lift_send_angles import stationary

    c = robot.client
    robot.check_fault()
    if c.is_moving() != 0 or c.get_servo_status() != [0] * 6 or c.get_motors_run_err() != [0] * 6:
        raise RuntimeError("Expected a stopped, fault-free arm")
    q = np.asarray(robot.read()[0])
    stationary(robot, q, 0.3)
    enc = read_encoder_reference(c)
    if any(
        "error" in value or len(value.get("result", [])) != 6 or any(type(n) is not int for n in value["result"])
        for value in enc.values()
    ):
        raise ValueError("Unreadable zero or servo encoder")
    data = {k: v["result"] for k, v in enc.items()}
    data.update(get_angles=q.tolist(), motion_commands=0)
    for key in (
        *FW,
        "get_pro_gripper_speed",
        "get_pro_gripper_torque",
        "get_pro_gripper_angle",
        "get_pro_gripper_status",
        "get_control_mode",
        "get_fresh_mode",
        "is_motor_pause",
        "is_power_on",
    ):
        if key.startswith("get_pro_gripper"):
            time.sleep(0.065)
        data[key] = getattr(c, key)(*([14] if key.startswith("get_pro_gripper") else []))
    robot.check_fault()
    stationary(robot, q, 0.15)
    if (
        data["get_zero_pos"] != c.get_zero_pos()
        or c.is_moving() != 0
        or any(data[key] not in (0, 1) for key in ("is_power_on", "get_fresh_mode", "is_motor_pause"))
        or data["get_control_mode"] != 0
        or type(data["get_pro_gripper_angle"]) is not int
        or not 0 <= data["get_pro_gripper_angle"] <= 100
        or type(data["get_pro_gripper_status"]) is not int
        or data["get_pro_gripper_status"] not in (0, 1, 2, 3)
    ):
        raise ValueError("Inconsistent stationary hardware snapshot")
    return data


PROFILE = ROOT / "src/mycobot450_isaaclab/assets/data/lift/pro450_f100_11.json"
RESPONSE_TRIALS = PROFILE.with_name("pro450_11_response.json.gz")
PROFILE_SHA256 = "ec9dc98969daaa2993772e4fa17610dc2117f13ff6ba06580171df4085b73c86"


def reference_profile():
    """One inspected Pro 450, D435i and F100 assembly. Never substitute a CAD pose for verified optics."""
    from lift_wrist_clearance import STEP_11_SHA256, verify_step_11_view

    if not PROFILE.is_file() or not RESPONSE_TRIALS.is_file():
        raise ValueError(
            "This station needs a matching private hardware profile and arm response. "
            "Use the simulation preview for a public checkout."
        )
    raw = PROFILE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PROFILE_SHA256:
        raise ValueError("Changed 11-degree hardware profile")
    data = json.loads(raw)
    if data["bracket_step_sha256"] != STEP_11_SHA256:
        raise ValueError("Hardware profile and bracket differ")
    cam = data["camera"]
    verify_step_11_view(dict(cam, extrinsic_source=cam["stage"]))
    return data


def check_hardware_profile(profile, serial, state):
    fw = profile["firmware"]
    if (
        serial != profile["camera"]["camera_serial"]
        or serial != profile["jaw"]["camera_serial"]
        or any(state[k] != fw[k] for k in (*FW, "get_zero_pos"))
        or state["get_pro_gripper_speed"] != profile["jaw"]["motor_settings"]["speed"]
        or state["get_pro_gripper_torque"] != profile["jaw"]["motor_settings"]["torque"]
    ):
        raise ValueError("No matching hardware profile for this D435i, encoder zero, firmware and F100")
    travel = np.subtract(state["get_servo_encoders"], fw["get_servo_encoders"]) / profile["response"]["counts_per_deg"]
    if not np.all(abs(travel - np.subtract(state["get_angles"], fw["get_angles"])) <= 0.4):
        raise ValueError("Encoder travel disagrees with the registered assembly")


def check_stream(serial, profile):
    """Verify live colour and depth delivery without changing the camera or fitting a transform."""
    import pyrealsense2 as rs

    cfg = rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    cfg.enable_stream(rs.stream.depth, 424, 240, rs.format.z16, 30)
    pipe = rs.pipeline()
    active = pipe.start(cfg)
    try:
        info = active.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        rgb = dict(
            resolution=[info.width, info.height],
            K=[[info.fx, 0, info.ppx], [0, info.fy, info.ppy], [0, 0, 1]],
            distortion=str(info.model),
            coeffs=list(info.coeffs),
        )
        if rgb != profile["camera"]["rgb_intrinsics"]:
            raise ValueError("D435i intrinsics differ from the registered assembly")
        # The depth counter can restart when the RGB stream comes up.
        for _ in range(15):
            pipe.wait_for_frames(1500)
        prev = (-1, -1)
        accepted = 0
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            frames = pipe.wait_for_frames(1500)
            color, depth = frames.get_color_frame(), frames.get_depth_frame()
            if not color or not depth or abs(color.get_timestamp() - depth.get_timestamp()) > 1000 / 30:
                continue
            current = color.get_frame_number(), depth.get_frame_number()
            if current[0] < prev[0] or current[1] < prev[1]:
                raise ValueError("D435i frame counter moved backwards")
            if current[0] == prev[0] or current[1] == prev[1] or not np.any(np.asanyarray(depth.get_data())):
                continue
            prev = current
            accepted += 1
            if accepted == 15:
                return rgb
        raise ValueError(f"Only {accepted}/15 independent D435i RGB-D pairs")
    finally:
        pipe.stop()


def probe(site, host, policy, bracket):
    from lift_wrist_clearance import uses_step_11

    if not uses_step_11(bracket):
        raise ValueError("Supply the installed CameraBracket.step")
    profile = reference_profile()
    serial = camera_id()
    with exclusive(host), NativePro450Interface(host) as robot:
        state = snapshot(robot)
        check_hardware_profile(profile, serial, state)
        rgb = check_stream(serial, profile)
        end = snapshot(robot)
        check_hardware_profile(profile, serial, end)
        if (
            np.max(abs(np.subtract(state["get_angles"], end["get_angles"]))) > 0.05
            or any(end[k] != state[k] for k in ("get_pro_gripper_angle", "get_pro_gripper_status", "is_motor_pause"))
            or not 83 <= state["get_pro_gripper_angle"] <= 93
            or state["get_pro_gripper_status"] != 1
        ):
            raise ValueError("Need an unchanged, stationary arm and open free F100")
    print(
        f"Stationary snapshot | D435i {serial} | angles {state['get_angles']} | "
        f"F100 {state['get_pro_gripper_angle']}/{state['get_pro_gripper_status']} | "
        f"motor pause {state['is_motor_pause']} | 11 degree STEP | 15 RGB-D frames | motion_commands=0"
    )
    save(
        site / "hardware.json",
        dict(
            kind="lift_station_v1",
            ip=host,
            port=4500,
            camera_serial=serial,
            policy_sha256=policy.contract["policy_sha256"],
            snapshot=state,
            profile_sha256=PROFILE_SHA256,
            bracket_sha256=profile["bracket_step_sha256"],
            rgb_intrinsics=rgb,
        ),
    )


def hardware(site, policy):
    spec = load(site / "hardware.json")
    if (
        spec["kind"] != "lift_station_v1"
        or spec["port"] != 4500
        or [spec["snapshot"][k] for k in FW] != [2.0, 0, 1.4, 1]
        or str(ipaddress.IPv4Address(spec["ip"])) != spec["ip"]
        or not spec["camera_serial"]
        or spec["policy_sha256"] != policy.contract["policy_sha256"]
        or spec["snapshot"]["motion_commands"] != 0
    ):
        raise ValueError("Use this run's stationary hardware survey")
    profile = reference_profile()
    if (
        spec.get("profile_sha256") != PROFILE_SHA256
        or spec.get("bracket_sha256") != profile["bracket_step_sha256"]
        or spec.get("rgb_intrinsics") != profile["camera"]["rgb_intrinsics"]
    ):
        raise ValueError("Repeat the hardware check for this profile")
    check_hardware_profile(profile, spec["camera_serial"], spec["snapshot"])
    return spec


def same_device(spec, state):
    check_hardware_profile(reference_profile(), camera_id(), state)
    if any(state[k] != spec["snapshot"][k] for k in (*FW, "get_zero_pos")):
        raise ValueError("Camera, firmware or joint zero changed since the survey")


def export_table(site, policy, *, preview):
    from lift_wrist_fit import save_wrist_candidate

    from mycobot450_isaaclab.utils.lift_table import build_table_policy

    if preview:
        # Pure geometry for a reproducible offline example. Never manufacture a measurement or arm certificate.
        center = np.array([-0.022, 0.283, 0.013])
        cube = Rotation.from_euler("z", 95, degrees=True) * Rotation.from_euler("x", np.pi)
        q = np.deg2rad([109, -17.5, -89, 9.8, -1.31, 58.18])
        z, serial, mount, source = -0.002, "SIMULATION_ONLY", None, ""
    else:
        path = site / "table.json"
        data = load(path)
        spec = hardware(site, policy)
        check_capture(data, spec, policy.contract["policy_sha256"], site)
        center = capture_center(data)
        cube = Rotation.from_quat([s["cube_quaternion_xyzw"] for s in data["samples"]]).mean()
        q = np.median([s["arm_position_rad"] for s in data["samples"]], axis=0)
        z = data["table_depth"]["table_z_at_tag_m"]
        serial, mount, source = spec["camera_serial"], data["mount_from_camera"], digest(path)
    actor, grasp, feedback = build_table_policy(policy, center, cube, q, z, serial, mount, source, preview=preview)
    dest = site / ("preview" if preview else "candidate")
    save_wrist_candidate(
        policy,
        dest,
        actor,
        "wrist_table_preview" if preview else "wrist_table_retarget",
        wrist_grasp_finetune=grasp,
        wrist_carry_feedback=feedback,
    )
    measurement_contract(LiftPolicy(dest).contract, policy.contract)


def view_encoder_scale(paths, zero):
    """Check the SDK angles used by the FK fit against actual zero-relative encoder travel."""
    views = [load(path) for path in paths]
    q = np.array([np.median([s["sdk_angles"] for s in v["samples"]], axis=0) for v in views])
    counts = np.asarray([[v["encoder_start"], v["encoder_end"]] for v in views])
    if (
        q.shape != (len(views), 6)
        or not np.isfinite(q).all()
        or counts.shape != (len(views), 2, 6)
        or counts.dtype.kind not in "iu"
        or np.min(np.ptp(q, axis=0)) < 0.4
        or np.min(np.max(abs(q), axis=0)) <= 0.4
    ):
        raise ValueError("Need independent, off-zero calibration observations for all six joints")
    travel = counts - zero
    ratio = (q * travel.mean(axis=1)).sum(axis=0) / (q**2).sum(axis=0)
    scale = np.sign(ratio) * np.median(abs(ratio))
    if not np.all((abs(ratio) > 140000) & (abs(ratio) < 150000)) or np.max(abs(travel / scale - q[:, None])) > 0.4:
        raise ValueError("Calibration encoder travel disagrees with SDK angles")
    return scale.tolist()


# Reviewed F100 mechanical geometry for the 70-bin, -0.18 rad finger model.
# Compare each station's independently measured gaps to the mesh, and use
# the observed *feedback*, never the requested motor command, as the knot.
FREE = {25: (2, 25.7), 35: (10, 37.1), 52: (23, 55.5), 87: (49, 89.3)}


def calibrated_jaw(site, spec, policy):
    def sample(name, cmd, loaded=False):
        row = load(site / "jaw" / f"{name}.json")
        gap = 30 if loaded else FREE[cmd][1]
        if (
            row["hardware_sha256"] != digest(site / "hardware.json")
            or row["motion_commands"] != 0
            or row["command_sdk"] != cmd
            or row["grip_status"] != (2 if loaded else 1)
            or not abs(row["operator_gap_mm"] - gap) <= (0.2 if loaded else 1)
            or len(row["feedback_sdk"]) != 5
            or np.ptp(row["feedback_sdk"]) > 1
            or any(type(v) is not int or abs(v - (27 if loaded else cmd)) > 1 for v in row["feedback_sdk"])
        ):
            raise ValueError(f"Invalid station F100 measurement {name}")
        return row

    free = [dict(sample(f"free-{cmd}", cmd), drive_step=step) for cmd, (step, _) in FREE.items()]
    contact = sample("loaded", 25, True)
    knots = [free[0], contact, *free[1:]]
    data = dict(
        kind="wrist_jaw_preview",
        camera_serial=spec["camera_serial"],
        policy_sha256=spec["policy_sha256"],
        cube_side_m=0.03,
        feedback_steps=70,
        pinch_rad=-0.18,
        motor_settings=dict(speed=15, torque=20),
        sdk=[int(np.median(r["feedback_sdk"])) for r in knots],
        policy_step=[2, 5, 10, 23, 49],
        free_motor_samples=free,
        source=dict(loaded_30mm=contact),
    )
    jaw = WristJawPreview(data, policy.contract, spec["camera_serial"], 0.03, tabletop_pinch=True)
    if jaw.contact_steps != (2, 5) or jaw.target_step(jaw.opening(30)) != 7:
        raise ValueError("The measured 30 mm contact and closing threshold do not match this model")
    return data


def station_mapping(site):
    # Nominal endpoints encode the 70-step model resolution. Actual wrist commands
    # use the station's measured free-stroke and contact maps.
    return dict(
        joint_sign=[1] * 6,
        joint_zero_deg=[0] * 6,
        sdk_speed=3,
        gripper_pinch_sdk=30,
        gripper_open_sdk=100,
        gripper_closing_bias_sdk=0,
        joint_mapping_verified=True,
        gripper_mapping_verified=False,
        gripper_sdk_mapping_verified=True,
        jaw_sha256=digest(site / "jaw.json"),
        hardware_sha256=digest(site / "hardware.json"),
        camera_sha256=digest(site / "camera.json"),
    )


def require_component(path, expected, *, install):
    if install and not path.exists():
        save(path, expected)
    if path.is_symlink() or load(path) != expected:
        raise ValueError(f"Changed or mismatched fixed hardware input: {path.name}")


def check_calibration(site, spec, policy, *, install=False):
    """Bind the approved assembly to this run. The FK offset never changes the robot zero."""
    from lift_wrist_deploy import require_hand_eye

    profile = reference_profile()
    camera = dict(
        profile["camera"],
        hardware_sha256=digest(site / "hardware.json"),
        profile_sha256=PROFILE_SHA256,
        counts_per_deg=profile["response"]["counts_per_deg"],
    )
    require_hand_eye(camera)
    data = dict(profile["jaw"], policy_sha256=spec["policy_sha256"])
    jaw = WristJawPreview(data, policy.contract, spec["camera_serial"], 0.03, tabletop_pinch=True)
    if jaw.contact_steps != (2, 5) or jaw.target_step(jaw.opening(30)) != 7:
        raise ValueError("The F100 profile does not match this policy")
    require_component(site / "camera.json", camera, install=install)
    require_component(site / "jaw.json", data, install=install)
    require_component(site / "calibration.json", station_mapping(site), install=install)


def standard_response(site, spec, *, install=False):
    """Refit the packaged measurements and verify the held-out trial without driving the arm."""
    from lift_wrist_response import source

    from mycobot450_isaaclab.utils.lift_arm_response import load_arm_response

    profile = reference_profile()
    response = profile["response"]
    raw = RESPONSE_TRIALS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != response["trials_sha256"]:
        raise ValueError("Changed fixed arm response trials")
    folder = site / "response"
    require_component(folder / "firmware.json", profile["firmware"], install=install)
    fw = source(folder / "firmware.json")
    records = []
    for i, trial in enumerate(json.loads(gzip.decompress(raw))):
        trial["external_encoder_reference"] = dict(fw, counts_per_deg=trial.pop("counts_per_deg"))
        path = folder / f"trial{i}.json"
        require_component(path, trial, install=install)
        records.append(source(path))
    manifest = dict(
        kind="wrist_sdk_arm_response_v1",
        control_hz=30,
        sdk_speed=response["speed"],
        camera_serial=spec["camera_serial"],
        zero_pos=spec["snapshot"]["get_zero_pos"],
        profile_sha256=PROFILE_SHA256,
        firmware_record=fw,
        speed_calibration=source(site / "calibration.json"),
        fit_recordings=records[:2],
        validation_recording=records[2],
    )
    path = site / "arm_response.json"
    require_component(path, manifest, install=install)
    result = load_arm_response(path, load(folder / "trial2.json"))
    if not np.allclose(result["weights"], response["weights"], rtol=0, atol=1e-6):
        raise ValueError("Refitted response differs from the approved assembly")
    return result["assessment"]["held_out"]


def standard(site, spec, policy):
    """Build a candidate from the tutorial policy and a single stationary observation."""
    if (site / "candidate").exists() or (site / "table.json").exists():
        raise FileExistsError("This run already contains a table measurement or candidate")
    check_calibration(site, spec, policy, install=True)
    held = standard_response(site, spec, install=True)
    print(f"11 degree profile | held-out response p95 {held['p95_abs_error_deg']:.3f} deg | no motion")
    capture(site, spec, policy, "table.json")
    export_table(site, policy, preview=False)
    model = candidate_model(site, spec, policy)
    print(f"Candidate {model.contract['policy_sha256'][:12]} | awaiting evaluation and site qualification")


def check_capture(data, spec, model_hash, site):
    from lift_wrist_clearance import verify_step_11_view
    from lift_wrist_deploy import verified_zero
    from lift_wrist_manual import check_open_start

    if (
        data["kind"] != "streaming_wrist_readonly"
        or data["motion_commands"] != 0
        or any(data.get(key) for key in ("error", "end_check_error", "camera_cleanup_error"))
        or data["camera_serial"] != spec["camera_serial"]
        or data["policy_sha256"] != model_hash
        or data["measurement_policy_sha256"] != spec["policy_sha256"]
        or data["rgb_intrinsics"] != spec["rgb_intrinsics"]
        or data["extrinsic_source"] != "validated"
        or data["mount_from_camera"] != load(site / "camera.json")["mount_from_camera"]
        or data["wrist_fk_correction"] != load(site / "camera.json")["wrist_fk_correction"]
        or data["jaw_preview_map"] != load(site / "jaw.json")
        or data["preview_goal_base_m"] != list(GOAL_M)
        or data["marker_id"] != 3
        or data["marker_m"] != 0.022
        or data["cube_side_m"] != 0.03
        or any(verified_zero(data[k]) != spec["snapshot"]["get_zero_pos"] for k in ("encoder_start", "encoder_end"))
        or any(s.get("gripper_status") not in (None, 1) or not 83 <= s["sdk_opening"] <= 93 for s in data["samples"])
    ):
        raise ValueError("Unverified read-only camera, opening, encoder, marker or policy")
    check_open_start(data)
    verify_step_11_view(data)
    return capture_center(data)


def camera_args(site, spec):
    return [
        "--ip",
        spec["ip"],
        "--calibration",
        site / "calibration.json",
        "--camera-calibration",
        site / "camera.json",
        *RGB[:3],
    ]


def capture(site, spec, policy, name):
    from lift_wrist_readonly import capture_parser, run_capture

    if name != "table.json":
        candidate_model(site, spec, policy)
    else:
        check_calibration(site, spec, policy)
    path = site / name
    if path.exists():
        raise FileExistsError(path)
    candidate = name != "table.json"
    bundle = site / "candidate" if candidate else site.parent / "bundle"
    cmd = [
        "--bundle",
        bundle,
        *camera_args(site, spec),
        *RGB[3:],
        *SCENE,
        "--jaw-preview-map",
        site / "jaw.json",
        "--tabletop-pinch",
        "--frames",
        "60",
        "--output-root",
        site / "captures",
    ]
    if candidate:
        cmd.extend(["--capture-bundle", site.parent / "bundle"])
    if name == "start.json":
        cmd.extend(["--region-reference", site / "mark.json"])
    args = capture_parser().parse_args(list(map(str, cmd)))
    model_hash = digest(bundle / "policy.pt")
    with exclusive(spec["ip"]):
        # Match the manual survey. Keep both reports, never combine frames across captures.
        for attempt in range(2):
            data = run_capture(args)
            try:
                center = check_capture(data, spec, model_hash, site)
            except UnstableTabletopPose as exc:
                if attempt:
                    raise
                print(f"{exc}. Taking one new, independent read-only capture.", flush=True)
                continue
            print(f"Measured cube center (mm) {np.round(1000 * center, 2).tolist()}")
            save(path, data)
            return


def run_script(name, *args):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    subprocess.run([sys.executable, str(ROOT / "scripts" / name), *map(str, args)], check=True, cwd=ROOT, env=env)


def only_report(directory, prefix):
    paths = list(directory.glob(prefix + "_*/result.json"))
    if len(paths) != 1:
        raise ValueError(f"Expected one {prefix} result in {directory}")
    return paths[0]


def candidate_model(site, spec, policy):
    check_calibration(site, spec, policy)
    model = LiftPolicy(site / "candidate")
    measurement_contract(model.contract, policy.contract)
    check_capture(load(site / "table.json"), spec, spec["policy_sha256"], site)
    check_station_binding(model.contract, spec, digest(site / "table.json"))
    return model


def check_station_binding(contract, spec, table_hash):
    grasp = contract.get("wrist_grasp_finetune", {})
    if (
        contract.get("adaptation") != "wrist_table_retarget"
        or grasp.get("method") != "table_geometry_v1"
        or grasp.get("simulation_only") is not False
        or grasp.get("center_pinch") is not True
        or grasp.get("parent_sha256") != spec["policy_sha256"]
        or grasp.get("camera_serial") != spec["camera_serial"]
        or grasp["fixed_observation_frame"]["source_capture_sha256"] != table_hash
        or grasp["table_reference"]["source_sha256"] != table_hash
    ):
        raise ValueError("This is not the wrist candidate for this camera and measured table")


def evaluate(site, parent, *, preview):
    from lift_deploy import check_validation

    model = site / ("preview" if preview else "candidate")
    report = site / ("preview64" if preview else "general64")
    policy = LiftPolicy(model)
    measurement_contract(policy.contract, parent.contract)
    kind = "wrist_table_preview" if preview else "wrist_table_retarget"
    if (
        policy.model.original_name != "FixedTable"
        or policy.contract.get("adaptation") != kind
        or policy.contract["wrist_grasp_finetune"]["simulation_only"] is not preview
        or policy.contract.get("adaptation_source_sha256") != parent.contract["policy_sha256"]
    ):
        raise ValueError("Unexpected evaluation model type or parent")
    result = load(report / "result.json")
    check_validation(policy.contract, result, control_hz=30)
    if (
        result.get("interrupted") is not False
        or result.get("scene_matches_policy") is not True
        or result.get("teacher_blend") is not False
        or result["control_hz"] != 30
    ):
        raise ValueError("Need an uninterrupted, unassisted 30 Hz evaluation in the same scene")
    print(
        f"Loaded {model}/policy.pt | FixedTable {policy.contract['policy_sha256'][:12]} | "
        f"{result['successes']}/{result['episodes']} successful holds | simulation only"
    )


def qualification_paths(site):
    folder = site / "qualification"
    return only_report(folder, "wrist_sim"), only_report(folder, "wrist_sdk")


def checked_replay(replay, simulation, model_hash):
    report = load(replay)
    comp = report.get("simulation_comparison", {})
    writes = report.get("writes", [])
    grip = [w for w in writes if w["method"] == "set_pro_gripper_angle"]
    if (
        report.get("kind") != "offline_wrist_sdk_replay"
        or report.get("source") != str(simulation)
        or report.get("motion_commands") != 0
        or report.get("error")
        or report.get("proposed_start")
        or report.get("policy_sha256") != model_hash
        or not writes
        or report.get("acknowledgements") != "synthetic"
        or report.get("physical_acceptance") is not False
        or report.get("tabletop_pinch") is not True
        or not grip
        or grip[-1].get("opening_sdk") != 25
        or comp.get("arm_write_count") != sum(w["method"] == "send_angles" for w in writes)
        or comp["arm_write_count"] < 1
        or writes[-1]["method"] != "stop"
        or comp.get("terminal_stop_tick") != writes[-1]["tick"]
        or not 0 <= comp.get("max_arm_error_deg", float("inf")) <= 0.01
        or comp.get("tool_mismatches") != []
        or not 0 <= comp.get("max_carry_correction_error_deg", float("inf")) <= 0.001
        or comp.get("post_stop_motor_writes") != 0
    ):
        raise ValueError("No matching successful SDK replay of this measured start")


def check_response_sources(site):
    """An earlier task trace or another station's response must never replace the three trials."""
    from lift_wrist_clearance import STEP_11_SHA256
    from lift_wrist_response import source

    spec_path = site / "hardware.json"
    if spec_path.is_file() and load(spec_path).get("profile_sha256") == PROFILE_SHA256:
        return standard_response(site, load(spec_path))
    folder = site / "response"
    fw = source(folder / "firmware.json")
    calibration = source(site / "calibration.json")
    records = [source(folder / f"trial{i}.json") for i in range(3)]
    manifest = load(site / "arm_response.json")
    if (
        manifest["fit_recordings"] != records[:2]
        or manifest["validation_recording"] != records[2]
        or manifest["firmware_record"] != fw
        or manifest["speed_calibration"] != calibration
    ):
        raise ValueError("Arm response must be fitted from this station's three calibration trials")
    for i, record in enumerate(records):
        data = load(Path(record["path"]))
        binding = data["inputs"]
        if (
            data["kind"] != "wrist_response_calibration"
            or data["completed"] is not True
            or binding["trial"] != i
            or binding["table"] != digest(site / "table.json")
            or binding["firmware"] != fw["sha256"]
            or binding["calibration"] != calibration["sha256"]
            or binding["bracket"] != STEP_11_SHA256
            or data["external_encoder_reference"]["path"] != fw["path"]
        ):
            raise ValueError("Calibration trial belongs to a different station")


def evidence(site, simulation, replay):
    paths = [
        site / name
        for name in (
            "hardware.json",
            "camera.json",
            "jaw.json",
            "calibration.json",
            "table.json",
            "mark.json",
            "start.json",
            "candidate/policy.pt",
            "candidate/contract.json",
            "general64/result.json",
            "arm_response.json",
        )
    ]
    paths.extend([simulation, simulation.with_name("cad_gaps.json"), simulation.with_name("trajectory.npz"), replay])
    if any(p.resolve(strict=True) != p for p in paths):
        raise ValueError("Qualification cannot use symlinks to other runs")
    return {str(p.relative_to(site)): digest(p) for p in paths}


def require_observation(state, start):
    """A paused or off-pose survey can test a model offline, never qualify an execution."""
    from lift_send_angles import OBSERVE

    if state["is_motor_pause"] != 0 or state["is_power_on"] != 1:
        raise ValueError("Drive paused or unpowered at survey. Physical qualification blocked")
    if state["get_control_mode"] != 0 or state["get_fresh_mode"] != 1:
        raise ValueError("Need position control and fresh mode 1 at survey")
    observed = np.median([s["sdk_angles"] for s in start["samples"]], axis=0)
    for q in (np.asarray(state["get_angles"]), observed):
        if q.shape != (6,) or not np.all(abs(q - OBSERVE) <= 0.2):
            raise ValueError("Survey and start must both match the stationary observation pose")


def check_audit(site, spec, policy):
    """Verify the simulation, CAD and replay against the fixed kit and this candidate. No motion permission."""
    from lift_wrist_deploy import WristTrial, checked_bracket_row

    from mycobot450_isaaclab.utils.lift_wrist_grasp import verify_grasp_plan

    model = candidate_model(site, spec, policy)
    standard_response(site, spec)
    simulation, replay = qualification_paths(site)
    evaluate(site, policy, preview=False)
    check_capture(load(site / "mark.json"), spec, model.contract["policy_sha256"], site)
    check_capture(load(site / "start.json"), spec, model.contract["policy_sha256"], site)
    sim = load(simulation)
    if (
        sim["capture"] != str(site / "start.json")
        or sim["num_envs"] != 32
        or sim["policy_sha256"] != model.contract["policy_sha256"]
        or sim["dynamic_grasp"]["region"]["reference"] != str(site / "mark.json")
        or sim["arm_response"]["calibration_path"] != str(site / "arm_response.json")
        or sim["arm_response"]["speed_calibration"]["sha256"] != digest(site / "calibration.json")
        or sim["dynamic_grasp"].get("align_grasp_yaw") is not True
        or sim["dynamic_grasp"].get("tabletop_handoff") is not True
    ):
        raise ValueError("The simulation does not belong to this station, calibration and measured start")
    trial = WristTrial(simulation, site / "general64/result.json", execute=False)
    if not trial.terminal_stop_enabled or sim.get("center_pinch") is not True:
        raise ValueError("A centered pinch with a terminal STOP is required")
    checked_bracket_row(sim, trial.reference, simulation)
    verify_grasp_plan(model, sim, trial.reference, trial.initial_centers)
    checked_replay(replay, simulation, model.contract["policy_sha256"])
    print("Measured start | 32/32 simulated holds | CAD and offline SDK replay passed")


def review(site, spec, policy, *, seal=False):
    """Check the actual surveyed start before issuing or using a physical qualification."""
    require_observation(spec["snapshot"], load(site / "start.json"))
    simulation, replay = qualification_paths(site)
    files = evidence(site, simulation, replay)
    if not seal and load(site / "qualification.json") != files:
        raise ValueError("Deployment inputs changed after qualification")
    check_audit(site, spec, policy)
    if seal:
        save(site / "qualification.json", files)
    return simulation


def audit(site, spec, policy, bracket):
    from lift_wrist_clearance import uses_step_11

    if not bracket.is_file() or not uses_step_11(bracket):
        raise ValueError("The supported 11-degree wrist assembly is required")
    model = candidate_model(site, spec, policy)
    standard_response(site, spec)
    evaluate(site, policy, preview=False)
    for name in ("mark", "start"):
        check_capture(load(site / f"{name}.json"), spec, model.contract["policy_sha256"], site)
    output = site / "qualification"
    output.mkdir()
    common = ["--bundle", site / "candidate", "--capture-bundle", site.parent / "bundle", "--output-root", output]
    z = load(site / "start.json")["table_depth"]["table_z_at_tag_m"]
    run_script(
        "lift_wrist_sim.py",
        *common,
        "--capture",
        site / "start.json",
        "--table-z-m",
        z,
        "--start",
        "capture",
        "--region-reference",
        site / "mark.json",
        "--align-grasp-yaw",
        "--tabletop-handoff",
        "--tabletop-pinch",
        "--limit-jaw-targets",
        "--j1-sector",
        "--arm-response",
        site / "arm_response.json",
        "--terminal-stop",
        "--num-envs",
        32,
        "--cad-dir",
        bracket,
        "--camera-delay-steps",
        2,
        "--hardware-schedule",
        "--seed",
        9931,
        "physics=isaacsim_physx",
    )
    sim = only_report(output, "wrist_sim")
    run_script("lift_wrist_replay.py", *common, "--simulation", sim, "--calibration", site / "calibration.json")
    check_audit(site, spec, policy)
    print("Offline audit complete | motion_commands=0 | no hardware authorization")


def inspect_preview(site, policy):
    """Load this run only, without opening a camera, controller or socket."""
    if (site / "qualification.json").exists():
        if load(site / "qualification.json") != evidence(site, *qualification_paths(site)):
            raise ValueError("Deployment inputs changed after qualification")
        print("Site file hashes match. Live checks still required.")
    if not (site / "hardware.json").exists() and not (site / "candidate").exists():
        evaluate(site, policy, preview=True)
        print("Site incomplete. Simulation preview only.")
    else:
        spec = hardware(site, policy)
        if (site / "qualification").exists():
            check_audit(site, spec, policy)
        else:
            candidate_model(site, spec, policy)
            standard_response(site, spec)
            evaluate(site, policy, preview=False)
            print("Site incomplete. Measured-start simulation, CAD and SDK replay required.")
        if not (site / "qualification.json").exists():
            print("Physical grasp blocked. No qualification for this start.")
    print("Offline inspection only | motion_commands=0 | no hardware authorization")


def manual_run(argv):
    parser = argparse.ArgumentParser(description="Use only the qualified start from one Lift run, without homing")
    parser.add_argument("--run", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inspect", action="store_true", help="Load this run's candidate or simulation preview offline")
    mode.add_argument("--manual", action="store_true", help="Prompt for one physical grasp after a read-only shadow")
    args = parser.parse_args(argv)
    if args.manual and not sys.stdin.isatty():
        parser.error("Physical grasp requires an interactive terminal")
    run = args.run.resolve(strict=True)
    site = run / "wrist"
    policy = check_tutorial(run)
    if args.inspect:
        return inspect_preview(site, policy)
    spec = hardware(site, policy)
    sim = review(site, spec, policy)
    with exclusive(spec["ip"]) as lock:
        with NativePro450Interface(spec["ip"]) as robot:
            before = snapshot(robot)
            same_device(spec, before)
            if before["get_pro_gripper_status"] != 1 or not 83 <= before["get_pro_gripper_angle"] <= 93:
                raise RuntimeError("Need a stationary empty F100 at the measured observation opening")
            require_observation(before, load(site / "start.json"))
            if args.manual and robot.client.is_paused() != 0:
                raise RuntimeError("Drive is paused. No automatic resume.")
        dest = Path(tempfile.mkdtemp(prefix="trial_", dir=site))
        options = ["--frames", 1200, "--shadow-frames", 150, "--manual"] if args.manual else ["--frames", 150]
        options = [
            "--bundle",
            site / "candidate",
            "--capture-bundle",
            run / "bundle",
            "--simulation",
            sim,
            "--validation",
            site / "general64/result.json",
            "--terminal-stop",
            "--output-root",
            dest,
            *camera_args(site, spec),
            *options,
        ]
        if args.manual:
            # Keep the lock until the live controller has finished its own STOP handler.
            os.set_inheritable(lock.fileno(), True)
            os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            os.execv(sys.executable, [sys.executable, str(ROOT / "scripts/lift_wrist_deploy.py"), *map(str, options)])
        from lift_wrist_deploy import check_shadow_feedback

        run_script("lift_wrist_deploy.py", *options)
        shadow = load(only_report(dest, "wrist_shadow"))
        check_shadow_feedback(shadow, require_coverage=True)
        if shadow["physical_start_checks"]:
            raise RuntimeError(shadow["physical_start_checks"])
        print("Shadow complete. No motion commands sent.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Fresh Lift-State tutorial directory")
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("check", help="Load and verify the training and play results offline")
    inspect = sub.add_parser("probe", help="Bind one stationary Pro450 and one D435i without moving")
    inspect.add_argument("--ip", required=True, type=ipaddress.IPv4Address)
    inspect.add_argument("--bracket", required=True, type=Path, help="Installed CameraBracket.step")
    sub.add_parser("preview", help="Export a simulation-only example with nominal table geometry")
    sub.add_parser("standard", help="Build a candidate with the matched 11-degree profile and stationary RGB-D")
    for stage in ("mark", "start"):
        sub.add_parser(stage)
    sub.add_parser("evaluate", help="Run 64 independent episodes with the measured table candidate")
    validation = sub.add_parser("audit", help="Check 32 wrist simulations, CAD and SDK replay offline")
    sub.add_parser("qualify", help="Require the surveyed observation start and a complete offline audit")
    validation.add_argument("--bracket", required=True, type=Path)
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    site = run / "wrist"
    policy = check_tutorial(run)
    if args.stage == "check":
        return
    if args.stage == "preview":
        return export_table(site, policy, preview=True)
    if args.stage == "probe":
        return probe(site, str(args.ip), policy, args.bracket)
    spec = hardware(site, policy)
    if args.stage == "standard":
        return standard(site, spec, policy)
    if args.stage == "evaluate":
        candidate_model(site, spec, policy)
        run_script(
            "lift_state.py",
            "play",
            "--policy",
            site / "candidate/policy.pt",
            "--control-hz",
            30,
            "--num-envs",
            32,
            "--episodes-per-env",
            2,
            "--steps",
            6000,
            "--seed",
            2027,
            "--output",
            site / "general64",
            "physics=isaacsim_physx",
        )
        return evaluate(site, policy, preview=False)
    if args.stage == "audit":
        return audit(site, spec, policy, args.bracket.resolve(strict=True))
    if args.stage == "qualify":
        return review(site, spec, policy, seal=True)
    if args.stage in ("mark", "start"):
        return capture(site, spec, policy, args.stage + ".json")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError, KeyError, TypeError, IndexError, subprocess.CalledProcessError) as e:
        raise SystemExit(f"Lift setup stopped: {e}") from e
