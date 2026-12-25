"""Offline swept-volume checks for one empty, open F100 return on the 11° wrist assembly."""

import argparse
import importlib.util
import itertools
import json
import multiprocessing
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mycobot450_isaaclab.utils.lift_wrist_return import ObservationReturn, _checked, closure_limit

ARCHIVE = ROOT / "outputs/lift/wrist_region50_20261217.8cCtwBOt/return20261221_final"
SWEEP = ROOT / "outputs/lift/terminal_hold_20261127/return_to_view"
SESSION = ROOT / "outputs/lift/verify_20261216.9RQg4Lq2/postguard/base_session.py"
PROOF_SHA = "3bce834ff30f3afa6c7c527ccb68b3fbadc366a533cc8109ea20138ab923f6b2"
OBSERVE = np.array([109, -17.5, -89, 9.8, -1.31, 58.18])


def check_jaw_calibration(s):
    anchor = s.x.jcal.resolve()
    sha = "a79c3a1a666fab7c21c7547561b62326b0f7966f6b08fd227caec10bbdcf130d"
    calibration = json.loads(_checked(anchor, sha))
    if calibration["sdk_opening"] != 66 or max(calibration["closure_angle_envelope_rad"]) > closure_limit(66):
        raise ValueError("Unverified F100 return opening range")
    s.src[str(anchor)] = sha


def load_geometry():
    """Check the archived geometry, meshes and solver sources before loading any archived module."""
    proof = json.loads(_checked(ARCHIVE / "boundView19.json", PROOF_SHA))
    route = json.loads(_checked(ARCHIVE / "obsView19.json", proof["geometry"]))
    sources = {Path(k).resolve(): v for k, v in (proof["source"] | route["source"]).items()}
    sources[SESSION] = "7ad115f103fb11f3595c854ed5166b5be5a86a620ae493a0d0a882ea7e0e1fa3"
    sources[SWEEP / "return_sweep.py"] = "05aa352ab84d9ae5b5ebe97413c35a179215f8fbccd3d2b6c766da9a3e0b6b0b"
    for path, digest in sources.items():
        _checked(path, digest)
    modules = [
        SWEEP / "waypoint_return.py",
        SWEEP / "return_sweep.py",
        SWEEP / "return_vision.py",
        SWEEP / "build_sweep_geometry.py",
        SESSION,
        ARCHIVE / "geomView19.py",
        ARCHIVE / "proofView19.py",
    ]
    for path in modules:
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[path.stem] = module
        spec.loader.exec_module(module)
    solver = sys.modules["proofView19"]
    solver.s.src.update({str(path): sources[path] for path in modules})
    if not np.array_equal(solver.s.cube, route["origin"]) or solver.s.margin != 0.05:
        raise ValueError("Expected the reviewed ±50 mm tabletop region")
    return solver


def certify_empty_starts(output):
    """Certify self-clearance and export geometry for evaluating the measured sweep."""
    p = load_geometry()
    s = p.s
    check_jaw_calibration(s)
    # Self-collision and table clearance are different questions. Cover the
    # measured low stop and the high starts in one self-collision audit.
    p.lo = np.array([90., -40.2, -90.2, 2.8, -18.2, 53.8])
    p.hi = np.array([110., 20.2, -78.8, 19.2, 1.2, 65.2])
    if (np.any(p.lo <= np.array(s.b.diag["get_joint_min_angle"]) + 1)
            or np.any(p.hi >= np.array(s.b.diag["get_joint_max_angle"]) - 1)):
        raise ValueError("Return box exceeds machine limits")
    # The archived solver defaults to the open hand. Rebuild both the support
    # hull and the self-collision cells before evaluating any joint combination.
    p.oc = s.cells(1.015, 192)
    p.outer = s.cells(1.015, 48)
    p.bounds = p.vertices(s)
    p.extremes.cache_clear()
    jobs = []
    for name in s.names:
        end = s.idx[name] - 1 if name in s.arm else 6 if name == "f100_base_link" else 7
        jobs.extend((name, i) for i in range(end))
    with multiprocessing.get_context("fork").Pool(8) as pool:
        relative = pool.map(p.relative, jobs, 1)
    fixed = s.fixed()
    gaps = dict(mechanism=min(row[0] for row in fixed.values()), arm=min(row[2] for row in relative))
    if len(relative) != 84 or not all(np.isfinite(g) and g > 0 for g in gaps.values()):
        raise ValueError(f"Empty return box failed: {gaps}")
    # Export numbers only. The live process never imports archived scripts or
    # starts a simulator. At SDK zero the transforms include the calibrated J5 offset.
    zero = np.asarray(p.frames((0.,) * 6))
    links = np.linalg.inv(zero[:-1]) @ zero[1:]
    # Only the table and cube queries use these smaller hulls. The independent
    # self-collision proof above continues to cover the entire F100 stroke.
    profiles = {}
    for opening in (66, 88):
        limit = closure_limit(opening)
        p.oc = s.cells(limit, 192)
        bounds = p.vertices(s)
        profiles[f"padding_{limit}"] = [bounds[n][1] for n in s.names]
        profiles.update({f"{n}_{limit}": bounds[n][0] for n in s.tools})
    output.mkdir(parents=True, exist_ok=True)
    geometry = output / "geometry.npz"
    with geometry.open("xb") as stream:
        np.savez_compressed(
            stream, links=links, names=s.names, indices=[s.idx[n] for n in s.names],
            axes=p.axes, offsets=s.offs, radii=p.radii, cube=s.cube, radius=p.limit,
            padding=[p.bounds[n][1] for n in s.names],
            **{n: p.bounds[n][0] for n in s.names},
            **profiles,
        )
    proof = dict(lower=p.lo.tolist(), upper=p.hi.tolist(), goal=OBSERVE.tolist(), speed=1,
                 full_stroke_rad=1.015, cube_half_width_m=s.margin, finger_reserve_m=p.tool_reserve("joint3_left_link"),
                 gaps_m=gaps, source=s.src, relative=relative, fixed=fixed, geometry_sha256=p.digest(geometry))
    path = output / "empty_starts.json"
    with path.open("x") as stream:
        json.dump(proof, stream, allow_nan=False, indent=2)
    print(path, p.digest(path), gaps)


def refine_opening_table(s, cell):
    """Resolve an inconclusive isotropic jaw bound against every table plane."""
    key = "gripper/table"
    if not all(np.isfinite(g[0]) for g in cell["gaps"].values()):
        raise ValueError("Non-finite opening clearance")
    if cell["gaps"][key][0] > 0:
        return
    low, high = np.asarray(cell["lower_sdk_deg"]), np.asarray(cell["upper_sdk_deg"])
    if (not cell["full_jaw"] or low.shape != (6,) or high.shape != (6,)
            or not np.isfinite([low, high]).all() or np.any(high < low)):
        raise ValueError("Invalid stationary opening bounds")
    corners = itertools.product(*zip(low, high, strict=True))
    poses = np.stack([s.fk(q)[0][6] for q in corners])
    # Project the table normals into the mount frame at each joint-box corner.
    axes = (s.normals @ poses[:, :3, :3]).reshape(-1, 3)
    bias = (poses[:, :3, 3] @ s.normals.T - s.offs).ravel()
    best = {}
    for name in s.tools:
        if s.idx[name] != 6:
            raise ValueError("Unexpected F100 kinematic frame")
        # The same chord-error bound as the independent solver. A point's
        # second derivative about each revolute joint is bounded by its radius.
        curvature = s.rho[name] @ (np.deg2rad(high - low) ** 2 / 8)
        for offsets, half_width in s.fulljaw:
            vertices = s.Tpoints(s.xv[name], offsets[name])
            error = curvature + s.jaw[name] * half_width + 0.000002
            gap = ((vertices @ axes.T).min(axis=0) + bias).min() - error
            s.record(best, key, gap, name)
    if not np.isfinite(best[key][0]):
        raise ValueError("Non-finite projected clearance")
    if best[key][0] > cell["gaps"][key][0]:
        cell["coarse_gripper_table"] = cell["gaps"][key]
        cell["gaps"][key] = best[key]
        cell["passed"] = all(np.isfinite(g[0]) and g[0] > 0 for g in cell["gaps"].values())


def table_sample(p, poses):
    """Show which assumed pose limits table clearance. Never used to authorize travel."""
    s = p.s
    points = list(poses)
    supports = np.stack([p.extremes(tuple(q))[:, len(s.plane):] for q in points])
    gaps = -supports - s.offs
    gaps[:, s.names.index("base_link"), :] = np.inf
    j, link, plane = np.unravel_index(gaps.argmin(), gaps.shape)
    name = s.names[link]
    return dict(q_deg=list(points[j]), link=name, plane=int(plane), clearance_mm=1000 * gaps[j, link, plane],
                finger_reserve_m=p.tool_reserve(name), plane_with_margin_mm=1000 * s.offs[plane])


def direct_route(p, start, opening):
    """Keep the whole tabletop region. Only the stationary F100 travel depends on feedback."""
    s = p.s
    check_jaw_calibration(s)
    # The archived run() hardcodes a full close at rest. Use the same per-cell
    # checks for the actual adjustment, then the existing SDK 88 moving envelope.
    limit = closure_limit(opening)
    s.fixedGaps = s.fixed()
    s.fulljaw = s.cells(limit, 96)
    s.openjaw = s.cells(0.36, 14)
    nodes = s.path(start, OBSERVE, 0.65)
    work = [(-1, start, start, 0.05, True)]
    work.extend((i, a, b, 0.2, False) for i, (a, b) in enumerate(zip(nodes[:-1], nodes[1:], strict=True)))
    with multiprocessing.get_context("fork").Pool(6) as pool:
        cells, volumes = zip(*pool.map(s.cell, work, 1), strict=True)
    refine_opening_table(s, cells[0])
    arrays = s.T / "route.npz"
    np.savez_compressed(arrays, names=s.names, normals=s.plane, values=np.asarray(volumes))
    s.src[str(arrays)] = p.digest(arrays)
    route = dict(
        source=s.src, cube=s.cube.tolist(), origin=s.center.tolist(), uncertainty=s.margin,
        radius_m=s.radius, table_z_m=s.table_z, table_offsets_m=s.offs.tolist(),
        approach="empty_return", monitor_speed_sdk=1, opening=cells[0], segments=cells[1:],
        opening_sdk=opening, target_opening_sdk=88, opening_closure_max_rad=limit,
        passed=all(c["passed"] for c in cells),
    )
    (s.T / "route.json").write_text(json.dumps(route, indent=1, allow_nan=False))


def certify(start, output, opening_sdk):
    if not np.array_equal(start, start.round(2)) or not np.isfinite(start).all() or not 90.2 <= start[0] <= 109.8:
        raise ValueError("Expected SDK feedback at 0.01° resolution within the padded J1 sector")
    goal = OBSERVE
    if max(abs(start - goal)) <= 0.15:
        raise ValueError("Already at the requested return pose")
    if not output.is_relative_to(ROOT) or any(
        (output / name).exists() for name in ("route.json", "route.npz", "proof.json", "proof.npz")
    ):
        raise ValueError("Use a fresh return directory within the project")
    output.mkdir(parents=True, exist_ok=True)
    p = load_geometry()
    s = p.s
    s.T = output
    direct_route(p, start, opening_sdk)
    route = output / "route.json"
    data = s.read(route)
    if not data["passed"]:
        # Compare the ideal synchronized line, uncertainty right at the start,
        # and all independent joint extremes using the same post-reset jaw.
        low, high = np.minimum(start, goal) - 0.2, np.maximum(start, goal) + 0.2
        data["synchronized_table_sample"] = table_sample(p, np.linspace(start, goal, 101))
        data["start_table_check"] = table_sample(p, itertools.product(*zip(start - 0.2, start + 0.2, strict=True)))
        data["independent_table_check"] = table_sample(p, itertools.product(*zip(low, high, strict=True)))
        route.write_text(json.dumps(data, indent=1, allow_nan=False))
        raise ValueError("Insufficient clearance on direct return")
    opening = data["opening"]
    if (
        not opening["full_jaw"]
        or not opening["passed"]
        or not all(np.isfinite(v[0]) and v[0] > 0 for v in opening["gaps"].values())
    ):
        raise ValueError("No clearance for jaw travel at the measured start")

    # The archived pair solver reads these bounds in every forked worker. Cover independent
    # joint travel too, even if the controller does not keep all axes exactly synchronized.
    p.lo, p.hi = np.minimum(start, goal) - 0.2, np.maximum(start, goal) + 0.2
    jobs = []
    for name in s.names:
        end = s.idx[name] - 1 if name in s.arm else 6 if name == "f100_base_link" else 7
        jobs.extend((name, i) for i in range(end))
    with multiprocessing.get_context("fork").Pool(8) as pool:
        pending = pool.map_async(p.relative, jobs, 1)
        cells = p.support(p.lo, p.hi)
        relative = pending.get(900)
    planes = {k: 1000 * min(c[v].min() for c in cells) for k, v in (("table", "t"), ("cube", "c"))}
    fixed = {k: min(c["gaps"][k][0] for c in data["segments"]) for k in ("mechanism/assembly", "left/right")}
    gaps = [*planes.values(), *fixed.values(), *(r[2] for r in relative)]
    if not relative or not all(np.isfinite(gap) and gap > 0 for gap in gaps):
        raise ValueError("Independent joint sweep has insufficient clearance")
    volume, proof = output / "proof.npz", output / "proof.json"
    np.savez_compressed(
        volume,
        names=s.names,
        normals=s.plane,
        limits=[c["u"] for c in cells],
        lower=[c["a"] for c in cells],
        upper=[c["b"] for c in cells],
    )
    report = dict(
        passed=True,
        source={str(k): p.digest(k) for k in (Path(__file__).resolve(), route, volume)},
        mode="independent_joint_bounds",
        approach="empty_return",
        geometry=p.digest(route),
        lower_sdk_deg=p.lo.tolist(),
        upper_sdk_deg=p.hi.tolist(),
        speed=1,
        box_count=len(cells),
        planes_mm=planes,
        fixed_gaps=fixed,
        finger_reserve_m=0.007,
        relative=relative,
    )
    proof.write_text(json.dumps(report, indent=1, allow_nan=False))
    digest = p.digest(proof)
    ObservationReturn(route, proof, digest)
    print(json.dumps({"proof_sha256": digest, "planes_mm": planes}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--start", type=float, nargs=6)
    mode.add_argument("--empty-starts", action="store_true", help="Export the self-collision proof and return geometry")
    parser.add_argument("--opening-sdk", type=int, help="Initial empty F100 feedback (0..100)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    target = args.output.resolve()
    os.chdir(ROOT)
    if args.empty_starts:
        certify_empty_starts(target)
    elif args.opening_sdk is None:
        parser.error("--start requires --opening-sdk")
    else:
        certify(np.array(args.start), target, args.opening_sdk)
