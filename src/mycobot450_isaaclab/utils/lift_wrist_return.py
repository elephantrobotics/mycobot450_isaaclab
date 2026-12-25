"""One SDK target for the verified straight, empty-hand return to the observation pose."""

from __future__ import annotations

import hashlib
import io
import itertools
import json
import math
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from .robot_interface import _authorize_operation, encode_sdk_angles

# Empty F100 reset: the motor command and the allowed SDK readbacks are distinct.
OBSERVATION_OPEN_COMMAND = 87
OBSERVATION_OPEN_FEEDBACK = 88
OBSERVATION_OPEN_TOLERANCE = 5
OBSERVATION_OPENINGS = range(
    OBSERVATION_OPEN_FEEDBACK - OBSERVATION_OPEN_TOLERANCE,
    OBSERVATION_OPEN_FEEDBACK + OBSERVATION_OPEN_TOLERANCE + 1,
)


def is_observation_opening(value):
    return type(value) is int and value in OBSERVATION_OPENINGS


def _checked(path, expected):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Return evidence changed: {path}")
    return data


def _pose(q):
    a = np.asarray(q, dtype=float)
    if a.shape != (6,) or not np.isfinite(a).all():
        raise ValueError("Expected six finite joint angles in SDK degrees")
    return a


def closure_limit(opening):
    """Conservative closure bound in radians for travel between this reading and SDK 88."""
    if type(opening) is not int or not 0 <= opening <= 100:
        raise ValueError("Invalid initial SDK opening")
    if opening >= 88:
        return 0.36
    if opening >= 66:
        return 0.45
    return 1.015


class MotionReported(RuntimeError):
    """The drive returned the integer moving flag, distinct from a pause or a bad reply."""


def read_stopped_drive(client, *, context):
    """Require no motion or paused program, then read the separate motor pause flag."""
    flags = {}
    for name in ("is_moving", "is_paused", "is_motor_pause"):
        value = getattr(client, name)()
        if name == "is_moving" and type(value) is int and value == 1:
            raise MotionReported(f"{context} inhibited by is_moving()=1")
        allowed = (0, 1) if name == "is_motor_pause" else (0,)
        if type(value) is not int or value not in allowed:
            raise RuntimeError(f"{context} inhibited by {name}()={value!r}")
        flags[name] = value
    return flags


def check_return_idle(client, *, context="Wrist motion"):
    """Require all three flags to be clear before allowing motion."""
    flags = read_stopped_drive(client, context=context)
    if flags["is_motor_pause"]:
        raise RuntimeError(f"{context} inhibited by is_motor_pause()=1")
    return flags


def check_start_response(start, delta, q):
    """Detect a stationary axis while the other axes have already started."""
    travel = (q - start) * np.sign(delta)
    progress = np.clip(travel.max() / np.max(abs(delta)), 0.0, 1.0)
    # Compare only after the projected movement exceeds feedback quantization.
    waiting = np.flatnonzero((abs(delta) * progress >= 0.12) & (travel < 0.025))
    if waiting.size:
        axes = ", ".join(f"J{i + 1}" for i in waiting)
        raise RuntimeError(f"Missing initial joint response on {axes} at {q.tolist()}")


class _ReturnMonitor:
    """Track one native SDK motion, with no repetition after a lost acknowledgement."""

    travel_opening = 88

    def locate(self, q):
        """Check an exposure or a feedback sample against the original padded CAD cells."""
        q = _pose(q)
        inside = np.all((q >= self.low - 1e-7) & (q <= self.high + 1e-7), axis=1)
        if not inside.any():
            raise RuntimeError("Joint feedback left the checked CAD path")
        u = float(np.clip((q - self.start) @ self.delta / (self.delta @ self.delta), 0.0, 1.0))
        if np.max(abs(q - self.start - u * self.delta)) > 0.2 + 1e-7:
            raise RuntimeError("Independent axes departed from the observation line")
        return int(np.flatnonzero(inside)[-1]), u

    def observe(self, q, stamp):
        q = _pose(q)
        cell, u = self.locate(q)
        check_start_response(self.start, self.delta, q)
        if not math.isfinite(stamp):
            raise ValueError("Missing joint timestamp")
        if self.previous is not None:
            last, old = self.previous
            dt = stamp - last
            if not 0 < dt < 0.1 or max(abs(q - old)) >= np.rad2deg(0.75) * dt + 0.05:
                raise RuntimeError("Joint feedback discontinuity during observation return")
        if self.speed_sample is None:
            self.speed_sample = stamp, q.copy()
        start, origin = self.speed_sample
        if stamp - start >= 0.08:
            if max(abs(q - origin)) > 3.0 * (stamp - start):
                raise RuntimeError("Observation return exceeded the speed monitor")
            self.speed_sample = stamp, q.copy()
        if (self.progress - u) * self.length > 0.15:
            raise RuntimeError("Observation return reversed")
        self.progress = max(self.progress, u)
        self.previous = stamp, q.copy()
        return cell

    def send_once(self, robot, *, opening_stamp, opening, clock=time.monotonic):
        """Latch the one endpoint before sending. Use the same clock for arm and jaw."""
        if robot.writable is not True or self.length <= 0.15:
            raise RuntimeError("This return does not permit a joint command")
        if self.attempted:
            raise RuntimeError("Observation target already attempted")
        if self.previous is None or type(opening) is not int or opening != self.travel_opening:
            raise RuntimeError("Missing checked open-jaw feedback")
        stamp, q = self.previous
        if max(abs(q - self.start)) > 0.05 or not 0 <= clock() - opening_stamp < 0.1:
            raise RuntimeError("Return start changed or jaw feedback expired")
        target = self.goal.tolist()
        cmd = encode_sdk_angles(target)
        _authorize_operation("send_angles", (cmd, 1), robot.writable, home_path=[self.start.tolist(), target])
        check_return_idle(robot.client)
        started = clock()
        if not (0 <= started - stamp < 0.1 and 0 <= started - opening_stamp < 0.1):
            raise RuntimeError("Return feedback expired during the final idle check")
        self.attempted = True
        if robot.client.send_angles(cmd, 1) != 1:
            raise RuntimeError("Observation target was not acknowledged")
        if not 0 <= clock() - started < 0.1:
            raise TimeoutError("Late observation target acknowledgement")


class _ClearanceError(ValueError):
    """Geometric separation failed for one phase of the empty return."""


def _sweep_clearance(geometry, start, low, high, cube_half_width, limit):
    """Bound table and cube separation over all orderings of the six joint movements."""
    with np.load(io.BytesIO(geometry), allow_pickle=False) as data:
        names, links = data["names"], data["links"]
        suffix = "" if limit == 1.015 else f"_{limit}"
        bodies = []
        for n, i, pad in zip(names, data["indices"], data[f"padding{suffix}"], strict=True):
            key = f"{n}{suffix}" if n.startswith("joint") or n == "f100_base_link" else n
            bodies.append((data[key], i, pad))
        axes, offsets, radii = data["axes"], data["offsets"], data["radii"]
        cube, radius = data["cube"], float(data["radius"])
    # The final axes point down toward each table plane. The first six are +/- XYZ.
    planes = axes[:-len(offsets)]
    size = np.array([cube_half_width, cube_half_width, 0.0])
    cube_min = planes @ cube - abs(planes) @ size
    if (names[0] != "base_link" or len(links) != 6
            or not np.array_equal(planes[:6], np.vstack([np.eye(3), -np.eye(3)]))):
        raise ValueError("Unexpected return geometry")

    @lru_cache(maxsize=1024)
    def support(q):
        poses = [np.eye(4)]
        for link, angle in zip(links, np.deg2rad(q), strict=True):
            c, s = math.cos(angle), math.sin(angle)
            rz = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
            poses.append(poses[-1] @ link @ rz)
        return np.stack([
            (vertices @ (poses[i][:3, :3].T @ axes.T)).max(0) + poses[i][:3, 3] @ axes.T + padding
            for vertices, i, padding in bodies
        ])

    def gaps(upper):
        # Only the bolted base is exempt from the tabletop check.
        table = (-upper[1:, len(planes):] - offsets).min(axis=1)
        distance = np.maximum(0, np.maximum(-upper[:, 3:6] - cube, cube - upper[:, :3]) - size)
        block = np.maximum(np.linalg.norm(distance, axis=1), (cube_min - upper[:, :len(planes)]).max(1)) - radius
        if not np.isfinite(table).all() or not np.isfinite(block).all():
            raise ValueError("Non-finite return clearance")
        return table, block

    def require_clear(table, block, where):
        reasons = []
        if table.min() <= 0:
            reasons.append(f"{names[1 + table.argmin()]}/table margin {1000 * table.min():.2f} mm")
        if block.min() <= 0:
            reasons.append(f"{names[block.argmin()]}/cube region (±{1000 * cube_half_width:g} mm) not separated")
        if reasons:
            raise _ClearanceError(f"{where}: " + ", ".join(reasons))

    require_clear(*gaps(support(tuple(start))), "measured start")
    boxes = [(low, high, 0)]
    minimum = np.full(2, np.inf)
    checked = 0
    while boxes:
        a, b, depth = boxes.pop()
        vertices = [support(q) for q in itertools.product(*zip(a, b, strict=True))]
        corners = np.maximum.reduce(vertices)
        # For a revolute axis the chord error is bounded by radius * angle² / 8.
        # Splitting a box refines the bound only. It never adds motion waypoints.
        error = radii * (np.deg2rad(b - a) ** 2 / 8)
        table, block = gaps(corners + (error.sum(1) + 0.000002)[:, None])
        if table.min() > 0 and block.min() > 0:
            minimum = np.minimum(minimum, [table.min(), block.min()])
            checked += 1
            continue
        # The combined hull can overlap the cube even when each corner is clear.
        for vertex in vertices:
            require_clear(*gaps(vertex), "independent joint extremes")
        if depth >= 27:
            require_clear(table, block, "sweep subdivision limit")
        j = error.max(0).argmax()
        left, right = b.copy(), a.copy()
        left[j] = right[j] = (a[j] + b[j]) / 2
        boxes.extend(((right, b, depth + 1), (a, left, depth + 1)))
    return dict(boxes=checked, table_m=float(minimum[0]), cube_m=float(minimum[1]), closure_limit_rad=limit)


class EmptyReturn(_ReturnMonitor):
    """One SDK target, checked from the measured pose using the 11° wrist geometry."""

    PROOF = Path("outputs/lift/wrist_empty_return_20261221/staged_sweep/empty_starts.json")
    SHA256 = "ab3f43d522bd6ca9af4366788ca39fcf6816ebd4fefde2c97816a67365dc3e32"

    def __init__(self, start, *, opening):
        self.start = _pose(start).copy()
        opening_limit = closure_limit(opening)
        proof = json.loads(_checked(self.PROOF, self.SHA256))
        self.goal = _pose(proof["goal"])
        self.delta = self.goal - self.start
        self.length = float(abs(self.delta).max())
        self.parked = self.length <= 0.15
        if (proof["speed"] != 1 or proof["full_stroke_rad"] < 1.015 or proof["cube_half_width_m"] != 0.05
                or proof["finger_reserve_m"] < 0.007 or len(proof["relative"]) != 84
                or not all(math.isfinite(v) and v > 0 for v in proof["gaps_m"].values())):
            raise ValueError("Invalid empty return bounds")
        if np.max(abs(self.start - self.start.round(2))) > 1e-8:
            raise ValueError("Expected SDK joint feedback in hundredths of a degree")
        # The self-collision proof covers all 84 pairs throughout this envelope.
        low = np.minimum(self.start.round(2), self.goal) - 0.2
        high = np.maximum(self.start.round(2), self.goal) + 0.2
        if np.any(low < _pose(proof["lower"])) or np.any(high > _pose(proof["upper"])):
            raise ValueError("Direct return lacks self-collision coverage for this pose. No command sent.")
        for path, digest in proof["source"].items():
            _checked(path, digest)
        geometry = _checked(self.PROOF.with_name("geometry.npz"), proof["geometry_sha256"])
        # Check both phases before enabling writes. The fingers move with the
        # arm stopped. During the entire six-axis move the jaw must stay open.
        phases = {}
        errors = []

        def check(name, description, pose, lower, upper, limit):
            try:
                phases[name] = _sweep_clearance(geometry, pose, lower, upper, proof["cube_half_width_m"], limit)
            except _ClearanceError as exc:
                errors.append(f"{description} at {exc}")

        if opening != self.travel_opening:
            # When approaching 88 from above the feedback can briefly reach
            # the commanded 87. Cover that travel at the measured start.
            if opening > self.travel_opening:
                opening_limit = closure_limit(87)
            check("jaw", f"stationary opening {opening} -> {self.travel_opening}", self.start,
                  self.start - 0.2, self.start + 0.2, opening_limit)
        if not self.parked:
            check("arm", f"return with F100 {self.travel_opening}", self.start,
                  low, high, closure_limit(self.travel_opening))
        if errors:
            raise ValueError("Unverified table and cube clearance. " + ". ".join(errors)
                             + ". Model bounds only. No command sent.")
        self.clearance = dict(phases=phases, boxes=sum(p["boxes"] for p in phases.values()),
                              table_m=min((p["table_m"] for p in phases.values()), default=None),
                              cube_m=min((p["cube_m"] for p in phases.values()), default=None))
        # Samples are used solely for following-error checks. Only the endpoint is sent.
        line = np.linspace(self.start, self.goal, max(1, math.ceil(self.length / 0.65)) + 1).round(2)
        self.low = np.minimum(line[:-1], line[1:]) - 0.2
        self.high = np.maximum(line[:-1], line[1:]) + 0.2
        self.attempted = False
        self.progress = 0.0
        self.previous = self.speed_sample = None


class ObservationReturn(_ReturnMonitor):
    """Keep the original CAD cells as feedback checks, never as separate motion requests.

    The caller supervises the empty jaw, robot, stop and e-stop readiness. The independent
    joint bounds additionally cover the volume between the two endpoint poses
    even if the controller does not interpolate all axes at exactly the same rate.
    """

    def __init__(self, path, proof, proof_sha256):
        proof = json.loads(_checked(proof, proof_sha256))
        route = json.loads(_checked(path, proof["geometry"]))
        if (
            not route["passed"]
            or not proof["passed"]
            or proof["mode"] != "independent_joint_bounds"
            or route["monitor_speed_sdk"] != 1
            or proof["speed"] != 1
            or not route["segments"]
        ):
            raise ValueError("Expected an approved SDK speed 1 single-target sweep")
        gaps = [*proof["planes_mm"].values(), *proof["fixed_gaps"].values(), *(r[2] for r in proof["relative"])]
        if not proof["relative"] or not all(math.isfinite(d) and d > 0 for d in gaps):
            raise ValueError("Independent joint bounds have no clearance")
        for evidence in (route, proof):
            for name, sha in evidence["source"].items():
                _checked(name, sha)

        segments = route["segments"]
        self.start = _pose(segments[0]["from_sdk_deg"])
        self.goal = _pose(segments[-1]["to_sdk_deg"])
        self.delta = self.goal - self.start
        self.length = float(np.max(np.abs(self.delta)))
        if self.length <= 0.15:
            raise ValueError("Return unnecessary, already at the observation pose")
        line = np.linspace(self.start, self.goal, len(segments) + 1).round(2)
        self.low = np.minimum(line[:-1], line[1:]) - 0.2
        self.high = np.maximum(line[:-1], line[1:]) + 0.2
        for i, segment in enumerate(segments):
            if (
                segment["index"] != i
                or not segment["passed"]
                or segment["full_jaw"]
                or not segment["gaps"]
                or not all(math.isfinite(v[0]) and v[0] > 0 for v in segment["gaps"].values())
                or np.max(abs(line[i + 1] - line[i])) > 1.000001
                or not np.array_equal(_pose(segment["from_sdk_deg"]), line[i])
                or not np.array_equal(_pose(segment["to_sdk_deg"]), line[i + 1])
                or not np.array_equal(_pose(segment["lower_sdk_deg"]), self.low[i])
                or not np.array_equal(_pose(segment["upper_sdk_deg"]), self.high[i])
            ):
                raise ValueError(f"Not a certified straight return at cell {i}")
        # An outside start needs its own independent ingress proof. Only an
        # inward, open-jaw line may enter the usual 90..110 degree policy sector.
        ingress = (
            route.get("approach") == proof.get("approach") == "empty_inward"
            and route["opening"] is None
            and 110 < self.start[0] < 160.8
            and self.goal[0] <= 109.8
            and np.all(np.diff(line[:, 0]) < 0)
        )
        if (
            self.low[:, 0].min() < 90
            or (self.high[:, 0].max() > 110 and not ingress)
            or not np.array_equal(_pose(proof["lower_sdk_deg"]), self.low.min(0))
            or not np.array_equal(_pose(proof["upper_sdk_deg"]), self.high.max(0))
        ):
            raise ValueError("Independent bounds and joint path disagree")
        (volume,) = (k for k in proof["source"] if k.endswith(".npz"))
        with np.load(io.BytesIO(_checked(volume, proof["source"][volume])), allow_pickle=False) as data:
            self.normals = data["normals"]
            self.names = data["names"]
            self.volume = data["limits"]
        checked_path = Path(path).with_suffix(".npz").resolve()
        (checked_sha,) = (sha for name, sha in route["source"].items() if Path(name).resolve() == checked_path)
        with np.load(io.BytesIO(_checked(checked_path, checked_sha)), allow_pickle=False) as data:
            if not np.array_equal(data["normals"], self.normals) or not np.array_equal(data["names"], self.names):
                raise ValueError("Inconsistent return coordinate frames")
            original = data["values"][int(route["opening"] is not None) :]
        if (
            self.volume.shape != (proof["box_count"], len(self.names), len(self.normals))
            or original.shape != (len(segments), len(self.names), len(self.normals))
            or not self.volume.size
            or not np.isfinite(self.volume).all()
            or not np.isfinite(original).all()
            or not np.array_equal(self.normals[:6], np.vstack([np.eye(3), -np.eye(3)]))
            or not np.allclose(np.linalg.norm(self.normals, axis=1), 1.0)
        ):
            raise ValueError("Invalid camera sweep geometry")
        self.volume = np.concatenate((self.volume, original)).reshape(-1, len(self.normals))
        self.aabb = self.volume[:, :6].max(0)
        self.attempted = False
        self.progress = 0.0
        self.previous = None
        self.speed_sample = None

    def foreground(self, points):
        """Test every remaining foreground point against the entire motion, including future cells."""
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all() or len(points) >= 2000:
            raise ValueError("Missing or excessive foreground evidence")
        if len(points) == 0:
            return None
        projected = points @ self.normals.T
        sep = (projected[:, :6] - self.aabb).max(1)
        best = float(sep[sep > 0.010].min(initial=np.inf))
        for point in projected[sep <= 0.010]:
            gaps = (point[:6] - self.volume[:, :6]).max(1)
            close = gaps <= 0.010
            if close.any():
                gaps[close] = (point - self.volume[close]).max(1)
            if gaps.min() <= 0.010:
                name = self.names[gaps.argmin() % len(self.names)]
                raise RuntimeError(f"Unexpected foreground near {name} on the return path: {point[:3]}")
            best = min(best, float(gaps.min()))
        return best
