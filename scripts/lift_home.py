# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["pymycobot==4.0.7", "numpy==2.3.1"]
# ///
"""Lift home: one absolute SDK joint target, then measured arrival/stop checks."""

import argparse
import json
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mycobot450_isaaclab.utils.reach_home import (  # noqa: E402
    HomeMotionBounds,
)
from mycobot450_isaaclab.utils.reach_home import (
    read_current_start as read_current_start,
)
from mycobot450_isaaclab.utils.reach_home import (
    run_direct_home as run_home,
)
from mycobot450_isaaclab.utils.robot_interface import Pro450Interface  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--goal-plan", type=Path, required=True, help="Approved joint and mount-motion bounds")
    parser.add_argument("--ip", default="192.168.0.232")
    parser.add_argument("--port", type=int, default=4500)
    parser.add_argument("--sdk-speed", type=int, choices=range(1, 11), default=10)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--open-gripper", action="store_true")
    parser.add_argument("--live", action="store_true")
    # Accept existing Lift commands; this entry always reads current state and homes fully.
    parser.add_argument("--current-start", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--full-home", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    contract = json.loads((args.bundle / "contract.json").read_text())
    if contract.get("interface") != "lift_state_v1":
        raise ValueError("lift_home requires a Lift bundle")
    bounds = HomeMotionBounds(contract, json.loads(args.goal_plan.read_text()))

    def interrupt(*_):
        raise KeyboardInterrupt("Home interrupted")

    signal.signal(signal.SIGTERM, interrupt)
    with Pro450Interface(
        args.ip,
        args.port,
        writable=args.execute,
        gripper_range=(30, 100) if args.execute and args.open_gripper else None,
        validate_f100_replies=False,
    ) as robot:
        report = run_home(
            robot,
            contract,
            bounds,
            execute=args.execute,
            sdk_speed=args.sdk_speed,
            open_gripper=args.open_gripper,
            timeout_s=args.timeout,
            progress=(lambda row: print(json.dumps(row), file=sys.stderr, flush=True)) if args.live else None,
        )
    print(json.dumps(report, indent=2), flush=True)
    if args.execute and not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
