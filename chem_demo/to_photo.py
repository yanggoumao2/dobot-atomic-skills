"""Bring one or both arms to the photo pose from wherever they are parked (e.g. the joint home).

Two straight legs per arm, each checked by the controller IK every few mm before anything moves:
vertical up to the photo height over the current XY, then across at that height to the photo XY.
The tool yaw is kept (the gripper is symmetric; ``near_photo`` checks position only). Right arm
first, then left. Speed 10 %. Ends with each arm disabled, brakes holding.

    python -m chem_demo.to_photo --check          # read-only: IK-check both routes, nothing moves
    python -m chem_demo.to_photo                  # move right, then left
    python -m chem_demo.to_photo --arm right
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from chem_demo.gripper_geometry import TABLE_Z_CW
from chem_demo.stations import near_photo, photo_pose

MIN_START_ABOVE_TABLE = 120.0   # flange Z above the table: lower than this, something may be in the way


def plan_legs(here: Sequence[float], photo_xyz: Sequence[float]) -> list[list[float]]:
    """Up first (never down while moving sideways), then across at the photo height."""
    top = max(float(here[2]), float(photo_xyz[2]))
    legs = []
    if top - here[2] > 0.5:
        legs.append([float(here[0]), float(here[1]), top])
    legs.append([float(photo_xyz[0]), float(photo_xyz[1]), top])
    if abs(top - photo_xyz[2]) > 0.5:
        legs.append([float(v) for v in photo_xyz])
    return legs


def move_arm(profile: dict, name: str, check_only: bool, log=print) -> str:
    from chem_demo.bottle_observation import read_passive_robot_state
    from chem_demo.run_neck_pick import NeckArm, _stop_key
    from task_skills.run_cartesian_jog import Jog, Limits, start_refusal

    state = read_passive_robot_state(profile["arms"][name]["ip"])
    here = [float(v) for v in state["pose"]]
    if near_photo(name, here):
        return f"{name}: 已在拍照位"
    problem = start_refusal(state["mode"])
    if problem:
        raise RuntimeError(f"{name}: {problem}")
    if here[2] < TABLE_Z_CW[name] + MIN_START_ABOVE_TABLE:
        raise RuntimeError(f"{name}: 当前 Z={here[2]:.0f} 太低，不自动回拍照位")
    photo_xyz, _ = photo_pose(name)
    legs = plan_legs(here, photo_xyz)
    arm = NeckArm(profile, name, 10, log=log)
    try:
        limits = Limits(photo_xyz, 400.0, TABLE_Z_CW[name] + MIN_START_ABOVE_TABLE - 1.0,
                        max(photo_xyz[2], here[2]) + 5.0)
        jog = Jog(arm, limits, record_path=None, ask=lambda _p: "", out=log, stop_pressed=_stop_key)
        finals = jog.check_route(legs)
        log(f"{name}: {here[:3]} -> {legs}，逆解检查通过")
        if check_only:
            return f"{name}: 路线可达（未动）"
        if arm.gripper_position() < 200:
            raise RuntimeError(f"{name}: 夹爪没张开（{arm.gripper_position()}），可能夹着东西，不自动移动")
        arm.open_session(home=False)
        arm.set_linear_speed(10)
        jog.run_route(legs, finals)
        state = arm.settle()
        return f"{name}: 已到拍照位 {[round(v, 1) for v in state['pose'][:3]]}"
    finally:
        arm.close()


def main(argv: Sequence[str] | None = None) -> int:
    from task_skills.run_cartesian_jog import DEFAULT_PROFILE

    p = argparse.ArgumentParser(description="两臂（或一臂）先竖直升高、再平移到拍照位")
    p.add_argument("--arm", choices=("right", "left", "both"), default="both")
    p.add_argument("--check", action="store_true", help="只读：逆解检查路线，不动")
    args = p.parse_args(argv)
    profile = json.loads(DEFAULT_PROFILE.read_text(encoding="utf-8"))
    for name in (("right", "left") if args.arm == "both" else (args.arm,)):
        try:
            print(move_arm(profile, name, args.check), flush=True)
        except Exception as error:  # noqa: BLE001 - stop at the first arm that fails
            print(f"中止：{error}", flush=True)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
