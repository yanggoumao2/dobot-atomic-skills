"""Right arm pours the bottle it holds (after run_handoff) into the beaker on the left balance.

Start state: the right jaws hold the bottle body at the hold pose the handoff leaves (tool axis
horizontal, bottle upright), the left arm at the photo pose, both arms disabled (mode 4).

  --preflight            read-only: top frame -> GPU worker locates the vessels again (the balances
                         move between sessions), plan with controller IK queries, save plan + picture.
  --live --until side    lift, carry the bottle upright to its transit end (beaker style: high above the
                         beaker; side style: beside it), take top + front frames, back.
  --live --until pretilt ... and tip to the last angle before liquid flows (beaker style: 60 deg with
                         the lip pivot_above over the beaker; side style: the pre-tilt at the pour point).
  --live                 full pour: tip about the lip to theta_max, dwell, the same way back to the hold.

Pour styles (--pour-style, pour_plan docstring): "beaker" (default, 12-03) moves like the beaker pour of
run_beaker_lift; "side" is the motion used until 12-03.

The right arm stays in the IK branch it is in (every sample is sent as a JointMovJ to the planned
joints); the pour needs the wrist-up branch (J4 above the flange), which the handoff has to choose
(HandoffConfig.right_branch_seed), so a hold in the wrist-down branch is refused here.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence
from uuid import uuid4

import numpy as np

from chem_demo.gripper_geometry import FINGERTIP_FROM_FLANGE_MM, table_z_real
from chem_demo.handoff_plan import HandoffConfig, _rot, _tool_axis, arm_capsules_in
from chem_demo.pour_plan import (FAST_LAST_DEG, PourConfig, PourInfeasible, PourPlan, Vessel, plan_pour, reverse_steps,
                                 side_view_svg)

POUR_DATA = Path(__file__).resolve().parents[1] / "calibration-data" / "chem-demo" / "pour"
RIGHT_SPEED_PERCENT = 16
PRE_FLOW = ("pretilt", "down", "flow")   # tilt phases before any liquid flows
LOW_LIP_HEIGHTS_MM = (15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 60.0)


def switch_progress(samples: Sequence[Mapping[str, Any]], switch_at: int, on_switch) -> Any:
    """A wait() progress callback that calls ``on_switch`` once, when the arm is nearest the sample just
    before ``switch_at`` (joint space, the pointer only moves forward): the speed changes in motion,
    with the rest of the path already queued, instead of stopping at the change."""
    joints = [list(s["joints"]) for s in samples]
    state = {"k": 0, "done": False}

    def dist(q, r):
        return max(abs(math.remainder(float(a) - float(b), 360.0)) for a, b in zip(q, r))

    def progress(reading: Mapping[str, Any]) -> None:
        q = reading.get("joints")
        if state["done"] or not q:
            return
        k = state["k"]
        while k + 1 < len(joints) and dist(q, joints[k + 1]) <= dist(q, joints[k]):
            k += 1
        state["k"] = k
        if k >= switch_at - 1:
            state["done"] = True
            on_switch()

    return progress
# The tilt from the pre-tilt (60 deg, nothing flows yet) to the full tilt runs faster than the rest
# (Kunyu 12-02: a slow pour lets the liquid run down the outside of the bottle). Global SpeedFactor and
# SpeedJ/AccJ for that phase only; 16 % x 50 % = 8 % before, 30 % x 80 % = 24 % (3x) now.
POUR_FAST_FACTOR = 30
POUR_FAST_JOINT = 80
# 12-02 18:45 all of 60->120 fast: while the bottle is still full the first part came out in a gush.
# Kunyu: slower at the start, faster at the end (so the last bit does not dribble).
# 12-02 20:1x (Kunyu): with little water in the bottle nothing flowed during the slow part; it only came
# out once the 90->120 fast part started and gushed past the beaker. Slow almost all the way; only the
# last POUR_FAST_LAST_DEG before the full tilt (about the last second) runs fast.
POUR_FAST_LAST_DEG = FAST_LAST_DEG   # the planner keeps the lip fixed over exactly this last part
# 12-02 19:32: even at the normal speed the full bottle gushed out at the start of the pour and shot past
# the beaker (Kunyu). The pre-tilt and the tilt up to the last POUR_FAST_LAST_DEG run at half that speed.
POUR_SLOW_FACTOR = 8
BEAKER_RADIUS_OK = (18.0, 40.0)   # plausible target beaker radius from the top camera (real ~27.5)
CP_RATIO = 80                  # blend between queued joint samples (50 left a visible halt at each sample)
DEFAULT_DWELL_S = 4.0
ARRIVAL_POSITION_TOL_MM = 1.5
ARRIVAL_ORIENTATION_TOL_DEG = 1.0
# Not seen as 3-D objects by the top-camera locate (ESTIMATES):
ROD_RADIUS_MM, ROD_ABOVE_RIM_MM = 8.0, 120.0     # glass rod standing in the centre beaker
RACK_RADIUS_MM, RACK_HEIGHT_MM = 90.0, 110.0     # tube rack footprint / height above the table
PAN_RADIUS_MM = 110.0                            # balance footprint around a pan beaker
MEASURED_GRASP_OFFSET_MM = (16.4, 25.3, 19.5)    # bottle in the right jaws vs the model (see add_pour_arguments)
# 12-03: at the pour pose the real lip sat ~55 mm higher than the model put it (front C920 frames of the
# 22:47 and 23:21 runs, beaker height as the scale: ~95 mm above the rim instead of 40); Kunyu: no ruler,
# pour by this estimate (PourConfig.tilt_raise_mm).
MEASURED_TILT_RAISE_MM = 48.0
# 23:49 run with 55: the lip ended ~33 mm above the rim where 40 was planned -> the real offset is ~48;
# with two consistent measurements the clearance checks assume it may be up to ~10 mm smaller.
TILT_RAISE_CHECK_FRACS = (0.8, 1.0)


# ----------------------------------------------------------------------------- pure helpers (tested)

def scene_from_locate(vessels: Mapping[str, Mapping[str, Any]], target: str = "left_beaker", *,
                      rack_xy: Sequence[float] | None = None,
                      fingertip_mm: float = FINGERTIP_FROM_FLANGE_MM) -> tuple[Vessel, list[Vessel]]:
    """Target beaker and obstacles in controller Z from a chem_demo.locate report (cw heights).

    locate gives axis XY in the right base frame and heights in the fingertip convention (cw);
    controller Z = cw - flange->tips. The pour planner adds the balance under the target itself.
    """
    if target not in vessels:
        raise RuntimeError(f"顶视没有找到目标烧杯 {target}（找到：{', '.join(vessels) or '无'}）")

    def vessel(name: str, v: Mapping[str, Any]) -> Vessel:
        return Vessel(name, float(v["x"]), float(v["y"]), float(v["radius"]),
                      float(v["base_z"]) - fingertip_mm, float(v["rim_z"]) - fingertip_mm)

    beaker = vessel(target, vessels[target])
    table = table_z_real("right", fingertip_mm)
    obstacles: list[Vessel] = []
    for name, v in vessels.items():
        if name == target or v.get("role") == "bottle":   # the bottle is the one in the hand
            continue
        o = vessel(name, v)
        obstacles.append(o)
        if v.get("support", "").endswith("_pan"):
            obstacles.append(Vessel(f"{name}_balance", o.x, o.y, PAN_RADIUS_MM, table, o.bottom_z))
        if name == "centre_beaker":
            obstacles.append(Vessel("centre_rod", o.x, o.y, ROD_RADIUS_MM, o.top_z, o.top_z + ROD_ABOVE_RIM_MM))
    if rack_xy is not None:
        obstacles.append(Vessel("rack", float(rack_xy[0]), float(rack_xy[1]), RACK_RADIUS_MM, table,
                                table + RACK_HEIGHT_MM))
    return beaker, obstacles


def lip_overlay(image, lip_xyz: Sequence[float], beaker: Vessel,
                fingertip_mm: float = FINGERTIP_FROM_FLANGE_MM):
    """Top frame with the planned lip (red dot) and the target rim circle (green) projected on it.

    Controller Z -> fingertip convention (cw) of the top-camera calibration: cw = real + flange->tips.
    """
    import cv2

    from chem_demo.camera_drift import load_corrected_camera
    from vision_pick.cup_locate import DEFAULT_SESSION

    camera = load_corrected_camera(DEFAULT_SESSION, "right")
    out = image.copy()
    a = np.linspace(0.0, 2.0 * math.pi, 72)
    rim = np.column_stack([beaker.x + beaker.radius * np.cos(a), beaker.y + beaker.radius * np.sin(a),
                           np.full_like(a, beaker.top_z + fingertip_mm)])
    axis = np.array([[beaker.x, beaker.y, beaker.top_z + fingertip_mm]])
    lip = np.array([[lip_xyz[0], lip_xyz[1], lip_xyz[2] + fingertip_mm]])
    cv2.polylines(out, [camera.project(rim).astype(np.int32)], True, (0, 220, 0), 2)
    for pts, colour in ((axis, (0, 220, 0)), (lip, (0, 0, 255))):
        u, v = camera.project(pts)[0]
        cv2.circle(out, (int(round(u)), int(round(v))), 5, colour, -1)
    cv2.putText(out, "red: planned lip, green: rim + axis", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 0, 255), 2)
    return out


def wrist_up(joints: Sequence[float], flange_z: float) -> bool:
    """True if J4 sits above the flange (the branch the pour planner can use)."""
    from chem_demo.nova2_model import link_points
    return float(link_points(joints)["wrist1"][2]) > flange_z + 50.0


def check_hold(state: Mapping[str, Any], jaw: int, window: Sequence[int]) -> list[str]:
    """Reasons the right arm is not in a pourable hold (empty = fine)."""
    problems = []
    pose, joints = list(state["pose"]), list(state["joints"])
    axis = _tool_axis(pose[3:])
    if abs(float(axis[2])) > 0.1:
        problems.append(f"右爪工具轴不水平（z 分量 {axis[2]:.2f}），不是交接后的持瓶姿态")
    if not window[0] <= jaw <= window[1]:
        problems.append(f"右爪读数 {jaw} 不在持瓶范围 {window[0]}–{window[1]}，可能没夹着瓶子")
    if not wrist_up(joints, pose[2]):
        problems.append("右臂在腕部朝下的分支（J4 在法兰下方）：倒液时前臂会扫过天平和中间烧杯。"
                        "需要交接时选腕部朝上的分支（HandoffConfig.right_branch_seed）")
    return problems


def phases(plan: PourPlan, until: str | None) -> list[tuple[str, list[dict[str, Any]]]]:
    """Forward samples grouped by phase, cut after ``until`` (side = end of transit; pretilt = the last
    tilt before liquid flows: "flow" in the beaker style, "pretilt" in the side style)."""
    has_flow = any(s["phase"] == "flow" for s in plan.steps)
    stop_after = {"side": "transit", "pretilt": "flow" if has_flow else "pretilt", None: "pour"}[until]
    groups: list[tuple[str, list[dict[str, Any]]]] = []
    for step in plan.steps[1:]:
        if groups and groups[-1][0] == stop_after and step["phase"] != stop_after:
            break
        if not groups or groups[-1][0] != step["phase"]:
            groups.append((step["phase"], []))
        groups[-1][1].append(step)
    return groups


def segments(forward: Sequence[tuple[str, list[dict[str, Any]]]], continuous: bool
             ) -> list[tuple[str, list[dict[str, Any]]]]:
    """Groups the controller runs without stopping. The full pour queues lift -> pour as ONE blended
    motion (no arrival wait, jaw read or photo between phases, which made it stop-and-go); the
    --until rehearsals keep one group per phase so each phase can be photographed."""
    if not continuous or not forward:
        return [(name, list(steps)) for name, steps in forward]
    return [("+".join(name for name, _ in forward), [s for _, steps in forward for s in steps])]


def way_back(forward: Sequence[tuple[str, list[dict[str, Any]]]], hold: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every executed sample in reverse, ending at the hold sample."""
    done = [s for _, steps in forward for s in steps]
    return list(reversed(done[:-1])) + [dict(hold)]


# ----------------------------------------------------------------------------- live

def _run(args, directory: Path, outcome: dict) -> bool:
    import cv2

    from chem_demo.bottle_observation import read_passive_robot_state
    from chem_demo.cameras import grab_c920
    from chem_demo.handoff_runtime import CachedIK
    from chem_demo.run_handoff import SharedArm, _joint_speed, _t_right_left
    from chem_demo.run_neck_pick import Cameras, _load_profile, _stop_key
    from chem_demo.stations import near_photo
    from chem_demo.wrist_runtime import VisionClient
    from task_skills.chemistry.driver import LiveDriver, _reply_status
    from task_skills.run_cartesian_jog import _rotation_angle_deg

    profile = _load_profile()
    left_state = read_passive_robot_state(profile["arms"]["left"]["ip"])
    right_state = read_passive_robot_state(profile["arms"]["right"]["ip"])
    for name, st in (("left", left_state), ("right", right_state)):
        if st["mode"] != 4 or st["enabled"]:
            raise RuntimeError(f"{name} 臂应为已下使能空闲（mode 4），当前 mode {st['mode']}")
    if not near_photo("left", left_state["pose"]):
        raise RuntimeError("左臂不在拍摄位：倒液规划假定左臂停在拍摄位")
    outcome["start"] = {"left": left_state["pose"], "right": right_state["pose"], "right_joints": right_state["joints"]}

    def front(name: str) -> None:
        if args.no_front:
            return
        try:
            cv2.imwrite(str(directory / f"front_{name}.png"), grab_c920())
        except Exception as error:  # noqa: BLE001 - the observer camera never blocks the run
            print(f"正面相机取帧失败（{name}）：{error}", flush=True)

    with ExitStack() as stack:
        sight = Cameras(stack, directory)
        driver = LiveDriver(profile, allow_live=True, confirmation=lambda: True, log=print)
        stack.callback(driver.close)
        right = SharedArm(profile, "right", RIGHT_SPEED_PERCENT, driver)
        jaw = int(right.gripper_position())
        problems = check_hold(right_state, jaw, args.right_hold_window)
        outcome["right_jaw_start"] = jaw
        if problems:
            raise RuntimeError("；".join(problems))

        # --- scene: the balances move between sessions, so the vessels are located now
        top_path = directory / "top_start.png"
        cv2.imwrite(str(top_path), sight.top_frame())
        if args.scene_image:
            # The held bottle hides the target beaker from the top camera at the hold pose, so the
            # vessels are located in a frame taken just before the handoff (arms at the photo pose).
            scene = cv2.imread(str(args.scene_image))
            if scene is None:
                raise RuntimeError(f"读不到场景图 {args.scene_image}")
            top_path = directory / "top_scene.png"
            cv2.imwrite(str(top_path), scene)
            outcome["scene_image"] = str(args.scene_image)
        client = VisionClient()
        stack.callback(client.close)
        beaker, obstacles = locate_scene(client, top_path, directory, args.target, outcome)
        right_state = {**right_state}
        pour_cfg = pour_config(args)
        plan = plan_for_hold(right, sight, left_state, right_state, beaker, obstacles, pour_cfg, directory, outcome)
        if args.preflight:
            return True
        try:
            if _stop_key():
                raise RuntimeError("已取消")
            front("before")
            right.open_session(home=False)
            _joint_speed(right)
            return execute_pour(right, sight, plan, beaker, until=args.until, dwell_s=args.dwell_s, jaw=jaw,
                                jaw_change_limit=args.jaw_change_limit, directory=directory, outcome=outcome,
                                front=front)
        except BaseException:
            if right.session_open:
                try:
                    right.stop()
                except Exception:  # noqa: BLE001
                    pass
            raise
        finally:
            right.close()


# ----------------------------------------------------------------------------- reusable steps
# (run_handoff --then-pour calls these with arms that stay enabled after the handoff)

def pour_config(args) -> PourConfig:
    kw = dict(theta_max_deg=args.theta_max, grasp_along_tool_mm=args.grasp_shift_mm, grasp_up_mm=args.grasp_up_mm,
              grasp_along_pour_mm=args.grasp_pour_mm, lip_back_mm=args.lip_back_mm,
              style=getattr(args, "pour_style", "beaker"), tilt_raise_mm=getattr(args, "tilt_raise_mm", 0.0),
              tilt_raise_check_fracs=TILT_RAISE_CHECK_FRACS)
    if kw["style"] == "beaker":
        # Kunyu 12-03 23:58: lower, the lip right at the beaker rim -> lowest lip first.
        kw.update(lip_heights_mm=LOW_LIP_HEIGHTS_MM)
    if getattr(args, "fast_plan", False):
        # The combination that passed every real run so far first: ~40 IK queries instead of ~380.
        if kw["style"] == "side":
            kw.update(lip_heights_mm=(40.0, 35.0, 45.0, 50.0, 30.0, 60.0), pretilt_candidates_deg=(60.0, 50.0, 40.0))
        else:
            kw.update(high_pretilt_candidates_deg=(45.0,), pivot_above_candidates_mm=(60.0, 80.0))
    return PourConfig(**kw)


def locate_scene(client, top_path: Path, directory: Path, target: str, outcome: dict) -> tuple[Vessel, list[Vessel]]:
    """Top frame -> GPU worker -> target beaker and obstacles (controller Z). Vision, no stored coordinates."""
    reply = client.locate_top(str(top_path), str(directory / "locate"))
    if not reply.get("ok"):
        raise RuntimeError(f"顶视定位失败：{reply.get('error')}")
    report = json.loads((directory / "locate" / "locate.json").read_text(encoding="utf-8"))
    rack = report.get("rack") or {}
    vessels = reply["vessels"]
    r = float((vessels.get(target) or {}).get("radius", 0.0))
    if not BEAKER_RADIUS_OK[0] <= r <= BEAKER_RADIUS_OK[1]:
        # 12-02 19:10-19:21: the target mask took in the whole balance (d 187 mm) three times running while
        # the run_full_flow scene from the same moment read 29.8-30.5. Use that one when it is plausible.
        alt = os.environ.get("CHEM_FLOW_SCENE_LOCATE")
        alt_v = None
        if alt and Path(alt).exists():
            alt_v = {v["name"]: v for v in json.loads(Path(alt).read_text(encoding="utf-8")).get("vessels", [])}
        ar = float(((alt_v or {}).get(target) or {}).get("radius", 0.0))
        if alt_v is None or not BEAKER_RADIUS_OK[0] <= ar <= BEAKER_RADIUS_OK[1]:
            raise RuntimeError(f"顶视把目标烧杯拟合成半径 {r:.0f} mm（应 {BEAKER_RADIUS_OK[0]:.0f}–"
                               f"{BEAKER_RADIUS_OK[1]:.0f}），没有可用的备用定位；请把烧杯摆回托盘中间")
        print(f"顶视目标烧杯半径 {r:.0f} mm 不合理，改用整套流程开头的定位（半径 {ar:.1f} mm）：{alt}", flush=True)
        outcome["scene_fallback"] = {"bad_radius": r, "from": alt}
        vessels = alt_v
    beaker, obstacles = scene_from_locate(vessels, target, rack_xy=rack.get("approx_xy"))
    outcome["scene"] = {"beaker": beaker.to_dict(), "obstacles": [o.to_dict() for o in obstacles],
                        "notes": reply.get("notes")}
    print("目标烧杯（控制器坐标）：", json.dumps(beaker.to_dict(), ensure_ascii=False), flush=True)
    return beaker, obstacles


def plan_for_hold(right, sight, left_state, right_state, beaker, obstacles, pour_cfg, directory, outcome) -> PourPlan:
    """Plan from the right arm's actual hold with controller IK queries (read-only)."""
    from chem_demo.handoff_runtime import CachedIK
    from chem_demo.run_handoff import _t_right_left

    T = _t_right_left(sight)
    cfg = HandoffConfig(body_model=True)
    other = arm_capsules_in(np.asarray(T), left_state["joints"], left_state["pose"][3:], cfg, "left")
    ik = CachedIK(right.plan, "right")
    started = time.monotonic()
    try:
        plan = plan_pour(right_state["pose"][:3], right_state["pose"][3:], right_state["joints"], beaker, obstacles,
                         ik, fk=right.forward, cfg=pour_cfg, arm_cfg=cfg, other_arm=other)
    except PourInfeasible as error:
        outcome["plan_rejected"] = error.rejected
        raise
    outcome["plan"] = {"lip_xyz": plan.lip_xyz, "lip_above_rim_mm": plan.lip_above_rim_mm,
                       "theta_pre_deg": plan.theta_pre_deg, "theta_max_deg": plan.theta_max_deg,
                       "yaw_deg": plan.yaw_deg, "min_clearance": plan.min_clearance, "samples": len(plan.steps),
                       "ik_queries": ik.calls, "seconds": round(time.monotonic() - started, 1)}
    (directory / "pour_plan.json").write_text(json.dumps(plan.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
    (directory / "pour_side.svg").write_text(side_view_svg(plan, right_state["pose"][:3], right_state["pose"][3:],
                                                           beaker, obstacles), encoding="utf-8")
    print("倒液规划（只读查询）可行：", json.dumps(outcome["plan"], ensure_ascii=False), flush=True)
    return plan


def execute_pour(right, sight, plan, beaker, *, until, dwell_s, jaw, jaw_change_limit, directory, outcome,
                 front) -> bool:
    """Run the planned pour on an arm whose session is already open (enabled)."""
    import cv2

    from chem_demo.run_handoff import _joint_speed
    from chem_demo.run_neck_pick import _stop_key
    from task_skills.chemistry.driver import _reply_status
    from task_skills.run_cartesian_jog import _rotation_angle_deg

    _joint_speed(right)
    if _reply_status(right.rig.dashboard.CP(CP_RATIO)) != 0:
        raise RuntimeError("CP 设置未被控制器确认")
    forward = phases(plan, until)

    def run_phase(name: str, steps: Sequence[Mapping[str, Any]], progress=None) -> None:
        if _stop_key():
            raise RuntimeError(f"空格：在 {name} 之前停止")
        for s in steps:
            right.move_joint(s["xyz"], s["rpy"], s["joints"])
        last = steps[-1]
        right.wait(last["xyz"], last["rpy"], last["joints"], _stop_key, progress=progress,
                   timeout_s=30.0 + 3.0 * len(steps))
        pose = right.read()["pose"]
        err_p = max(abs(pose[i] - last["xyz"][i]) for i in range(3))
        err_r = _rotation_angle_deg(pose[3:], last["rpy"])
        if err_p > ARRIVAL_POSITION_TOL_MM or err_r > ARRIVAL_ORIENTATION_TOL_DEG:
            raise RuntimeError(f"{name} 末点未到位（{err_p:.2f} mm, {err_r:.2f}°）")
        now = int(right.gripper_position())
        outcome.setdefault("phases", []).append({"phase": name, "measured": pose, "jaw": now,
                                                 "time": datetime.now().isoformat(timespec="milliseconds")})
        if abs(now - jaw) > jaw_change_limit:
            raise RuntimeError(f"{name} 后右爪读数 {jaw}→{now}，可能滑瓶，停止")
        print(f"{name} 完成，右爪 {now}", flush=True)

    groups = segments(forward, continuous=until is None)
    if until is not None:
        # rehearsals: one group per phase, the beaker style's high pretilt/down/flow named pretilt
        merged: list[tuple[str, list[dict[str, Any]]]] = []
        for name, steps in groups:
            name = "pretilt" if name in PRE_FLOW else name
            if merged and merged[-1][0] == name == "pretilt":
                merged[-1][1].extend(steps)
            else:
                merged.append((name, list(steps)))
        groups = merged
    if until is None and len(forward) > 1 and forward[-1][0] == "pour":
        # pour on its own, in two parts: slow up to POUR_FAST_LAST_DEG before the full tilt, then only
        # that last bit fast (the last drops run out cleanly instead of dribbling)
        pour_steps = forward[-1][1]
        fast_from = float(plan.theta_max_deg) - POUR_FAST_LAST_DEG
        slow = [s for s in pour_steps if float(s.get("theta_deg", 0.0)) <= fast_from + 1e-6]
        quick = [s for s in pour_steps if float(s.get("theta_deg", 0.0)) > fast_from + 1e-6]
        # beaker style: pretilt (high up) + down + flow are one slow blended motion, like the pretilt
        before = [(n, st) for n, st in forward[:-1] if n not in PRE_FLOW]
        pretilt = [st for n, st in forward[:-1] if n in PRE_FLOW]
        groups = [("+".join(n for n, _ in before), [s for _, st in before for s in st])] if before else []
        groups += [("pretilt", [s for st in pretilt for s in st])] if pretilt else []
        groups += [("pour", slow)] if slow else []
        groups += [("pour_fast", quick)] if quick else []
        if getattr(plan, "style", "side") == "beaker" and slow and quick:
            # Kunyu 12-03 23:58 "smoother": high pretilt -> down -> 60 deg -> slow pour -> fast end as ONE
            # queued motion; the speed goes up in motion when the arm passes the last slow sample.
            whole = [s for st in pretilt for s in st] + slow + quick
            groups = groups[:1 if before else 0] + [("pour_all", whole)]
            switch_at = len(whole) - len(quick)

    def slow() -> None:
        for cmd, value in (("SpeedFactor", POUR_SLOW_FACTOR),):
            if _reply_status(getattr(right.rig.dashboard, cmd)(value)) != 0:
                raise RuntimeError(f"{cmd} 未被控制器确认")

    def fast(on: bool) -> None:
        if not on:
            _joint_speed(right)
            return
        for cmd, value in (("SpeedFactor", POUR_FAST_FACTOR), ("SpeedJ", POUR_FAST_JOINT), ("AccJ", POUR_FAST_JOINT)):
            if _reply_status(getattr(right.rig.dashboard, cmd)(value)) != 0:
                raise RuntimeError(f"{cmd} 未被控制器确认")

    beaker_style = getattr(plan, "style", "side") == "beaker"
    labels = {"pretilt": (f"高处绕瓶口预倾 {plan.theta_pre_deg:.0f}° → 竖直下降 → 绕瓶口转到 {plan.flow_from_deg:.0f}°"
                          f"（瓶口在倒液点上方 {plan.pivot_above_mm:.0f} mm）") if beaker_style else "pretilt",
              "pour": (f"绕瓶口慢倒到 {float(plan.theta_max_deg) - POUR_FAST_LAST_DEG:.0f}°（瓶口同时降到倒液点，"
                       f"杯口上方 {plan.lip_above_rim_mm:.0f} mm）") if beaker_style else "pour"}
    for name, steps in groups:
        if name == "pour_all":
            slow()
            print(f"{labels['pretilt']} → {labels['pour']} → 最后 {POUR_FAST_LAST_DEG:.0f}° 运动中提速，一气呵成："
                  f"慢速全局 {POUR_SLOW_FACTOR}%", flush=True)

            def speed_up():
                fast(True)
                print(f"运动中提速（过 {float(plan.theta_max_deg) - POUR_FAST_LAST_DEG:.0f}°）：全局 {POUR_FAST_FACTOR}%，"
                      f"关节 {POUR_FAST_JOINT}%", flush=True)

            try:
                run_phase(name, steps, progress=switch_progress(steps, switch_at, speed_up))
            finally:
                fast(False)
            continue
        if name in ("pretilt", "pour"):
            slow()
            print(f"{labels[name]} 慢速：全局 {POUR_SLOW_FACTOR}%", flush=True)
        if name == "pour_fast":
            fast(True)
            print(f"倾倒最后 {POUR_FAST_LAST_DEG:.0f}°（>{float(plan.theta_max_deg) - POUR_FAST_LAST_DEG:.0f}°）提速：全局 {POUR_FAST_FACTOR}%，关节 {POUR_FAST_JOINT}%", flush=True)
        try:
            run_phase(name, steps)
        finally:
            if name in ("pretilt", "pour", "pour_fast"):
                fast(False)            # back to the normal speeds
        if name == "transit":
            cv2.imwrite(str(directory / "top_side.png"), sight.top_frame())
            front("side")
        if name == "pretilt":
            # Where the lip should be vs the beaker, drawn on the calibrated top camera.
            try:
                top = sight.top_frame()
                cv2.imwrite(str(directory / "top_pretilt.png"), top)
                cv2.imwrite(str(directory / "top_pretilt_overlay.png"), lip_overlay(top, plan.lip_xyz, beaker))
            except Exception as error:  # noqa: BLE001 - a picture never blocks the return path
                print(f"预倾顶视取帧失败：{error}", flush=True)
    if until is None:
        end = time.monotonic() + dwell_s   # the photos are taken inside the dwell
        print(f"倾倒中，停留 {dwell_s:.1f} s", flush=True)
        front("pour")
        try:
            cv2.imwrite(str(directory / "top_pour.png"), sight.top_frame())
        except Exception as error:  # noqa: BLE001
            print(f"倾倒顶视取帧失败：{error}", flush=True)
        while time.monotonic() < end:
            if _stop_key():
                break
            time.sleep(0.05)
    elif until == "pretilt":
        front("pretilt")
    back = way_back(forward, plan.steps[0])
    run_phase("return", back)
    front("after")
    outcome["status"] = "poured_and_back" if until is None else f"stopped_after_{until}_and_back"
    return True


def add_pour_arguments(parser, *, defaults_measured: bool = False) -> None:
    """Pour options shared by run_pour and run_handoff --then-pour."""
    parser.add_argument("--target", default="left_beaker")
    parser.add_argument("--theta-max", type=float, default=120.0)
    parser.add_argument("--dwell-s", type=float, default=8.0 if defaults_measured else DEFAULT_DWELL_S)
    parser.add_argument("--jaw-change-limit", type=int, default=8)
    parser.add_argument("--no-front", action="store_true", help="不用正面 C920 取帧")
    # 2026-11-23: three handoffs measured (17.8,24.7,12.2), (17.6,26.6,18.3), (16.4,25.3,19.5) mm with
    # chem_demo.grasp_offset; the last one put ~40 ml of water into the beaker.
    m = MEASURED_GRASP_OFFSET_MM if defaults_measured else (0.0, 0.0, 0.0)
    parser.add_argument("--grasp-shift-mm", type=float, default=m[0],
                        help="瓶子在爪中比模型沿工具轴多出的距离（chem_demo.grasp_offset 测得）")
    parser.add_argument("--grasp-up-mm", type=float, default=m[1], help="瓶子在爪中比模型高出的距离")
    parser.add_argument("--grasp-pour-mm", type=float, default=m[2], help="瓶子在爪中比模型沿倾倒方向多出的距离")
    parser.add_argument("--lip-back-mm", type=float, default=PourConfig.lip_back_mm,
                        help="唇边目标点离杯轴往回收的距离（沿倾倒方向）")
    parser.add_argument("--tilt-raise-mm", type=float, default=MEASURED_TILT_RAISE_MM if defaults_measured else 0.0,
                        help="倒液姿态下真实瓶子比模型高多少 mm（12-03 正面录像估计 55）；规划把真实瓶口送到目标，"
                             "碰撞检查同时按一半偏差再查一遍")
    parser.add_argument("--pour-style", choices=("beaker", "side"), default="beaker",
                        help="beaker（默认，12-03 起）：照烧杯倒液——目标上方高处预倾 45°、竖直下降、绕瓶口转到 60°、"
                             "边倒边把瓶口降到倒液点、最后瓶口不动提速；side：12-03 之前的侧面平移预倾")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="右臂持瓶绕瓶口唇边倾倒到左天平烧杯（顶视重新定位，控制器逆解规划）")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true", help="只读：定位烧杯并规划，不动机械臂")
    mode.add_argument("--live", action="store_true", help="现场执行")
    parser.add_argument("--until", choices=("side", "pretilt"), default=None,
                        help="与 --live 一起用：到侧悬停（side）或预倾（pretilt）后原路返回，不出液")
    parser.add_argument("--path-clear", action="store_true", help="确认倒液区域没有规划之外的器材（--live 必须）")
    parser.add_argument("--right-hold-window", type=int, nargs=2, default=(150, 210), metavar=("MIN", "MAX"),
                        help="右爪持瓶读数范围（11-23 实测 180）")
    add_pour_arguments(parser)
    parser.add_argument("--scene-image", type=Path, default=None,
                        help="用这张顶视图定位烧杯（如交接开始时两臂在拍照位拍的 01_top.png）；持瓶时瓶子会挡住目标烧杯")
    args = parser.parse_args(argv)
    if args.until and not args.live:
        parser.error("--until 只能和 --live 一起用")
    if args.live and not args.path_clear:
        parser.error("--live 需要 --path-clear")
    directory = POUR_DATA / (datetime.now().strftime("run-%Y%m%d_%H%M%S") + "-" + uuid4().hex[:10])
    directory.mkdir(parents=True)
    outcome: dict[str, Any] = {"mode": "preflight" if args.preflight else f"live:{args.until or 'full'}"}
    print(f"倒液 | 记录：{directory}", flush=True)
    started = time.perf_counter()
    try:
        passed = _run(args, directory, outcome)
    except (Exception, KeyboardInterrupt) as exc:
        outcome["error"] = str(exc) or type(exc).__name__
        print(f"已停止：{outcome['error']}", flush=True)
        passed = False
    outcome.update(success=passed, elapsed_s=round(time.perf_counter() - started, 3))
    (directory / "result.json").write_text(json.dumps(outcome, ensure_ascii=False, indent=2, default=str),
                                           encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
