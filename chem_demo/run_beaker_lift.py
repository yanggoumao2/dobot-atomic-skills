"""Left arm takes the left-balance beaker from the side, lifts it and holds it at a meeting point where
the right arm (holding the dropper upright) can drip into it; ``--put-back`` returns it to the pan.

Geometry (controller coordinates = Tool0 flange, each arm's own base; the top camera gives "cw"
heights, real Z = cw - 180, see gripper_geometry):
  * tool horizontal along ``a`` (pointing at the beaker), jaws (tool Y) closing horizontally;
  * pad centre 22 mm below the rim on the beaker axis; flange 164 mm (= 180 - 16) behind it;
  * approach: high staging pose (joint move from the photo pose), straight down to the pre-grasp
    70 mm back, straight in, close, lift 100, carry at that height, down to the meeting height.
Every straight leg is IK-checked every 10 mm by the controller and the whole-arm capsule model is
checked against the table, both balances, the centre beaker + rod, the tube rack and the right arm
(at its photo pose). Nothing moves in ``--preflight``.

    C:/software/anaconda3/envs/dobot-xtrainer/python.exe -X utf8 -m chem_demo.run_beaker_lift --preflight
    ... --live --until stage|pre|grasp|lift|meet      (ends with the arm disabled, brakes holding)
    ... --put-back                                      (meeting -> pan, open, retreat, photo pose)
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from chem_demo.gripper_geometry import FINGERTIP_FROM_FLANGE_MM, PAD_CENTRE_ABOVE_TIPS_MM
from chem_demo.wrist_runtime import PERCEPTION_PYTHON, ROOT

DATA = ROOT / "calibration-data" / "chem-demo" / "beaker-lift"
PAD_BACK = FINGERTIP_FROM_FLANGE_MM - PAD_CENTRE_ABOVE_TIPS_MM      # flange -> pad centre along the tool
GRIP_BELOW_RIM = 22.0
APPROACH_BACK = 70.0
LIFT = 100.0
STAGE_UP = 110.0                    # staging pose this far above the pre-grasp
BEAKER_RADIUS_MAX = 35.0
# meeting: beaker axis (left base) and rim height (cw, left). Corridor between the balances
# (feasibility 11-25: right radius ~380, >=70 mm outside the right balance footprint).
MEET_LEFT_XY = (100.0, -700.0)
MEET_RIM_CW = 400.0
AZ_PREFERENCE = (300, 315, 330, 345, 285, 240, 225)
PITCHES = (20.0, 30.0, 40.0, 10.0)   # tool tipped down: level tool keeps J5 ~0 here (11-25 17:57)
J5_MARGIN = 10.0
STAGE_J5_MIN = 15.0                 # staging pose J5 away from 0 (was 25 for the 20-40 deg tilted grasps; a
                                    # 10 deg tilt sits at ~15-20, 12-01); every straight leg still keeps 10
FAR_WALL_X_LEFT = -260.0             # far table edge (left base X), partitions stand behind it (top image 11-25)
PAN_RADIUS = 115.0                  # balance footprint around its beaker (ESTIMATE, run_pour uses 110)
PAN_CLEAR = 12.0
GRIP_OPEN = 255
MM_PER_CODE = 91.6 / 255.0
SQUEEZE_MM = 5.0                    # close target below the measured beaker diameter
HELD_MIN_MM = 30.0                  # jaws stopping wider than this = something (the beaker) is in them
# The jaws must STOP at least this many codes short of the close target, i.e. be squeezing the glass.
# 12-01 18:30 the target came from the top camera's 59.5 mm, the jaws reached it exactly (152) without
# squeezing and the lifted beaker hung tilted; the earlier runs stopped 6-8 codes short of their target.
GRIP_BLOCKED_MIN = 3
LIFT_CHECK = 20.0                   # first lift only this far, pause and photograph (is the rim level?)
LIFT_CHECK_PAUSE_S = 1.5

# --pour: tip the held beaker into the 250 ml beaker next to the rack (glass rod taken out, 12-01).
# The tool axis is J6's axis and the pad centre lies on it, so tipping is a pure J6 turn: the flange
# stays put and the lip sweeps a circle about the tool axis.
POUR_TARGET_RIM = 95.0                    # rim above the table (250 ml)
POUR_TARGET_RADIUS = 34.0
LIP_ABOVE_RIM = 35.0                      # lowest lip point above the target rim while tipped
PRE_TILT = 45.0                           # 40 ml in this beaker starts to run out only near ~65 deg
FLOW_FROM = 60.0                          # lip must be over the opening from here ...
POUR_MAX = 110.0                          # ... to the deepest tilt
LIP_INSIDE_MARGIN = 8.0                   # lip at least this far inside the target rim
POUR_SPLIT_ABOVE = 20.0                   # tip from PRE_TILT to FLOW_FROM this far above the pour height
UPRIGHT_CLEAR = 15.0                     # upright held beaker bottom above the target rim when carried
POUR_DWELL_S = 6.0
# Level jaws first (Kunyu 12-01: with the balance moved away a tilted gripper is unnecessary and its
# low finger tip hit the pan at 15:45). The old 20-40 deg tilt only avoided J5 ~ 0 when the beaker
# sat ~400 mm from the left base.
POUR_PITCHES = (0.0, 10.0, 20.0, 30.0)
# Roll about the tool axis for the side grasp. Both +90 and -90 close the jaws horizontally; on the
# LEFT arm +90 puts the wrist camera underneath (seen 12-01 14:10, close to the pan and blind), -90
# puts it on top looking forward-down. (The right arm is mirrored: +90 there is camera-up.)
LEFT_GRIP_ROLL = -90.0
# Real jaw centre relative to the modelled one (flange axis + PAD_BACK), along the camera side of the
# gripper (= beaker-up at the grasp with LEFT_GRIP_ROLL). 12-01 14:20 look-only at roll -90: fingers sat
# on the rim instead of 22 mm below it -> the jaws are higher than modelled. The right arm's bottle sat
# (16, 25, 20) mm off its model too (run_pour.MEASURED_GRASP_OFFSET_MM).
# 12-01 16:20 teaching at az 295 / pitch 20 / roll -90: jaws open at the planned grasp sat on the rim;
# lowered 60 then raised 10 (Kunyu on site) -> closed at 53 mm on the body and lifted the beaker 100 mm
# (griptest-20261201_162109, front frame shows it off the pan). So the jaws are 50 mm above the model.
JAW_OFFSET_MM = 50.0
# Kunyu's taught grasp (12-01 16:20, griptest-20261201_162109): flange (-107.0, -340.5, 227.5), az 295 /
# pitch 20, jaws stopped at 53 mm and lifted the beaker. The beaker sits on the balance pan, so this
# height is fixed; the top camera's rim height wanders by ~9 mm between runs (418.4 / 423.7 / 429.4 /
# 432.5), which moved the planned grasp with it (12-02: 256.6 and 243.5 instead of the taught height).
# Pour runs therefore pin the beaker rim to the value that puts the grasp exactly at the taught height.
TAUGHT_GRASP_Z, TAUGHT_AZ, TAUGHT_PITCH = 227.5, 295.0, 20.0
POUR_AZIMUTHS = (295.0, 300.0)


def rim_for_taught_grasp(jaw_offset: float, pitch: float = TAUGHT_PITCH, grasp_z: float = TAUGHT_GRASP_Z) -> float:
    """Inverse of plan_pour's grasp height: the rim (cw) at which the planned grasp flange Z = grasp_z."""
    return (grasp_z + GRIP_BELOW_RIM + FINGERTIP_FROM_FLANGE_MM + jaw_offset
            - PAD_BACK * math.sin(math.radians(pitch)))
# The offset was taught at az 295 / pitch 20, but it is a gripper-geometry error along the tool's camera
# side, so it carries over to other pitches. Pitch 20 put the long V fingers' tips near the beaker
# bottom (front frames 12-01 16:21 / 18:30), a low grip the glass can pivot about. Level jaws are tried
# first (POUR_PITCHES starts at 0), but preflight 12-02 14:18 with the beaker at (-41,-478): pitch 0/10
# are all rejected (az 285/300 wrist singular J5 4-13, 315/330 wrist hits the far partition, 240/225
# forearm hits the table), so the plan stays at az 300 / pitch 20. Grip height is then set with
# --jaw-offset (smaller = jaws higher on the glass); check it with --look-only before closing.


def log(text: str) -> None:
    print(text, flush=True)


# --------------------------------------------------------------------------------------------- scene
def locate_now(out_dir: Path) -> dict[str, Any]:
    from chem_demo.run_dropper import grab_top
    top = out_dir / "top.png"
    cv2.imwrite(str(top), grab_top())
    env = {**__import__("os").environ, "HF_HUB_OFFLINE": "1", "PYTHONPATH": str(ROOT)}
    proc = subprocess.run([str(PERCEPTION_PYTHON), "-X", "utf8", "-m", "chem_demo.locate", "--image", str(top),
                           "--out", str(out_dir / "locate")], cwd=str(ROOT), env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"顶部定位失败：{proc.stderr[-400:]}")
    return json.loads((out_dir / "locate" / "locate.json").read_text(encoding="utf-8"))


def frames() -> tuple[np.ndarray, np.ndarray]:
    from vision_pick.cup_locate import DEFAULT_SESSION, load_camera
    r, l = load_camera(DEFAULT_SESSION, "right"), load_camera(DEFAULT_SESSION, "left")
    T_rl = r.T_base_camera @ np.linalg.inv(l.T_base_camera)        # right <- left
    return T_rl, np.linalg.inv(T_rl)


class Scene:
    """Obstacles in the LEFT base, real controller Z."""

    def __init__(self, loc: dict[str, Any], T_lr: np.ndarray):
        from chem_demo.run_pour import RACK_HEIGHT_MM, RACK_RADIUS_MM, ROD_ABOVE_RIM_MM
        from chem_demo.wrist_runtime import TABLE_Z
        V = {v["name"]: v for v in loc["vessels"]}
        if "left_beaker" not in V:
            raise RuntimeError("顶部图里没找到左天平上的烧杯")
        b = V["left_beaker"]
        if b["radius"] > BEAKER_RADIUS_MAX:
            raise RuntimeError(f"左烧杯半径 {b['radius']:.1f} mm 不像实验用烧杯")
        bx, by, rim_cw = b["left_base"]["axis_xyz_at_rim"]
        self.beaker = {"xy": [bx, by], "rim_cw": rim_cw, "height": b["height"], "radius": b["radius"],
                       "score": b["score"]}
        to_left = lambda x, y: (T_lr @ [x, y, 0.0, 1.0])[:2]
        self.table_real = TABLE_Z["left"] - FINGERTIP_FROM_FLANGE_MM
        self.cylinders = []     # (name, xy, radius, top real z)
        for name, v in V.items():
            if v["support"] in ("left_pan", "right_pan"):
                pan_real = v["base_z"] - FINGERTIP_FROM_FLANGE_MM
                self.cylinders.append((v["support"].replace("_pan", "_balance"), to_left(v["x"], v["y"]),
                                       PAN_RADIUS, pan_real))
                if name != "left_beaker":
                    self.cylinders.append((name, to_left(v["x"], v["y"]), v["radius"] + 5,
                                           v["rim_z"] - FINGERTIP_FROM_FLANGE_MM))
            elif name == "centre_beaker":
                self.cylinders.append(("centre_beaker+rod", to_left(v["x"], v["y"]), v["radius"] + 10,
                                       v["rim_z"] - FINGERTIP_FROM_FLANGE_MM + ROD_ABOVE_RIM_MM))
        # The standing bottle: checked only on the joint move that starts right above it (run_full_flow,
        # left arm coming straight from putting the bottle back). The pour path itself passes ~5 mm
        # from it in the model and was run that way (12-02 16:01, Kunyu: no contact).
        self.bottle = None
        if "bottle" in V:
            v = V["bottle"]
            self.bottle = ("bottle", to_left(v["x"], v["y"]), v["radius"] + 10, v["rim_z"] - FINGERTIP_FROM_FLANGE_MM)
        if loc.get("rack"):
            self.cylinders.append(("rack", to_left(*loc["rack"]["approx_xy"]), RACK_RADIUS_MM,
                                   self.table_real + RACK_HEIGHT_MM + 60))    # + tubes/dropper above it

    def set_pour_target(self, xy_left: Sequence[float], rim_real: float, radius: float) -> None:
        """The pour target replaces whatever the top view called the beaker there (``centre_beaker+rod``
        would add a rod that has been taken out)."""
        self.cylinders = [c for c in self.cylinders if math.dist(c[1], xy_left) > 40.0]
        self.cylinders.append(("pour_target", np.asarray(xy_left, float), radius + 5.0, rim_real))
        self.target = {"xy": [float(xy_left[0]), float(xy_left[1])], "rim_real": float(rim_real),
                       "radius": float(radius)}

    def hits(self, capsules: Sequence[tuple], ignore: Sequence[str] = (), extra: Sequence[tuple] = ()) -> str | None:
        cylinders = [*self.cylinders, *extra]
        for a, b, r, name in capsules:
            if name == "base":
                continue
            n = max(2, int(np.linalg.norm(b - a) / 8) + 1)
            for t in np.linspace(0, 1, n):
                p = a + (b - a) * t
                if p[2] - r < self.table_real + 15:
                    return f"{name}_hits_table"
                if p[0] - r < FAR_WALL_X_LEFT + 15:
                    return f"{name}_hits_far_partition"
                for cname, cxy, crad, ctop in cylinders:
                    if cname in ignore:
                        continue
                    if math.hypot(p[0] - cxy[0], p[1] - cxy[1]) < crad + r and p[2] - r < ctop + PAN_CLEAR:
                        return f"{name}_hits_{cname}"
        return None


def beaker_capsule(axis_xy: Sequence[float], rim_real: float, height: float, radius: float):
    return (np.array([axis_xy[0], axis_xy[1], rim_real - height + radius]),
            np.array([axis_xy[0], axis_xy[1], rim_real - radius * 0.5]), radius, "beaker")


# ---------------------------------------------------------------------------------------------- plan
class Planner:
    def __init__(self, arm, scene: Scene, right_caps: Sequence[tuple]):
        from chem_demo.handoff_plan import HandoffConfig, _tool_segments
        self.arm, self.scene, self.right_caps = arm, scene, list(right_caps)
        self.segments = _tool_segments(HandoffConfig())
        self.lip_above = LIP_ABOVE_RIM
        self.jaw_offset = JAW_OFFSET_MM
        self.aim_shift = np.zeros(2)       # left base; where the lip arc is centred relative to the target axis
        self.pivot_above = 60.0   # PIVOT_ABOVE; spout height over its pour point while pivoting 45 -> 60

    def tool_caps(self, joints, rpy) -> list[tuple]:
        """Arm + gripper capsules, with the gripper and fingers moved by jaw_offset to where they really are
        (12-01 teaching: the jaws sit ~65 mm off the modelled axis on the camera side at LEFT_GRIP_ROLL)."""
        from chem_demo.handoff_plan import _rot
        from chem_demo.nova2_model import capsules
        caps = capsules(joints, rpy, tool_segments=self.segments)
        if self.jaw_offset and getattr(self, "up_tool", None) is not None:
            shift = self.jaw_offset * (_rot(rpy) @ self.up_tool)
            caps = [(a + shift, b + shift, r, n) if n in ("fingers", "gripper") else (a, b, r, n)
                    for a, b, r, n in caps]
        return caps

    def ik(self, xyz, rpy, seed, *, jump_check=True):
        j = self.arm.plan([float(v) for v in xyz], [float(v) for v in rpy], [float(v) for v in seed])
        if abs(math.remainder(j[4], 180.0)) < J5_MARGIN:
            raise RuntimeError(f"腕部奇异 J5={j[4]:.1f}")
        if jump_check and max(abs(math.remainder(j[i] - seed[i], 360.0)) for i in range(6)) > 20.0:
            raise RuntimeError("逆解跳解支")
        return [float(v) for v in j]

    def stage_ik(self, xyz, rpy, start) -> list[float]:
        """Horizontal-tool solution away from the wrist singularity, closest to the start joints. Seeded
        from the photo pose alone the controller returns J5 ~ 0 (11-25 17:56)."""
        found, errors = [], []
        for j5 in (90.0, -90.0, 45.0, -45.0, 120.0, -120.0):
            for j6 in (start[5], start[5] + 90.0, start[5] - 90.0, start[5] + 180.0):
                seed = [start[0], start[1], start[2], start[3], j5, j6]
                try:
                    j = self.ik(xyz, rpy, seed, jump_check=False)
                except Exception as error:  # noqa: BLE001
                    errors.append(str(error)[:50])
                    continue
                if abs(math.remainder(j[4], 180.0)) < STAGE_J5_MIN:
                    errors.append(f"J5={j[4]:.1f}")
                    continue
                found.append(j)
        if not found:
            raise RuntimeError(f"转姿态位无合适逆解（{sorted(set(errors))[:6]}）")
        return min(found, key=lambda j: sum(abs(math.remainder(j[i] - start[i], 360.0)) for i in range(6)))

    def body(self, joints, rpy, carrying: dict | None, ignore=()) -> str | None:
        from chem_demo.handoff_plan import _segment_distance
        from chem_demo.nova2_model import capsules
        caps = self.tool_caps(joints, rpy)
        if carrying is not None:
            caps.append(beaker_capsule(carrying["xy"], carrying["rim_real"], self.scene.beaker["height"],
                                       self.scene.beaker["radius"]))
        hit = self.scene.hits(caps, ignore)
        if hit:
            return hit
        for a, b, r, n in caps:
            if n == "base":
                continue
            for c in self.right_caps:
                if _segment_distance(a, b, c[0], c[1]) < r + c[2] + 30.0:
                    return f"{n}_hits_{c[3]}"
        return None

    def leg(self, start, end, rpy, seed, *, carry_from=None, ignore=(), step=10.0) -> list[float]:
        """Straight leg checked every ``step`` mm. ``carry_from`` (beaker axis xy + rim real at the
        start) moves with the flange."""
        start, end = np.asarray(start, float), np.asarray(end, float)
        n = max(1, math.ceil(np.linalg.norm(end - start) / step))
        for k in range(1, n + 1):
            p = start + (end - start) * k / n
            seed = self.ik(p, rpy, seed)
            carrying = None
            if carry_from is not None:
                d = p - start
                carrying = {"xy": [carry_from["xy"][0] + d[0], carry_from["xy"][1] + d[1]],
                            "rim_real": carry_from["rim_real"] + d[2]}
            hit = self.body(seed, rpy, carrying, ignore)
            if hit:
                raise RuntimeError(f"在 {np.round(p, 0).tolist()} 处碰撞：{hit}")
        return seed

    def joint_move(self, j0, j1, rpy_end, *, samples=24) -> None:
        """Joint-interpolated move: whole arm checked at samples along it."""
        from chem_demo.nova2_model import capsules, fk_pose
        for t in np.linspace(0, 1, samples)[1:]:
            j = [a + math.remainder(b - a, 360.0) * t for a, b in zip(j0, j1)]
            rpy = fk_pose(j)["rpy"] if t < 1 else rpy_end
            caps = self.tool_caps(j, rpy)
            hit = self.scene.hits(caps, extra=[self.scene.bottle] if getattr(self.scene, "bottle", None) else ())
            if hit:
                raise RuntimeError(f"关节运动途中碰撞（t={t:.2f}）：{hit}")

    def plan(self, az: float, pitch: float, start_joints, meet_xy=MEET_LEFT_XY,
             meet_rim_cw=MEET_RIM_CW) -> dict[str, Any]:
        from chem_demo.handoff_plan import rpy_for_tool_axis
        sc = self.scene.beaker
        c = math.cos(math.radians(pitch))
        a = np.array([math.cos(math.radians(az)) * c, math.sin(math.radians(az)) * c, -math.sin(math.radians(pitch))])
        rpy = [float(v) for v in rpy_for_tool_axis(a, 90.0)]
        pad_z = sc["rim_cw"] - GRIP_BELOW_RIM - FINGERTIP_FROM_FLANGE_MM
        grasp = np.array([sc["xy"][0], sc["xy"][1], pad_z]) - PAD_BACK * a
        pre = grasp - APPROACH_BACK * a
        stage = pre + [0, 0, STAGE_UP]
        lift = grasp + [0, 0, LIFT]
        meet_pad_z = meet_rim_cw - GRIP_BELOW_RIM - FINGERTIP_FROM_FLANGE_MM
        meet = np.array([meet_xy[0], meet_xy[1], meet_pad_z]) - PAD_BACK * a
        carry = np.array([meet[0], meet[1], lift[2]])
        j_stage = self.stage_ik(stage, rpy, start_joints)   # reached by a checked joint move
        self.joint_move(start_joints, j_stage, rpy)
        if self.body(j_stage, rpy, None):
            raise RuntimeError(f"转姿态位碰撞：{self.body(j_stage, rpy, None)}")
        j_pre = self.leg(stage, pre, rpy, j_stage)
        # approaching / closing on the beaker: the target beaker itself is not an obstacle
        j_grasp = self.leg(pre, grasp, rpy, j_pre, ignore=("left_beaker",))
        rim_real = sc["rim_cw"] - FINGERTIP_FROM_FLANGE_MM
        held = {"xy": sc["xy"], "rim_real": rim_real}
        # the beaker leaves its own pan: the left balance is not an obstacle on the way up
        j_lift = self.leg(grasp, lift, rpy, j_grasp, carry_from=held, ignore=("left_balance",))
        held_up = {"xy": sc["xy"], "rim_real": rim_real + LIFT}
        j_carry = self.leg(lift, carry, rpy, j_lift, carry_from=held_up)
        held_carry = {"xy": list(np.asarray(meet_xy)), "rim_real": rim_real + LIFT}
        j_meet = self.leg(carry, meet, rpy, j_carry, carry_from=held_carry)
        return {"az": az, "pitch": pitch, "rpy": rpy, "approach": a.tolist(),
                "poses": {k: np.round(v, 2).tolist() for k, v in
                          dict(stage=stage, pre=pre, grasp=grasp, lift=lift, carry=carry, meet=meet).items()},
                "joints": {"stage": j_stage, "pre": j_pre, "grasp": j_grasp, "lift": j_lift, "carry": j_carry,
                           "meet": j_meet},
                "meet": {"axis_left": list(meet_xy), "rim_cw_left": meet_rim_cw}}

    # ------------------------------------------------------------------------------------- pour
    def held_capsule(self, flange, rpy, up_tool) -> tuple:
        """The held beaker at any tilt: pad centre on the tool axis, 22 mm below the rim."""
        from chem_demo.handoff_plan import _rot
        sc = self.scene.beaker
        R = _rot(rpy)
        a, u = R[:, 2], R @ up_tool
        pad = np.asarray(flange, float) + PAD_BACK * a
        rim_c = pad + GRIP_BELOW_RIM * u
        bottom = rim_c - sc["height"] * u
        r = sc["radius"]
        return (bottom + r * u, rim_c - 0.5 * r * u, r, "held_beaker")

    def held_wall(self, flange, rpy, up_tool, n: int = 12) -> list[tuple]:
        """The held beaker as its real cylinder: n wall lines (bottom circle -> rim circle), 3 mm thick.
        A single fat capsule rounds the bottom corner into a hemisphere and, tipped 45 deg over the
        target, reports a collision ~30 mm before the real wall would touch (12-01 preflight)."""
        from chem_demo.handoff_plan import _rot
        sc = self.scene.beaker
        R = _rot(rpy)
        a, u = R[:, 2], R @ up_tool
        pad = np.asarray(flange, float) + PAD_BACK * a + self.jaw_offset * u
        rim_c = pad + GRIP_BELOW_RIM * u
        bottom = rim_c - sc["height"] * u
        e1 = np.cross(u, [0.0, 0.0, 1.0]) if abs(u[2]) < 0.99 else np.cross(u, [1.0, 0.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(u, e1)
        r = sc["radius"]
        out = []
        for k in range(n):
            t = 2 * math.pi * k / n
            d = r * (math.cos(t) * e1 + math.sin(t) * e2)
            out.append((bottom + d, rim_c + d, 3.0, "held_beaker"))
        return out

    def lip(self, rpy, up_tool) -> np.ndarray:
        """Lowest rim point relative to the pad centre."""
        from chem_demo.handoff_plan import _rot
        u = _rot(rpy) @ up_tool
        w = -(np.array([0.0, 0.0, 1.0]) - u[2] * u)
        n = np.linalg.norm(w)
        rel = GRIP_BELOW_RIM * u
        return rel + (self.scene.beaker["radius"] * w / n if n > 1e-6 else 0.0)

    def body_held(self, joints, rpy, flange, up_tool, ignore=()) -> str | None:
        from chem_demo.handoff_plan import _segment_distance
        from chem_demo.nova2_model import capsules
        caps = self.tool_caps(joints, rpy)
        caps.extend(self.held_wall(flange, rpy, up_tool))
        hit = self.scene.hits(caps, ignore)
        if hit:
            return hit
        for a, b, r, n in caps:
            if n == "base":
                continue
            for c in self.right_caps:
                if _segment_distance(a, b, c[0], c[1]) < r + c[2] + 30.0:
                    return f"{n}_hits_{c[3]}"
        return None

    def leg_held(self, start, end, rpy, seed, up_tool, ignore=(), step=10.0) -> list[float]:
        start, end = np.asarray(start, float), np.asarray(end, float)
        n = max(1, math.ceil(np.linalg.norm(end - start) / step))
        for k in range(1, n + 1):
            p = start + (end - start) * k / n
            seed = self.ik(p, rpy, seed)
            hit = self.body_held(seed, rpy, p, up_tool, ignore)
            if hit:
                raise RuntimeError(f"在 {np.round(p, 0).tolist()} 处碰撞：{hit}")
        return seed

    def turn_held(self, flange, a, roll_from, roll_to, seed, up_tool, step=5.0) -> list[float]:
        """Tip about the tool axis with the flange fixed; must be a J6-only turn so the executed joint
        move is exactly the checked rotation."""
        from chem_demo.handoff_plan import rpy_for_tool_axis
        n = max(1, math.ceil(abs(roll_to - roll_from) / step))
        j0 = list(seed)
        for k in range(1, n + 1):
            roll = roll_from + (roll_to - roll_from) * k / n
            rpy = rpy_for_tool_axis(a, roll)
            seed = self.ik(flange, rpy, seed)
            hit = self.body_held(seed, rpy, flange, up_tool)
            if hit:
                raise RuntimeError(f"倾斜到 {roll - LEFT_GRIP_ROLL:+.0f}° 时碰撞：{hit}")
        drift = max(abs(math.remainder(seed[i] - j0[i], 360.0)) for i in range(5))
        if drift > 1.0:
            raise RuntimeError(f"倾倒不是纯 J6 转动（J1-J5 变化 {drift:.1f}°）")
        return seed

    def pivot(self, t0, t1, point, seed, up_tool, rpy_t, flange_at, r, step=None) -> list[dict]:
        """Tilt from t0 to t1 with the spout held at ``point``: every sample IK + whole-arm/held-beaker
        collision checked (same checks as the straight legs)."""
        n = max(1, math.ceil(abs(t1 - t0) / (step or PIVOT_STEP_DEG)))
        samples = []
        p0, p1 = (point if isinstance(point, tuple) else (point, point))   # spout may move linearly with the tilt
        for k in range(1, n + 1):
            t = t0 + (t1 - t0) * k / n
            spot = np.asarray(p0, float) + (np.asarray(p1, float) - np.asarray(p0, float)) * k / n
            f, rp = flange_at(t, spot), rpy_t(t)
            seed = self.ik(f, rp, seed)
            hit = self.body_held(seed, rp, f, up_tool)
            if hit:
                raise RuntimeError(f"绕杯嘴倾斜到 {t:.0f}° 时碰撞：{hit}")
            samples.append({"xyz": r(f), "rpy": [float(v) for v in rp], "joints": list(seed), "tilt": round(t, 1)})
        return samples

    def plan_pour(self, az: float, pitch: float, sign: float, start_joints) -> dict[str, Any]:
        from chem_demo.handoff_plan import _rot, rpy_for_tool_axis
        sc, tg = self.scene.beaker, self.scene.target
        c = math.cos(math.radians(pitch))
        a = np.array([math.cos(math.radians(az)) * c, math.sin(math.radians(az)) * c, -math.sin(math.radians(pitch))])
        rpy = [float(v) for v in rpy_for_tool_axis(a, LEFT_GRIP_ROLL)]
        up_tool = _rot(rpy).T @ np.array([0.0, 0.0, 1.0])
        self.up_tool = up_tool
        roll = lambda tilt: LEFT_GRIP_ROLL + sign * tilt
        rpy_t = lambda tilt: [float(v) for v in rpy_for_tool_axis(a, roll(tilt))]
        # Tip about the SPOUT, like the bottle pour about its lip (Kunyu 12-02 19:05: a pure J6 turn swings the
        # spout along an arc, 13-18 mm here, and the end of the pour ran outside the target). The lowest rim
        # point (the spout, turned there by the operator) stays on one point over the target opening while
        # the arm moves; every PIVOT_STEP_DEG sample is IK- and collision-checked, executed as one blended
        # joint path.
        jaw = lambda t: self.jaw_offset * (_rot(rpy_t(t)) @ up_tool)     # axis point -> real jaw centre
        lip_rel = lambda t: self.lip(rpy_t(t), up_tool) + jaw(t)          # spout relative to the modelled pad
        aim = np.asarray(tg["xy"], float) + self.aim_shift                 # --aim-shift (right base) rotated
        off = float(np.linalg.norm(aim - np.asarray(tg["xy"], float)))
        if off > tg["radius"] - LIP_INSIDE_MARGIN:
            raise RuntimeError(f"杯嘴瞄准点离目标中心 {off:.0f} mm，超出目标杯口")
        spout = np.array([aim[0], aim[1], tg["rim_real"] + self.lip_above])
        spout_hi = spout + [0.0, 0.0, self.pivot_above]
        flange_at = lambda t, point: np.asarray(point, float) - lip_rel(t) - PAD_BACK * a
        p_pre = flange_at(PRE_TILT, spout_hi)
        pour = flange_at(POUR_MAX, spout)
        # grasp / lift as for the meeting point (the real jaw centre is jaw_offset above the axis point)
        pad_z = sc["rim_cw"] - GRIP_BELOW_RIM - FINGERTIP_FROM_FLANGE_MM
        grasp = np.array([sc["xy"][0], sc["xy"][1], pad_z - self.jaw_offset]) - PAD_BACK * a
        pre = grasp - APPROACH_BACK * a
        # staging height as without the offset: the joint move from the photo pose to it was executed
        # (12-01 16:00) and the lower staging pose brings the forearm near the far partition model
        stage = pre + [0, 0, STAGE_UP + max(0.0, self.jaw_offset)]
        hop = grasp + [0, 0, LIFT_CHECK]
        lift = grasp + [0, 0, LIFT]
        # upright over the target: its bottom must clear the target rim by UPRIGHT_CLEAR
        flange_min = tg["rim_real"] + UPRIGHT_CLEAR - (PAD_BACK * a[2] + self.jaw_offset + GRIP_BELOW_RIM - sc["height"])
        high_z = max(lift[2], flange_min + 10.0, p_pre[2])
        rise = np.array([lift[0], lift[1], high_z])
        over = np.array([p_pre[0], p_pre[1], high_z])
        j_stage = self.stage_ik(stage, rpy, start_joints)
        self.joint_move(start_joints, j_stage, rpy)
        if self.body(j_stage, rpy, None):
            raise RuntimeError(f"转姿态位碰撞：{self.body(j_stage, rpy, None)}")
        j_pre = self.leg(stage, pre, rpy, j_stage)
        j_grasp = self.leg(pre, grasp, rpy, j_pre, ignore=("left_beaker",))
        j_hop = self.leg_held(grasp, hop, rpy, j_grasp, up_tool, ignore=("left_balance",))
        j_lift = self.leg_held(hop, lift, rpy, j_hop, up_tool, ignore=("left_balance",))
        j_rise = self.leg_held(lift, rise, rpy, j_lift, up_tool) if high_z > lift[2] + 0.5 else j_lift
        j_over = self.leg_held(rise, over, rpy, j_rise, up_tool)
        # High above the target: pre-tilt by J6 alone (far from anything), straight down until the spout is
        # POUR_SPLIT_ABOVE over its pour point, pivot to FLOW_FROM there, down the last POUR_SPLIT_ABOVE,
        # then pivot slow to POUR_FAST_FROM and fast to POUR_MAX with the spout fixed.
        r = lambda v: np.round(v, 2).tolist()
        j_tilt = self.turn_held(over, a, roll(0.0), roll(PRE_TILT), j_over, up_tool)
        j_down = self.leg_held(over, p_pre, rpy_t(PRE_TILT), j_tilt, up_tool)
        s_flow = self.pivot(PRE_TILT, FLOW_FROM, spout_hi, j_down, up_tool, rpy_t, flange_at, r)
        # 60 -> 85 slow, the spout coming down from spout_hi to the pour point while it tips: at 60 deg the
        # beaker's bottom edge hangs ~40 mm below the spout and would reach the target rim (19:08 preflight)
        s_mid = self.pivot(FLOW_FROM, POUR_FAST_FROM, (spout_hi, spout), s_flow[-1]["joints"], up_tool, rpy_t,
                           flange_at, r)
        s_pour = self.pivot(POUR_FAST_FROM, POUR_MAX, spout, s_mid[-1]["joints"], up_tool, rpy_t, flange_at, r)
        pv = lambda name, samples: {"name": name, "xyz": samples[-1]["xyz"], "rpy": samples[-1]["rpy"],
                                    "joints": samples[-1]["joints"], "move": "pivot", "samples": samples}
        # waypoints in order; "move" is how each one is reached from the previous one (and left on the way back)
        waypoints = [
            {"name": "stage", "xyz": r(stage), "rpy": rpy, "joints": j_stage, "move": "joint"},
            {"name": "pre", "xyz": r(pre), "rpy": rpy, "joints": j_pre, "move": "line"},
            {"name": "grasp", "xyz": r(grasp), "rpy": rpy, "joints": j_grasp, "move": "line"},
            {"name": "hop", "xyz": r(hop), "rpy": rpy, "joints": j_hop, "move": "line"},
            {"name": "lift", "xyz": r(lift), "rpy": rpy, "joints": j_lift, "move": "line"},
            {"name": "rise", "xyz": r(rise), "rpy": rpy, "joints": j_rise, "move": "line"},
            {"name": "over", "xyz": r(over), "rpy": rpy, "joints": j_over, "move": "line"},
            {"name": "tilt", "xyz": r(over), "rpy": rpy_t(PRE_TILT), "joints": j_tilt, "move": "joint"},
            {"name": "down", "xyz": r(p_pre), "rpy": rpy_t(PRE_TILT), "joints": j_down, "move": "line"},
            pv("flow", s_flow),
            pv("pour_mid", s_mid),
            pv("pour", s_pour),
        ]
        if high_z <= lift[2] + 0.5:
            waypoints = [w for w in waypoints if w["name"] != "rise"]
        return {"az": az, "pitch": pitch, "sign": sign, "rpy": rpy, "approach": a.tolist(),
                "lip_spread_mm": round(off, 1), "spout_point": r(spout), "waypoints": waypoints,
                "poses": {w["name"]: w["xyz"] for w in waypoints if w["move"] == "line" or w["name"] == "stage"},
                "joints": {w["name"]: w["joints"] for w in waypoints}, "target": tg}


def right_photo_capsules(T_lr: np.ndarray, right_joints, right_rpy):
    from chem_demo.handoff_plan import HandoffConfig, arm_capsules_in
    return arm_capsules_in(T_lr, right_joints, right_rpy, HandoffConfig(), "right")


def draw_plan(top: np.ndarray, plan: dict, scene: Scene, T_rl: np.ndarray, path: Path) -> None:
    from chem_demo.camera_drift import load_corrected_camera
    from vision_pick.cup_locate import DEFAULT_SESSION
    cam = load_corrected_camera(DEFAULT_SESSION, "right")
    img = top.copy()
    to_r = lambda p: (T_rl @ [p[0], p[1], p[2] + FINGERTIP_FROM_FLANGE_MM, 1.0])[:3]
    for name, xy, rad, ztop in scene.cylinders:
        pts = [to_r([xy[0] + rad * math.cos(t), xy[1] + rad * math.sin(t), ztop]) for t in np.linspace(0, 6.3, 40)]
        cv2.polylines(img, [cam.project(np.array(pts)).astype(int)], True, (0, 0, 255), 1)
    a = np.array(plan["approach"])
    prev = None
    for k in plan["poses"]:
        f = np.array(plan["poses"][k])
        pad = f + PAD_BACK * a
        u, v = cam.project(np.array([to_r(pad)]))[0]
        uf, vf = cam.project(np.array([to_r(f)]))[0]
        cv2.line(img, (int(uf), int(vf)), (int(u), int(v)), (0, 200, 255), 2)
        cv2.circle(img, (int(u), int(v)), 5, (255, 0, 255), -1)
        cv2.putText(img, k, (int(u) + 6, int(v) - 6), 0, 0.5, (255, 0, 255), 2)
        if prev is not None:
            cv2.line(img, prev, (int(u), int(v)), (255, 0, 255), 1)
        prev = (int(u), int(v))
    cv2.imwrite(str(path), img)


# ---------------------------------------------------------------------------------------------- run
def newest_run() -> Path | None:
    runs = sorted([*DATA.glob("live-*/beaker_run.json"), *DATA.glob("pour-live-*/beaker_run.json")],
                  key=lambda p: p.stat().st_mtime)
    return runs[-1] if runs else None


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="左臂横抓左天平烧杯 → 举起 → 送到交汇点；--put-back 放回")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--put-back", action="store_true")
    mode.add_argument("--nudge", type=float, metavar="DZ",
                      help="左臂保持姿态，只竖直移动 DZ mm（负数向下，单次不超过 10），夹爪须张开")
    mode.add_argument("--grip-test", action="store_true",
                      help="就地合爪 → 竖直提起 100 mm → 放回 → 松开（示教到位后用）")
    mode.add_argument("--recover", action="store_true", help="--pour 运行中止后：从当前航点原路回拍照位（有烧杯先放回）")
    p.add_argument("--until", choices=("stage", "pre", "grasp", "hop", "lift", "meet", "over", "tilt", "down", "pour"),
                   help="走到这一步为止（默认 meet；--pour 时默认 pour，且走完自动原路放回）")
    p.add_argument("--pour", action="store_true", help="举起后倒进试管架旁的 250 ml 烧杯（玻璃棒已取出）")
    p.add_argument("--target-xy", type=float, nargs=2, default=None,
                   help="倒入烧杯中心（右基座 mm）；默认用分割结果里台面上的烧杯（centre_beaker），不用存的坐标")
    p.add_argument("--target-rim", type=float, default=POUR_TARGET_RIM, help="倒入烧杯口离台面 mm")
    p.add_argument("--dwell", type=float, default=POUR_DWELL_S, help="倾倒停留秒数")
    p.add_argument("--pivot-above", type=float, default=PIVOT_ABOVE,
                   help="预倾 45° 下降后、绕杯嘴转到 60° 时杯嘴高出倒液点 mm（高一些烧杯下沿不碰目标杯口）")
    p.add_argument("--aim-shift", type=float, nargs=2, default=(0.0, 0.0),
                   help="杯嘴瞄准点相对目标烧杯中心的偏移（右基座 mm；+x 朝天平）。只挪瞄准点，烧杯位置不变")
    p.add_argument("--jaw-offset", type=float, default=JAW_OFFSET_MM,
                   help="夹持中心相对模型沿相机一侧的偏移 mm（正 = 实际夹爪比模型高）")
    p.add_argument("--beaker-diameter", type=float, default=55.0, help="烧杯外径 mm（合爪目标 = 外径 - 5；16:21 试夹实测夹爪停在 53 mm）")
    p.add_argument("--stay", action="store_true", help="走到 --until 后停住，不原路退回")
    p.add_argument("--look-only", action="store_true", help="到抓取位张开拍照（顶视/左腕/正面），不合爪就退出")
    p.add_argument("--lip-above", type=float, default=LIP_ABOVE_RIM, help="倾倒时杯嘴最低点高出目标杯口 mm")
    p.add_argument("--speed", type=int, default=16, help="全局/直线速度 %%（与瓶子倒液一致 16）")
    p.add_argument("--az", type=float, help="只试这个接近方位角（度，左基座）")
    p.add_argument("--pitch", type=float, help="只试这个工具俯角（度，0 = 夹爪水平）")
    p.add_argument("--locate", type=Path, help="用已有的 locate.json（不重新拍）")
    p.add_argument("--fast", action="store_true",
                   help="演示用：检查照片后台拍（只拍顶部+左腕，不拍正面 C920），提起 20 mm 后不停顿")
    p.add_argument("--measured-rim", action="store_true",
                   help="--pour 时用顶部相机现测的杯口高度（默认固定为 Kunyu 示教的抓取高度 227.5）")
    p.add_argument("--resume", action="store_true", help="左臂不在拍照位时从当前位置重新规划（关节运动照样查碰撞）")
    args = p.parse_args(argv)
    if args.until is None:
        args.until = "pour" if args.pour else "meet"
    if args.pour and args.until not in POUR_STAGES:
        p.error(f"--pour 时 --until 只能是 {', '.join(POUR_STAGES)}")
    if not args.pour and args.until not in ("stage", "pre", "grasp", "lift", "meet"):
        p.error("hop/over/tilt/down/pour 只能和 --pour 一起用")

    from chem_demo.bottle_observation import read_passive_robot_state
    from chem_demo.run_neck_pick import NeckArm
    from chem_demo.stations import near_photo, photo_pose
    from task_skills.run_cartesian_jog import DEFAULT_PROFILE, start_refusal

    profile = json.loads(DEFAULT_PROFILE.read_text(encoding="utf-8"))
    states = {a: read_passive_robot_state(profile["arms"][a]["ip"]) for a in ("left", "right")}
    tag = ("pour-" if args.pour else "") + (
        "preflight" if args.preflight else "putback" if args.put_back else "recover" if args.recover
        else "nudge" if args.nudge is not None else "griptest" if args.grip_test else f"live-{args.until}")
    out = DATA / f"{tag}-{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    log(f"记录目录 {out}")
    for a, s in states.items():
        log(f"{a}: mode {s['mode']} pose {[round(v, 1) for v in s['pose']]}")
    record: dict[str, Any] = {"start": datetime.now().isoformat(timespec="seconds"), "args": vars(args) | {
        "locate": str(args.locate) if args.locate else None}, "states": states, "steps": []}

    def save():
        (out / "beaker_run.json").write_text(json.dumps(record, ensure_ascii=False, indent=1, default=str),
                                             encoding="utf-8")

    problem = start_refusal(states["left"]["mode"])
    if problem:
        log(f"拒绝启动：{problem}")
        return 5
    T_rl, T_lr = frames()
    arm = NeckArm(profile, "left", args.speed, log=log)
    code, result = 1, "未开始"
    try:
        if args.grip_test:
            result = grip_test(arm, states, record, save, args, out)
            code = 0
            return code
        if args.nudge is not None:
            result = nudge(arm, states, record, save, args, out)
            code = 0
            return code
        if args.recover:
            result = recover_pour(arm, states, record, save, args)
            code = 0
            return code
        if args.put_back:
            result = put_back(arm, states, out, record, save, args)
            code = 0
            return code
        if near_photo("left", states["left"]["pose"]):
            record["photo_joints"] = states["left"]["joints"]
        elif args.resume:
            prev = newest_run()
            record["photo_joints"] = json.loads(prev.read_text(encoding="utf-8")).get("photo_joints") if prev else None
            if not record["photo_joints"]:
                raise RuntimeError("--resume 找不到拍照位关节角")
            log("左臂不在拍照位：从当前位置重新规划（--resume）")
        else:
            raise RuntimeError("左臂不在拍照位，不启动")
        if not near_photo("right", states["right"]["pose"]):
            raise RuntimeError("右臂不在拍照位（交汇前右臂应停在拍照位），不启动")
        loc = json.loads(args.locate.read_text(encoding="utf-8")) if args.locate else locate_now(out)
        scene = Scene(loc, T_lr)
        record["scene"] = {"beaker": scene.beaker, "cylinders": [(n, list(map(float, xy)), r, t) for n, xy, r, t
                                                                in scene.cylinders]}
        log(f"左烧杯（左基座）轴 ({scene.beaker['xy'][0]:.1f}, {scene.beaker['xy'][1]:.1f})，杯口 cw "
            f"{scene.beaker['rim_cw']:.1f}，直径 {2 * scene.beaker['radius']:.1f}，score {scene.beaker['score']:.2f}")
        right_caps = right_photo_capsules(T_lr, states["right"]["joints"], states["right"]["pose"][3:])
        planner = Planner(arm, scene, right_caps)
        planner.lip_above = args.lip_above
        planner.jaw_offset = args.jaw_offset
        # --aim-shift is given in the RIGHT base (same frame as --target-xy); rotate it into the left base
        planner.aim_shift = (T_lr[:3, :3] @ [args.aim_shift[0], args.aim_shift[1], 0.0])[:2]
        planner.pivot_above = args.pivot_above
        start_joints = [float(v) for v in states["left"]["joints"]]
        if args.pour:
            from chem_demo.wrist_runtime import TABLE_Z
            if args.target_xy is None:
                # Kunyu 12-02: no stored object positions; 21:38 the stored (-297,-388) was 21 mm off the
                # beaker after it had been moved
                tb = next((v for v in loc.get("vessels", []) if v.get("name") == "centre_beaker"), None)
                if tb is None:
                    raise RuntimeError("分割结果里没有台面上的目标烧杯（centre_beaker），不倒")
                args.target_xy = [float(v) for v in tb["right_base"]["axis_xy"]]
                log(f"倒入烧杯中心取自分割：右基座 ({args.target_xy[0]:.1f}, {args.target_xy[1]:.1f})")
            rim_real_right = TABLE_Z["right"] + args.target_rim - FINGERTIP_FROM_FLANGE_MM
            t_left = (T_lr @ [args.target_xy[0], args.target_xy[1], rim_real_right, 1.0])[:3]
            scene.set_pour_target(t_left[:2], float(t_left[2]), POUR_TARGET_RADIUS)
            log(f"倒入烧杯（左基座）轴 ({t_left[0]:.1f}, {t_left[1]:.1f})，杯口实 Z {t_left[2]:.1f}，"
                f"离左基座 {math.hypot(t_left[0], t_left[1]):.0f} mm")
            record["scene"]["cylinders"] = [(n, list(map(float, xy)), r, t) for n, xy, r, t in scene.cylinders]
            pitches = [args.pitch] if args.pitch is not None else POUR_PITCHES
            # only the taught grasp direction and the one run on 12-02 (300): 19:34 the search fell through to
            # an untested 240 and the joint move to its staging pose alarmed the controller (RobotMode 9)
            azimuths = [args.az] if args.az is not None else list(POUR_AZIMUTHS)
            if not args.measured_rim:
                pitches = [TAUGHT_PITCH]
                pinned = rim_for_taught_grasp(args.jaw_offset)
                log(f"杯口高度固定为 cw {pinned:.1f}（抓取法兰 Z = 示教 {TAUGHT_GRASP_Z}；相机现测 "
                    f"{scene.beaker['rim_cw']:.1f} 不用）")
                record["scene"]["beaker_rim_measured"] = scene.beaker["rim_cw"]
                scene.beaker["rim_cw"] = pinned
                record["scene"]["beaker"] = scene.beaker
            why = {}

            def search(start):
                for pitch in pitches:
                    for az in azimuths:
                        for sign in (1.0, -1.0):
                            try:
                                return planner.plan_pour(az, pitch, sign, start)
                            except Exception as error:  # noqa: BLE001
                                key = f"{az:.0f}/{pitch:.0f}/{sign:+.0f}"
                                why[key] = str(error)[:120]
                                log(f"方位 {az:.0f}° 俯角 {pitch:.0f}° 倾向 {sign:+.0f}：{why[key]}")
                return None

            plan = search(start_joints)
            if plan is None and not near_photo("left", states["left"]["pose"]) and record.get("photo_joints"):
                # 12-02 21:38: from above the bottle (moved after cleaning) every staging joint move hit the
                # far partition. The photo pose is where the preflight plans from. Kunyu 12-03 23:58: going all
                # the way back there is a detour -> first try points part way along that same straight line
                # (a prefix of the move already used), only then the photo pose itself.
                photo_j = [float(v) for v in record["photo_joints"]]
                for frac, via in via_candidates(arm, states["left"], photo_j, VIA_FRACTIONS):
                    log(f"从当前位置没有可行方案：试先朝拍照位直线退 {frac:.0%} 到 {np.round(via['xyz'], 1).tolist()} 再规划")
                    plan = search(via["joints"])
                    if plan is not None:
                        plan["via_first"] = {**via, "frac": frac}
                        break
                if plan is None:
                    log("中间点都不行：先直线回拍照位，再从拍照位规划")
                    plan = search(photo_j)
                    if plan is not None:
                        plan["back_to_photo_first"] = True
            if plan is None:
                raise RuntimeError("没有可行的抓取+倾倒方案")
            record["plan"], record["rejected"] = plan, why
            log(f"方案：方位 {plan['az']:.0f}° 俯角 {plan['pitch']:.0f}° 倾向 {plan['sign']:+.0f}，"
                f"杯嘴扫动半径 {plan['lip_spread_mm']} mm，J5 {[round(j[4]) for j in plan['joints'].values()]}")
            for k, v in plan["poses"].items():
                log(f"  {k:6s} 法兰 {v}")
            top = cv2.imread(str(out / "top.png")) if (out / "top.png").exists() else None
            if top is not None:
                draw_plan(top, plan, scene, T_rl, out / "plan.jpg")
            save()
            if args.preflight:
                result, code = "预检完成（未动）", 0
                return code
            result = execute_pour(arm, plan, scene, args, record, save, record["photo_joints"], out)
            code = 0
            return code
        plan, why = None, {}
        for pitch in PITCHES:
            for az in ([args.az] if args.az is not None else AZ_PREFERENCE):
                try:
                    plan = planner.plan(az, pitch, start_joints)
                    break
                except Exception as error:  # noqa: BLE001
                    why[f"{az:.0f}/{pitch:.0f}"] = str(error)[:120]
                    log(f"方位 {az:.0f}° 俯角 {pitch:.0f}°：{why[f'{az:.0f}/{pitch:.0f}']}")
            if plan is not None:
                break
        if plan is None:
            raise RuntimeError("没有可行的抓取方向")
        meet_r = (T_rl @ [*plan["meet"]["axis_left"], plan["meet"]["rim_cw_left"], 1.0])[:3]
        plan["meet"].update(axis_right=[float(meet_r[0]), float(meet_r[1])], rim_cw_right=float(meet_r[2]))
        record["plan"], record["rejected"] = plan, why
        log(f"方案：方位 {plan['az']:.0f}° 俯角 {plan['pitch']:.0f}°，J5 {[round(j[4]) for j in plan['joints'].values()]}，交汇点（右基座）轴 ({meet_r[0]:.1f}, {meet_r[1]:.1f})，杯口 cw {meet_r[2]:.1f}")
        for k, v in plan["poses"].items():
            log(f"  {k:6s} 法兰 {v}")
        top = cv2.imread(str(out / "top.png")) if (out / "top.png").exists() else None
        if top is None and args.locate:
            top = cv2.imread(str(args.locate.parent.parent / "top.png"))
        if top is not None:
            draw_plan(top, plan, scene, T_rl, out / "plan.jpg")
        save()
        if args.preflight:
            result, code = "预检完成（未动）", 0
            return code
        result = execute(arm, plan, scene, args, record, save)
        code = 0
        return code
    except Exception as error:  # noqa: BLE001
        result = f"中止：{type(error).__name__}: {error}"
        log(f"已中止，机械臂停在当前位置：{error}")
        try:
            if arm.session_open:
                arm.stop()
        except Exception:  # noqa: BLE001
            pass
        return code
    finally:
        arm.close()          # disables if enabled and releases the device lease (11-25 18:01: disable() kept it)
        record["result"] = result
        save()
        log(f"结果：{result}；记录 {out}")


JOINT_SPEED_PERCENT = 50   # JointMovJ ratio, as run_handoff / run_pour
# The J6 turns that tip the beaker past the lip (45 -> 60 -> 110 deg) run faster (Kunyu 12-02: a slow
# pour runs down the outside of the beaker): global SpeedFactor / SpeedJ for those turns only.
POUR_FAST_FACTOR = 30
POUR_FAST_JOINT = 80
POUR_FAST_FROM = 85.0     # 60 -> 85 at the normal speed (beaker still full), 85 -> 110 fast (Kunyu 12-02 18:47)
PIVOT_STEP_DEG = 3.0      # spout-pivot tilt sampling
PIVOT_ABOVE = 60.0        # spout over its pour point while pivoting 45 -> 60 (20 hits the target rim, 19:06 preflight;
                          # 40 left 295/300 colliding after the beaker was re-centred, 19:34)


class Mover:
    def __init__(self, arm, record, save, speed):
        self.arm, self.record, self.save = arm, record, save
        arm.open_session(home=False)
        # same speeds as the bottle pour (run_pour: SpeedFactor/SpeedL/AccL 16 %, SpeedJ/AccJ 50 %);
        # at 10 % with SpeedJ left at the controller's old value every move crawled (12-01)
        from task_skills.chemistry.driver import _reply_status
        arm.driver._configure_speed(arm.rig, int(speed), linear=False)
        arm.driver._configure_speed(arm.rig, int(speed), linear=True)
        for name in ("SpeedJ", "AccJ"):
            if _reply_status(getattr(arm.rig.dashboard, name)(JOINT_SPEED_PERCENT)) != 0:
                raise RuntimeError(f"{name} 未被控制器确认")
        arm.speed = int(speed)

    def straight(self, xyz, rpy, joints, label):
        here = self.arm.read()["pose"]
        dist = math.dist(here[:3], [float(v) for v in xyz])
        # a long carry at 10 % overran the default 30 s (12-01 16:31, 450 mm): allow ~8 mm/s
        timeout = min(240.0, max(30.0, dist / 8.0 + 15.0))
        self.arm.move(list(map(float, xyz)), list(map(float, rpy)), list(joints))
        self.arm.wait(list(map(float, xyz)), list(map(float, rpy)), list(joints), lambda: False, timeout_s=timeout)
        st = self.arm.settle()
        err = max(abs(st["pose"][i] - xyz[i]) for i in range(3))
        self.record["steps"].append({"step": label, "target": list(map(float, xyz)), "measured": st["pose"],
                                     "err_mm": round(err, 2), "t": time.time()})
        self.save()
        log(f"{label}：到达 {np.round(xyz, 1).tolist()}（偏差 {err:.2f} mm）")
        if err > 3.0:
            raise RuntimeError(f"{label} 实测偏差 {err:.1f} mm")

    def joint(self, xyz, rpy, joints, label):
        self.arm.move_joint(list(map(float, xyz)), list(map(float, rpy)), list(joints))
        # a 130 deg base turn at 10 % takes well over the 30 s default (11-25 17:59)
        self.arm.wait(list(map(float, xyz)), list(map(float, rpy)), list(joints), lambda: False, timeout_s=240.0)
        st = self.arm.settle()
        self.record["steps"].append({"step": label, "joints": joints, "measured": st["pose"], "t": time.time()})
        self.save()
        log(f"{label}：到达 {np.round(st['pose'][:3], 1).tolist()}")

    before_grip = None

    def path(self, samples, label):
        """Spout pivot: the checked joint samples queued as one blended JointMovJ path (CP), one wait."""
        from task_skills.chemistry.driver import _reply_status
        if _reply_status(self.arm.rig.dashboard.CP(80)) != 0:
            raise RuntimeError("CP 设置未被控制器确认")
        try:
            for smp in samples:
                self.arm.move_joint(list(map(float, smp["xyz"])), list(map(float, smp["rpy"])), list(smp["joints"]))
            last = samples[-1]
            self.arm.wait(list(map(float, last["xyz"])), list(map(float, last["rpy"])), list(last["joints"]),
                          lambda: False, timeout_s=60.0 + 3.0 * len(samples))
        finally:
            _reply_status(self.arm.rig.dashboard.CP(0))
        st = self.arm.settle()
        err = max(abs(st["pose"][i] - float(samples[-1]["xyz"][i])) for i in range(3))
        self.record["steps"].append({"step": label, "samples": len(samples), "target": samples[-1]["xyz"],
                                     "measured": st["pose"], "err_mm": round(err, 2), "t": time.time()})
        self.save()
        log(f"{label}：{len(samples)} 个点连续，到达 {np.round(st['pose'][:3], 1).tolist()}（偏差 {err:.2f} mm）")
        if err > 3.0:
            raise RuntimeError(f"{label} 实测偏差 {err:.1f} mm")

    def fast_joints(self, on: bool) -> None:
        from task_skills.chemistry.driver import _reply_status
        values = ((("SpeedFactor", POUR_FAST_FACTOR), ("SpeedJ", POUR_FAST_JOINT), ("AccJ", POUR_FAST_JOINT)) if on
                  else (("SpeedFactor", int(self.arm.speed)), ("SpeedJ", JOINT_SPEED_PERCENT), ("AccJ", JOINT_SPEED_PERCENT)))
        for name, value in values:
            if _reply_status(getattr(self.arm.rig.dashboard, name)(value)) != 0:
                raise RuntimeError(f"{name} 未被控制器确认")

    def grip(self, code, speed, label):
        if self.before_grip is not None:
            self.before_grip()
        fb = self.arm.grip_to(int(code), speed)
        self.record["steps"].append({"step": "gripper", "label": label, **fb})
        self.save()
        log(f"夹爪{label}：{fb.get('start')} -> {fb.get('final')}（目标 {code}）")
        return fb


class NotHeld(RuntimeError):
    pass


def close_on_beaker(m, diameter: float, record) -> float:
    """Close on the beaker with the target ``diameter - SQUEEZE_MM`` and require the jaws to be stopped
    by the glass (GRIP_BLOCKED_MIN codes short of the target). Raises NotHeld with the jaws still closed."""
    target = int(max(0, round((float(diameter) - SQUEEZE_MM) / MM_PER_CODE)))
    fb = m.grip(target, 3, f"合爪（烧杯外径按 {diameter:.0f} mm）")
    final = fb.get("final")
    final_mm = (final or 0) * MM_PER_CODE
    record["grip"] = {"target_code": target, "final_code": final, "final_mm": round(final_mm, 1),
                      "short_of_target": None if final is None else final - target}
    if final is None or final_mm < HELD_MIN_MM:
        raise NotHeld(f"合爪到 {final_mm:.0f} mm，没夹到烧杯")
    if final - target < GRIP_BLOCKED_MIN:
        raise NotHeld(f"夹爪合到目标 {target}（停在 {final}）没被杯身挡住 = 没夹紧")
    return final_mm


def execute(arm, plan, scene, args, record, save) -> str:
    order = ["stage", "pre", "grasp", "lift", "meet"]
    stop_at = order.index(args.until)
    P, J, rpy = plan["poses"], plan["joints"], plan["rpy"]
    m = Mover(arm, record, save, args.speed)
    if m.arm.gripper_position() < GRIP_OPEN - 5:
        m.grip(GRIP_OPEN, 10, "张开")
    m.joint(P["stage"], rpy, J["stage"], "关节运动到转姿态位（工具水平）")
    if stop_at == 0:
        return "到转姿态位"
    m.straight(P["pre"], rpy, J["pre"], "竖直下降到预抓位")
    if stop_at == 1:
        return "到预抓位（离烧杯 70 mm，未接触）"
    m.straight(P["grasp"], rpy, J["grasp"], "水平伸入到抓取位")
    try:
        final_mm = close_on_beaker(m, args.beaker_diameter, record)
    except NotHeld as error:
        m.grip(GRIP_OPEN, 10, "张开（没夹紧）")
        m.straight(P["pre"], rpy, J["pre"], "退回预抓位")
        raise RuntimeError(f"{error}；已张开退回预抓位") from None
    if stop_at == 2:
        return f"已夹住（夹爪停在 {final_mm:.0f} mm），未举起"
    m.straight(P["lift"], rpy, J["lift"], f"竖直举起 {LIFT:.0f} mm")
    if stop_at == 3:
        return "已举起"
    m.straight(P["carry"], rpy, J["carry"], "水平平移到交汇点上方")
    m.straight(P["meet"], rpy, J["meet"], "下降到交汇点")
    return "烧杯在交汇点"


POUR_STAGES = ("stage", "pre", "grasp", "hop", "lift", "over", "tilt", "down", "pour")
POUR_LABELS = {"stage": "关节运动到转姿态位（工具水平）", "pre": "竖直下降到预抓位", "grasp": "水平伸入到抓取位",
               "hop": f"先竖直提起 {LIFT_CHECK:.0f} mm（停下拍照看杯口是否水平）",
               "lift": f"继续竖直举到 {LIFT:.0f} mm", "rise": "继续竖直升到搬运高度",
               "over": "水平平移到目标烧杯上方（直立）", "tilt": f"高位预倾 {PRE_TILT:.0f}°（转 J6）",
               "down": "保持预倾，竖直下降", "flow": f"绕杯嘴转到 {FLOW_FROM:.0f}°（杯嘴在倒液点上方 {POUR_SPLIT_ABOVE:.0f} mm）",
               "low": f"保持 {FLOW_FROM:.0f}°，降到倾倒高度",
               "pour_mid": f"绕杯嘴先慢倒到 {POUR_FAST_FROM:.0f}°（杯嘴同时降到倒液点）", "pour": f"绕杯嘴再快倒到 {POUR_MAX:.0f}°"}


def snap(out: Path, tag: str, front: bool = True) -> None:
    """Top, left wrist and front views for checking the jaws against the beaker. Never stops the run.
    ``front=False`` skips the C920, whose V4L2 select() times out for up to 60 s while a D405 streams."""
    from chem_demo.cameras import grab_c920, grab_realsense
    from chem_demo.wrist_runtime import camera_serial
    from chem_demo.run_dropper import grab_top
    views = [("top", grab_top),
             ("lwrist", lambda: grab_realsense(camera_serial("left_wrist"), width=848, height=480)[0])]
    if front:
        views.append(("front", grab_c920))
    for name, grab in views:
        try:
            cv2.imwrite(str(out / f"{tag}_{name}.jpg"), grab())
        except Exception as error:  # noqa: BLE001
            log(f"  {tag} {name} 取图失败：{str(error)[:80]}")


def execute_pour(arm, plan, scene, args, record, save, photo_joints, out: Path) -> str:
    """Forward through the checked waypoints up to ``--until``, then back through the same waypoints
    (same move types), beaker onto its pan, arm to the photo pose. A fault stops where it happened:
    no automatic unwinding after an exception."""
    from chem_demo.stations import photo_pose
    W = plan["waypoints"]
    names = [w["name"] for w in W]
    last = names.index(args.until)
    m = Mover(arm, record, save, args.speed)
    # --fast (run_full_flow): check photos in a background thread, top + wrist only, no pause at the hop;
    # 12-02 16:01 the blocking photos held the arm 50 s at the hop and 35 s at the pour
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=1) if getattr(args, "fast", False) else None
    pending = []

    def shoot(tag):
        if pool is None:
            snap(out, tag)
        elif tag != "grasp_open":           # right before closing: no camera traffic then (below)
            pending.append(pool.submit(snap, out, tag, False))

    def quiet():
        """No camera streaming while the gripper is commanded: the D405s and the gripper FTDIs share
        one USB hub, and 12-02 16:43 a wrist photo started at the grasp made the left gripper's
        ReadPos fail (comm_result -6) right as it was to close (also 16:30, torque-mode at start)."""
        for f in pending:
            f.result()
        pending.clear()

    m.before_grip = quiet
    if plan.get("via_first"):
        v = plan["via_first"]
        m.straight(list(v["xyz"]), list(v["rpy"]), list(v["joints"]),
                   f"从瓶子上方朝拍照位直线退 {v['frac']:.0%}（不回拍照位）")
    elif plan.get("back_to_photo_first"):
        # the way the handoff reset always brings the left back from above the bottle
        xyz = [float(v) for v in m.arm.forward(photo_joints)["xyz"]]
        _, prpy = photo_pose("left")
        m.straight(xyz, list(prpy), list(photo_joints), "从瓶子上方直线回拍照位")

    def go(w, label):
        if w["move"] == "pivot":
            m.path(w["samples"], label)
        elif w["move"] == "joint":
            m.joint(w["xyz"], w["rpy"], w["joints"], label)
        else:
            m.straight(w["xyz"], w["rpy"], w["joints"], label)

    try:
        return _pour_waypoints(m, W, names, last, args, record, photo_joints, shoot, go, pool is not None)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)     # cameras free before the next stage


def _pour_waypoints(m, W, names, last, args, record, photo_joints, shoot, go, fast) -> str:
    if m.arm.gripper_position() < GRIP_OPEN - 5:
        m.grip(GRIP_OPEN, 10, "张开")
    holding = False
    for k, w in enumerate(W[:last + 1]):
        if w["name"] == "pour":           # only the end of the tilt fast (front slow, Kunyu 12-02)
            m.fast_joints(True)
            try:
                go(w, POUR_LABELS[w["name"]] + f"（提速 {POUR_FAST_FACTOR}%/{POUR_FAST_JOINT}%）")
            finally:
                m.fast_joints(False)
            continue
        go(w, POUR_LABELS[w["name"]])
        if w["name"] == "grasp":
            shoot("grasp_open")
            if args.look_only:
                log("--look-only：张开状态拍照后不合爪，原路退出")
                last = k
                break
            # the jaw target comes from the known beaker size, not the top camera's estimate: 12-01 18:30
            # it read 59.5 mm, the jaws stopped exactly at that target (152), barely squeezed, and the
            # lifted beaker hung tilted
            try:
                close_on_beaker(m, args.beaker_diameter, record)
            except NotHeld as error:
                shoot("grasp_notheld")
                m.grip(GRIP_OPEN, 10, "张开（没夹紧）")
                pre = W[names.index("pre")]
                m.straight(pre["xyz"], pre["rpy"], pre["joints"], "水平退回预抓位")
                raise RuntimeError(f"{error}；已张开退回预抓位（--recover 回拍照位）") from None
            holding = True
            shoot("grasp_closed")
        if w["name"] == "hop":
            if not fast:
                time.sleep(LIFT_CHECK_PAUSE_S)
            shoot("at_hop")
    if W[last]["name"] not in ("stage", "pre", "grasp", "hop"):
        shoot(f"at_{W[last]['name']}")
    if W[last]["name"] == "pour":
        log(f"倾倒中，停留 {args.dwell:.0f} s")
        time.sleep(args.dwell)
    result = f"走到 {W[last]['name']}"
    if args.stay:
        log("--stay：停在这里，不退回（之后用 --nudge 微调或 --recover 退回）")
        return result + "，停住"
    unwind(m, W, last, holding, photo_joints)
    return result + "，已原路放回"


VIA_FRACTIONS = (0.35, 0.6)


def via_candidates(arm, state: dict, photo_joints, fractions=VIA_FRACTIONS):
    """Points part way along the straight line from the current pose to the photo pose (the path the
    fallback already drives), with the current orientation when it matches the photo pose's; each with
    the controller IK seeded from the current joints. Yields (fraction, {xyz, rpy, joints})."""
    from chem_demo.handoff_plan import _rot
    # The photo pose's orientation from its joints: poses.json stores the left rpy as (180, 0, 90) while the
    # arm reads (180, 0, -90) there (12-04 00:11: that 180 deg "turn" suppressed every via point).
    photo = arm.forward(photo_joints)
    pose = [float(v) for v in state["pose"]]
    R0, R1 = _rot(pose[3:]), _rot([float(v) for v in photo["rpy"]])
    turn = math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(R0.T @ R1)) - 1.0) / 2.0))))
    if turn > 3.0:
        return            # the line would also turn the tool: only the full move to the photo pose
    end = np.asarray(photo["xyz"], float)
    start = np.asarray(pose[:3], float)
    for frac in fractions:
        xyz = (start + (end - start) * frac).tolist()
        try:
            joints = arm.plan(xyz, pose[3:], state["joints"])
        except Exception:  # noqa: BLE001 - no IK here: try the next point
            continue
        yield frac, {"xyz": [round(v, 2) for v in xyz], "rpy": pose[3:], "joints": [float(j) for j in joints]}


def photo_target(run: dict | None):
    """Where the photo joints really put the flange: the arm's own pose read at the start of a run that
    began at the photo pose. The nominal poses.json pose is 0.6 mm off in Z (300.2,-160.3,534.4 vs
    300,-160,535), more than the 0.5 mm arrival tolerance, so every return used to wait out the 240 s
    timeout and end with StopScript (12-01 22:xx, 12-02 14:36)."""
    from chem_demo.stations import near_photo, photo_pose
    xyz, rpy = photo_pose("left")
    pose = (((run or {}).get("states") or {}).get("left") or {}).get("pose")
    if pose and near_photo("left", pose):
        xyz = [float(v) for v in pose[:3]]
    return xyz, rpy


def unwind(m, W, last: int, holding: bool, photo_joints, photo_run: dict | None = None) -> None:
    """Back through the waypoints from index ``last``: leaving waypoint k towards k-1 uses k's own move
    type (a J6 turn back is a joint move); open at the grasp before backing out to 'pre'."""
    from chem_demo.stations import photo_pose
    for k in range(last, 0, -1):
        prev = W[k - 1]
        if prev["name"] == "pre" and holding:
            m.grip(GRIP_OPEN, 3, "松开烧杯")
            holding = False
        if W[k]["move"] == "pivot":
            back = [*reversed(W[k]["samples"][:-1]), {"xyz": prev["xyz"], "rpy": prev["rpy"], "joints": prev["joints"]}]
            m.path(back, f"绕杯嘴转回 {prev['name']}")
        elif W[k]["move"] == "joint":
            m.joint(prev["xyz"], prev["rpy"], prev["joints"], f"回到 {prev['name']}")
        else:
            m.straight(prev["xyz"], prev["rpy"], prev["joints"], f"回到 {prev['name']}")
    xyz, prpy = photo_target(photo_run if photo_run is not None else m.record)
    try:
        # exactly where these joints put the flange (the arrival test is 0.5 mm; after --resume the
        # start pose is not the photo pose, so photo_target would fall back to the nominal 535)
        xyz = [float(v) for v in m.arm.forward(photo_joints)["xyz"]]
    except Exception as error:  # noqa: BLE001
        log(f"拍照位正解失败，用记录值：{str(error)[:60]}")
    m.joint(xyz, prpy, photo_joints, "关节运动回拍照位")
    log("烧杯已放回天平，左臂回拍照位")


def nudge(arm, states, record, save, args, out: Path) -> str:
    """Teaching aid: move the left flange straight up/down by ``args.nudge`` mm, orientation kept,
    jaws must be open. Each call enables, moves, disables (brakes hold)."""
    dz = float(args.nudge)
    if abs(dz) > 10.0:
        raise RuntimeError("--nudge 单次不超过 10 mm")
    pose = [float(v) for v in states["left"]["pose"]]
    target = [pose[0], pose[1], pose[2] + dz]
    rpy = pose[3:]
    joints = arm.plan(target, rpy, [float(v) for v in states["left"]["joints"]])
    m = Mover(arm, record, save, args.speed)
    if m.arm.gripper_position() < GRIP_OPEN - 20:
        raise RuntimeError("夹爪不是张开的，不微调")
    m.straight(target, rpy, joints, f"竖直移动 {dz:+.0f} mm")
    snap(out, "nudge")
    st = m.arm.read()
    record["nudge_pose"] = st["pose"]
    log(f"现在法兰 {[round(v, 2) for v in st['pose']]}")
    return f"竖直移动 {dz:+.0f} mm"


def grip_test(arm, states, record, save, args, out: Path) -> str:
    """Teaching aid: at the current pose (jaws open around the beaker) close, lift straight up
    ``LIFT`` mm, hold, set it back down, open. Leaves the arm where it started."""
    pose = [float(v) for v in states["left"]["pose"]]
    joints0 = [float(v) for v in states["left"]["joints"]]
    rpy = pose[3:]
    up = [pose[0], pose[1], pose[2] + LIFT]
    j_up = arm.plan(up, rpy, joints0)
    m = Mover(arm, record, save, args.speed)
    if m.arm.gripper_position() < GRIP_OPEN - 20:
        raise RuntimeError("夹爪不是张开的，不试夹")
    try:
        final_mm = close_on_beaker(m, args.beaker_diameter, record)
    except NotHeld as error:
        snap(out, "closed")
        m.grip(GRIP_OPEN, 10, "张开（没夹紧）")
        raise RuntimeError(f"{error}；已张开，不提起") from None
    snap(out, "closed")
    m.straight(up, rpy, j_up, f"竖直提起 {LIFT:.0f} mm")
    time.sleep(3.0)
    snap(out, "lifted")
    m.straight(pose[:3], rpy, joints0, "放回原高度")
    m.grip(GRIP_OPEN, 3, "松开")
    return f"试夹：夹爪停在 {final_mm:.0f} mm，已提起 {LIFT:.0f} mm 并放回"


def recover_pour(arm, states, record, save, args) -> str:
    """After a stopped --pour run: find the waypoint the left arm is at and go back the planned way."""
    runs = sorted(DATA.glob("pour-live-*/beaker_run.json"), key=lambda q: q.stat().st_mtime)
    if not runs:
        raise RuntimeError("找不到倒液运行记录")
    run = json.loads(runs[-1].read_text(encoding="utf-8"))
    W = run["plan"]["waypoints"]
    here = [float(v) for v in states["left"]["joints"]]
    pose = [float(v) for v in states["left"]["pose"]]
    dist = [max(abs(math.remainder(here[i] - w["joints"][i], 360.0)) for i in range(6)) for w in W]
    k = int(np.argmin(dist))
    record["from_run"], record["plan"] = str(runs[-1]), run["plan"]
    m = Mover(arm, record, save, args.speed)
    if dist[k] > 1.0:
        # after --nudge: straight above/below a waypoint with the same orientation -> straight back to it
        near = None
        for i, w in enumerate(W):
            same_xy = math.hypot(pose[0] - w["xyz"][0], pose[1] - w["xyz"][1]) < 1.0
            same_rpy = max(abs(math.remainder(pose[3 + j] - w["rpy"][j], 360.0)) for j in range(3)) < 0.5
            if same_xy and same_rpy and abs(pose[2] - w["xyz"][2]) <= 80.0:
                near = i
                break
        seg = None
        if near is None:
            # stopped part-way along a planned straight leg (same orientation, on the line): back along it
            for i in range(1, len(W)):
                if W[i]["move"] != "line":
                    continue
                a0, b0 = np.asarray(W[i - 1]["xyz"], float), np.asarray(W[i]["xyz"], float)
                same_rpy = max(abs(math.remainder(pose[3 + j] - W[i]["rpy"][j], 360.0)) for j in range(3)) < 0.5
                ab = b0 - a0
                t = float(np.clip(np.dot(np.asarray(pose[:3]) - a0, ab) / max(np.dot(ab, ab), 1e-9), 0.0, 1.0))
                off = float(np.linalg.norm(a0 + t * ab - np.asarray(pose[:3])))
                if same_rpy and off < 3.0:
                    seg = i
                    break
        if near is None and seg is not None:
            k = seg - 1
            log(f"左臂停在 {W[k]['name']} → {W[seg]['name']} 的直线上，沿原线退回 {W[k]['name']}")
            m.straight(W[k]["xyz"], W[k]["rpy"], W[k]["joints"], f"沿原线退回 {W[k]['name']}")
        elif near is None:
            raise RuntimeError(f"左臂不在上次规划的任何航点（最近 {W[k]['name']} 关节差 {dist[k]:.1f}°）")
        else:
            k = near
            if m.arm.gripper_position() < GRIP_OPEN - 20:
                raise RuntimeError("夹爪不是张开的，不自动竖直移动，请现场处理")
            if pose[2] > W[k]["xyz"][2] and k > 0:
                # above the waypoint (e.g. lifted off the pan after --nudge): never go back down to it;
                # straight to the previous waypoint instead (for the grasp that is 'pre': back and up)
                k -= 1
                m.straight(W[k]["xyz"], W[k]["rpy"], W[k]["joints"], f"从上方直接退到 {W[k]['name']}")
            else:
                m.straight(W[k]["xyz"], W[k]["rpy"], W[k]["joints"], f"竖直回到 {W[k]['name']}")
    names = [w["name"] for w in W]
    holding = k >= names.index("grasp") and m.arm.gripper_position() < GRIP_OPEN - 20
    log(f"左臂在 {W[k]['name']}（{runs[-1].parent.name}），夹爪 {m.arm.gripper_position()}，"
        f"{'手里有烧杯' if holding else '手里没东西'}，原路返回")
    unwind(m, W, k, holding, run["photo_joints"], photo_run=run)
    return f"从 {W[k]['name']} 原路返回拍照位"


def put_back(arm, states, out, record, save, args) -> str:
    """Reverse of the newest live run from wherever it ended (meet / lift / grasp)."""
    path = newest_run()
    if path is None:
        raise RuntimeError("找不到上次抓烧杯的记录")
    run = json.loads(path.read_text(encoding="utf-8"))
    plan = run["plan"]
    P, J, rpy = plan["poses"], plan["joints"], plan["rpy"]
    here = [float(v) for v in states["left"]["pose"]]
    at = min(P, key=lambda k: math.dist(here[:3], P[k]))
    if math.dist(here[:3], P[at]) > 3.0:
        raise RuntimeError(f"左臂不在上次规划的任何位置（最近 {at} 差 {math.dist(here[:3], P[at]):.1f} mm）")
    record["from_run"], record["plan"] = str(path), plan
    log(f"从 {at} 位放回（{path.parent.name}）")
    m = Mover(arm, record, save, args.speed)
    seq = {"meet": ["carry", "lift", "grasp"], "carry": ["lift", "grasp"], "lift": ["grasp"], "grasp": [],
           "pre": None, "stage": None}[at]
    if seq is not None:
        for k in seq:
            m.straight(P[k], rpy, J[k], f"回到 {k}")
        m.grip(GRIP_OPEN, 3, "松开烧杯")
        m.straight(P["pre"], rpy, J["pre"], "水平退出到预抓位")
    m.straight(P["stage"], rpy, J["stage"], "竖直升到转姿态位")
    from chem_demo.stations import photo_pose
    xyz, prpy = photo_target(run)
    start = run.get("photo_joints") or run["states"]["left"]["joints"]
    m.joint(xyz, prpy, start, "关节运动回拍照位")
    return "烧杯已放回天平，左臂回拍照位"


if __name__ == "__main__":
    raise SystemExit(main())
