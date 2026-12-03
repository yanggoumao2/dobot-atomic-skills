"""The whole chemistry demo in one command, stage after stage without stopping in between:

  1. bottle   left arm picks the bottle, hands it to the right arm, the right pours into the left-balance
              beaker, the bottle goes back where it stood          (chem_demo.run_handoff --then-pour)
  2. beaker   left arm takes the left-balance beaker at the taught grasp and pours it into the target
              beaker, then puts it back on the pan                  (chem_demo.run_beaker_lift --pour)
  3. titrate  right arm takes the dropper, draws liquid and drips 5 drops into the target beaker,
              puts the dropper back                                 (chem_demo.run_dropper --titrate)
  4. stir     right arm takes the glass rod (blue connector up, in its own tube on the rack) the same
              way, stirs in the target beaker, puts it back         (chem_demo.run_dropper --stir)

Each stage still runs its own checks, planning and arrival tests; this only removes the dead time
between them (12-02 the three separate commands took ~8 min with pauses; Kunyu: "要连贯"):
  * both arms stay ENABLED from the first stage to the end (CHEM_FLOW_KEEP_ENABLED); the flow disables
    them once, at the end or as soon as a stage fails;
  * after setting the bottle down the left arm does not go back to the photo pose: the beaker stage
    starts right there (run_beaker_lift --resume; that joint move is checked against the bottle too);
  * one command; each stage runs in its own child process (serial ports and device leases are
    released for sure) and starts as soon as the previous one has both arms at the photo pose;
  * the beaker stage's top-camera localisation (balances, beakers, rack) is taken from the starting
    photo and segmented in the background while the bottle stage moves (the beaker stage does not use
    the bottle's position);
  * the beaker stage runs with --fast: check photos in the background, no pause after the 20 mm lift.

    PYTHONPATH=. .venv-perception/bin/python -X utf8 -m chem_demo.run_full_flow --preflight
    PYTHONPATH=. .venv-perception/bin/python -X utf8 -m chem_demo.run_full_flow --live
    ... --live --from beaker        (start at stage 2, e.g. after a stop in stage 2)

--live implies the operator has checked that the bottle's lift/handoff path is clear (run_handoff
--path-clear). Any stage that fails stops the flow where it is; the remaining stages are not run.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Sequence

from chem_demo.wrist_runtime import PERCEPTION_PYTHON, ROOT

DATA = ROOT / "calibration-data" / "chem-demo" / "full-flow"
STAGES = ("bottle", "beaker", "titrate", "stir")
LABELS = {"bottle": "① 瓶子交接倒液", "beaker": "② 烧杯倒液", "titrate": "③ 滴定", "stir": "④ 玻璃棒搅拌"}


def log(text: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {text}", flush=True)


def stage_argv(stage: str, args, live: bool, locate: Path | None, after_bottle: bool = False,
               scene: dict | None = None) -> list[str]:
    """``scene``: what the cameras saw at the start (rack items from the top RGB-D frame, the target
    beaker from the segmentation). No object position is stored in this file (Kunyu 12-02)."""
    scene = scene or {}
    if stage == "bottle":
        a = ["--live", "--path-clear", "--then-pour"] if live else ["--preflight"]
        if live and args.record:
            a.append("--no-front")        # the flow's recorder owns the C920
        return a + ["--workspace-margin", str(args.workspace_margin)]
    if stage == "beaker":
        a = ["--live", "--pour", "--fast"] if live else ["--preflight", "--pour"]
        a += ["--aim-shift", str(args.beaker_aim_shift[0]), str(args.beaker_aim_shift[1])]
        if scene.get("beaker"):   # the target beaker as seen now (12-02 21:38: stored target 21 mm off)
            a += ["--target-xy", f"{scene['beaker']['xy'][0]:.1f}", f"{scene['beaker']['xy'][1]:.1f}",
                  "--target-rim", f"{scene['beaker']['rim']:.1f}"]
        if live and after_bottle:
            a.append("--resume")            # the left arm is still above the bottle it just set down
        return a + (["--locate", str(locate)] if locate is not None else [])
    beaker = scene.get("beaker")
    target = [] if beaker is None else ["--beaker-xy", f"{beaker['xy'][0]:.1f}", f"{beaker['xy'][1]:.1f}",
                                        "--beaker-rim", f"{beaker['rim']:.1f}", "--beaker-radius", f"{beaker['radius']:.1f}"]
    if scene.get("rack_zone_file"):
        target += ["--rack-zone", str(scene["rack_zone_file"])]
    if stage == "stir":
        rod = scene["rod"]
        return ["--live" if live else "--preflight", "--stir", "--allow-no-ref", "--tol", "3", "--max-iter", "6",
                "--bulb-xy", f"{rod['xy'][0]:.1f}", f"{rod['xy'][1]:.1f}", "--bulb-top", f"{rod['top']:.1f}",
                "--stir-laps", str(args.stir_laps), "--stir-radius", str(args.stir_radius),
                "--carry-clear", str(args.rod_carry_clear), "--grip-depth", str(args.rod_grip_depth), *target]
    # no --allow-no-ref: without the centring reference Kunyu confirmed, the dropper is not grasped blind
    # (12-02 20:18 it was lifted pinched at the pad edge); --centre-tol 4: 12-02 22:12 three touches at
    # -3.2..-3.8 mm were refused at 3 mm, Kunyu: that is acceptable, no need to be that strict
    a = ["--live" if live else "--preflight", "--titrate", "--centre-tol", "4", "--tol", "3", "--max-iter", "6",
         "--bulb-xy", f"{scene['dropper']['xy'][0]:.1f}", f"{scene['dropper']['xy'][1]:.1f}",
         "--bulb-top", f"{scene['dropper']['top']:.1f}",
         "--suck-code", str(args.suck_code), "--suck-wait", str(args.suck_wait), *target]
    return a


MODULES = {"bottle": "chem_demo.run_handoff", "beaker": "chem_demo.run_beaker_lift",
           "titrate": "chem_demo.run_dropper", "stir": "chem_demo.run_dropper"}


def run_stage(stage: str, argv: list[str], env_extra: dict[str, str] | None = None) -> int:
    """Each stage in its own process, exactly as when run by hand. 12-02 16:30 calling the stages'
    main() one after another in this process failed at the start of the beaker stage with "Failed to
    set torque mode for Feetech with ID 22": the left gripper's serial port from the bottle stage was
    not fully released. A process exit releases ports, camera handles and device leases for sure."""
    env = {**os.environ, "PYTHONPATH": str(ROOT), **(env_extra or {})}
    proc = subprocess.run([sys.executable, "-X", "utf8", "-u", "-m", MODULES[stage], *argv], cwd=str(ROOT), env=env)
    return proc.returncode


def arms_ready(left_anywhere: bool = False, right_anywhere: bool = False) -> str | None:
    """Both arms idle at the photo pose (what every stage expects at its start). ``left_anywhere``:
    the beaker stage straight after the bottle stage starts the left from where it set the bottle down."""
    from chem_demo.bottle_observation import read_passive_robot_state
    from chem_demo.stations import near_photo
    from task_skills.run_cartesian_jog import DEFAULT_PROFILE
    profile = json.loads(DEFAULT_PROFILE.read_text(encoding="utf-8"))
    for arm in ("left", "right"):
        s = read_passive_robot_state(profile["arms"][arm]["ip"])
        anywhere = (arm == "left" and left_anywhere) or (arm == "right" and right_anywhere)
        if not anywhere and not near_photo(arm, s["pose"]):
            return f"{arm} 臂不在拍照位（{[round(v, 1) for v in s['pose'][:3]]}）"
        if s["mode"] not in (4, 5):
            return f"{arm} 臂状态 {s['mode']}（应为 4 下使能或 5 空闲）"
    return None


def disable_both() -> None:
    """End of the flow (or a failed stage): disable whichever arm is still enabled. Brakes hold."""
    from task_skills.run_cartesian_jog import DEFAULT_PROFILE
    from chem_demo.run_neck_pick import NeckArm
    profile = json.loads(DEFAULT_PROFILE.read_text(encoding="utf-8"))
    for name in ("left", "right"):
        arm = NeckArm(profile, name, 10, log=log)
        try:
            if arm.read()["mode"] in (5, 7):
                log(f"{name}: {arm.disable()}")
        except Exception as error:  # noqa: BLE001
            log(f"{name} 下使能失败，请在示教器上手动下使能：{type(error).__name__}: {error}")
        finally:
            arm.driver.close()


def frames_encoded(progress: Path) -> int:
    """Latest frame count ffmpeg wrote to its -progress file (0 when none yet)."""
    try:
        counts = [line.split("=", 1)[1] for line in progress.read_text(encoding="utf-8", errors="replace").splitlines()
                  if line.startswith("frame=")]
        return int(counts[-1]) if counts else 0
    except (OSError, ValueError):
        return 0


def recording_started(recorder, wait_s: float = 25.0) -> bool:
    """ffmpeg still running and already encoding camera frames. Not the file size: it grows in 4 MB
    blocks (0 bytes for ~10 s of a good 720p recording). 12-02 20:11 a recorder that had opened the
    camera but got no frames held the C920 for the whole flow."""
    progress = recorder[1].with_suffix(".progress")
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if recorder[0].poll() is not None:
            return False
        if frames_encoded(progress) > 0:
            return True
        time.sleep(0.5)
    return False


def finish_recording(recorder, out: Path) -> None:
    """Stop the C920 recording and add a 3x copy (as run_handoff --record did)."""
    from chem_demo.run_handoff import _stop_recording, ffmpeg_exe
    _stop_recording(recorder[0])
    video = recorder[1]
    log(f"录像：{video}")
    try:
        mp4 = out / "flow_front.mp4"
        subprocess.run([ffmpeg_exe() or "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video),
                        "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", "-an", str(mp4)], check=True, timeout=900)
        fast = out / "flow_front_3x.mp4"
        subprocess.run([ffmpeg_exe() or "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video),
                        "-filter:v", "setpts=PTS/3", "-an", "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p",
                        "-r", "30", str(fast)], check=True, timeout=900)
        log(f"录像 mp4：{mp4}；3 倍速：{fast}")
    except Exception as error:  # noqa: BLE001
        log(f"录像转码失败（原始录像仍在）：{error}")


def start_locate(out: Path) -> subprocess.Popen:
    """Top photo now (both arms at the photo pose), segmentation in a background process."""
    import cv2
    from chem_demo.run_dropper import grab_top
    out.mkdir(parents=True, exist_ok=True)
    top = out / "top.png"
    cv2.imwrite(str(top), grab_top())
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONPATH": str(ROOT)}
    return subprocess.Popen([str(PERCEPTION_PYTHON), "-X", "utf8", "-m", "chem_demo.locate", "--image", str(top),
                             "--out", str(out / "locate")], cwd=str(ROOT), env=env,
                            stdout=open(out / "locate.log", "w", encoding="utf-8"), stderr=subprocess.STDOUT)


def see_rack(args, out: Path, scene: dict) -> str | None:
    """Dropper bulb and rod connector from the top RGB-D frame now (arms at the photo pose). Manual
    --bulb-xy / --rod-xy only replace what the camera gives; nothing falls back to stored positions."""
    from chem_demo.run_dropper import detect_rack_items
    try:
        found = detect_rack_items(out)
    except Exception as error:  # noqa: BLE001
        found = {"ok": False, "reason": f"顶部相机取图失败：{error}"}
    if not found.get("ok") and found.get("rack_zone"):
        # 12-02 21:55: the rod connector read 158 mm and the bulb 155 (the top depth reads the thin rod
        # 25-45 mm low), so height could not tell them apart. Label the two blue tops seen now by the
        # wrist-measured positions of the last titration / stirring (each within ROD_SAME_MM, one-to-one).
        labelled = label_by_last_wrist([f for f in found.get("items", []) if "xy" in f])
        if labelled:
            found.update(ok=True, reason=None, **labelled)
            log("顶部高度分不出滴管和玻璃棒：按上次右腕测得的位置区分（各自 30 mm 内、一一对应）")
    if found.get("rack_zone"):
        scene["rack_zone_file"] = str(out / "rack_items.json")
        scene["top_depth_file"] = str(out / "top_depth.npy")
    for name in ("dropper", "rod"):
        item = found.get(name)
        if item:
            scene[name] = {"xy": [round(v, 1) for v in item["xy"]], "top": round(item["top_above_table"], 1),
                           "source": "top camera"}
    if "rod" in scene:
        # The top depth reads the thin rod connector ~30 mm low (168 vs 202, 12-02) and the preflight then
        # refuses ("rod too short"). Use the wrist-measured top of the last stirring run, but only when
        # that run grasped the rod within ROD_SAME_MM of where the top camera sees it now (same tube).
        last = last_rod_top(scene["rod"]["xy"])
        if last is not None:
            scene["rod"].update(top=last["top"], source=f"wrist {last['run']}")
    if args.bulb_xy is not None:
        scene["dropper"] = {**scene.get("dropper", {"top": None}), "xy": list(args.bulb_xy), "source": "manual"}
    if args.rod_xy is not None:
        scene["rod"] = {**scene.get("rod", {"top": None}), "xy": list(args.rod_xy), "source": "manual"}
    if args.rod_top is not None and "rod" in scene:
        scene["rod"]["top"] = float(args.rod_top)
    if not scene.get("rack_zone_file"):
        return f"顶部深度没量出试管架范围（{found.get('reason')}）"
    missing = [n for n in ("dropper", "rod") if n not in scene or scene[n].get("top") is None]
    if missing:
        return f"试管架上没认出{'、'.join({'dropper': '滴管', 'rod': '玻璃棒'}[m] for m in missing)}（{found.get('reason')}）"
    log(f"顶部识别：滴管 {scene['dropper']['xy']} 高 {scene['dropper']['top']} mm；"
        f"玻璃棒 {scene['rod']['xy']} 高 {scene['rod']['top']} mm（{out / 'top_rack_items.jpg'}）")
    return None


ROD_SAME_MM = 30.0


def _last_wrist_xy(pattern: str, max_age_h: float = 12.0):
    import time
    runs = sorted((ROOT / "calibration-data" / "chem-demo" / "dropper").glob(pattern),
                  key=lambda q: q.stat().st_mtime, reverse=True)
    for path in runs:
        if time.time() - path.stat().st_mtime > max_age_h * 3600:
            return None
        try:
            plan = json.loads(path.read_text(encoding="utf-8")).get("plan") or {}
        except (OSError, ValueError):
            continue
        if plan.get("bulb_xy"):
            return [float(v) for v in plan["bulb_xy"]]
    return None


def label_by_last_wrist(items: list) -> dict | None:
    """{'dropper': item, 'rod': item} when each blue top seen now is within ROD_SAME_MM of exactly one of
    the last wrist-measured dropper / rod positions; else None."""
    refs = {"dropper": _last_wrist_xy("live-lift-titrate-*/dropper_run.json"),
            "rod": _last_wrist_xy("live-lift-stir-*/dropper_run.json")}
    if None in refs.values() or len(items) < 2:
        return None
    dist = lambda a, b: ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
    out = {}
    for name, ref in refs.items():
        near = [f for f in items if dist(f["xy"], ref) <= ROD_SAME_MM]
        if len(near) != 1:
            return None
        out[name] = near[0]
    return out if out["dropper"] is not out["rod"] else None


def last_rod_top(xy, max_age_h: float = 12.0) -> dict | None:
    """Wrist-measured rod connector top of the newest live stirring run near ``xy`` (right base)."""
    import time
    runs = sorted((ROOT / "calibration-data" / "chem-demo" / "dropper").glob("live-lift-stir-*/dropper_run.json"),
                  key=lambda q: q.stat().st_mtime, reverse=True)
    for path in runs:
        if time.time() - path.stat().st_mtime > max_age_h * 3600:
            break
        try:
            plan = json.loads(path.read_text(encoding="utf-8")).get("plan") or {}
        except (OSError, ValueError):
            continue
        if plan.get("bulb_top_above_table") and plan.get("bulb_xy"):
            near = ((plan["bulb_xy"][0] - xy[0]) ** 2 + (plan["bulb_xy"][1] - xy[1]) ** 2) ** 0.5 <= ROD_SAME_MM
            return {"top": round(float(plan["bulb_top_above_table"]), 1), "run": path.parent.name} if near else None
    return None


def target_beaker(locate_json: Path | None, scene: dict) -> str | None:
    """The beaker on the table (segmentation 'centre_beaker') is where the dropper drips and the rod stirs."""
    from chem_demo.run_dropper import TABLE
    try:
        vessels = json.loads(Path(locate_json).read_text(encoding="utf-8"))["vessels"]
    except Exception as error:  # noqa: BLE001
        return f"烧杯定位结果不可用（{error}）"
    beaker = next((v for v in vessels if v.get("name") == "centre_beaker"), None)
    if beaker is None:
        return "烧杯定位里没有台面上的目标烧杯（centre_beaker）"
    rb = beaker["right_base"]
    xy = [round(float(rb["axis_xy"][0]), 1), round(float(rb["axis_xy"][1]), 1)]
    radius = round(float(beaker["radius"]), 1)
    rim, source = round(float(rb["rim_z"]) - TABLE, 1), "segmentation"
    # 12-02 21:2x: the segmentation box gave 80-82 mm for the 95 mm beaker (the stir point came 14 mm
    # lower and the rod was dragged through the rack); the top depth on the glass rim reads 96-98.
    if scene.get("top_depth_file"):
        import numpy as np
        from chem_demo.camera_drift import load_corrected_camera
        from chem_demo.run_dropper import beaker_rim_from_top
        from vision_pick.cup_locate import DEFAULT_SESSION
        measured = beaker_rim_from_top(np.load(scene["top_depth_file"]), load_corrected_camera(DEFAULT_SESSION, "right"),
                                       xy, radius)
        if measured is not None:
            rim, source = round(measured, 1), "top depth on the rim"
    scene["beaker"] = {"xy": xy, "rim": rim, "radius": radius, "source": source}
    log(f"目标烧杯：中心 {scene['beaker']['xy']}（分割），杯口离台面 {scene['beaker']['rim']} mm"
        f"（{scene['beaker']['source']}），半径 {scene['beaker']['radius']} mm")
    return None


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="化学演示整套流程：瓶子交接倒液 → 烧杯倒液 → 滴定，一条命令连续执行")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true", help="三段都只读预检，不动")
    mode.add_argument("--live", action="store_true", help="现场连续执行三段（等同确认了 run_handoff --path-clear）")
    p.add_argument("--from", dest="start", choices=STAGES, default="bottle", help="从哪一段开始")
    p.add_argument("--no-record", dest="record", action="store_false",
                   help="不录像（--live 默认全程录正面 C920，结束后另存 3 倍速版本）")
    p.add_argument("--to", dest="end", choices=STAGES, default="stir", help="做到哪一段为止")
    p.add_argument("--workspace-margin", type=float, default=60.0,
                   help="瓶子允许超出 11-23 验证抓瓶区的毫米数（12-02 瓶在 (269,-339)，用 60）")
    p.add_argument("--bulb-xy", type=float, nargs=2, default=None,
                   help="手动覆盖滴管捏头粗位置（右基座）；默认由开头的顶部 RGB-D 识别")
    p.add_argument("--beaker-aim-shift", type=float, nargs=2, default=(0.0, 0.0),
                   help="烧杯倒液时杯嘴瞄准点相对目标烧杯中心的偏移（右基座 mm）。12-02 18:58 的 (15,0) 是补偿当时"
                        "写死的目标中心；21:44 改用视觉实测中心后再加 15 mm 明显偏出中心（Kunyu），默认不偏")
    p.add_argument("--suck-code", type=int, default=29, help="吸液时夹爪松到的读数（12-01 Kunyu 嫌 26 吸得少）")
    p.add_argument("--suck-wait", type=float, default=3.0)
    p.add_argument("--rod-xy", type=float, nargs=2, default=None,
                   help="手动覆盖玻璃棒接头粗位置（右基座）；默认由开头的顶部 RGB-D 识别")
    p.add_argument("--rod-top", type=float, default=None,
                   help="手动覆盖玻璃棒接头顶端离台面 mm；默认顶部深度（偏低 ~25 mm，右腕再测）")
    p.add_argument("--rod-carry-clear", type=float, default=10.0,
                   help="搬运玻璃棒时棒尖高出管口/杯口 mm（滴管用 20；棒比滴管高 ~18 mm，20 时烧杯中心够不到）")
    p.add_argument("--rod-grip-depth", type=float, default=70.0,
                   help="夹在玻璃棒接头顶端以下多少 mm（12-02：棒长、离右基座 477 mm，夹 40/55 拔不出管，"
                        "70 可达；Kunyu 同意夹棒身）")
    p.add_argument("--stir-laps", type=int, default=5)
    p.add_argument("--stir-radius", type=float, default=10.0)
    args = p.parse_args(argv)
    todo = list(STAGES[STAGES.index(args.start):STAGES.index(args.end) + 1])
    if not todo:
        p.error("--from 在 --to 之后")

    out = DATA / f"{'live' if args.live else 'preflight'}-{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    record = {"start": datetime.now().isoformat(timespec="seconds"), "args": vars(args), "stages": []}

    def save():
        (out / "flow.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")

    log(f"整套流程（{'现场执行' if args.live else '只读预检'}）：{' → '.join(LABELS[s] for s in todo)}；记录 {out}")
    stop_file = ROOT / "calibration-data" / "chem-demo" / "STOP"
    if stop_file.exists():
        log(f"有急停文件 {stop_file}，不启动")
        return 5
    problem = arms_ready()
    if problem:
        log(f"不启动：{problem}")
        return 5

    locate_proc, locate_json = None, None
    if {"beaker", "titrate", "stir"} & set(todo):
        locate_proc = start_locate(out / "beaker-scene")
        locate_json = out / "beaker-scene" / "locate" / "locate.json"
        log("已拍顶部图，烧杯定位在后台进行")
    scene: dict = {}
    if {"beaker", "titrate", "stir"} & set(todo):
        problem = see_rack(args, out / "rack", scene)
        record["scene"] = scene
        save()
        if problem:
            log(f"不启动：{problem}")
            return 1

    recorder = None
    if args.live and args.record:
        from chem_demo.run_handoff import _start_recording
        # 12-02 21:0x: after idling the C920 sometimes gives no frames on the first open and is fine on
        # the next one (8 s probes right after: ~30 fps)
        for attempt in (1, 2, 3):
            try:
                recorder = _start_recording(out)
            except Exception as error:  # noqa: BLE001 - the demo still runs without a video
                log(f"录像没启动（{error}）")
                recorder = None
                break
            # 12-02 19:14 ffmpeg could not open the C920 right after the previous run and exited silently.
            # 12-02 20:11 the first ffmpeg was still starting after 4 s, was given up on but left running: it
            # held the C920 for the whole flow (second attempt and every C920 grab: "busy"), file 0 bytes.
            # Up only once the file has data; a failed attempt stops its own ffmpeg before the retry.
            if recording_started(recorder):
                record["recording"] = str(recorder[1])
                break
            from chem_demo.run_handoff import _stop_recording
            _stop_recording(recorder[0])
            log(f"录像第 {attempt} 次没起来（相机可能还被占用）" + ("，2 s 后重试" if attempt < 3 else "，流程照常执行、不录像"))
            recorder = None
            time.sleep(2.0)
    t_flow = time.monotonic()
    code = 0
    for stage in todo:
        if stage == "beaker" and locate_proc is not None:
            if locate_proc.wait(timeout=600) != 0 or not locate_json.exists():
                log(f"烧杯段定位失败（见 {out / 'beaker-scene' / 'locate.log'}），停止")
                code = 1
                break
        after_bottle = stage == "beaker" and "bottle" in todo
        # the rod straight after the dropper: the right arm starts from the hover height where the
        # titration left it (run_dropper checks that height and the vertical tool itself)
        after_titrate = args.live and stage == "stir" and "titrate" in todo
        if stage != todo[0]:
            problem = arms_ready(left_anywhere=after_bottle, right_anywhere=after_titrate)
            if problem:
                log(f"{LABELS[stage]} 前检查不通过：{problem}；停止")
                code = 1
                break
        if stage in ("beaker", "titrate", "stir") and "beaker" not in scene:
            if locate_proc is not None and locate_proc.poll() is None:
                locate_proc.wait(timeout=600)
            problem = target_beaker(locate_json, scene)
            record["scene"] = scene
            save()
            if problem:
                log(f"{LABELS[stage]} 前：{problem}；停止")
                code = 1
                break
        argv_s = stage_argv(stage, args, args.live, locate_json if stage == "beaker" else None, after_bottle, scene)
        env_extra = {}
        if recorder is not None:
            env_extra["CHEM_FLOW_NO_FRONT"] = "1"
        if locate_json is not None:
            env_extra["CHEM_FLOW_SCENE_LOCATE"] = str(locate_json)   # fallback scene for the bottle pour
        if args.live:
            env_extra["CHEM_FLOW_KEEP_ENABLED"] = "1"
            env_extra["CHEM_FLOW_FAST"] = "1"     # no evidence photos between moves (the flow records video)
            if stage == "bottle" and "beaker" in todo:
                env_extra["CHEM_FLOW_LEFT_STAY"] = "1"
            if stage == "titrate" and "stir" in todo:
                env_extra["CHEM_FLOW_RIGHT_STAY"] = "1"
            if after_titrate:
                env_extra["CHEM_FLOW_RIGHT_FROM_HOVER"] = "1"
        log(f"开始 {LABELS[stage]}：{' '.join(argv_s)}")
        t0 = time.monotonic()
        code = run_stage(stage, argv_s, env_extra)
        dt = time.monotonic() - t0
        record["stages"].append({"stage": stage, "argv": argv_s, "code": code, "seconds": round(dt, 1)})
        save()
        log(f"{LABELS[stage]} {'完成' if code == 0 else f'失败（返回 {code}）'}，用时 {dt:.0f} s")
        if code != 0:
            break
    if args.live:
        disable_both()
    total = time.monotonic() - t_flow
    if recorder is not None:
        finish_recording(recorder, out)
    record.update(end=datetime.now().isoformat(timespec="seconds"), code=code, seconds=round(total, 1))
    save()
    done = [s["stage"] for s in record["stages"] if s["code"] == 0]
    log(f"整套流程{'完成' if code == 0 and len(done) == len(todo) else '中止'}：完成 {len(done)}/{len(todo)} 段，"
        f"总用时 {total:.0f} s；记录 {out / 'flow.json'}")
    return code


if __name__ == "__main__":
    sys.exit(main())
