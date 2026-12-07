"""Supervised hardware check for the live harness (run on the workstation, operator at the bench).

Two questions the offline tests cannot answer:
  1. Does a stop halt a multi-leg MovL queue, and how fast? Tested twice per arm: sdk.stop() and the STOP file.
  2. What does the SDK "speed" percent mean in mm/s (does SpeedFactor multiply SpeedL)?

All motion is in free air around the arm's current pose (expected: the photo pose, tool down, ~530 mm high):
at most 80 mm down and 80 mm sideways, speed <= 30, every leg validated by the server first. One arm moves at a time.

    python -m agent_harness.hwcheck --arm right [--arm left] [--url http://127.0.0.1:18790]
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np

from agent_harness import sdk

DROP = 80.0      # mm down from the start pose
SIDE = 80.0      # mm sideways (world X)
MIN_START_Z = 450.0


def _xyz(state: dict) -> np.ndarray:
    return np.asarray(state["tcp_world"]["xyz"], float)


def _timed(fn, *a, **k):
    t0 = time.monotonic()
    out = fn(*a, **k)
    return out, time.monotonic() - t0


def speed_test(arm: str, start: np.ndarray, rpy, log: list) -> None:
    down = (start + [0, 0, -DROP]).tolist()
    for speed in (5, 10, 20, 30):
        out1, t1 = _timed(sdk.goto_pose, arm, down, rpy, speed=speed)
        out2, t2 = _timed(sdk.goto_pose, arm, start.tolist(), rpy, speed=speed)
        rec = {"test": "speed", "arm": arm, "speed": speed, "leg_mm": DROP, "t_down_s": round(t1, 3), "t_up_s": round(t2, 3),
               "mean_mm_s": round(DROP / ((t1 + t2) / 2), 2), "ok": bool(out1.get("ok") and out2.get("ok")),
               "detail": None if out1.get("ok") and out2.get("ok") else [out1, out2]}
        print(json.dumps(rec, ensure_ascii=False))
        log.append(rec)
        if not rec["ok"]:
            raise SystemExit(f"speed test failed at speed {speed}; stopping the check")


def stop_test(arm: str, start: np.ndarray, rpy, how: str, stop_file: Path, log: list) -> None:
    legs = [start + [0, 0, -DROP], start + [SIDE, 0, -DROP], start + [SIDE, 0, 0], start]
    waypoints = [(p.tolist(), rpy) for p in legs]
    result: dict = {}

    def run():
        result["out"], result["t"] = _timed(sdk.move_waypoints, arm, waypoints, speed=10)

    th = threading.Thread(target=run)
    th.start()
    time.sleep(2.0)                                  # well inside the first two legs at speed 10
    t_stop = time.monotonic()
    if how == "sdk":
        stop_out = sdk.stop()
    else:
        stop_file.touch()
        stop_out = {"stop_file": str(stop_file)}
    th.join(timeout=60)
    t_ret = time.monotonic()
    after = sdk.get_state(arm)
    time.sleep(1.5)
    later = sdk.get_state(arm)                       # did anything keep moving after the call returned?
    drift = float(np.linalg.norm(_xyz(later) - _xyz(after)))
    rec = {"test": f"stop_{how}", "arm": arm, "move_result": result.get("out"), "stop_call": stop_out,
           "stop_to_return_s": round(t_ret - t_stop, 3), "pose_after": _xyz(after).round(1).tolist(),
           "drift_1p5s_mm": round(drift, 2), "mode_after": after.get("mode"),
           "halted_mid_path": float(np.linalg.norm(_xyz(after) - start)) > 5.0 and not result.get("out", {}).get("ok", False)}
    print(json.dumps(rec, ensure_ascii=False, default=str))
    log.append(rec)
    if how == "file":
        refused = sdk.goto_pose(arm, start.tolist(), rpy, speed=10)
        log.append({"test": "stop_file_refuses_motion", "arm": arm, "refused": refused.get("refused"), "reason": refused.get("reason")})
        print(json.dumps(log[-1]))
        stop_file.unlink()                           # only the file this test created, after the arm was seen stationary
    if drift > 1.0:
        raise SystemExit(f"arm still moving {drift:.1f} mm after the stop returned; stopping the check")
    back = sdk.goto_pose(arm, start.tolist(), rpy, speed=10)   # straight line back to the start pose
    if not back.get("ok"):
        raise SystemExit(f"could not return to start: {back}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", action="append", choices=("left", "right"), required=True)
    p.add_argument("--url", default="http://127.0.0.1:18790")
    p.add_argument("--stop-file", required=True, help="the server's STOP file (run root / STOP)")
    p.add_argument("--out", default="hwcheck.json")
    p.add_argument("--drop", type=float, default=DROP, help="mm down from the start pose (default 80)")
    p.add_argument("--side", type=float, default=SIDE, help="mm along world X, sign = direction (default 80)")
    p.add_argument("--min-start-z", type=float, default=MIN_START_Z, help="refuse to move below this start height (fake arms start lower)")
    a = p.parse_args()
    global DROP, SIDE
    DROP, SIDE = a.drop, a.side
    sdk.connect(a.url)
    stop_file = Path(a.stop_file)
    if stop_file.exists():
        raise SystemExit(f"{stop_file} exists; not starting")
    log: list = []
    try:
        for arm in a.arm:
            st = sdk.get_state(arm)
            start = _xyz(st)
            rpy = st["tcp_world"]["rpy"]
            print(f"{arm}: start {start.round(1).tolist()} rpy {rpy} mode {st.get('mode')}")
            if start[2] < a.min_start_z:
                raise SystemExit(f"{arm} start Z {start[2]:.0f} < {a.min_start_z}: not at the photo pose, not moving")
            for wp in ([start + [0, 0, -DROP]], [start + [SIDE, 0, -DROP]], [start + [SIDE, 0, 0]]):
                v = sdk.validate_motion(arm, waypoints=[(w.tolist(), rpy) for w in wp], speed=30)
                if not v.get("ok"):
                    raise SystemExit(f"{arm}: test region refused by the validator: {v}")
            speed_test(arm, start, rpy, log)
            stop_test(arm, start, rpy, "sdk", stop_file, log)
            stop_test(arm, start, rpy, "file", stop_file, log)
    finally:
        Path(a.out).write_text(json.dumps(log, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
