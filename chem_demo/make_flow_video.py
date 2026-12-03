"""Shareable video of one run_full_flow --live run, rendered as the run-monitor window of the system.

1920x1080, plain desktop-software look (no title cards, no lower thirds): the front C920 recording at
native 1280x720 with its time stamp, the stage table (done / running / waiting, real durations), the
recognition result belonging to the moment on screen, the run log (real step records with their wall
times) and a status bar with the run time and the playback speed. Transit is fast-forwarded with frame
blending, key actions (grasp, handoff, pours, drops, stirring) play slower.

The edit (speed segments, vision tiles, log sources) is the per-run JSON passed with --plan; times are
wall-clock "HH:MM:SS" of the run day, mapped onto the recording by its end time and frame count.

  python -m chem_demo.make_flow_video <full-flow live dir> --plan plan.json [--preview 30,75,140]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from chem_demo.cameras import ffmpeg_exe

W, H, FPS = 1920, 1080, 30
WIN = (30, 30, 30)          # window background
PANEL = (37, 37, 38)
HEAD = (45, 45, 48)
LINE = (60, 60, 60)
TEXT = (212, 212, 212)
MUTED = (140, 140, 140)
OK = (78, 201, 120)
RUN = (79, 166, 255)
FONT_DIR = Path("/usr/share/fonts/opentype/noto")
VID_X, VID_Y = 12, 96                      # front video at native 1280x720
SIDE_X = 1304
SIDE_W = W - SIDE_X - 12
LOG_Y = VID_Y + 720 + 10
LOG_H = H - 32 - LOG_Y
TILE_H = 340


def font(size: int, mono: bool = False, weight: str = "Regular"):
    p = FONT_DIR / f"NotoSansCJK-{weight}.ttc"
    if not p.exists():
        p = FONT_DIR / "NotoSansCJK-Regular.ttc"
    try:
        return ImageFont.truetype(str(p), size, index=7 if mono else 2)   # 2: Sans SC, 7: Mono SC
    except OSError:
        return ImageFont.load_default()


F = {"ui": font(15), "title": font(14), "mono": font(14, mono=True), "osd": font(22, mono=True),
     "small": font(13)}


def ts(day: str, hms_: str) -> float:
    return datetime.fromisoformat(f"{day}T{hms_}").timestamp()


def mmss(s: float) -> str:
    s = max(0, int(s))
    return f"{s // 60:02d}:{s % 60:02d}"


def hms(t: float, ms: bool = False) -> str:
    d = datetime.fromtimestamp(t)
    return d.strftime("%H:%M:%S") + (f".{d.microsecond // 100000}" if ms else "")


def cover(img: Image.Image, size) -> Image.Image:
    s = max(size[0] / img.width, size[1] / img.height)
    img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.LANCZOS)
    x, y = (img.width - size[0]) // 2, (img.height - size[1]) // 2
    return img.crop((x, y, x + size[0], y + size[1]))


# -- run log: real step records with their wall times ------------------------------------------------
def _time(o: dict):
    for k in ("t", "time", "ts", "t_wall", "wall", "timestamp", "at"):
        v = o.get(k)
        if isinstance(v, (int, float)) and v > 1.7e9:
            return float(v)
        if isinstance(v, str) and re.match(r"\d{4}-\d\d-\d\dT", v):
            return datetime.fromisoformat(v).timestamp()
    return None


def _walk(o, out, prefix):
    if isinstance(o, dict):
        t = _time(o)
        if t is not None:
            lab = o.get("label") or o.get("event") or o.get("name") or o.get("phase") or o.get("step") or ""
            if lab and lab not in ("look", "rim"):
                out.append((float(t), f"{prefix}{lab}"))
        for v in o.values():
            _walk(v, out, prefix)
    elif isinstance(o, list):
        for v in o:
            _walk(v, out, prefix)


def run_log(plan: dict, run: Path) -> list[tuple[float, str]]:
    day = plan["day"]
    out: list[tuple[float, str]] = []
    for src in plan["log_sources"]:
        path = Path(src["file"]) if src["file"].startswith("/") else run / src["file"]
        data = json.loads(path.read_text(encoding="utf-8"))
        prefix = src.get("prefix", "")
        _walk(data, out, prefix)
        rim = data.get("beaker_rim_wrist") if isinstance(data, dict) else None
        if rim and rim.get("ok"):
            exit_t = [s["t"] for s in data["steps"] if s.get("label") == "水平移出试管架"]
            bx, by = data["args"]["beaker_xy"]
            out.append((exit_t[-1] + 0.6, f"{prefix}腕部杯口拟合 圆心 ({rim['centre'][0]:.1f}, {rim['centre'][1]:.1f}) "
                                          f"r {rim['radius']:.0f} 残差 {rim['residual_mm']:.1f} mm → 修正 "
                                          f"({rim['centre'][0] - bx:+.1f}, {rim['centre'][1] - by:+.1f}) mm"))
    console = Path(plan["console"]) if plan["console"].startswith("/") else run.parent / plan["console"]
    for line in console.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"\[(\d\d:\d\d:\d\d)\] (.*)", line)
        if m:
            text = re.sub(r"：--.*$", "", m.group(2))          # drop the argument list of "开始 … ：--live …"
            text = re.sub(r"（/home/.*?）|；?记录 /home/\S+|/home/\S+", "", text).strip()
            out.append((ts(day, m.group(1)), "flow: " + text[:90]))
    return sorted(out)


class Plan:
    def __init__(self, path: Path, run: Path):
        p = json.loads(path.read_text(encoding="utf-8"))
        day = p["day"]
        self.window_title, self.task_line = p["window_title"], p["task_line"]
        self.stages = [{**s, "t0": ts(day, s["start"]), "t1": ts(day, s["end"])} for s in p["stages"]]
        self.segments = [{**s, "t0": ts(day, s["start"]), "t1": ts(day, s["end"])} for s in p["segments"]]
        self.tiles = []
        for t in p["tiles"]:
            img = Image.open(t["image"] if t["image"].startswith("/") else run / t["image"]).convert("RGB")
            if t.get("crop"):
                img = img.crop(tuple(t["crop"]))
            if t.get("circle"):
                d = ImageDraw.Draw(img)
                cx, cy, r = t["circle"]["centre"][0], t["circle"]["centre"][1], t["circle"]["radius"]
                d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(0, 255, 0), width=2)
                d.line([cx - 8, cy, cx + 8, cy], fill=(0, 255, 0), width=2)
                d.line([cx, cy - 8, cx, cy + 8], fill=(0, 255, 0), width=2)
            self.tiles.append({**t, "t0": ts(day, t["start"]), "t1": ts(day, t["end"]),
                               "img": cover(img, (SIDE_W - 2, TILE_H))})
        self.log = run_log(p, run)
        self.params = sorted((ts(day, q["t"]), q["key"], q["value"]) for q in p.get("params", []))
        self.record = p.get("record_name", run.name)
        self.t_start, self.t_end = self.stages[0]["t0"], self.stages[-1]["t1"]


def output_schedule(plan: Plan) -> list[tuple[float, float, dict]]:
    out = []
    for seg in plan.segments:
        step = seg["speed"] / FPS
        n = max(1, round((seg["t1"] - seg["t0"]) / step))
        out += [(seg["t0"] + k * step, step, seg) for k in range(n)]
    return out


class Source:
    """Sequential reader of the recording returning (blended) frames for increasing real times."""

    def __init__(self, video: Path, end_ts: float):
        self.cap = cv2.VideoCapture(str(video))
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.t0 = end_ts - self.n / self.fps
        self.i, self.cache = -1, {}

    def _frame(self, idx: int):
        idx = min(max(idx, 0), self.n - 1)
        while self.i < idx:
            self.i += 1
            if self.i < idx - 8:
                self.cap.grab()
                continue
            ok, f = self.cap.read()
            if ok:
                self.cache[self.i] = f
            for k in [k for k in self.cache if k < self.i - 40]:
                del self.cache[k]
        while idx not in self.cache and idx > 0:
            idx -= 1
        return self.cache.get(idx)

    def at(self, t: float, span: float) -> np.ndarray:
        a = (t - self.t0) * self.fps
        b = (t + span - self.t0) * self.fps
        taps = 1 if span * self.fps < 2.5 else 4
        idx = sorted({int(round(a + (b - a) * j / taps)) for j in range(taps)})
        frames = [f for f in (self._frame(i) for i in idx) if f is not None]
        if not frames:
            return np.zeros((720, 1280, 3), np.uint8)
        return np.mean(frames, axis=0).astype(np.uint8) if len(frames) > 1 else frames[0]


def panel(d: ImageDraw.ImageDraw, box, title: str, right: str = "") -> None:
    x0, y0, x1, y1 = box
    d.rectangle(box, fill=PANEL, outline=LINE)
    d.rectangle([x0, y0, x1, y0 + 26], fill=HEAD, outline=LINE)
    d.text((x0 + 10, y0 + 13), title, font=F["title"], fill=TEXT, anchor="lm")
    if right:
        d.text((x1 - 10, y0 + 13), right, font=F["small"], fill=MUTED, anchor="rm")


def base_canvas(plan: Plan) -> Image.Image:
    img = Image.new("RGB", (W, H), WIN)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 30], fill=(24, 24, 24))                     # window title bar
    d.text((14, 15), plan.window_title, font=F["ui"], fill=TEXT, anchor="lm")
    for k, ch in enumerate("—□×"):
        d.text((W - 110 + k * 40, 15), ch, font=F["ui"], fill=(150, 150, 150), anchor="mm")
    d.rectangle([0, 30, W, 62], fill=(37, 37, 38))                    # task line
    d.text((14, 46), plan.task_line, font=F["ui"], fill=MUTED, anchor="lm")
    d.line([0, 62, W, 62], fill=LINE)
    panel(d, [VID_X - 1, VID_Y - 27, VID_X + 1280, VID_Y + 720], "正面相机  C920  1280×720")
    return img


def compose(plan: Plan, base: Image.Image, frame: np.ndarray, t: float, seg: dict) -> Image.Image:
    img = base.copy()
    img.paste(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), (VID_X, VID_Y))
    d = ImageDraw.Draw(img)
    stamp = datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S")      # camera OSD time stamp
    d.text((VID_X + 18, VID_Y + 14), stamp, font=F["osd"], fill=(0, 0, 0))
    d.text((VID_X + 16, VID_Y + 12), stamp, font=F["osd"], fill=(245, 245, 245))
    # stage table
    y0 = VID_Y - 27
    rows = len(plan.stages)
    panel(d, [SIDE_X, y0, SIDE_X + SIDE_W, y0 + 27 + 30 + rows * 34 + 8], "流程")
    hy = y0 + 27
    cols = [SIDE_X + 12, SIDE_X + 44, SIDE_X + 300, SIDE_X + 410, SIDE_X + 510]
    for x, name in zip(cols, ("#", "步骤", "状态", "开始", "用时")):
        d.text((x, hy + 15), name, font=F["small"], fill=MUTED, anchor="lm")
    d.line([SIDE_X + 1, hy + 30, SIDE_X + SIDE_W - 1, hy + 30], fill=LINE)
    for i, s in enumerate(plan.stages):
        ry = hy + 30 + 4 + i * 34
        state = "完成" if t >= s["t1"] else "运行中" if t >= s["t0"] else "等待"
        if state == "运行中":
            d.rectangle([SIDE_X + 1, ry, SIDE_X + SIDE_W - 1, ry + 30], fill=(38, 52, 72))
        col = OK if state == "完成" else RUN if state == "运行中" else MUTED
        d.text((cols[0], ry + 15), str(i + 1), font=F["ui"], fill=TEXT, anchor="lm")
        d.text((cols[1], ry + 15), s["name"], font=F["ui"], fill=TEXT if state != "等待" else MUTED, anchor="lm")
        d.ellipse([cols[2], ry + 10, cols[2] + 9, ry + 19], fill=col)
        d.text((cols[2] + 16, ry + 15), state, font=F["ui"], fill=col, anchor="lm")
        d.text((cols[3], ry + 15), hms(s["t0"]) if state != "等待" else "--:--:--", font=F["mono"], fill=MUTED, anchor="lm")
        dur = (s["t1"] - s["t0"]) if state == "完成" else (t - s["t0"]) if state == "运行中" else None
        d.text((cols[4], ry + 15), mmss(dur) if dur is not None else "--:--", font=F["mono"], fill=TEXT, anchor="lm")
    # vision view
    vy = y0 + 27 + 30 + rows * 34 + 8 + 10
    tile = next((tl for tl in plan.tiles if tl["t0"] <= t < tl["t1"]), None)
    panel(d, [SIDE_X, vy, SIDE_X + SIDE_W, vy + 27 + TILE_H + 1], "视觉", tile["source"] if tile else "")
    if tile is not None:
        img.paste(tile["img"], (SIDE_X + 1, vy + 27))
    ny = vy + 27 + TILE_H + 1 + 10
    panel(d, [SIDE_X, ny, SIDE_X + SIDE_W, LOG_Y + LOG_H], "识别结果")
    if tile is not None:
        for j, line in enumerate(tile["caption"].split("\n")):
            d.text((SIDE_X + 12, ny + 36 + j * 23), line, font=F["ui"], fill=TEXT if j == 0 else MUTED)
    py = ny + 36 + 2 * 23 + 10
    d.line([SIDE_X + 1, py, SIDE_X + SIDE_W - 1, py], fill=LINE)
    rows = [q for q in plan.params if q[0] <= t]
    n_rows = max(1, (LOG_Y + LOG_H - py - 14) // 24)
    for j, (qt, key, value) in enumerate(rows[-n_rows:]):
        yy = py + 10 + j * 24
        fresh = t - qt < 4.0
        d.text((SIDE_X + 12, yy), key, font=F["small"], fill=MUTED)
        d.text((SIDE_X + 210, yy), value, font=F["mono"], fill=RUN if fresh else TEXT)
    # run log
    panel(d, [VID_X - 1, LOG_Y, VID_X + 1280, LOG_Y + LOG_H], "运行日志")
    lines = [e for e in plan.log if e[0] <= t][-((LOG_H - 40) // 21):]
    for j, (et, text) in enumerate(lines):
        yy = LOG_Y + 34 + j * 21
        d.text((VID_X + 10, yy), hms(et, ms=True), font=F["mono"], fill=MUTED)
        d.text((VID_X + 110, yy), text[:120], font=F["mono"], fill=TEXT if j == len(lines) - 1 else (175, 175, 175))
    # status bar
    d.rectangle([0, H - 26, W, H], fill=(0, 122, 204))
    status = (f"运行时间 {mmss(t - plan.t_start)} / {mmss(plan.t_end - plan.t_start)}     "
              f"回放 {seg['speed']:g}×     记录 {plan.record}")
    d.text((12, H - 13), status, font=F["small"], fill=(255, 255, 255), anchor="lm")
    d.text((W - 12, H - 13), "左臂 192.168.5.1 已连接    右臂 192.168.5.2 已连接", font=F["small"],
           fill=(255, 255, 255), anchor="rm")
    return img


def render(run: Path, plan: Plan, out: Path, preview: list[float] | None) -> None:
    video = run / "c920.mkv"
    src = Source(video, video.stat().st_mtime)
    sched = output_schedule(plan)
    base = base_canvas(plan)
    if preview is not None:
        for p in preview:
            k = min(len(sched) - 1, int(p * FPS))
            t, span, seg = sched[k]
            compose(plan, base, src.at(t, span), t, seg).save(out.parent / f"{out.stem}_preview_{int(p):03d}.png")
        print(f"run part {len(sched) / FPS:.1f} s")
        return
    cmd = [ffmpeg_exe() or "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for t, span, seg in sched:
        enc.stdin.write(compose(plan, base, src.at(t, span), t, seg).tobytes())
    enc.stdin.close()
    enc.wait()
    print(f"wrote {out}  ({len(sched) / FPS:.1f} s)")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="整套流程演示视频：运行监视窗口样式的加速回放")
    p.add_argument("run", type=Path, help="full-flow/live-* 目录（含 c920.mkv）")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--preview", default=None, help="只渲染这些输出秒数的静帧（逗号分隔）")
    a = p.parse_args(argv)
    plan = Plan(a.plan, a.run)
    render(a.run, plan, a.out or a.run / "flow_demo.mp4",
           [float(v) for v in a.preview.split(",")] if a.preview else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
