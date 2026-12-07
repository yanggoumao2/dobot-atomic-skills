"""Find prompts that make SAM3 / Molmo2 find the thin glass rod and the dropper on real bench frames.

Runs against the live perception service (127.0.0.1:18800). Writes overlays and a JSON summary to --out.
    python probe_rod.py --out DIR IMAGE [IMAGE ...]
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

URL = "http://127.0.0.1:18800"
# Operator, 2026-12-07: the dropper and the glass rod both have BLUE heads; the orange-capped tubes are other instruments.
TEXT_PROMPTS = {
    "blue": ["blue cap", "blue tip", "small blue object"],
    "rod": ["glass rod with a blue end", "thin transparent rod with blue top", "stirring rod"],
    "dropper": ["dropper with blue bulb", "pipette with a blue rubber bulb", "pipette"],
}
POINT_PROMPTS = {
    "blue": "Point to every small blue cap or blue tip on the table (not the orange caps).",
    "rod": "Point to the blue top end of the thin glass stirring rod (it has a blue head; ignore orange-capped tubes).",
    "dropper": "Point to the blue rubber bulb of the dropper (ignore the orange-capped tubes).",
}


def call(path: str, payload: dict) -> dict:
    req = urllib.request.Request(URL + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def overlay(img: Image.Image, masks: list, points: list | None, path: Path) -> None:
    base = np.asarray(img.convert("RGB")).astype(np.float32)
    colors = [(255, 0, 0), (0, 200, 0), (0, 0, 255), (255, 160, 0)]
    for i, m in enumerate(masks[:4]):
        mk = np.asarray(Image.open(io.BytesIO(base64.b64decode(m["png_b64"])))) > 127
        base[mk] = base[mk] * 0.45 + np.array(colors[i]) * 0.55
    out = Image.fromarray(base.astype(np.uint8))
    d = ImageDraw.Draw(out)
    for i, m in enumerate(masks[:4]):
        d.rectangle(m["box"], outline=colors[i], width=3)
        d.text((m["box"][0] + 3, m["box"][1] + 3), f"{m['score']:.2f}", fill=colors[i])
    for u, v in points or []:
        d.ellipse([u - 9, v - 9, u + 9, v + 9], outline=(255, 0, 255), width=3)
    out.thumbnail((1280, 1280))
    out.save(path, quality=80)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("images", nargs="+")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for ip in a.images:
        img = Image.open(ip).convert("RGB")
        tag = Path(ip).parent.name + "_" + Path(ip).stem
        enc = b64(img)
        for target, prompts in TEXT_PROMPTS.items():
            for prompt in prompts:
                t0 = time.time()
                r = call("/sam3/text", {"image_png_b64": enc, "prompt": prompt, "threshold": 0.3})
                ms = sorted(r.get("masks", []), key=lambda m: -m["score"])
                rec = {"image": tag, "target": target, "kind": "sam3_text", "prompt": prompt, "n": len(ms),
                       "top": [{"score": round(m["score"], 3), "box": [round(v) for v in m["box"]]} for m in ms[:3]],
                       "s": round(time.time() - t0, 2)}
                summary.append(rec)
                print(json.dumps(rec))
                if ms:
                    overlay(img, ms, None, out / f"{tag}_{target}_{prompt.replace(' ', '_')}.jpg")
            t0 = time.time()
            mp = call("/molmo/point", {"image_png_b64": enc, "prompt": POINT_PROMPTS[target]})
            pts = mp.get("points", [])
            ms = []
            if pts:
                r = call("/sam3/points", {"image_png_b64": enc, "points": pts[:1], "labels": [1]})
                ms = sorted(r.get("masks", []), key=lambda m: -m["score"])
            rec = {"image": tag, "target": target, "kind": "molmo_then_sam3_points", "points": pts, "raw": mp.get("raw_text"),
                   "top": [{"score": round(m["score"], 3), "box": [round(v) for v in m["box"]]} for m in ms[:3]],
                   "s": round(time.time() - t0, 2)}
            summary.append(rec)
            print(json.dumps(rec))
            overlay(img, ms[:1], pts, out / f"{tag}_{target}_molmo_sam3pts.jpg")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
