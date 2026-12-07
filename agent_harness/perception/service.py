"""Perception service for the agent harness: SAM3 (text/point segmentation) and
Molmo2 (pointing) behind a small local HTTP API.

Contract (see agent_harness/PERCEPTION_API.md):
  POST /sam3/text    {image_png_b64, prompt, threshold?}  -> {masks:[{png_b64, box, score}]}
  POST /sam3/points  {image_png_b64, points, labels}      -> {masks:[...]}
  POST /molmo/point  {image_png_b64, prompt}              -> {points:[[u,v],...], raw_text}
  GET  /health

Listens on 127.0.0.1 only. Two processes, one per venv (Molmo2 needs transformers 4.57.1,
SAM3 needs transformers 5.x):
  role "main"  (port 18800, agent-perception-venv): Molmo2 in-process, proxies /sam3/* to the worker
  role "sam3"  (port 18801, agent-perception-sam3-venv): SAM3 worker
Use run_perception.sh to start/stop both. See README.md.
"""
from __future__ import annotations

import argparse
import base64
import io
import os
import re
import threading
import time
from typing import List, Optional

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel

MODELS_DIR = os.environ.get("PERCEPTION_MODELS_DIR", "/home/yxy/data/models")
SAM3_PATH = os.environ.get("SAM3_PATH", os.path.join(MODELS_DIR, "sam3"))
MOLMO_PATH = os.environ.get("MOLMO_PATH", os.path.join(MODELS_DIR, "Molmo2-8B"))
# Quadro RTX 8000 is Turing (no native bf16 tensor cores). Measured: Molmo2 in float16 overflows to
# NaN (output is all "!"), bfloat16 works (slower, emulated). Override with PERCEPTION_DTYPE.
DTYPE_NAME = os.environ.get("PERCEPTION_DTYPE", "bfloat16")
SAM3_DTYPE_NAME = os.environ.get("SAM3_DTYPE", "float16")  # see README for the fp16/fp32 check
MOLMO_MAX_NEW_TOKENS = int(os.environ.get("MOLMO_MAX_NEW_TOKENS", "256"))

ROLE = "main"
SAM3_WORKER_URL = os.environ.get("SAM3_WORKER_URL", "http://127.0.0.1:18801")
app = FastAPI(title="agent perception service")
_lock = threading.Lock()  # one GPU job at a time
_state = {"sam3": None, "molmo": None, "errors": {}}


# ---------------------------------------------------------------- helpers
def _dtype():
    return getattr(torch, DTYPE_NAME)


def _sdtype():
    return getattr(torch, SAM3_DTYPE_NAME)


def pick_gpu() -> int:
    """Index of the CUDA device with the most free memory."""
    best, best_free = 0, -1
    for i in range(torch.cuda.device_count()):
        free, _ = torch.cuda.mem_get_info(i)
        if free > best_free:
            best, best_free = i, free
    return best


def decode_image(b64: str) -> Image.Image:
    try:
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"bad image_png_b64: {e}")


def encode_mask(mask: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def mask_box(mask: np.ndarray) -> List[int]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return [0, 0, 0, 0]
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


# ---------------------------------------------------------------- SAM3
class Sam3:
    def __init__(self, path: str):
        from transformers import Sam3Model, Sam3Processor  # needs a transformers with SAM3
        self.dev = torch.device(f"cuda:{pick_gpu()}")
        self.processor = Sam3Processor.from_pretrained(path)
        self.model = Sam3Model.from_pretrained(path, dtype=_sdtype()).to(self.dev).eval()
        self.tracker = None
        self.tracker_proc = None
        self.path = path

    def text(self, image: Image.Image, prompt: str, threshold: float):
        inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.dev)
        inputs = {k: (v.to(_sdtype()) if v.is_floating_point() else v) for k, v in inputs.items()}
        with torch.inference_mode():
            out = self.model(**inputs)
        res = self.processor.post_process_instance_segmentation(
            out, threshold=threshold, mask_threshold=0.5,
            target_sizes=[(image.height, image.width)])[0]
        masks = res["masks"].cpu().numpy().astype(bool)
        scores = res["scores"].float().cpu().numpy()
        return [(m, float(s)) for m, s in zip(masks, scores)]

    def points(self, image: Image.Image, points, labels):
        from transformers import Sam3TrackerModel, Sam3TrackerProcessor
        if self.tracker is None:
            self.tracker_proc = Sam3TrackerProcessor.from_pretrained(self.path)
            self.tracker = Sam3TrackerModel.from_pretrained(
                self.path, dtype=_sdtype()).to(self.dev).eval()
        inputs = self.tracker_proc(images=image, input_points=[[points]],
                                   input_labels=[[labels]], return_tensors="pt").to(self.dev)
        inputs = {k: (v.to(_sdtype()) if v.is_floating_point() else v) for k, v in inputs.items()}
        with torch.inference_mode():
            out = self.tracker(**inputs, multimask_output=True)
        masks = self.tracker_proc.post_process_masks(
            out.pred_masks.cpu(), [(image.height, image.width)])[0]  # (1, 3, H, W)
        ious = out.iou_scores.float().cpu().numpy().reshape(-1)
        k = int(np.argmax(ious))
        return [(masks[0, k].numpy().astype(bool), float(ious[k]))]


# ---------------------------------------------------------------- Molmo2
COORD_RE = re.compile(r"<(?:points|tracks).*? coords=\"([0-9\t:;, .]+)\"/?>")
FRAME_RE = re.compile(r"(?:^|\t|:|,|;)([0-9\.]+) ([0-9\. ]+)")
POINT_RE = re.compile(r"([0-9]+) ([0-9]{3,4}) ([0-9]{3,4})")


def parse_molmo_points(text: str, w: int, h: int) -> List[List[float]]:
    """Molmo2 emits <points coords="img_idx obj_idx x y ...">; x,y are scaled by 1000
    (model card), so pixel = value / 1000 * size."""
    pts = []
    for c in COORD_RE.finditer(text):
        for g in FRAME_RE.finditer(c.group(1)):
            for p in POINT_RE.finditer(g.group(2)):
                x, y = float(p.group(2)) / 1000 * w, float(p.group(3)) / 1000 * h
                if 0 <= x <= w and 0 <= y <= h:
                    pts.append([round(x, 1), round(y, 1)])
    return pts


class Molmo:
    def __init__(self, path: str):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.dev = torch.device(f"cuda:{pick_gpu()}")
        self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            path, trust_remote_code=True, dtype=_dtype()).to(self.dev).eval()

    def point(self, image: Image.Image, prompt: str):
        messages = [{"role": "user", "content": [
            {"type": "text", "text": prompt}, {"type": "image", "image": image}]}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_tensors="pt", return_dict=True)
        inputs = {k: (v.to(self.dev, _dtype()) if v.is_floating_point() else v.to(self.dev))
                  for k, v in inputs.items()}
        with torch.inference_mode():
            ids = self.model.generate(**inputs, max_new_tokens=MOLMO_MAX_NEW_TOKENS, do_sample=False)
        text = self.processor.tokenizer.decode(ids[0, inputs["input_ids"].size(1):],
                                               skip_special_tokens=True)
        return parse_molmo_points(text, image.width, image.height), text


def get_sam3() -> Sam3:
    if _state["sam3"] is None:
        if not os.path.isdir(SAM3_PATH):
            raise HTTPException(503, f"SAM3 weights not found at {SAM3_PATH}")
        try:
            _state["sam3"] = Sam3(SAM3_PATH)
        except Exception as e:  # noqa: BLE001
            _state["errors"]["sam3"] = repr(e)
            raise HTTPException(503, f"SAM3 failed to load: {e!r}")
    return _state["sam3"]


def get_molmo() -> Molmo:
    if _state["molmo"] is None:
        if not os.path.isdir(MOLMO_PATH):
            raise HTTPException(503, f"Molmo2 weights not found at {MOLMO_PATH}")
        try:
            _state["molmo"] = Molmo(MOLMO_PATH)
        except Exception as e:  # noqa: BLE001
            _state["errors"]["molmo"] = repr(e)
            raise HTTPException(503, f"Molmo2 failed to load: {e!r}")
    return _state["molmo"]


# ---------------------------------------------------------------- API
class TextReq(BaseModel):
    image_png_b64: str
    prompt: str
    threshold: Optional[float] = 0.5


class PointsReq(BaseModel):
    image_png_b64: str
    points: List[List[float]]
    labels: List[int]


class MolmoReq(BaseModel):
    image_png_b64: str
    prompt: str


def _mask_payload(results):
    out = []
    for m, s in results:
        out.append({"png_b64": encode_mask(m), "box": mask_box(m), "score": round(s, 4)})
    out.sort(key=lambda d: -d["score"])
    return {"masks": out}


def _proxy(path: str, body: dict):
    import json
    import urllib.error
    import urllib.request
    req = urllib.request.Request(SAM3_WORKER_URL + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise HTTPException(e.code, e.read().decode(errors="replace"))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(503, f"SAM3 worker unreachable at {SAM3_WORKER_URL}: {e!r}")


@app.post("/sam3/text")
def sam3_text(req: TextReq):
    if ROLE == "main":
        return _proxy("/sam3/text", req.dict())
    img = decode_image(req.image_png_b64)
    with _lock:
        return _mask_payload(get_sam3().text(img, req.prompt, req.threshold or 0.5))


@app.post("/sam3/points")
def sam3_points(req: PointsReq):
    if len(req.points) != len(req.labels) or not req.points:
        raise HTTPException(400, "points and labels must be non-empty and equal length")
    if ROLE == "main":
        return _proxy("/sam3/points", req.dict())
    img = decode_image(req.image_png_b64)
    with _lock:
        return _mask_payload(get_sam3().points(img, req.points, req.labels))


@app.post("/molmo/point")
def molmo_point(req: MolmoReq):
    if ROLE != "main":
        raise HTTPException(404, "Molmo is served by the main process (port 18800)")
    img = decode_image(req.image_png_b64)
    with _lock:
        pts, raw = get_molmo().point(img, req.prompt)
    return {"points": pts, "raw_text": raw}


@app.get("/health")
def health():
    gpus = []
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        gpus.append({"index": i, "used_mb": (total - free) // 2**20, "total_mb": total // 2**20})
    mine = {i: torch.cuda.memory_allocated(i) // 2**20 for i in range(torch.cuda.device_count())}
    worker = None
    if ROLE == "main":
        import json
        import urllib.request
        try:
            worker = json.load(urllib.request.urlopen(SAM3_WORKER_URL + "/health", timeout=5))
        except Exception as e:  # noqa: BLE001
            worker = {"error": repr(e)}
    return {
        "role": ROLE, "sam3_worker": worker,
        "sam3_loaded": _state["sam3"] is not None,
        "molmo_loaded": _state["molmo"] is not None,
        "sam3_path": SAM3_PATH, "molmo_path": MOLMO_PATH,
        "sam3_present": os.path.isdir(SAM3_PATH), "molmo_present": os.path.isdir(MOLMO_PATH),
        "dtype": DTYPE_NAME, "sam3_dtype": SAM3_DTYPE_NAME,
        "device": {"sam3": str(_state["sam3"].dev) if _state["sam3"] else None,
                   "molmo": str(_state["molmo"].dev) if _state["molmo"] else None},
        "gpu_memory": gpus, "service_allocated_mb": mine, "errors": _state["errors"],
    }


def main():
    global ROLE
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["main", "sam3"], default="main")
    ap.add_argument("--port", type=int, default=None, help="default 18800 (main) / 18801 (sam3)")
    ap.add_argument("--preload", choices=["none", "all"], default="all",
                    help="load this process's model at start (default) or on first call")
    a = ap.parse_args()
    ROLE = a.role
    port = a.port or (18800 if ROLE == "main" else 18801)
    if a.preload == "all":
        t = time.time()
        if ROLE == "sam3" and os.path.isdir(SAM3_PATH):
            get_sam3(); print(f"SAM3 loaded in {time.time()-t:.1f}s", flush=True)
        if ROLE == "main" and os.path.isdir(MOLMO_PATH):
            get_molmo(); print(f"Molmo2 loaded in {time.time()-t:.1f}s", flush=True)
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")


if __name__ == "__main__":
    main()
