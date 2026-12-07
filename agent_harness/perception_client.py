"""Server-side client for the perception service (contract: PERCEPTION_API.md) and mask decoding.

``PerceptionClient`` talks HTTP/JSON to http://127.0.0.1:18800. ``decode_mask`` accepts every mask
encoding the contract allows (PNG base64, or uncompressed run-length) and returns a bool array.
"""
from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from typing import Any, Sequence

import numpy as np


class PerceptionError(RuntimeError):
    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


def encode_png(image: np.ndarray) -> bytes:
    try:
        import cv2
        ok, buf = cv2.imencode(".png", image)
        if ok:
            return buf.tobytes()
    except ImportError:
        pass
    from io import BytesIO
    from PIL import Image
    arr = image if image.ndim == 2 else image[:, :, ::-1]
    out = BytesIO()
    Image.fromarray(arr).save(out, format="PNG")
    return out.getvalue()


def decode_png(data: bytes) -> np.ndarray:
    try:
        import cv2
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        if img is not None:
            return img
    except ImportError:
        pass
    from io import BytesIO
    from PIL import Image
    return np.array(Image.open(BytesIO(data)))


def decode_mask(entry: dict, shape: tuple[int, int]) -> np.ndarray:
    """bool (H, W) from a contract mask entry. Canonical key: ``png_b64`` (8-bit PNG, 0/255). Also accepted:
    mask_png_b64, rle_or_png_b64 (a string = PNG base64, a dict = RLE) and rle {"size": [h, w], "counts": [...]}."""
    h, w = shape
    value = None
    for key in ("png_b64", "mask_png_b64", "rle_or_png_b64", "rle"):
        if entry.get(key) is not None:
            value = entry[key]
            break
    if value is None:
        raise PerceptionError("bad_response", "mask entry has none of mask_png_b64 / rle_or_png_b64 / rle")
    if isinstance(value, str):
        img = decode_png(base64.b64decode(value))
        if img.ndim == 3:
            img = img[:, :, 0] if img.shape[2] == 1 else img.max(axis=2)
        if img.shape != (h, w):
            raise PerceptionError("bad_response", f"mask PNG is {img.shape[::-1]} but the image is {(w, h)}: masks must be in original image resolution")
        return img > 0
    size, counts = value.get("size"), value.get("counts")
    if not isinstance(counts, list) or list(size) != [h, w]:
        raise PerceptionError("bad_response", f"RLE needs counts list and size [{h}, {w}]")
    flat = np.zeros(h * w, bool)
    pos, val = 0, False
    for c in counts:
        flat[pos:pos + int(c)] = val
        pos += int(c)
        val = not val
    return flat.reshape(h, w)


def pack_mask(mask: np.ndarray) -> str:
    """zlib(packbits) base64 of a bool mask (client unpacks with numpy only)."""
    import zlib
    return base64.b64encode(zlib.compress(np.packbits(mask.reshape(-1)).tobytes(), 3)).decode()


def encode_mask_png(mask: np.ndarray) -> bytes:
    return encode_png((mask.astype(np.uint8) * 255))


class PerceptionClient:
    def __init__(self, base_url: str = "http://127.0.0.1:18800", timeout: float = 180.0):
        self.base_url, self.timeout = base_url.rstrip("/"), timeout

    def _post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(self.base_url + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as error:
            reason = "perception_model_unavailable" if error.code == 503 else "perception_error"   # 503 = weights missing/not loaded
            raise PerceptionError(reason, f"{path}: HTTP {error.code} {error.read()[:300]!r}") from None
        except (urllib.error.URLError, OSError, TimeoutError) as error:
            raise PerceptionError("perception_unavailable", f"{self.base_url}{path}: {error}") from None
        except ValueError as error:
            raise PerceptionError("bad_response", f"{path}: not JSON ({error})") from None

    def text(self, png: bytes, prompt: str, threshold: float | None = None) -> dict:
        body: dict[str, Any] = {"image_png_b64": base64.b64encode(png).decode(), "prompt": prompt}
        if threshold is not None:
            body["threshold"] = float(threshold)
        return self._post("/sam3/text", body)

    def points(self, png: bytes, points: Sequence[Sequence[float]], labels: Sequence[int]) -> dict:
        return self._post("/sam3/points", {"image_png_b64": base64.b64encode(png).decode(),
                                           "points": [[float(u), float(v)] for u, v in points], "labels": [int(v) for v in labels]})

    def molmo(self, png: bytes, prompt: str) -> dict:
        return self._post("/molmo/point", {"image_png_b64": base64.b64encode(png).decode(), "prompt": prompt})


class StubPerception:
    """In-process stand-in with the same return shapes as the real service (for fake mode and tests).
    Deterministic and dumb: text -> a centred ellipse, points -> a disc around each positive point."""
    name = "stub"

    @staticmethod
    def _image_shape(png: bytes) -> tuple[int, int]:
        return decode_png(png).shape[:2]

    @staticmethod
    def _entry(mask: np.ndarray, score: float) -> dict:
        ys, xs = np.nonzero(mask)
        box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else [0, 0, 0, 0]
        return {"png_b64": base64.b64encode(encode_mask_png(mask)).decode(), "box": box, "score": score}

    def text(self, png: bytes, prompt: str, threshold: float | None = None) -> dict:
        h, w = self._image_shape(png)
        yy, xx = np.mgrid[0:h, 0:w]
        mask = ((xx - w / 2) / (w * 0.15)) ** 2 + ((yy - h / 2) / (h * 0.15)) ** 2 <= 1.0
        return {"masks": [self._entry(mask, 0.9)], "stub": True}

    def points(self, png: bytes, points, labels) -> dict:
        h, w = self._image_shape(png)
        yy, xx = np.mgrid[0:h, 0:w]
        mask = np.zeros((h, w), bool)
        for (u, v), lab in zip(points, labels):
            disc = (xx - u) ** 2 + (yy - v) ** 2 <= 40.0 ** 2
            mask = (mask | disc) if lab else (mask & ~disc)
        return {"masks": [self._entry(mask, 0.8)], "stub": True}

    def molmo(self, png: bytes, prompt: str) -> dict:
        h, w = self._image_shape(png)
        return {"points": [[w / 2.0, h / 2.0]], "raw_text": f'<point x="50.0" y="50.0">{prompt}</point>', "stub": True}
