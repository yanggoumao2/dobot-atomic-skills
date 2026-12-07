# Perception service contract

Shared by the harness server (client side, `perception_client.py`) and the perception service
(`agent_harness/perception/service.py`, SAM3 + Molmo2). HTTP/JSON on `http://127.0.0.1:18800`
(loopback on the HP workstation). Images travel as base64 PNG; all pixel coordinates are in the
ORIGINAL resolution of the image that was sent (u to the right, v down, origin top-left).

Images the harness sends: `top` 1280x720, wrist D405 848x480 (live) , `front` 1920x1080; RGB, standard
colour order inside the PNG.

## POST /sam3/text

Request: `{"image_png_b64": str, "prompt": str, "threshold": float?}`

Response: `{"masks": [{"png_b64": str, "box": [x0, y0, x1, y1], "score": float}, ...]}`

* `png_b64`: 8-bit single-channel PNG, same width and height as the request image, 0 = background,
  255 = object. (The harness also accepts the aliases `mask_png_b64` and `rle_or_png_b64` (string = PNG,
  object = RLE) and an uncompressed run-length `rle: {"size": [h, w], "counts": [...]}` with row-major
  alternating runs starting with background; a service should send `png_b64`.)
* `box`: pixel box of the mask, `x1`, `y1` inclusive or exclusive both fine (the harness does not rely on it).
* `score` in 0..1. Order: highest score first. An empty list means nothing matched (HTTP 200).
* The harness keeps at most 20 masks per call.

## POST /sam3/points

Request: `{"image_png_b64": str, "points": [[u, v], ...], "labels": [1 | 0, ...]}` (1 = foreground, 0 = background,
same length as `points`).

Response: same as `/sam3/text` (usually one mask: the best of the candidates).

## POST /molmo/point

Request: `{"image_png_b64": str, "prompt": str}`

Response: `{"points": [[u, v], ...], "raw_text": str}` with points in original pixels (may be empty). The harness
flags points outside the image (`out_of_image`).

## Errors

* Bad request body: HTTP 400. Model weights missing / not loaded: HTTP 503 (the harness reports
  `perception_model_unavailable` to the agent). Anything else: non-200 with a JSON or text body.
* The harness maps a refused connection or timeout to `perception_unavailable`; no retries (the agent decides).
* Calls may take seconds; the harness waits up to 180 s per call.

`GET /health` is optional for the harness (used by humans).

## Added by the harness side

Nothing new is required of the service. (Harness-internal: the server stores each observation and forwards
its PNG, so the agent only sends an observation id, never raw images.)
