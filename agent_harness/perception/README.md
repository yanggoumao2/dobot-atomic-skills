# Perception service (SAM3 + Molmo2)

Local HTTP service for the agent harness. Listens on `127.0.0.1:18800` only.
Contract: `agent_harness/PERCEPTION_API.md`.

| Endpoint | Body | Returns |
|---|---|---|
| `POST /sam3/text` | `image_png_b64`, `prompt`, `threshold?` | `masks:[{png_b64, box, score}]` (mask: 8-bit 0/255 PNG at original size) |
| `POST /sam3/points` | `image_png_b64`, `points:[[u,v]]`, `labels:[1|0]` | same shape (best of 3 candidate masks) |
| `POST /molmo/point` | `image_png_b64`, `prompt` | `points:[[u,v]]` in original pixels, `raw_text` |
| `GET /health` | | models loaded, device, GPU memory |

## Where things live (HP workstation)

- Code: `/home/yxy/data/projects/chem-llm-agent/agent_harness/perception/`
- venv: `/home/yxy/data/tools/agent-perception-venv` (python 3.11, torch 2.8.0+cu128, transformers 4.57.1)
- Models: `/home/yxy/data/models/Molmo2-8B`, `/home/yxy/data/models/sam3` (SAM3 may be absent, see below)
- The service uses whichever of the two GPUs has more free memory at load time. Weights are bfloat16: Molmo2 in
  float16 overflows to NaN on this model (output is all `!`), bf16 works on the Turing cards (emulated, slower).
  Override with `PERCEPTION_DTYPE=float16|float32`.
- Env overrides: `PERCEPTION_MODELS_DIR`, `SAM3_PATH`, `MOLMO_PATH`, `MOLMO_MAX_NEW_TOKENS`.

## Start / stop

```bash
cd /home/yxy/data/projects/chem-llm-agent
nohup /home/yxy/data/tools/agent-perception-venv/bin/python agent_harness/perception/service.py \
    --preload all > perception.log 2>&1 &
echo $! > perception.pid
curl -s http://127.0.0.1:18800/health

kill $(cat perception.pid)        # stop
```

`--preload none` loads each model on its first request. A model whose weights directory is missing
answers `503` instead of crashing the service.

## Test client

```bash
/home/yxy/data/tools/agent-perception-venv/bin/python agent_harness/perception/client_test.py \
    IMAGE.png --out out [--only molmo|sam3] [--repeat 3]
```

Runs the bench prompts (SAM3: beaker, glass bottle, dropper, glass rod; Molmo2: bottle mouth, beaker
rim), prints latency and writes overlay JPEGs. Examples are in `samples/`.

## Notes

- Molmo2 returns coordinates scaled to 0-1000 as `<points coords="img idx x y">`; the service converts to
  original-resolution pixels (see `parse_molmo_points`).
- Requests are serialised with one lock; the GPU is shared with other jobs, check `/health` first.
- The workstation has no internet. Weights and wheels were staged through the Windows host.

## Status (2026-12-07)

- Molmo2-8B: loaded and tested on bench images (`samples/*_molmo_*.jpg`). Warm latency about 7 s per call
  (bf16 is emulated on Turing), about 16.5 GB of GPU memory.
- SAM3: weights are not installed. `facebook/sam3` is gated on Hugging Face and the Windows login token was
  rejected (401), so nothing was downloaded. The `/sam3/*` code is written against the transformers SAM3 API
  (`Sam3Model`, `Sam3TrackerModel`) but has NOT been run; it may also need a newer transformers than the
  pinned 4.57.1. Until the weights are in `/home/yxy/data/models/sam3` the endpoints answer 503.
- Molmo2 always returns a point for the prompt, even when the object is not in view (wrist-camera samples):
  check the target is visible before trusting a point.
