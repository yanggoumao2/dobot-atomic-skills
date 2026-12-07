# Perception service (SAM3 + Molmo2)

Local HTTP service for the agent harness. Listens on `127.0.0.1:18800` only.
Contract: `agent_harness/PERCEPTION_API.md`.

| Endpoint | Body | Returns |
|---|---|---|
| `POST /sam3/text` | `image_png_b64`, `prompt`, `threshold?` (default 0.5) | `masks:[{png_b64, box, score}]` (mask: 8-bit 0/255 PNG at original size) |
| `POST /sam3/points` | `image_png_b64`, `points:[[u,v]]`, `labels:[1|0]` | same shape (best of 3 candidate masks) |
| `POST /molmo/point` | `image_png_b64`, `prompt` | `points:[[u,v]]` in original pixels, `raw_text` |
| `GET /health` | | models loaded, device, GPU memory (also reports the SAM3 worker) |

## Two processes, two venvs

Molmo2's remote code is pinned to transformers 4.57.1, which has no SAM3. So there are two processes:

| Process | Port | Venv | transformers | Serves |
|---|---|---|---|---|
| main | 18800 | `/home/yxy/data/tools/agent-perception-venv` | 4.57.1 | Molmo2, and proxies `/sam3/*` to the worker |
| sam3 worker | 18801 | `/home/yxy/data/tools/agent-perception-sam3-venv` | 5.26.0 | SAM3 text and point prompts |

Both venvs: Python 3.11, torch 2.8.0+cu128. Clients only talk to 18800; the HTTP contract is unchanged.
The Molmo venv was not modified when SAM3 was added.

## Models (HP workstation)

- Molmo2: `/home/yxy/data/models/Molmo2-8B` (allenai/Molmo2-8B, Apache-2.0). Downloaded from the ModelScope
  mirror `allenai/Molmo2-8B`; the 8 shards and tokenizer.json match the sha256 published by Hugging Face.
- SAM3: `/home/yxy/data/models/sam3`. Source: ModelScope repo `facebook/sam3`, revision `master`
  (commit `96f3e1b404ba14f2cfac60ee6ae87c269a7b7923`, file revision `f8ee5d16d5c30d0e87b1d22cbd358ce97761df56`).
  This is a third-party upload of the gated Hugging Face repo `facebook/sam3` (HF commit
  `3c879f39826c281e95690f02c7821c4de09afae7`); the owner chose it on 2026-12-07 (the HF login was rejected).
  Provenance check against the HF file listing (metadata is readable although downloads are gated): file names
  and sizes of all 11 files used here match, and `model.safetensors` (3,439,938,512 bytes) has sha256
  `6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a`, identical to the LFS hash HF publishes,
  verified again after the copy to the workstation. `sam3.pt` (the original-format checkpoint, also listed by HF
  with a matching hash on ModelScope) was not downloaded because the service does not use it. ModelScope adds
  `configuration.json` and a longer `.gitattributes`; neither is used. The SAM License (`LICENSE` in the folder) applies.

## Precision

- Molmo2: bfloat16 (`PERCEPTION_DTYPE`). float16 overflows to NaN (output is all `!`); bf16 works on the Turing
  Quadro RTX 8000 but is emulated, so it is slow.
- SAM3: float16 (`SAM3_DTYPE`, default). Checked against float32 on the bench images: same masks, boxes and scores
  within 0.01, no NaNs; fp16 is about 2.5x faster and half the memory.
- The processes pick the GPU with the most free memory at load time.

## Start / stop (on the workstation)

```bash
cd /home/yxy/data/projects/chem-llm-agent/agent_harness/perception
./run_perception.sh start      # starts the sam3 worker (18801) and main (18800); wait ~30 s
./run_perception.sh status     # pids and /health
./run_perception.sh stop
```

Logs and pid files: `/home/yxy/data/projects/chem-llm-agent/run/`. Start refuses if either process is
already running. A model whose weights directory is missing answers `503` instead of crashing.

## Test client

```bash
/home/yxy/data/tools/agent-perception-venv/bin/python client_test.py IMAGE.png --out out \
    [--only molmo|sam3] [--repeat 3] [--points] [--threshold 0.25] [--prompts "glass rod" ...]
```

Runs the bench prompts (SAM3: beaker, glass bottle, dropper, glass rod, test tube rack; Molmo2: bottle mouth,
beaker rim), prints latency and writes overlay JPEGs. `--points` also runs `/sam3/points` seeded from the first
Molmo2 point. Examples are in `samples/`.

## Measured on the bench (2026-12-07, warm, GPU shared with other jobs)

| Call | Latency | GPU memory |
|---|---|---|
| `/sam3/text` (fp16) | 0.31-0.45 s (fp32: 0.8-0.95 s) | about 1.6 GB (fp16), 3.3 GB (fp32) allocated |
| `/sam3/points` (fp16) | about 0.3 s | tracker model loads on first call, extra memory |
| `/molmo/point` (bf16) | 4.5-5.6 s (6-8 s on a busier GPU) | about 16.5 GB allocated |

Both loaded: GPU 0 showed about 22-24 GB used in total, of which roughly 2 GB belonged to other jobs.

## Results on the bench images (see `samples/`)

- SAM3 text, `ro_front` (2026-12-03 front camera) and `s21_front` (2026-11-21):
  - beaker: hit on both. 2 of 2 beakers on `ro_front`, 3 of 3 on `s21_front` (scores 0.91-0.95), plus one false
    positive on `s21_front` (a cup at the far right edge, score 0.52).
  - glass bottle: hit on both (0.87 / 0.81); on `s21_front` it is partly hidden behind a beaker and the mask is the visible part.
  - test tube rack: hit on both (0.89 / 0.96); the mask covers the orange rack, not the tubes.
  - dropper: miss on `ro_front`. On `s21_front` two weak hits (0.56, 0.52): a pipette tip above the rack and the glass rod standing in the centre beaker, so it is ambiguous with the rod.
  - glass rod: miss on both, even with threshold 0.25. The stirring rod in the `s21_front` centre beaker was picked up only under "dropper".
- `/sam3/points` seeded from the Molmo2 bottle-mouth point: the mask covers the whole bottle (0.95 / 0.90). On
  `ro_front` the box is wider than the bottle (558..806 vs 558..728), so a small stray region is included.
- Molmo2 pointing: see the earlier samples `*_molmo_*.jpg`. Coordinates come as `<points coords="img idx x y">`, x and y scaled to
  0-1000 and often zero-padded; the service converts them to original pixels. Molmo2 always returns a point, even
  when the target is not in view (wrist-camera samples), so check visibility first.
