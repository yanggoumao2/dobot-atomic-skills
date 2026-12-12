# Agent harness: Codex-as-policy on the dual Nova2 bench

A coding agent (Codex CLI, on Windows) imports `agent_harness.sdk`, looks at camera images, calls
perception (SAM3 / Molmo2), computes grasp and pour poses itself, sends TCP waypoints, checks the result
and retries, in the style of CaP-X and AMP1. The harness provides **no task skills**: only sensing,
perception calls, kinematics, validated motion and gripper commands.

```
Windows (agent + sdk.py) --ssh -L 18790--> HP workstation: server.py (arms, grippers, cameras)
                                                              |  http://127.0.0.1:18800
                                                              +--> perception service (SAM3, Molmo2)
```

## Frames and units (read this first)

* **World frame = the right arm's base frame**, controller convention, mm; `rpy = [rx, ry, rz]` degrees with
  `R = Rz(rz) Ry(ry) Rx(rx)` (at |ry| = 90 only `rx - rz` is defined; it is reported with `rx = 0`).
* Poses are the **flange (Tool0)** in **real controller Z**. The closed fingertips are ~180 mm below the flange when the tool points
  down (`FINGERTIP_FROM_FLANGE_MM`, an estimate). The older "cw" numbers in `chem_demo` (table 240.18) are 180 mm higher than real Z;
  the harness already converts the camera calibrations, so a point lifted from an image is a real controller coordinate.
  The white table is at **Z = 60.18**.
* The **left arm** has its own base. Everything you send or read in world terms is converted through the calibrated
  `T_world_left` (right <- left, from the top-camera calibration: about (+16, -1062, -3) mm, yaw -178.6 deg, see `get_info()`).
  `get_state` gives both `tcp_world` and `tcp_base`. **Motion commands take WORLD poses for both arms.**
* Tool pointing straight down: `rpy = [180, 0, 90]` for both arms in world terms (the left base is yawed ~180 deg, so the same
  orientation reads `[180, 0, -90]` in the left arm's own base, which is what its photo pose uses).
* Gripper: code 0 = closed ... 255 = open (91.6 mm between the pads, `mm = code * 0.359`).

## Start the server (HP workstation)

Fake backend (no hardware: simulated arms with `chem_demo/nova2_model` kinematics, recorded camera frames, in-process stub perception):

```bash
cd <repo>                          # dobot-atomic-skills
python -m agent_harness.server --backend fake --port 18790
# without calibration-data: add --synthetic-calibration
```

Live backend (real arms, grippers, cameras). Use the Python environment `chem_demo.run_beaker_lift` runs in (needs numpy, opencv,
pyrealsense2, pyserial). Start the perception service first (its README), and make sure no demo/gateway process is running:

```bash
python -m agent_harness.server --backend live --allow-live --port 18790 --perception http://127.0.0.1:18800
```

It refuses to start without `--allow-live`, refuses if either arm is in an alarm/e-stop mode, and takes the same device lease as the
demo (`task_skills/device_lease.py`), so it will not start while another process owns the rig. Arms are **enabled lazily on the first
motion** (EnableRobot, no homing, alarms are never cleared) and disabled when the server exits. D405s are opened one shot per
observation, never streaming while a gripper command runs (shared USB hub).

Logs: `calibration-data/agent-harness/run-<time>/calls.jsonl` and `images/` (override `--run-root`). **Kill switch:** create a file named
`STOP` in the run root (`calibration-data/agent-harness/STOP`): every motion and gripper call is refused and a running motion is stopped
until you delete it. `sdk.stop()` stops the arms now; `sdk.stop(latch=True)` also creates the file.

## Tunnel and agent side (Windows)

```powershell
ssh -N -L 18790:127.0.0.1:18790 <hp-workstation ssh alias>
# the agent:
python -c "from agent_harness import sdk; print(sdk.connect('http://127.0.0.1:18790'))"
```

Copy `agent_harness/sdk.py`, `frames.py` and an empty `__init__.py` to the agent's working directory as the package
`agent_harness` (client needs only numpy; Pillow/OpenCV optional for `load_rgb`). Set `BENCH_URL` and `BENCH_RUN_DIR` to
avoid passing arguments. Run folder (client): images, depth `.npy`, masks, `calls.jsonl`.

## API reference (`from agent_harness import sdk`)

| Call | Returns / notes |
|---|---|
| `connect(url=None, run_dir=None, raise_on_refusal=False)` | ping dict; creates the run folder |
| `get_info()` | frames, limits (speed cap, workspace box, clearances), calibration notes, scene, gripper codes |
| `get_observation(camera)` | top depth is rescaled every frame so the visible table lands on Z = 60.18 (raw D405 depth at ~1 m reads 1-3 % short; residual about +-6 mm), see `notes`. camera in `top, left_wrist, right_wrist, front`. dict with `rgb_path`, `depth_path` (float32 mm `.npy`, 0 invalid, None for front), `K`, `dist`, `T_world_cam` (None if uncalibrated), `width/height`, `timestamp`, `notes`, `arm_states`. Top 1280x720 (use `dist`), wrist 848x480 undistorted, front 1920x1080 uncalibrated |
| `segment_sam3_text_prompt(camera_or_obs, text, threshold=None)` | `{"masks": [{"mask" bool HxW, "mask_path", "box", "score", "area_px"}], "obs"}` |
| `segment_sam3_point_prompt(obs, points, labels=None)` | same shape; points `[[u, v]]`, labels 1 fg / 0 bg |
| `point_prompt_molmo(obs, text)` | `{"points": [[u, v]], "raw_text"}` pixel coordinates |
| `convert_depth_to_pointcloud(obs, mask=None, frame="world", stride=1)` | Nx3 mm; mask = array / mask dict / PNG path |
| `pixel_to_world(obs, u, v, z=None)` | world point; with `z` intersects the pixel ray with the plane Z = z, else median depth |
| `world_to_pixel(obs, xyz)` | pixel of a world point |
| `get_state(arm)` | joints, `tcp_world`, `tcp_base`, gripper `{code, width_mm, open}`, mode, enabled, error |
| `forward_kinematics(arm, joints)`, `solve_ik(arm, xyz, rpy, seed=None, payload=None)` | IK for a world pose from the current branch; `safe` = limits/collision verdict for that pose |
| `goto_pose(arm, xyz, rpy, speed=None, payload=None, blend=0)` | straight line (MovL); `blend > 0` is refused (`blend_not_allowed`); a declared payload is remembered per arm until its gripper opens |
| `move_waypoints(arm, [(xyz, rpy), ...], speed=None, payload=None, blend=0)` | queued continuous legs; all validated before the first moves |
| `move_joints(arm, joints, speed=None, payload=None)` | JointMovJ |
| `validate_motion(arm, waypoints=None, joints=None, ..., start_joints=None)` | dry run, nothing moves; `start_joints` checks the path as if the arm started there (chain stages with the previous dry run's `end_joints`) |
| `open_gripper(arm)`, `close_gripper(arm, code=..., width_mm=...)` | start/target/final code and width; stopping short of the target means something is between the pads (feedback only, not proof of a grasp) |
| `stop(latch=False)` | StopScript on enabled arms |
| `get_scene()`, `set_obstacles([...])` | register vertical-cylinder obstacles; `allow_links=["fingers", "gripper", "payload"]` for objects you mean to touch. An entry named `rack`, `left_balance` or `right_balance` REPLACES that default (e.g. the rack with `allow_links=["payload"]` while pulling a rod out of a tube); `set_obstacles([])` restores the defaults. A **measured** obstacle may carry `clearance_mm` (default 12, floor 5). A `payload` inside the footprint of an obstacle that allows `payload` is not checked against the table there (a rod resting in its tube) |
| `rpy_to_matrix, matrix_to_rpy, pose_to_matrix, matrix_to_pose` | the controller's Euler convention as numpy |

`speed` is the controller speed percent (SpeedFactor with SpeedL/AccL or SpeedJ/AccJ): default 10, **server cap 30**. `payload =
{"start_mm", "end_mm", "radius_mm"}` declares a held object along tool Z from the flange so its capsule is collision checked.
Omitting it (`None`) means the payload the server remembers for that arm, until the gripper actually opens fully (code >= 250),
also in `validate_motion` with `start_joints`. Pass `payload={}` for an explicitly empty hand: the steps after a release in a dry
run, or after a partial open (e.g. code 100) that lets go of the object.

### Results and refusals

Success: `{"ok": True, "error_mm", "state", "samples_checked", "min_table_gap_mm", ...}`. Refusal (nothing moved):
`{"ok": False, "refused": True, "reason", "detail", "waypoint_index", "pose_world", "hint"}`. A failure during motion:
`{"ok": False, "refused": False, "reason": "execution_error" | "stopped" | "not_at_target"}`: read `get_state` before continuing.

Reasons: `stop_file, stopped, blend_not_allowed, bad_input, unknown_arm, arm_not_ready, too_fast, too_many_waypoints, jump_too_large, outside_workspace, ik_unreachable,
ik_jump, joint_limit, wrist_singularity, below_table_clearance, collision_scene, collision_other_arm, bad_gripper_value, unknown_obs`
(perception: `perception_unavailable, perception_model_unavailable, perception_error, bad_response`).

What is checked before anything moves: finite inputs; speed cap; leg length (<= 600 mm, <= 150 deg); TCP box of the arm in its own base
(x in +-560, y in -860..-100, z in 80..650, radius <= 650); then every 10 mm / 10 deg along each straight leg (joint moves every 5 deg):
IK from the previous sample (controller `InverseSolution` live, `nova2_model` fake), branch-flip detector (15 deg), joint limits, elbow
fold, wrist singularity (J5 within 5 deg of 0/180), and capsule collisions of the arm links, gripper and payload against the table
(15 mm; a held payload only 3 mm, and none inside a container that allows the payload), the far partition, static furniture, your obstacles (12 mm, or the obstacle's own `clearance_mm` >= 5 when you measured it) and the other arm held at its current pose (30 mm). Limits are in
`limits.py`; `--limits file.json` overrides them.

## Hardware checks pending (supervised, not testable offline)

* Confirm that StopScript halts a multi-leg MovL queue, and measure the stop latency. The server sends StopScript, waits until each arm
  leaves RobotMode 7 (bounded 10 s) and reports the result in `halt`; if the queue survives StopScript the arm would restart legs.
* Measure whether SpeedFactor and SpeedL multiply (effective speed). Until known the arrival timeout assumes effective speed =
  speed^2/100 percent (0.8 mm/s per percent), so it is generous and cannot fire early; fix the formula in `LiveBackend._timeout_*` once measured.
* Blending (CP) stays refused; the server sends CP(0) before every move and fails closed if the controller does not acknowledge it.
* Mode gating: the moving arm must be in RobotMode 5 (4 before its first lazy enable) and the other arm in 4 or 5.

## What is estimated, not measured

Capsule radii, gripper dimensions, the fingertip offset (180 mm), balance/rack positions in the default scene (from the 2026-12-01
locate report), the far partition (from the left base X = -260 of `run_beaker_lift`) and the joint limits are estimates. Refresh
obstacle positions from perception (`set_obstacles`) rather than trusting the defaults. The wrist hand-eye file
`calibration-data/chem-demo/wrist-calibration/<arm>_wrist.json` must exist on the workstation for wrist `T_world_cam`; otherwise it is None.

## Tests (offline)

```bash
python -m pytest tests/agent_harness -q          # needs numpy, opencv-python, pytest; some tests need calibration-data
```
