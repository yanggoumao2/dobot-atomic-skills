"""Shared helpers for the agent_harness tests (offline; fake backend, synthetic or real calibration)."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_harness.backends import FakeBackend  # noqa: E402
from agent_harness.calib import Calibration  # noqa: E402
from agent_harness.limits import Limits  # noqa: E402
from agent_harness.scene import Scene  # noqa: E402
from agent_harness.validator import Validator  # noqa: E402

HAVE_CALIBRATION = (ROOT / "calibration-data" / "cal-20261103-153131-49df4d" / "session.json").exists()
try:
    import cv2  # noqa: F401
    HAVE_CV2 = True
except ImportError:
    HAVE_CV2 = False


def make_stack(limits: Limits | None = None, run_root: Path | None = None):
    calib = Calibration.synthetic()
    backend = FakeBackend(calib, snap_dir=Path(tempfile.gettempdir()) / "no-such-snap")   # synthetic frames
    limits = limits or Limits()
    run_root = run_root or Path(tempfile.mkdtemp(prefix="ah-run-"))
    scene = Scene(limits)
    return calib, backend, scene, limits, Validator(backend, calib, scene, limits, run_root), run_root


def move_arm_to_world(calib, backend, arm: str, xyz, rpy) -> None:
    """Teleport a fake arm to a WORLD pose (IK seeded from where it stands)."""
    from agent_harness import frames as F
    T = F.invert(calib.T_world_base(arm)) @ F.pose_to_matrix(xyz, rpy)
    bx, br = F.matrix_to_pose(T)
    seed = backend.read_state(arm)["joints"]
    backend.set_joints(arm, backend.ik_base(arm, bx, br, seed))
