"""Map the Windows gripper port names kept in the profiles (COM7/COM8) to Linux devices.

The profiles and resource locks keep the Windows names so both hosts share one profile. On Linux a
``COMn`` name is looked up in ``DOBOT_SERIAL_PORTS`` ("COM7=/dev/...,COM8=/dev/...") or, failing
that, in ``config/serial_ports.local.json`` ({"COM7": "/dev/serial/by-id/..."}), which is ignored by
git because it describes one host. Any other name (``/dev/ttyUSB0``, ``COM7`` on Windows) passes
through unchanged.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCAL_MAP = ROOT / "config" / "serial_ports.local.json"


def _mapping() -> dict[str, str]:
    text = os.environ.get("DOBOT_SERIAL_PORTS", "").strip()
    if text:
        pairs = (item.split("=", 1) for item in text.split(",") if "=" in item)
        return {key.strip().upper(): value.strip() for key, value in pairs}
    if LOCAL_MAP.exists():
        data = json.loads(LOCAL_MAP.read_text(encoding="utf-8"))
        return {str(key).upper(): str(value) for key, value in data.items()}
    return {}


def resolve_port(port: str, platform: str | None = None) -> str:
    platform = os.name if platform is None else platform
    if platform == "nt" or not re.fullmatch(r"COM\d+", port.strip(), re.IGNORECASE):
        return port
    mapped = _mapping().get(port.strip().upper())
    if not mapped:
        raise RuntimeError(f"{port} 在本机没有对应的串口设备：在 {LOCAL_MAP} 或 DOBOT_SERIAL_PORTS 里写上映射")
    return mapped
