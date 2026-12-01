"""Linux-host shims: gripper port mapping and the file-based software stop."""

import os
import unittest
from unittest import mock

from dobot_control.gripper import port_map


class PortMapTest(unittest.TestCase):
    def test_windows_and_device_paths_pass_through(self):
        self.assertEqual(port_map.resolve_port("COM7", platform="nt"), "COM7")
        self.assertEqual(port_map.resolve_port("/dev/ttyUSB0", platform="posix"), "/dev/ttyUSB0")

    def test_env_mapping_wins_on_linux(self):
        with mock.patch.dict(os.environ, {"DOBOT_SERIAL_PORTS": "COM7=/dev/a, com8=/dev/b"}):
            self.assertEqual(port_map.resolve_port("COM7", platform="posix"), "/dev/a")
            self.assertEqual(port_map.resolve_port("COM8", platform="posix"), "/dev/b")

    def test_unmapped_com_port_refuses_instead_of_guessing(self):
        with mock.patch.dict(os.environ, {"DOBOT_SERIAL_PORTS": "COM8=/dev/b"}):
            with self.assertRaises(RuntimeError):
                port_map.resolve_port("COM7", platform="posix")


@unittest.skipIf(os.name == "nt", "posix stop only")
class PosixStopTest(unittest.TestCase):
    def test_stop_file_stops(self):
        from chem_demo import run_neck_pick
        with mock.patch.object(run_neck_pick, "STOP_FILE") as stop_file:
            stop_file.exists.return_value = True
            self.assertTrue(run_neck_pick._stop_key())
            stop_file.exists.return_value = False
            with mock.patch("sys.stdin") as stdin:
                stdin.isatty.return_value = False
                self.assertFalse(run_neck_pick._stop_key())


if __name__ == "__main__":
    unittest.main()
