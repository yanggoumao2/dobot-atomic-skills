import math
import unittest

import numpy as np

import ah_fixtures as fx
from agent_harness import frames as F
from agent_harness.calib import Calibration


class RpyTests(unittest.TestCase):
    def test_matches_controller_convention_module(self):
        from task_skills.chemistry.geometry import euler_zyx_to_matrix, matrix_to_euler_zyx
        rng = np.random.default_rng(1)
        for _ in range(50):
            rpy = rng.uniform(-170, 170, 3)
            rpy[1] = rng.uniform(-80, 80)
            np.testing.assert_allclose(F.rot_from_rpy(rpy), np.array(euler_zyx_to_matrix(rpy.tolist())), atol=1e-12)
            np.testing.assert_allclose(F.rpy_from_rot(F.rot_from_rpy(rpy)), rpy, atol=1e-9)
        # degenerate |ry| = 90: free degree folded into rz, rx = 0, like geometry.matrix_to_euler_zyx
        R = F.rot_from_rpy([-5.776, -90.0, 0.0])
        self.assertEqual(F.rpy_from_rot(R)[0], 0.0)
        np.testing.assert_allclose(F.rot_from_rpy(F.rpy_from_rot(R)), R, atol=1e-9)
        np.testing.assert_allclose(F.rpy_from_rot(R), list(matrix_to_euler_zyx(R.tolist())), atol=1e-9)


class LeftRightTests(unittest.TestCase):
    def test_synthetic_transform_matches_documented_numbers(self):
        T = Calibration.synthetic().T_world_left
        xyz, rpy = F.matrix_to_pose(T)
        np.testing.assert_allclose(xyz, [16.0, -1062.0, -3.0], atol=1e-9)
        self.assertAlmostEqual(rpy[2], -178.6, places=6)
        # a point 100 mm in front of the left base (left y = -100) is ~962 mm from the right base along y
        p = F.transform_points(T, np.array([[0.0, -100.0, 0.0]]))[0]
        self.assertAlmostEqual(p[1], -1062.0 + 100.0 * math.cos(math.radians(1.4)), delta=0.5)

    def test_round_trip_right_left(self):
        calib = Calibration.synthetic()
        rng = np.random.default_rng(2)
        for _ in range(30):
            xyz, rpy = rng.uniform(-400, 400, 3), rng.uniform(-170, 170, 3)
            rpy[1] = rng.uniform(-80, 80)
            wx, wr = F.pose_base_to_world(calib.T_world_left, xyz, rpy)
            bx, br = F.pose_world_to_base(calib.T_world_left, wx, wr)
            np.testing.assert_allclose(bx, xyz, atol=1e-9)
            np.testing.assert_allclose(F.rot_from_rpy(br), F.rot_from_rpy(rpy), atol=1e-9)
        np.testing.assert_allclose(F.invert(calib.T_world_left) @ calib.T_world_left, np.eye(4), atol=1e-12)

    def test_right_arm_world_equals_base(self):
        calib = Calibration.synthetic()
        wx, wr = F.pose_base_to_world(calib.T_world_base("right"), [1, 2, 3], [10, 20, 30])
        np.testing.assert_allclose(wx, [1, 2, 3])
        np.testing.assert_allclose(wr, [10, 20, 30], atol=1e-9)

    @unittest.skipUnless(fx.HAVE_CALIBRATION and fx.HAVE_CV2, "needs calibration-data and cv2")
    def test_real_calibration_left_in_right(self):
        calib = Calibration.load()
        xyz, rpy = F.matrix_to_pose(calib.T_world_left)
        np.testing.assert_allclose(xyz, [16.0, -1062.0, -3.0], atol=3.0)      # spec: approx (+16, -1062, -3)
        self.assertAlmostEqual(rpy[2], -178.6, delta=0.3)
        self.assertLess(abs(rpy[0]) + abs(rpy[1]), 0.1)                         # bases are levelled


class CameraTests(unittest.TestCase):
    @unittest.skipUnless(fx.HAVE_CALIBRATION and fx.HAVE_CV2, "needs calibration-data and cv2")
    def test_pixel_to_world_on_real_top_calibration(self):
        """Known calibration sample: the demo's own Camera.ray_to_plane (cw Z convention) must agree with the SDK
        maths (numpy undistortion, real Z = cw - 180) for pixels all over the image, and project() must invert it."""
        import cv2
        from agent_harness import sdk
        from chem_demo.camera_drift import load_corrected_camera
        from vision_pick.cup_locate import DEFAULT_SESSION
        cam = load_corrected_camera(DEFAULT_SESSION, "right")
        calib = Calibration.load()
        obs = {"camera": "top", "K": calib.top_K, "dist": calib.top_dist, "T_world_cam": calib.T_world_top, "depth_path": None}
        for (u, v) in [(640, 360), (100, 80), (1200, 650), (300, 600), (900, 120)]:
            for z_cw in (240.18, 339.73):
                ref = cam.ray_to_plane((u, v), z_cw)
                got = sdk.pixel_to_world(obs, u, v, z=z_cw - F.FINGERTIP_FROM_FLANGE_MM)
                np.testing.assert_allclose(got[:2], ref[:2], atol=1e-6)
                self.assertAlmostEqual(got[2], z_cw - 180.0, places=6)
                px = cam.project(np.array([[ref[0], ref[1], ref[2]]]))[0]       # demo projection (OpenCV distortion)
                np.testing.assert_allclose(sdk.world_to_pixel(obs, got), px, atol=1e-3)
                np.testing.assert_allclose(px, [u, v], atol=1e-3)

    def test_undistort_roundtrip_numpy(self):
        K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
        dist = np.array([-0.2, 0.08, 0.001, -0.002, 0.0])
        T = np.eye(4)
        pts = np.array([[0.1, -0.05, 1.0], [-0.4, 0.3, 1.0], [0.3, 0.2, 1.0]])
        from agent_harness import sdk
        obs = {"camera": "t", "K": K, "dist": dist, "T_world_cam": T}
        for p in pts:
            px = sdk.world_to_pixel(obs, p * 800.0)
            back = sdk.pixel_to_world(obs, px[0], px[1], z=800.0)
            np.testing.assert_allclose(back, p * 800.0, atol=1e-6)

    def test_cw_to_real(self):
        T_cw = F.pose_to_matrix([16, -1062, -3], [0, 0, -178.6])
        real = F.cw_to_real_transform(T_cw)
        # pure yaw about Z: real translation == cw translation (the Z shift cancels)
        np.testing.assert_allclose(real[:3, 3], T_cw[:3, 3], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
