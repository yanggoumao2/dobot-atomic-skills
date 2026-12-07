"""Server (fake backend) + HTTP stub perception service + SDK client, all in-process on loopback."""
import json
import tempfile
import threading
import unittest
import urllib.request
from argparse import Namespace
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

import ah_fixtures as fx
from agent_harness import sdk, stub_perception
from agent_harness.server import build_service, make_handler

DOWN = [180.0, 0.0, 90.0]


def serve(handler, ready: list):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    ready.append(httpd)
    return httpd


def namespace(perception: str, run_root: Path, synthetic: bool = True, fake_images: str | None = None) -> Namespace:
    return Namespace(backend="fake", allow_live=False, host="127.0.0.1", port=0, perception=perception, run_root=str(run_root), limits=None,
                     session=None, fake_images=fake_images, synthetic_calibration=synthetic)


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        cls.perception_httpd = serve(stub_perception.Handler, [])
        cls.service = build_service(namespace(f"http://127.0.0.1:{cls.perception_httpd.server_address[1]}", tmp / "server",
                                              fake_images=str(tmp / "none")), log=lambda *_: None)
        cls.httpd = serve(make_handler(cls.service), [])
        cls.url = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        cls.client_run = tmp / "client"
        sdk.connect(cls.url, run_dir=cls.client_run)

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.perception_httpd.shutdown()
        cls.tmp.cleanup()

    def test_01_full_loop(self):
        info = sdk.get_info()
        self.assertEqual(info["backend"], "fake")
        self.assertEqual(info["limits"]["max_speed_percent"], 30)

        obs = sdk.get_observation("top")
        self.assertTrue(obs["ok"] and obs["calibrated"] and obs["depth_path"])
        self.assertTrue(Path(obs["rgb_path"]).exists() and Path(obs["depth_path"]).exists())
        self.assertEqual(obs["T_world_cam"].shape, (4, 4))

        seg = sdk.segment_sam3_text_prompt(obs, "glass beaker")          # stub perception over HTTP
        self.assertEqual(seg["count"], 1)
        mask = seg["masks"][0]
        self.assertEqual(mask["mask"].shape, (obs["height"], obs["width"]))
        self.assertTrue(Path(mask["mask_path"]).exists())
        cloud = sdk.convert_depth_to_pointcloud(obs, mask)
        self.assertGreater(len(cloud), 1000)
        np.testing.assert_allclose(cloud[:, 2], 60.18, atol=0.5)             # the synthetic depth is the table plane
        # the stub mask is a disc around the image centre: its world centroid is what the synthetic camera looks at
        centroid = cloud.mean(axis=0)
        np.testing.assert_allclose(centroid[:2], [-150.0, -420.0], atol=15.0)
        pts = sdk.segment_sam3_point_prompt(obs, [[300, 200]], [1])
        self.assertAlmostEqual(float(np.mean(np.nonzero(pts["masks"][0]["mask"])[1])), 300, delta=2)
        molmo = sdk.point_prompt_molmo(obs, "beaker")
        self.assertEqual(molmo["points"], [[obs["width"] / 2, obs["height"] / 2]])

        # the agent plans a hover pose itself: 80 mm above where the closed fingertips would touch the cloud, tool down
        target = [float(centroid[0]), float(centroid[1]), float(centroid[2]) + 180.0 + 80.0]
        chosen = None
        for arm in ("right", "left"):
            ik = sdk.solve_ik(arm, target, DOWN)
            if ik.get("reachable") and ik.get("safe"):
                chosen = arm
                break
        self.assertEqual(chosen, "right")
        before = sdk.get_state("right")
        res = sdk.goto_pose("right", target, DOWN, speed=10)
        self.assertTrue(res["ok"], res)
        self.assertLess(res["error_mm"], 1.0)
        after = sdk.get_state("right")
        np.testing.assert_allclose(after["tcp_world"]["xyz"], target, atol=0.5)
        self.assertNotEqual(before["tcp_world"]["xyz"], after["tcp_world"]["xyz"])

        # out of the workspace: refused, structured, and the arm stays where it was
        bad = sdk.goto_pose("right", [900.0, -450.0, 400.0], DOWN, speed=10)
        self.assertFalse(bad["ok"])
        self.assertTrue(bad["refused"])
        self.assertEqual(bad["reason"], "outside_workspace")
        np.testing.assert_allclose(sdk.get_state("right")["tcp_world"]["xyz"], target, atol=0.5)
        fast = sdk.goto_pose("right", target, DOWN, speed=80)
        self.assertEqual(fast["reason"], "too_fast")

        # waypoints, joints, gripper
        wp = sdk.move_waypoints("right", [([target[0], target[1], target[2] + 40], DOWN), ([target[0] + 30, target[1], target[2] + 40], DOWN)], speed=10)
        self.assertTrue(wp["ok"], wp)
        mj = sdk.move_joints("right", sdk.get_state("right")["joints"], speed=10)
        self.assertTrue(mj["ok"], mj)
        self.assertTrue(sdk.close_gripper("right", code=100)["ok"])
        self.assertAlmostEqual(sdk.get_state("right")["gripper"]["code"], 100)
        self.assertTrue(sdk.close_gripper("right", width_mm=30)["ok"])
        self.assertTrue(sdk.open_gripper("right")["ok"])
        self.assertEqual(sdk.close_gripper("right", code=999)["reason"], "bad_gripper_value")
        self.assertTrue(sdk.validate_motion("right", waypoints=[(target, DOWN)])["dry_run"])

        # wrist camera: no hand-eye file with synthetic calibration => uses the synthetic mount, calibrated
        wrist = sdk.get_observation("left_wrist")
        self.assertTrue(wrist["ok"])
        front = sdk.get_observation("front")
        self.assertIsNone(front["T_world_cam"])
        with self.assertRaises(sdk.BenchError):
            sdk.convert_depth_to_pointcloud(front)

    def test_02_logs_written(self):
        sdk.get_observation("top")
        sdk.goto_pose("right", [900.0, -450.0, 400.0], DOWN)
        server_log = [json.loads(l) for l in (self.service.run_dir / "calls.jsonl").read_text().splitlines()]
        names = [r["endpoint"] for r in server_log]
        self.assertIn("observe", names)
        self.assertIn("goto_pose", names)
        refused = [r for r in server_log if r["endpoint"] == "goto_pose" and r["response"].get("reason") == "outside_workspace"]
        self.assertTrue(refused)
        self.assertNotIn("rgb_png_b64\": \"iVBOR", json.dumps(server_log))     # images are elided in the log, saved as files
        self.assertTrue(any(p.suffix == ".png" for p in (self.service.run_dir / "images").iterdir()))
        client_log = [json.loads(l) for l in (self.client_run / "calls.jsonl").read_text().splitlines()]
        self.assertGreaterEqual(len(client_log), 10)
        self.assertTrue(any(p.name.endswith("_depth.npy") for p in (self.client_run / "images").iterdir()))

    def test_03_stop_and_latch(self):
        self.assertTrue(sdk.stop()["ok"])
        self.assertNotIn("latched_stop_file", sdk.stop())                              # plain stop does not latch
        self.assertFalse((self.service.run_root / "STOP").exists())
        sdk.stop(latch=True)
        self.assertTrue((self.service.run_root / "STOP").exists())
        r = sdk.goto_pose("right", [-100, -450, 400], DOWN)
        self.assertEqual(r["reason"], "stop_file")
        self.assertEqual(sdk.close_gripper("right", code=100)["reason"], "stop_file")
        (self.service.run_root / "STOP").unlink()
        self.assertTrue(sdk.open_gripper("right")["ok"])

    def test_04_http_robustness(self):
        req = urllib.request.Request(self.url + "/api/goto_pose", data=b"{not json", headers={"Content-Type": "application/json"})
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req)
        self.assertEqual(ctx.exception.code, 400)
        out = json.loads(urllib.request.urlopen(urllib.request.Request(self.url + "/api/nope", data=b"{}")).read())
        self.assertEqual(out["reason"], "unknown_endpoint")
        out = json.loads(urllib.request.urlopen(urllib.request.Request(self.url + "/api/goto_pose", data=b'{"arm": "right"}')).read())
        self.assertEqual(out["reason"], "bad_input")
        self.assertEqual(sdk.set_obstacles([{"name": "x"}])["reason"], "bad_input")
        self.assertTrue(sdk.set_obstacles([{"name": "cup", "x": 0, "y": -300, "radius": 30, "z_bottom": 60, "z_top": 120}])["ok"])
        names = [o["name"] for o in sdk.get_scene()["obstacles"]]
        self.assertIn("cup", names)
        self.assertIn("rack", names)
        unknown = sdk.segment_sam3_point_prompt({"obs_id": "top-9999", "width": 1, "height": 1}, [[1, 1]])
        self.assertEqual(unknown["reason"], "unknown_obs")


class PerceptionDown(unittest.TestCase):
    def test_unavailable_service_is_reported_not_raised(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = build_service(namespace("http://127.0.0.1:1", Path(tmp) / "s", fake_images=str(Path(tmp) / "none")), log=lambda *_: None)
            httpd = serve(make_handler(service), [])
            try:
                sdk.connect(f"http://127.0.0.1:{httpd.server_address[1]}", run_dir=Path(tmp) / "c")
                obs = sdk.get_observation("top")
                out = sdk.segment_sam3_text_prompt(obs, "beaker")
                self.assertFalse(out["ok"])
                self.assertEqual(out["reason"], "perception_unavailable")
            finally:
                httpd.shutdown()


@unittest.skipUnless(fx.HAVE_CALIBRATION and fx.HAVE_CV2, "needs calibration-data and cv2")
class RealCalibrationRecordedFrames(unittest.TestCase):
    def test_top_cloud_lies_on_the_table_inside_the_platform(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = build_service(namespace("stub", Path(tmp) / "s", synthetic=False), log=lambda *_: None)
            httpd = serve(make_handler(service), [])
            try:
                sdk.connect(f"http://127.0.0.1:{httpd.server_address[1]}", run_dir=Path(tmp) / "c")
                obs = sdk.get_observation("top")
                self.assertEqual((obs["width"], obs["height"]), (1280, 720))
                seg = sdk.segment_sam3_text_prompt(obs, "anything")
                cloud = sdk.convert_depth_to_pointcloud(obs, seg["masks"][0], stride=4)
                self.assertGreater(len(cloud), 500)
                np.testing.assert_allclose(cloud[:, 2], 60.18, atol=1.0)
                self.assertTrue(-600 < cloud[:, 0].mean() < 300 and -950 < cloud[:, 1].mean() < -100, cloud.mean(axis=0))
            finally:
                httpd.shutdown()


if __name__ == "__main__":
    unittest.main()
