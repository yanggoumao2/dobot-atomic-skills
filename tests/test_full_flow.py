"""run_full_flow orchestration: stage order, arguments handed to each stage, stop on the first failure."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from chem_demo import run_full_flow as flow


class FakeProc:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")

    def wait(self, timeout=None):
        return 0

    def poll(self):
        return 0


class _Running:
    def poll(self):
        return None


def fake_recorder(out, frames=30):
    out.mkdir(parents=True, exist_ok=True)
    video = out / "c920.mkv"
    video.write_bytes(b"")                       # the real file stays 0 bytes for the first 4 MB
    (out / "c920.progress").write_text(f"frame={frames}\nprogress=continue\n", encoding="utf-8")
    return _Running(), video, 0.0


class RecorderStartTest(unittest.TestCase):
    def test_started_means_frames_encoded_not_file_size(self):
        # 12-02 20:42: a good recording still had a 0-byte file after 10 s and was given up on;
        # 12-02 20:11: a recorder with the camera open but no frames held the C920 for the whole flow
        with TemporaryDirectory() as tmp:
            rec = fake_recorder(Path(tmp), frames=0)
            with patch.object(flow.time, "sleep"), \
                    patch.object(flow.time, "monotonic", side_effect=[0.0, 0.0, 12.0, 26.0]):
                self.assertFalse(flow.recording_started(rec))
            rec = fake_recorder(Path(tmp), frames=12)
            self.assertEqual(rec[1].stat().st_size, 0)
            self.assertTrue(flow.recording_started(rec))


SCENE = {"dropper": {"xy": [-321.0, -322.0], "top": 150.5, "source": "top camera"},
         "rod": {"xy": [-381.0, -296.0], "top": 176.2, "source": "top camera"}}
BEAKER = {"xy": [-295.4, -387.6], "rim": 82.0, "radius": 39.1, "source": "segmentation"}


def fake_see_rack(args, out, scene):
    scene.update({k: dict(v) for k, v in SCENE.items()})
    scene["rack_zone_file"] = "rack/rack_items.json"
    return None


def fake_target_beaker(locate_json, scene):
    scene["beaker"] = dict(BEAKER)
    return None


class FullFlowTest(unittest.TestCase):
    def run_flow(self, argv, codes, see_rack=fake_see_rack):
        calls = []

        def fake_stage(stage, argv_s, env_extra=None):
            calls.append((stage, argv_s, env_extra or {}))
            return codes.get(stage, 0)

        with TemporaryDirectory() as tmp, \
                patch.object(flow, "DATA", Path(tmp)), \
                patch.object(flow, "ROOT", Path(tmp)), \
                patch.object(flow, "arms_ready", return_value=None), \
                patch.object(flow, "see_rack", side_effect=see_rack), \
                patch.object(flow, "target_beaker", side_effect=fake_target_beaker), \
                patch.object(flow, "start_locate",
                             side_effect=lambda out: FakeProc(out / "locate" / "locate.json")), \
                patch.object(flow, "run_stage", side_effect=fake_stage), \
                patch.object(flow, "disable_both") as disable, \
                patch("chem_demo.run_handoff._start_recording", side_effect=lambda out: fake_recorder(out)), \
                patch.object(flow.time, "sleep"), \
                patch.object(flow, "finish_recording") as finish:
            self.finished = finish
            self.disabled = disable
            code = flow.main(argv)
        return code, calls

    def test_live_runs_three_stages_in_order_with_demo_arguments(self):
        code, calls = self.run_flow(["--live"], {})
        self.assertEqual(code, 0)
        self.assertEqual([c[0] for c in calls], ["bottle", "beaker", "titrate", "stir"])
        bottle, beaker, titrate, stir = (c[1] for c in calls)
        self.assertIn("--stir", stir)
        self.assertEqual(stir[stir.index("--bulb-top") + 1], "176.2")                  # from the top camera
        self.assertEqual(stir[stir.index("--bulb-xy") + 1:stir.index("--bulb-xy") + 3], ["-381.0", "-296.0"])
        for stage_args in (titrate, stir):                                              # beaker from segmentation
            self.assertEqual(stage_args[stage_args.index("--beaker-xy") + 1:stage_args.index("--beaker-xy") + 3],
                             ["-295.4", "-387.6"])
            self.assertEqual(stage_args[stage_args.index("--beaker-rim") + 1], "82.0")
            self.assertEqual(stage_args[stage_args.index("--rack-zone") + 1], "rack/rack_items.json")
        self.assertEqual(stir[stir.index("--grip-depth") + 1], "70.0")
        envs = [c[2] for c in calls]
        self.assertTrue(all(e.get("CHEM_FLOW_KEEP_ENABLED") == "1" for e in envs))   # never disabled in between
        self.assertEqual(envs[0].get("CHEM_FLOW_LEFT_STAY"), "1")
        self.assertIn("--resume", beaker)                                               # left starts above the bottle
        self.assertIn("--then-pour", bottle)
        self.assertIn("--no-front", bottle)                                             # the recorder owns the C920
        self.assertTrue(all(e.get("CHEM_FLOW_NO_FRONT") == "1" for e in envs))
        self.assertTrue(all(e.get("CHEM_FLOW_FAST") == "1" for e in envs))
        self.finished.assert_called_once()
        self.assertIn("--path-clear", bottle)
        self.assertEqual(bottle[bottle.index("--workspace-margin") + 1], "60.0")
        self.assertIn("--fast", beaker)
        self.assertEqual(beaker[beaker.index("--target-xy") + 1:beaker.index("--target-xy") + 3], ["-295.4", "-387.6"])
        self.assertEqual(beaker[beaker.index("--target-rim") + 1], "82.0")              # seen now, not stored
        self.assertEqual(beaker[beaker.index("--aim-shift") + 1:beaker.index("--aim-shift") + 3], ["0.0", "0.0"])           # vision centre: no stored-target fix
        self.assertTrue(beaker[beaker.index("--locate") + 1].endswith("locate.json"))
        self.assertEqual(titrate[titrate.index("--suck-code") + 1], "29")
        self.assertNotIn("--allow-no-ref", titrate)        # no blind grasp without the centring reference
        self.assertEqual(envs[2].get("CHEM_FLOW_RIGHT_STAY"), "1")        # titration ends at the hover
        self.assertEqual(envs[3].get("CHEM_FLOW_RIGHT_FROM_HOVER"), "1")  # the rod is fetched from there
        self.assertEqual(titrate[titrate.index("--bulb-xy") + 1:titrate.index("--bulb-xy") + 3], ["-321.0", "-322.0"])
        self.assertEqual(titrate[titrate.index("--bulb-top") + 1], "150.5")

    def test_failed_recording_attempts_stop_their_ffmpeg_and_the_flow_still_runs(self):
        with patch.object(flow, "recording_started", return_value=False), \
                patch("chem_demo.run_handoff._stop_recording") as stop:
            code, calls = self.run_flow(["--live", "--from", "titrate"], {})
        self.assertEqual(code, 0)
        self.assertEqual([c[0] for c in calls], ["titrate", "stir"])
        self.assertEqual(stop.call_count, 3)            # every attempt's ffmpeg stopped, none left running
        self.finished.assert_not_called()

    def test_rack_not_seen_refuses_to_start_instead_of_using_stored_positions(self):
        code, calls = self.run_flow(["--live"], {}, see_rack=lambda args, out, scene: "试管架上没认出滴管")
        self.assertEqual(code, 1)
        self.assertEqual(calls, [])                                                     # nothing ran

    def test_failure_stops_the_remaining_stages(self):
        code, calls = self.run_flow(["--live"], {"beaker": 1})
        self.assertEqual(code, 1)
        self.assertEqual([c[0] for c in calls], ["bottle", "beaker"])
        self.disabled.assert_called_once()                                              # arms disabled on failure

    def test_preflight_moves_nothing(self):
        code, calls = self.run_flow(["--preflight"], {})
        self.assertEqual(code, 0)
        self.disabled.assert_not_called()
        for _, argv_s, _env in calls:
            self.assertNotIn("--live", argv_s)
            self.assertIn("--preflight", argv_s)

    def test_from_beaker_skips_the_bottle(self):
        code, calls = self.run_flow(["--live", "--from", "beaker"], {})
        self.assertEqual([c[0] for c in calls], ["beaker", "titrate", "stir"])
        self.assertNotIn("--resume", calls[0][1])                                       # left starts at the photo pose


if __name__ == "__main__":
    unittest.main()


class RodTopMemoryTest(unittest.TestCase):
    """The top depth reads the rod ~30 mm low; the last wrist value is used only for the same tube."""

    def write_run(self, root, name, xy, top):
        d = root / "calibration-data" / "chem-demo" / "dropper" / name
        d.mkdir(parents=True)
        (d / "dropper_run.json").write_text(
            '{"plan": {"bulb_xy": [%f, %f], "bulb_top_above_table": %f}}' % (xy[0], xy[1], top), encoding="utf-8")

    def test_same_tube_uses_the_wrist_value_moved_rod_does_not(self):
        with TemporaryDirectory() as tmp, patch.object(flow, "ROOT", Path(tmp)):
            self.write_run(Path(tmp), "live-lift-stir-20261202_214709", (-384.8, -299.7), 201.9)
            self.assertEqual(flow.last_rod_top([-381.1, -291.3])["top"], 201.9)   # 9 mm away: same tube
            self.assertIsNone(flow.last_rod_top([-320.0, -300.0]))               # moved: top camera only


class LabelByWristTest(RodTopMemoryTest):
    def test_two_blue_tops_of_equal_height_are_told_apart_by_the_last_wrist_positions(self):
        with TemporaryDirectory() as tmp, patch.object(flow, "ROOT", Path(tmp)):
            self.write_run(Path(tmp), "live-lift-titrate-20261202_214517", (-312.3, -305.7), 154.9)
            self.write_run(Path(tmp), "live-lift-stir-20261202_214709", (-384.8, -299.7), 201.9)
            seen = [{"xy": [-314.3, -307.4]}, {"xy": [-376.5, -285.3]}]
            got = flow.label_by_last_wrist(seen)
            self.assertIs(got["dropper"], seen[0])
            self.assertIs(got["rod"], seen[1])
            moved = [{"xy": [-250.0, -307.4]}, {"xy": [-376.5, -285.3]}]       # dropper moved: no guess
            self.assertIsNone(flow.label_by_last_wrist(moved))
