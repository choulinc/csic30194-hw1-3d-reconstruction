"""Run-manifest bookkeeping tests independent of native registration libraries."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


class RunSummaryContracts(unittest.TestCase):
    def test_summary_records_actual_processed_stems_and_nonfinite_metric_as_null(self):
        fake_api = types.ModuleType("api")
        fake_api._workspace_for_experiment_file = lambda path: str(Path(path).parent)
        fake_api._pair_frames = lambda path: [(str(stem), "rgb", "depth") for stem in (10, 20, 30)]
        fake_api._floor_from_batch_name = lambda name: int(name.split("_")[0][5:])
        fake_utils = types.ModuleType("utils")
        fake_utils.__file__ = str(ROOT / "utils.py")
        fake_utils._trajectory_data = lambda predicted, data_root, frames: (
            None, None, np.array([0], dtype=int))
        with mock.patch.dict(sys.modules, {"api": fake_api, "utils": fake_utils}):
            spec = importlib.util.spec_from_file_location("_hw1_summary_under_test", ROOT / "reconstruct.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        class Positions(np.ndarray):
            pass
        predicted = np.zeros((2, 3)).view(Positions)
        predicted.frame_stems = (10, 30)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            experiment = folder / "exp.ttl"
            experiment.write_text("# test fixture only\n")
            query = folder / "selection.rq"
            query.write_text("SELECT ?frameIndex WHERE {}\n")
            screenshot = folder / "reconstruction.png"
            screenshot.write_bytes(b"test fixture screenshot bytes")
            args = types.SimpleNamespace(experiment=str(experiment), voxel_size=0.05, seed=3,
                selection_query=str(query), run_note="Retain evidence-selected frames", no_vis=True)
            output = module._save_run_summary(args,
                {"exp_name": "exp", "batch_name": "floor2_capture"},
                "selected", str(folder), [10, 20, 30], predicted, float("inf"),
                str(screenshot), types.SimpleNamespace(points=[]), "open3d",
                {"total_execution_time_s": 4.0, "reconstruction_time_s": 3.0,
                 "evaluation_time_s": 0.5}, True)
            summary = json.loads(Path(output).read_text())
            self.assertEqual(summary["processed_frames"], [10, 30])
            self.assertEqual(summary["processed_frame_count"], 2)
            self.assertEqual(summary["evaluated_frame_count"], 1)
            self.assertEqual(summary["requested_frame_count"], 3)
            self.assertEqual(summary["capture_frame_count"], 3)
            self.assertEqual(summary["floor"], 2)
            self.assertIsNone(summary["mean_l2_m"])
            self.assertEqual(summary["seed"], 3)
            self.assertTrue(summary["written_to_turtle"])
            self.assertEqual(len(summary["query_sha256"]), 64)
            self.assertEqual(len(summary["utils_sha256"]), 64)
            self.assertEqual(Path(summary["reconstruction_image"]).read_bytes(), screenshot.read_bytes())
            self.assertNotEqual(Path(summary["reconstruction_image"]), screenshot)
            self.assertFalse(Path(output + ".tmp").exists())

    def test_segment_metadata_preserves_selection_gap_information(self):
        fake_api = types.ModuleType("api")
        fake_utils = types.ModuleType("utils")
        with mock.patch.dict(sys.modules, {"api": fake_api, "utils": fake_utils}):
            spec = importlib.util.spec_from_file_location("_hw1_segments_under_test", ROOT / "reconstruct.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        segments = module._segments_from_frames([8, 2, 1, 8, 9, 5])
        self.assertEqual(segments, [[1, 2], [5], [8, 9]])
        self.assertEqual(module._segment_metadata(segments), {"spliceCount": 2, "maxGapLength": 2})


if __name__ == "__main__":
    unittest.main(verbosity=2)
