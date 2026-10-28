"""Math and native metric checks for the separate optional planar treatment."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
import copy

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
try:
    spec = importlib.util.spec_from_file_location('hw1_planar_treatment', ROOT / 'scripts/reconstruct_planar.py')
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
except (ImportError, OSError):
    module = None


@unittest.skipIf(module is None, 'Native reconstruction dependencies unavailable')
class PlanarTreatmentTests(unittest.TestCase):
    def result(self, name, fitness, rmse, translation=0.1, yaw=0.0):
        transform = np.eye(4)
        transform[0, 3] = translation
        transform[:3, :3] = [[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]]
        return module.Candidate(name, SimpleNamespace(transformation=transform, fitness=fitness,
                               inlier_rmse=rmse), transform.copy(), fitness, rmse)

    def test_projection_preserves_horizontal_motion_and_uses_camera_y_axis(self):
        original = self.result('coarse', 1, 0, translation=0.2, yaw=np.deg2rad(12)).result.transformation
        original[1, 3] = 0.17
        original[2, 3] = -0.1
        projected = module.project_to_planar(original)
        self.assertAlmostEqual(projected[1, 3], 0)
        np.testing.assert_allclose(projected[[0, 2], 3], original[[0, 2], 3])
        np.testing.assert_allclose(projected[:3, :3], original[:3, :3], atol=1e-14)
        np.testing.assert_allclose(projected[1], [0, 1, 0, 0], atol=1e-14)

    def test_projection_is_nearest_yaw_rotation_for_a_tilted_rotation(self):
        from scipy.spatial.transform import Rotation
        original = np.eye(4)
        original[:3, :3] = Rotation.from_euler('xyz', [0.23, 0.31, -0.17]).as_matrix()
        projected = module.project_to_planar(original)
        error = np.linalg.norm(original[:3, :3] - projected[:3, :3])
        for yaw in np.linspace(-np.pi, np.pi, 1001):
            candidate = self.result('coarse', 1, 0, yaw=yaw).result.transformation
            self.assertLessEqual(error, np.linalg.norm(original[:3, :3] - candidate[:3, :3]) + 1e-12)

    def test_planar_composition_cannot_accumulate_vertical_drift(self):
        first = self.result('coarse', 1, 0, translation=0.2, yaw=0.1).result.transformation
        transform = np.eye(4)
        for _ in range(100):
            transform = transform @ module.project_to_planar(first)
        self.assertEqual(transform[1, 3], 0)
        np.testing.assert_allclose(transform[1], [0, 1, 0, 0], atol=1e-13)

    def test_selection_uses_actual_fitness_then_rmse_then_exact_coarse_tie(self):
        coarse = self.result('coarse', 0.8, 0.01)
        fallback = self.result('identity_fallback', 0.9, 0.02)
        self.assertIs(module.choose_candidate([coarse, fallback]), fallback)
        fallback.result.fitness = 0.8
        self.assertIs(module.choose_candidate([coarse, fallback]), coarse)
        fallback.result.inlier_rmse = 0.01
        self.assertIs(module.choose_candidate([fallback, coarse]), coarse)

    def test_motion_bounds_reject_high_fitness_but_impossible_pose(self):
        wrong = self.result('coarse', 1.0, 0, translation=1.0)
        fallback = self.result('identity_fallback', 0.7, 0.03)
        self.assertIs(module.choose_candidate([wrong, fallback]), fallback)
        fallback.result.transformation[0, 3] = 1.0
        with self.assertRaisesRegex(RuntimeError, 'Neither'):
            module.choose_candidate([wrong, fallback])
        with self.assertRaisesRegex(ValueError, 'consecutive'):
            module.require_full_consecutive_frames([1, 2, 4])
        with self.assertRaisesRegex(ValueError, 'Gapped'):
            module.require_full_consecutive_frames([1, 2, 3], [1, 3])

    def test_acquisition_config_checks_level_camera_calibration_and_action_bounds(self):
        good = {'camera': {'orientation': [0, 0, 0], 'position': [0, 1.5, 0],
                           'width': 512, 'height': 512, 'hfov': 120},
                'agent': {'move_forward': .2, 'move_backward': .2, 'turn_left': 6, 'turn_right': 6}}
        intrinsics = {'width': 512, 'height': 512, 'hfov': 120}
        result = module.validate_acquisition(good, intrinsics)
        self.assertEqual(result['camera_intrinsics']['hfov'], 120)
        for section, key, value in [('camera', 'orientation', [.1, 0, 0]),
                                    ('camera', 'position', [.1, 1.5, 0]),
                                    ('camera', 'hfov', 90),
                                    ('agent', 'move_forward', .4),
                                    ('agent', 'turn_left', 11)]:
            with self.subTest(section=section, key=key):
                invalid = copy.deepcopy(good)
                invalid[section][key] = value
                with self.assertRaises(ValueError):
                    module.validate_acquisition(invalid, intrinsics)

    def test_returned_metrics_are_native_evaluation_of_projected_transform(self):
        rng = np.random.default_rng(7)
        points = rng.normal(size=(80, 3))
        truth = self.result('coarse', 1, 0, translation=0.12, yaw=0.05).result.transformation
        source = module.utils.o3d.geometry.PointCloud()
        target = module.utils.o3d.geometry.PointCloud()
        source.points = module.utils.o3d.utility.Vector3dVector(points)
        target.points = module.utils.o3d.utility.Vector3dVector(points @ truth[:3, :3].T + truth[:3, 3])
        tilted = truth.copy()
        tilted[1, 3] = 0.04
        calls = []
        def native(_source, _target, initial, threshold):
            calls.append(initial.copy())
            transform = tilted if len(calls) == 1 else np.eye(4)
            return SimpleNamespace(transformation=transform, fitness=0.123, inlier_rmse=999.0)
        treatment = module.PlanarRefinement(native, [1, 2])
        result = treatment(source, target, tilted, 0.025)
        expected = module.utils.o3d.pipelines.registration.evaluate_registration(source, target, 0.025, truth)
        np.testing.assert_allclose(result.transformation, truth, atol=1e-14)
        self.assertAlmostEqual(result.fitness, expected.fitness)
        self.assertAlmostEqual(result.inlier_rmse, expected.inlier_rmse)
        self.assertNotEqual(result.fitness, 0.123)
        self.assertEqual(treatment.counts['coarse'], 1)
        self.assertEqual(len(calls), 2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
