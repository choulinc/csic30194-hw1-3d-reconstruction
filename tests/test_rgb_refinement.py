"""Native checks for the separate RGB-assisted refinement treatment."""
import importlib.util
import unittest

import numpy as np

AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ('open3d', 'cv2'))


@unittest.skipUnless(AVAILABLE, 'Native Open3D/OpenCV are unavailable')
class RGBRefinementTests(unittest.TestCase):
    def test_textured_nonplanar_cloud_recovers_motion_and_reports_actual_metrics(self):
        import copy
        import utils
        from scripts.reconstruct_rgb_guarded import RGBRefinement
        y, x = np.mgrid[:35, :35]
        points = np.column_stack((x.ravel() * .012, y.ravel() * .012,
                                  1.2 + .08 * np.sin(x.ravel() / 4) + .05 * np.cos(y.ravel() / 5)))
        source = utils.o3d.geometry.PointCloud()
        source.points = utils.o3d.utility.Vector3dVector(points)
        source.colors = utils.o3d.utility.Vector3dVector(np.column_stack(
            ((x.ravel() % 9) / 8, (y.ravel() % 11) / 10, (np.sin(x.ravel() / 3) + 1) / 2)))
        source.estimate_normals(utils.o3d.geometry.KDTreeSearchParamHybrid(radius=.06, max_nn=30))
        expected = np.eye(4)
        angle = .035
        expected[:3, :3] = [[np.cos(angle), 0, np.sin(angle)], [0, 1, 0],
                            [-np.sin(angle), 0, np.cos(angle)]]
        expected[:3, 3] = [.025, .004, -.015]
        target = copy.deepcopy(source)
        target.transform(expected)
        treatment = RGBRefinement(utils.local_icp_algorithm, [0, 1])
        result = treatment(source, target, np.eye(4), .08)
        np.testing.assert_allclose(result.transformation, expected, atol=2e-3)
        actual = utils.o3d.pipelines.registration.evaluate_registration(
            source, target, .08, result.transformation)
        self.assertAlmostEqual(result.fitness, actual.fitness)
        self.assertAlmostEqual(result.inlier_rmse, actual.inlier_rmse)
        self.assertTrue(treatment.records[0]['selected'].startswith('rgb_'))

    def test_empty_pair_stops_instead_of_fabricating_a_supported_identity_pose(self):
        import utils
        from scripts.reconstruct_rgb_guarded import RGBRefinement
        treatment = RGBRefinement(utils.local_icp_algorithm, [0, 1])
        empty = utils.o3d.geometry.PointCloud()
        with self.assertRaisesRegex(RuntimeError, 'No supported pose'):
            treatment(empty, empty, np.eye(4), .08)
        self.assertIsNone(treatment.records[0]['selected'])


if __name__ == '__main__':
    unittest.main()
