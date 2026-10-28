"""Native Open3D smoke checks; skipped when actual runtime is unavailable.

These tests use a deterministic synthetic fixture. Passing them is not evidence
of successful apartment reconstruction or a substitute for the required runs.
"""
import importlib.util
from pathlib import Path
import unittest

import numpy as np


AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ("open3d", "cv2"))


@unittest.skipUnless(AVAILABLE, "native Open3D and OpenCV are not installed")
class NativeOpen3DChecks(unittest.TestCase):
    def test_native_unprojection_preprocessing_and_identity_point_to_plane_icp(self):
        import open3d as o3d
        import utils
        y, x = np.mgrid[:40, :40]
        depth = 1.5 + 0.2 * np.sin(x / 5) + 0.1 * np.cos(y / 7)
        rgb = np.zeros((40, 40, 3), dtype=np.uint8)
        cloud = utils.depth_image_to_point_cloud(rgb, depth, 40, 40, 70)
        down, features = utils.preprocess_point_cloud(cloud, 0.03)
        self.assertIsInstance(cloud, o3d.geometry.PointCloud)
        self.assertTrue(down.has_normals())
        self.assertEqual(np.asarray(features.data).shape, (33, len(down.points)))
        result = utils.local_icp_algorithm(down, down, np.eye(4), 0.045)
        np.testing.assert_allclose(result.transformation, np.eye(4), atol=1e-8)
        self.assertGreater(result.fitness, 0.99)


if __name__ == "__main__":
    unittest.main(verbosity=2)
