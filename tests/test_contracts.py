"""Mathematical and pipeline contracts using test doubles for native libraries.

These tests execute the submitted NumPy geometry and control flow. The doubles
do not validate Open3D's registration, FPFH, rendering, or real scene accuracy.
Run native checks in test_native.py separately when dependencies are installed.
"""
import copy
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


class Cloud:
    def __init__(self, other=None):
        self.points = np.empty((0, 3), dtype=float)
        self.colors = np.empty((0, 3), dtype=float)
        self.normals = np.empty((0, 3), dtype=float)
        if other is not None:
            self.points = np.asarray(other.points).copy()
            self.colors = np.asarray(other.colors).copy()
            self.normals = np.asarray(other.normals).copy()

    def has_colors(self):
        return len(self.colors) == len(self.points) and len(self.points) > 0

    def has_normals(self):
        return len(self.normals) == len(self.points) and len(self.points) > 0

    def estimate_normals(self, search_param=None):
        self.normal_search = search_param
        self.normals = np.tile([0.0, 0.0, 1.0], (len(self.points), 1))

    def voxel_down_sample(self, voxel_size):
        result = Cloud(self)
        result.used_voxel_size = voxel_size
        return result

    def transform(self, transformation):
        self.points = self.points @ transformation[:3, :3].T + transformation[:3, 3]
        return self

    def select_by_index(self, indices):
        result = Cloud()
        result.points = self.points[indices].copy()
        if self.has_colors():
            result.colors = self.colors[indices].copy()
        if self.has_normals():
            result.normals = self.normals[indices].copy()
        return result

    def __iadd__(self, other):
        self.points = np.concatenate([self.points, other.points])
        if other.has_colors():
            self.colors = np.concatenate([self.colors, other.colors])
        return self


class LineSet:
    def __init__(self):
        self.points = np.empty((0, 3))
        self.lines = np.empty((0, 2), dtype=int)
        self.colors = np.empty((0, 3))

    def paint_uniform_color(self, color):
        self.colors = np.tile(color, (len(self.lines), 1))


class Params:
    def __init__(self, *args, **kwargs):
        self.args = args
        for key, value in kwargs.items():
            setattr(self, key, value)


class PointToPlane(Params):
    pass


class PointToPoint(Params):
    pass


class Feature:
    def __init__(self):
        self.data = np.empty((33, 0))

    def resize(self, rows, columns):
        self.data = np.empty((rows, columns))


def result(transform=None, fitness=0.8, rmse=0.02, correspondences=12):
    return types.SimpleNamespace(
        transformation=np.eye(4) if transform is None else np.array(transform).copy(),
        fitness=fitness, inlier_rmse=rmse,
        correspondence_set=np.array([[i, i] for i in range(correspondences)], dtype=int).reshape(-1, 2))


class Tree:
    """Tiny deterministic exact-NN double, adequate only for these small fixtures."""
    def __init__(self, points):
        self.points = np.asarray(points.points if hasattr(points, "points") else points)

    def query(self, points, *args, **kwargs):
        distances = np.linalg.norm(np.asarray(points)[:, None, :] - self.points[None, :, :], axis=2)
        indices = distances.argmin(axis=1)
        return distances[np.arange(len(points)), indices], indices

    def search_knn_vector_3d(self, point, k):
        distances = np.sum((self.points - point) ** 2, axis=1)
        indices = np.argsort(distances)[:k]
        return len(indices), indices.tolist(), distances[indices].tolist()


def load_test_module():
    reg = types.SimpleNamespace(
        Feature=Feature,
        compute_fpfh_feature=mock.Mock(side_effect=lambda cloud, params: types.SimpleNamespace(data=np.zeros((33, len(cloud.points))))),
        registration_ransac_based_on_feature_matching=mock.Mock(side_effect=lambda *a, **k: result()),
        registration_icp=mock.Mock(side_effect=lambda source, target, threshold, init, *a, **k: result(init)),
        evaluate_registration=mock.Mock(side_effect=lambda source, target, threshold, transform: result(transform)),
        TransformationEstimationPointToPlane=PointToPlane,
        TransformationEstimationPointToPoint=PointToPoint,
        CorrespondenceCheckerBasedOnEdgeLength=Params,
        CorrespondenceCheckerBasedOnDistance=Params,
        RANSACConvergenceCriteria=Params,
        ICPConvergenceCriteria=Params,
    )
    o3d = types.ModuleType("open3d")
    o3d.geometry = types.SimpleNamespace(PointCloud=Cloud, LineSet=LineSet,
        KDTreeSearchParamHybrid=Params, KDTreeFlann=Tree)
    o3d.utility = types.SimpleNamespace(
        Vector3dVector=lambda x: np.asarray(x, dtype=float).reshape(-1, 3).copy(),
        Vector2iVector=lambda x: np.asarray(x, dtype=int).reshape(-1, 2).copy(),
        random=types.SimpleNamespace(seed=mock.Mock()))
    o3d.pipelines = types.SimpleNamespace(registration=reg)
    o3d.visualization = types.SimpleNamespace(draw_geometries=mock.Mock())
    cv2 = types.ModuleType("cv2")
    cv2.IMREAD_COLOR = 1
    cv2.IMREAD_UNCHANGED = -1
    cv2.imread = mock.Mock()
    scipy = types.ModuleType("scipy")
    spatial = types.ModuleType("scipy.spatial")
    spatial.cKDTree = Tree
    spatial_transform = types.ModuleType("scipy.spatial.transform")
    # New implementation does quaternion math itself. This symbol allows tests
    # to load the original template while implementation is being completed.
    spatial_transform.Rotation = None
    with mock.patch.dict(sys.modules, {"open3d": o3d, "cv2": cv2, "scipy": scipy,
            "scipy.spatial": spatial, "scipy.spatial.transform": spatial_transform}):
        spec = importlib.util.spec_from_file_location("_hw1_contract_utils", ROOT / "utils.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module, o3d, cv2


class GeometryContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.utils, cls.o3d, cls.cv2 = load_test_module()

    def setUp(self):
        reg = self.o3d.pipelines.registration
        reg.registration_ransac_based_on_feature_matching.reset_mock()
        reg.registration_ransac_based_on_feature_matching.side_effect = lambda *a, **k: result()
        reg.registration_icp.reset_mock()
        reg.registration_icp.side_effect = lambda source, target, threshold, init, *a, **k: result(init)
        reg.compute_fpfh_feature.reset_mock()
        self.cv2.imread.reset_mock()

    def capture(self, directory, stems=(10, 20, 30), scale=1000.0):
        path = Path(directory)
        (path / "rgb").mkdir()
        (path / "depth").mkdir()
        for stem in stems:
            (path / "rgb" / f"{stem}.png").touch()
            (path / "depth" / f"{stem}.png").touch()
        (path / "intrinsics.json").write_text(json.dumps({"width": 4, "height": 4, "hfov": 90.0, "depth_scale": scale}))
        self.cv2.imread.side_effect = lambda filename, *a, **k: (
            np.full((4, 4), scale, dtype=np.uint16) if Path(filename).parent.name == "depth"
            else np.zeros((4, 4, 3), dtype=np.uint8))
        return path

    def score(self, path, predicted, frames=None):
        return self.utils.visualize_and_evaluate(Cloud(), predicted, str(path), frames=frames, show=False)

    def test_unprojection_non_square_intrinsics_invalids_colors_and_order(self):
        depth = np.array([[1, 0, 2], [np.nan, np.inf, -1]], dtype=float)
        rgb = np.array([[[0, 0, 255], [1, 2, 3], [255, 128, 0]],
                        [[4, 5, 6], [7, 8, 9], [10, 11, 12]]], dtype=np.uint8)
        rgb_copy, depth_copy = rgb.copy(), depth.copy()
        cloud = self.utils.depth_image_to_point_cloud(rgb, depth, 3, 2, 90)
        np.testing.assert_allclose(cloud.points, [[-1, -2 / 3, 1], [2 / 3, -4 / 3, 2]], atol=1e-12)
        np.testing.assert_allclose(cloud.colors, [[1, 0, 0], [0, 128 / 255, 1]])
        np.testing.assert_equal(rgb, rgb_copy)
        np.testing.assert_equal(depth, depth_copy)

    def test_fov_changes_focal_length_and_public_depth_is_already_metric(self):
        depth = np.ones((2, 4)) * 2
        rgb = np.zeros((2, 4, 3), dtype=np.uint8)
        a = self.utils.depth_image_to_point_cloud(rgb, depth, 4, 2, 90)
        b = self.utils.depth_image_to_point_cloud(rgb, depth, 4, 2, 60)
        np.testing.assert_allclose(np.asarray(a.points)[:, 2], 2)
        np.testing.assert_allclose(np.asarray(b.points)[:, 0], np.asarray(a.points)[:, 0] / np.sqrt(3))

    def test_empty_unprojection_and_shape_validation(self):
        rgb = np.zeros((2, 3, 3), dtype=np.uint8)
        cloud = self.utils.depth_image_to_point_cloud(rgb, np.zeros((2, 3)), 3, 2, 90)
        self.assertEqual(np.asarray(cloud.points).shape, (0, 3))
        with self.assertRaises(ValueError):
            self.utils.depth_image_to_point_cloud(rgb, np.ones((3, 2)), 3, 2, 90)

    def test_preprocess_neighborhoods_and_point_to_plane_backend(self):
        cloud = Cloud()
        cloud.points = np.arange(36).reshape(-1, 3).astype(float)
        down, fpfh = self.utils.preprocess_point_cloud(cloud, 0.05)
        self.assertAlmostEqual(down.used_voxel_size, 0.05)
        self.assertAlmostEqual(down.normal_search.radius, 0.1)
        self.assertEqual(down.normal_search.max_nn, 30)
        feature_args = self.o3d.pipelines.registration.compute_fpfh_feature.call_args
        feature_search = feature_args.args[1] if len(feature_args.args) > 1 else feature_args.kwargs["search_param"]
        self.assertAlmostEqual(feature_search.radius, 0.25)
        self.assertEqual(feature_search.max_nn, 100)
        target = Cloud(down)
        refined = self.utils.local_icp_algorithm(down, target, np.eye(4), 0.075)
        args = self.o3d.pipelines.registration.registration_icp.call_args
        values = list(args.args) + list(args.kwargs.values())
        self.assertTrue(any(isinstance(item, PointToPlane) for item in values))
        self.assertIsNotNone(refined.transformation)

    def test_pose_chain_is_current_to_previous_in_order_and_callbacks_complete(self):
        A = np.array([[0., -1, 0, 1], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        B = np.eye(4)
        B[0, 3] = 1
        self.o3d.pipelines.registration.registration_ransac_based_on_feature_matching.side_effect = [result(A), result(B)]
        events = []
        with tempfile.TemporaryDirectory() as directory:
            path = self.capture(directory)
            with mock.patch.object(self.utils.np, "load", side_effect=AssertionError("registration must not load GT")):
                cloud, positions = self.utils.reconstruct(str(path), frames=[30, 10, 20], build_cloud=False,
                    verbose=False, pipeline_callback=lambda kind, values: events.append((kind, values)))
        np.testing.assert_allclose(positions, [[0, 0, 0], [1, 0, 0], [1, 1, 0]], atol=1e-12)
        self.assertEqual(len(cloud.points), 0)
        frames = [values for kind, values in events if kind == "frame"]
        pairs = [values for kind, values in events if kind == "pair"]
        self.assertEqual([f["stem"] for f in frames], [30, 10, 20])
        self.assertEqual([(p["prev_stem"], p["stem"]) for p in pairs], [(30, 10), (10, 20)])
        self.assertEqual(len(pairs), 2)
        for frame in frames:
            self.assertEqual(frame["raw_point_count"], 16)
            self.assertEqual(frame["point_yield"], 16)
        for pair in pairs:
            for key in ("coarse_fitness", "coarse_rmse", "coarse_correspondences",
                        "icp_fitness", "icp_rmse", "icp_correspondences"):
                self.assertIn(key, pair)
                self.assertTrue(np.isfinite(pair[key]))

    def test_capture_depth_scale_is_used_and_common_stems_are_numerically_sorted(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.capture(directory, stems=(20, 2), scale=200)
            (path / "rgb" / "3.png").touch()
            events = []
            clouds = []
            original = self.utils.depth_image_to_point_cloud
            def record(*args, **kwargs):
                cloud = original(*args, **kwargs)
                clouds.append(cloud)
                return cloud
            with mock.patch.object(self.utils, "depth_image_to_point_cloud", side_effect=record):
                _, positions = self.utils.reconstruct(str(path), verbose=False, build_cloud=False,
                    pipeline_callback=lambda kind, values: events.append((kind, values)))
        self.assertEqual([values["stem"] for kind, values in events if kind == "frame"], [2, 20])
        for cloud in clouds:
            np.testing.assert_allclose(cloud.points[:, 2], 1)

    def test_metric_is_mean_euclidean_distance_without_gt_fitting(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.capture(directory)
            gt = np.array([[0, 0, 0, 1, 0, 0, 0], [1, 0, 0, 1, 0, 0, 0], [2, 0, 0, 1, 0, 0, 0]], dtype=float)
            np.save(path / "GT_pose.npy", gt)
            value = self.score(path, np.array([[0, 0, 0], [4, 0, 0], [6, 0, 0]], dtype=float))
        self.assertAlmostEqual(value, 7 / 3)

    def test_metric_maps_sparse_common_stems_and_anchors_first_selected_pose(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.capture(directory)
            (path / "rgb" / "5.png").touch()  # unpaired image is not a GT row
            gt = np.array([[10, 5, 2, 1, 0, 0, 0], [11, 5, 2, 1, 0, 0, 0], [13, 5, 2, 1, 0, 0, 0]], dtype=float)
            np.save(path / "GT_pose.npy", gt)
            value = self.score(path, np.array([[0, 0, 0], [-3, 0, 0]], dtype=float), frames=[30, 10])
        self.assertAlmostEqual(value, 0.0)

    def test_metric_first_pose_quaternion_and_image_to_habitat_axes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.capture(directory, stems=(10, 20))
            q = np.sqrt(0.5)
            gt = np.array([[4, 5, 6, q, 0, 0, q], [4, 6, 6, q, 0, 0, q]], dtype=float)
            np.save(path / "GT_pose.npy", gt)
            self.assertAlmostEqual(self.score(path, np.array([[0, 0, 0], [1, 0, 0]], dtype=float)), 0.0)
            # Identity camera: forward image Z corresponds to negative Habitat Z.
            gt = np.array([[0, 0, 0, 1, 0, 0, 0], [0, -2, -3, 1, 0, 0, 0]], dtype=float)
            np.save(path / "GT_pose.npy", gt)
            self.assertAlmostEqual(self.score(path, np.array([[0, 0, 0], [0, 2, 3]], dtype=float)), 0.0)

    def test_missing_and_empty_ground_truth_return_infinity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.capture(directory)
            self.assertTrue(np.isinf(self.score(path, np.zeros((2, 3)))))
            np.save(path / "GT_pose.npy", np.empty((0, 7)))
            self.assertTrue(np.isinf(self.score(path, np.zeros((2, 3)))))
            self.assertTrue(np.isinf(self.score(path, np.empty((0, 3)))))

    def test_custom_icp_recovers_rigid_transform_without_open3d_icp(self):
        rng = np.random.default_rng(12)
        source = Cloud()
        source.points = rng.uniform(-2, 2, (80, 3))
        angle = np.deg2rad(1)
        expected = np.eye(4)
        expected[:3, :3] = [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
        expected[:3, 3] = [0.01, -0.02, 0.015]
        target = Cloud(source)
        target.transform(expected)
        with mock.patch.object(self.o3d.pipelines.registration, "registration_icp", side_effect=AssertionError("custom ICP delegated to native ICP")):
            recovered = self.utils.my_local_icp_algorithm(source, target, np.eye(4), 0.1)
        np.testing.assert_allclose(recovered.transformation, expected, atol=1e-7)
        self.assertGreater(np.linalg.det(recovered.transformation[:3, :3]), 0.999999)

    def test_unreadable_skip_metadata_prevents_ground_truth_row_shift(self):
        transform = np.eye(4)
        transform[0, 3] = 3
        self.o3d.pipelines.registration.registration_ransac_based_on_feature_matching.side_effect = [result(transform)]
        with tempfile.TemporaryDirectory() as directory:
            path = self.capture(directory)
            reader = self.cv2.imread.side_effect
            self.cv2.imread.side_effect = lambda filename, *a, **k: (
                None if Path(filename).stem == "20" else reader(filename, *a, **k))
            np.save(path / "GT_pose.npy", np.array([
                [0, 0, 0, 1, 0, 0, 0], [1, 0, 0, 1, 0, 0, 0],
                [3, 0, 0, 1, 0, 0, 0]], dtype=float))
            events = []
            _, positions = self.utils.reconstruct(str(path), verbose=False, build_cloud=False,
                pipeline_callback=lambda kind, values: events.append((kind, values)))
            self.assertEqual(positions.frame_stems, (10, 30))
            self.assertAlmostEqual(self.score(path, positions, frames=[10, 20, 30]), 0)
            self.assertEqual([kind for kind, values in events], ["frame", "frame"])

    def test_map_accumulation_and_downsampling_do_not_change_trajectory(self):
        A = np.eye(4)
        A[0, 3] = 0.1
        with tempfile.TemporaryDirectory() as directory:
            path = self.capture(directory)
            def reconstruct(build_cloud, down_voxel=None):
                self.o3d.pipelines.registration.registration_ransac_based_on_feature_matching.side_effect = [result(A), result(A)]
                return self.utils.reconstruct(str(path), verbose=False, build_cloud=build_cloud, down_voxel=down_voxel)
            _, no_map = reconstruct(False)
            map_cloud, map_positions = reconstruct(True)
            small_cloud, small_positions = reconstruct(True, 0.1)
        np.testing.assert_allclose(no_map, map_positions)
        np.testing.assert_allclose(no_map, small_positions)
        self.assertGreater(len(map_cloud.points), 0)
        self.assertGreater(len(small_cloud.points), 0)

    def test_zero_depth_frames_still_emit_complete_zero_support_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.capture(directory, stems=(10, 20))
            self.cv2.imread.side_effect = lambda filename, *a, **k: (
                np.zeros((4, 4), dtype=np.uint16) if Path(filename).parent.name == "depth"
                else np.zeros((4, 4, 3), dtype=np.uint8))
            events = []
            _, positions = self.utils.reconstruct(str(path), verbose=False, build_cloud=False,
                pipeline_callback=lambda kind, values: events.append((kind, values)))
        self.assertEqual(positions.shape, (2, 3))
        self.assertEqual([kind for kind, values in events], ["frame", "frame", "pair"])
        pair = events[-1][1]
        for key in ("coarse_fitness", "coarse_rmse", "coarse_correspondences",
                    "icp_fitness", "icp_rmse", "icp_correspondences"):
            self.assertEqual(pair[key], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
