"""Independent-domain and depth-occlusion checks for the coverage evaluator."""
import struct
import json
import tempfile
from pathlib import Path
import unittest
import numpy as np
from scripts.audit_navmesh_coverage import read_navmesh, floor_samples, depth_visibility


class CoverageAuditTests(unittest.TestCase):
    def test_fusion_replays_rotated_translation_without_a_gt_file_and_rejects_gaps(self):
        from scripts.fuse_coverage_maps import load_chain
        first = np.array([[0., 0, 1, .2], [0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1]])
        second = np.eye(4)
        second[0, 3] = .2
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for channel in ('rgb', 'depth'):
                (root/channel).mkdir()
                for index in range(3):
                    (root/channel/f'{index}.png').touch()
            (root/'intrinsics.json').write_text(json.dumps({'width': 8, 'height': 8, 'hfov': 90.}))
            record = {'success': True, 'ground_truth_used_for_registration': False, 'pairs': []}
            for index, matrix in enumerate((first, second)):
                record['pairs'].append({'previous_frame': index, 'current_frame': index+1,
                    'selected': 'measured', 'candidates': [{'name': 'measured', 'eligible': True,
                                                          'transformation': matrix.tolist()}]})
            diagnostic = root/'poses.json'
            diagnostic.write_text(json.dumps(record))
            frames, poses, _ = load_chain(root, diagnostic)
            self.assertEqual(len(frames), 3)
            np.testing.assert_allclose(poses[-1][:3, 3], [.2, 0., -.2])
            self.assertFalse((root/'GT_pose.npy').exists())
            record['pairs'][1]['previous_frame'] = 0
            diagnostic.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, 'frame order'):
                load_chain(root, diagnostic)

    def test_floor_grid_matches_analytic_square_and_excludes_other_level(self):
        square = np.array([[0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1]], float)
        other = square + [0, 3, 0]
        points, area, selected = floor_samples([{'vertices': square}, {'vertices': other}], 1., .1)
        self.assertAlmostEqual(area, 1.)
        self.assertEqual(len(points), 100)
        self.assertEqual(len(selected), 1)
        np.testing.assert_allclose(points[:, 1], 1.)
        self.assertTrue(np.all((points[:, [0, 2]] > 0) & (points[:, [0, 2]] < 1)))
        with self.assertRaises(ValueError):
            floor_samples([{'vertices': square}], 1., 0.)

    def test_depth_occlusion_frustum_and_tolerance_are_distinct(self):
        pose = np.array([0., 0., 0., 1., 0., 0., 0.])
        points = np.array([[0, 0, -1], [0, 0, -3], [0, 0, 1], [3, 0, -1], [0, 0, -2.05]])
        depth = np.full((8, 8), 2000, dtype=np.uint16)
        calibration = {'width': 8, 'height': 8, 'hfov': 90., 'depth_scale': 1000.}
        actual = depth_visibility(points, pose, depth, calibration, [0., .1])
        np.testing.assert_array_equal(actual, [[True, False, False, False, False],
                                             [True, False, False, False, True]])
        depth[4, 4] = 0
        self.assertFalse(depth_visibility(points, pose, depth, calibration, [0., .1]).any())

    def test_binary_navmesh_fixture_and_invalid_payload_are_checked(self):
        vertices = np.array([[0, 1, 0], [1, 1, 0], [0, 1, 1]], dtype='<f4')
        header = [0x444e4156, 7, 0, 0, 0, 0, 1, 3, 0, 0, 0, 0, 0, 0, 0]
        tile = (struct.pack('<15i10f', *header, *([0.]*10)) + vertices.tobytes()
                + struct.pack('<I6H6HHBB', 0, 0, 1, 2, 0, 0, 0, *([0]*6), 1, 3, 0))
        data = struct.pack('<3i5f2i', 0x4d534554, 1, 1, *([0.]*5), 1, 1)
        data += struct.pack('<II', 1, len(tile)) + tile
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'fixture.navmesh'
            path.write_bytes(data)
            polygons = read_navmesh(path)
            self.assertEqual(len(polygons), 1)
            np.testing.assert_array_equal(polygons[0]['vertices'], vertices)
            for invalid in (data[:-1], b'bad', data[:4]+struct.pack('<i', 2)+data[8:]):
                path.write_bytes(invalid)
                with self.assertRaises(ValueError):
                    read_navmesh(path)


if __name__ == '__main__':
    unittest.main()
