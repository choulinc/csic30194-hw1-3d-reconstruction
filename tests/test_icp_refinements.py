"""Native geometric checks for the opt-in custom ICP improvement experiments."""
import unittest
from unittest import mock
import numpy as np
import utils
from icp_refinements import custom_icp, se3_exp


class ICPRefinementTests(unittest.TestCase):
    def clouds(self):
        rng = np.random.default_rng(31)
        points, normals = [], []
        for axis in range(3):
            plane = rng.uniform(-.7, .7, (500, 3))
            plane[:, axis] = .8
            normal = np.zeros_like(plane)
            normal[:, axis] = 1.
            points.append(plane);normals.append(normal)
        target = utils.o3d.geometry.PointCloud()
        target.points = utils.o3d.utility.Vector3dVector(np.concatenate(points))
        target.normals = utils.o3d.utility.Vector3dVector(np.concatenate(normals))
        expected = se3_exp(np.array([.012,-.018,.009,.018,-.012,.014]))
        source = utils.o3d.geometry.PointCloud()
        source.points = utils.o3d.utility.Vector3dVector(
            (np.asarray(target.points)-expected[:3, 3]) @ expected[:3, :3])
        return source, target, expected

    def test_both_custom_objectives_recover_nonzero_motion_without_native_icp(self):
        source, target, expected = self.clouds()
        with mock.patch.object(utils.o3d.pipelines.registration,'registration_icp',
                               side_effect=AssertionError('Custom solver delegated to native ICP')):
            for objective in ('point_to_point','point_to_plane'):
                for huber in ([None] if objective=='point_to_point' else [None,.04]):
                    result, details = custom_icp(source,target,np.eye(4),.12,
                        formulation=objective,huber_delta_m=huber)
                    np.testing.assert_allclose(result.transformation,expected,atol=1e-5)
                    self.assertGreater(details['iterations'],0)
                    self.assertEqual(details['stop_reason'],'converged_metrics')
                    actual = utils.o3d.pipelines.registration.evaluate_registration(
                        source,target,.12,result.transformation)
                    self.assertAlmostEqual(result.fitness,actual.fitness)
                    self.assertAlmostEqual(result.inlier_rmse,actual.inlier_rmse)

    def test_se3_exponential_preserves_rigid_geometry(self):
        for twist in (np.zeros(6),np.array([1e-12,-2e-12,3e-12,1.,2.,3.]),
                      np.array([.3,-.2,.1,.2,-.3,.4])):
            transform = se3_exp(twist)
            rotation = transform[:3,:3]
            np.testing.assert_allclose(rotation.T @ rotation,np.eye(3),atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(rotation),1.,places=12)
            np.testing.assert_array_equal(transform[3],[0,0,0,1])

    def test_missing_support_is_reported_with_zero_fitness(self):
        source,target,_ = self.clouds()
        bad = np.eye(4);bad[0,3] = 10.
        result,details = custom_icp(source,target,bad,.01)
        self.assertEqual(result.fitness,0.)
        self.assertEqual(details['stop_reason'],'insufficient_correspondences')
        self.assertEqual(details['iterations'],0)


if __name__=='__main__':
    unittest.main()
