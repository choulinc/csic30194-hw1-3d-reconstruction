"""Experimental custom ICP solvers, kept separate from the submitted baseline.

Correspondences use SciPy's KD-tree; rigid updates, normal equations, robust
weights and convergence are implemented here. Native ICP is called only by
explicit native control conditions. GT is never read by this module.
"""
import math
import numpy as np
from scipy.spatial import cKDTree
import utils


def se3_exp(twist):
    """Exponential map for a left-applied [rotation, translation] twist."""
    value = np.asarray(twist, dtype=float)
    if value.shape != (6,) or not np.isfinite(value).all():
        raise ValueError('A finite six-vector is required.')
    omega, velocity = value[:3], value[3:]
    theta = float(np.linalg.norm(omega))
    skew = np.array([[0., -omega[2], omega[1]], [omega[2], 0., -omega[0]],
                     [-omega[1], omega[0], 0.]])
    square = skew @ skew
    if theta < 1e-8:
        a, b, c = 1-theta*theta/6, .5-theta*theta/24, 1/6-theta*theta/120
    else:
        a = math.sin(theta)/theta
        b = (1-math.cos(theta))/(theta*theta)
        c = (theta-math.sin(theta))/(theta**3)
    matrix = np.eye(4)
    matrix[:3, :3] = np.eye(3)+a*skew+b*square
    matrix[:3, 3] = (np.eye(3)+b*skew+c*square) @ velocity
    return matrix


def custom_icp(source, target, initial, threshold, *, formulation='point_to_point',
               max_iterations=100, huber_delta_m=None, trace=False):
    if formulation not in ('point_to_point','point_to_plane'):
        raise ValueError('Unknown ICP objective.')
    if threshold <= 0 or max_iterations < 1:
        raise ValueError('Positive threshold and iteration budget required.')
    if huber_delta_m is not None and (huber_delta_m <= 0 or formulation != 'point_to_plane'):
        raise ValueError('Positive Huber scale is supported for the point-to-plane treatment.')
    points = np.asarray(source.points, dtype=float)
    targets = np.asarray(target.points, dtype=float)
    transform = utils._transform(initial)
    details = {'iterations':0, 'stop_reason':'empty_cloud', 'normal_equation_min_rank':None,
               'last_fitness_change':None, 'last_rmse_change_m':None,
               'last_step_translation_m':None, 'last_step_rotation_degrees':None}
    if trace:
        details['iteration_history'] = []
    if not len(points) or not len(targets):
        return utils._empty_registration(transform), details
    normals = None
    if formulation == 'point_to_plane':
        normals = np.asarray(target.normals, dtype=float)
        if normals.shape != targets.shape:
            raise ValueError('Target normals must be supplied by the fixed preprocessing stage.')
    tree = cKDTree(targets)

    def matches(matrix):
        transformed = points @ matrix[:3, :3].T + matrix[:3, 3]
        distances, indices = tree.query(transformed, k=1)
        keep = np.isfinite(distances) & (distances < threshold)
        fitness = float(keep.mean())
        rmse = float(np.sqrt(np.mean(distances[keep]**2))) if keep.any() else 0.
        return transformed, indices, keep, fitness, rmse

    transformed, indices, keep, fitness, rmse = matches(transform)
    details['initial_fitness'], details['initial_rmse_m'] = fitness, rmse
    details['stop_reason'] = 'max_iterations'
    for iteration in range(max_iterations):
        if keep.sum() < 10:
            details['stop_reason'] = 'insufficient_correspondences'
            break
        source_match = transformed[keep]
        target_match = targets[indices[keep]]
        if formulation == 'point_to_point':
            source_center, target_center = source_match.mean(0), target_match.mean(0)
            covariance = (source_match-source_center).T @ (target_match-target_center)
            u, singular, vt = np.linalg.svd(covariance)
            if singular[0] == 0 or np.count_nonzero(singular > singular[0]*1e-12) < 2:
                details['stop_reason'] = 'degenerate_correspondences'
                break
            reflection = np.eye(3)
            reflection[2, 2] = np.linalg.det(vt.T @ u.T)
            rotation = vt.T @ reflection @ u.T
            delta = np.eye(4)
            delta[:3, :3], delta[:3, 3] = rotation, target_center-rotation @ source_center
        else:
            n = normals[indices[keep]]
            norm = np.linalg.norm(n, axis=1)
            valid = np.isfinite(n).all(axis=1) & (norm > 1e-12)
            if valid.sum() < 10:
                details['stop_reason'] = 'insufficient_valid_normals'
                break
            p, q, n = source_match[valid], target_match[valid], n[valid]/norm[valid, None]
            residual = np.einsum('ij,ij->i', p-q, n)
            jacobian = np.column_stack((np.cross(p, n), n))
            if huber_delta_m is not None:
                weight = np.sqrt(np.minimum(1., huber_delta_m/np.maximum(np.abs(residual), 1e-15)))
                jacobian = jacobian * weight[:, None]
                residual = residual * weight
            twist, _, rank, _ = np.linalg.lstsq(jacobian, -residual, rcond=1e-8)
            old_rank = details['normal_equation_min_rank']
            details['normal_equation_min_rank'] = int(rank) if old_rank is None else min(old_rank, int(rank))
            delta = se3_exp(twist)
        updated = delta @ transform
        next_transformed, next_indices, next_keep, next_fitness, next_rmse = matches(updated)
        fitness_change, rmse_change = abs(next_fitness-fitness), abs(next_rmse-rmse)
        details.update(iterations=iteration+1, last_fitness_change=fitness_change,
            last_rmse_change_m=rmse_change,
            last_step_translation_m=float(np.linalg.norm(delta[:3, 3])),
            last_step_rotation_degrees=math.degrees(math.acos(float(np.clip((np.trace(delta[:3,:3])-1)/2,-1,1)))))
        if trace:
            details['iteration_history'].append({'iteration':iteration+1, 'fitness':next_fitness,
                'rmse_m':next_rmse, 'correspondences':int(next_keep.sum())})
        transform = updated
        transformed, indices, keep, fitness, rmse = next_transformed, next_indices, next_keep, next_fitness, next_rmse
        if keep.sum() < 10:
            details['stop_reason'] = 'insufficient_correspondences'
            break
        # Re-evaluate closest correspondences before convergence, matching the
        # native control's fitness/RMSE stopping quantities rather than the
        # original custom function's old-correspondence mean residual.
        if fitness_change < 1e-6 and rmse_change < 1e-6:
            details['stop_reason'] = 'converged_metrics'
            break
    result = utils.o3d.pipelines.registration.evaluate_registration(source, target, threshold, transform)
    return result, details


def run_icp(condition, source, target, initial, threshold, voxel_size):
    backend = condition['backend']
    if backend == 'original':
        return getattr(utils, "my_local_icp_algorithm_v1", utils.my_local_icp_algorithm)(source, target, initial, voxel_size), {
            'iterations':None, 'stop_reason':'original_function_does_not_expose_iteration_count'}
    if backend in ('native_p2p','native_p2l'):
        registration = utils.o3d.pipelines.registration
        estimator = (registration.TransformationEstimationPointToPoint(False) if backend=='native_p2p'
                     else registration.TransformationEstimationPointToPlane())
        result = registration.registration_icp(source, target, threshold, initial, estimator,
            registration.ICPConvergenceCriteria(relative_fitness=1e-6, relative_rmse=1e-6,
                                               max_iteration=condition['max_iterations']))
        return result, {'iterations':None, 'stop_reason':'native_iteration_count_not_exposed'}
    return custom_icp(source, target, initial, threshold,
        formulation='point_to_point' if backend=='custom_p2p' else 'point_to_plane',
        max_iterations=condition['max_iterations'], huber_delta_m=condition.get('huber_delta_m'),
        trace=condition.get('trace',False))
