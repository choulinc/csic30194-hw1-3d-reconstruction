"""RGB-D reconstruction helpers.

All reconstruction geometry uses image camera axes (+X right, +Y down,
+Z forward). Ground truth is read only by the evaluation/rendering helpers.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
from types import SimpleNamespace

import cv2
import numpy as np
import open3d as o3d

DEPTH_SCALE = 1000.0
CAM_TO_GT_AXES = np.diag([1.0, -1.0, -1.0])


def _positive(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return value


def _transform(value):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (4, 4) or not np.isfinite(result).all():
        raise ValueError("A transformation must be a finite 4x4 matrix")
    if not np.allclose(result[3], [0, 0, 0, 1], atol=1e-8):
        raise ValueError("A transformation must have homogeneous last row [0,0,0,1]")
    return result.copy()


def _empty_registration(transformation):
    """The zero-support registration outcome, including callback metrics."""
    return SimpleNamespace(transformation=_transform(transformation), fitness=0.0,
                           inlier_rmse=0.0,
                           correspondence_set=np.empty((0, 2), dtype=np.int32))


def depth_image_to_point_cloud(rgb, depth_m, width, height, hfov):
    """Manually unproject metric RGB-D using capture-specific camera parameters.

    ``rgb`` is HxWx3 BGR; ``depth_m`` is HxW depth already in metres.
    Square pixels give fx=fy=width/(2*tan(hfov/2)), cx=width/2,
    cy=height/2. Only finite positive depths survive, in row-major order.
    Returned points use +X right, +Y down, +Z forward and RGB colors [0,1].
    """
    if int(width) != width or int(height) != height or width <= 0 or height <= 0:
        raise ValueError("width and height must be positive integer image dimensions")
    width, height = int(width), int(height)
    hfov = float(hfov)
    if not np.isfinite(hfov) or not 0 < hfov < 180:
        raise ValueError("hfov must be in degrees, strictly between 0 and 180")
    depth = np.asarray(depth_m, dtype=np.float64)
    color = np.asarray(rgb)
    if depth.shape != (height, width):
        raise ValueError(f"depth shape {depth.shape} differs from capture intrinsics {(height, width)}")
    if color.shape != (height, width, 3):
        raise ValueError(f"BGR image must have shape {(height, width, 3)}, got {color.shape}")
    if not np.isfinite(color).all():
        raise ValueError("BGR image contains nonfinite colors")
    valid = np.isfinite(depth) & (depth > 0)
    v, u = np.indices((height, width), dtype=np.float64)
    z = depth[valid]
    focal = width / (2.0 * np.tan(np.deg2rad(hfov) / 2.0))
    points = np.column_stack(((u[valid] - width / 2.0) * z / focal,
                              (v[valid] - height / 2.0) * z / focal, z))
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.colors = o3d.utility.Vector3dVector(
        np.clip(color[valid][:, ::-1].astype(np.float64) / 255.0, 0.0, 1.0))
    return cloud


def preprocess_point_cloud(pcd, voxel_size):
    """Voxelize, estimate normals (2v/30), and compute FPFH (5v/100)."""
    voxel_size = _positive(voxel_size, "voxel_size")
    down = pcd.voxel_down_sample(voxel_size)
    if not len(down.points):
        features = o3d.pipelines.registration.Feature()
        features.resize(33, 0)
        return down, features
    down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
        radius=voxel_size * 2.0, max_nn=30))
    features = o3d.pipelines.registration.compute_fpfh_feature(
        down, o3d.geometry.KDTreeSearchParamHybrid(
            radius=voxel_size * 5.0, max_nn=100))
    return down, features


def local_icp_algorithm(source_down, target_down, trans_init, threshold):
    """Required Open3D point-to-plane ICP, at most 100 iterations."""
    threshold = _positive(threshold, "threshold")
    initial = _transform(trans_init)
    if not len(source_down.points) or not len(target_down.points):
        return _empty_registration(initial)
    for cloud in (source_down, target_down):
        if not cloud.has_normals():
            cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
                radius=threshold * 2.0, max_nn=30))
    registration = o3d.pipelines.registration
    return registration.registration_icp(
        source_down, target_down, threshold, initial,
        registration.TransformationEstimationPointToPlane(),
        registration.ICPConvergenceCriteria(
            relative_fitness=1e-6, relative_rmse=1e-6, max_iteration=100))


def my_local_icp_algorithm_v1(source_down, target_down, trans_init, voxel_size):
    """Bonus point-to-point ICP: nearest neighbors and Kabsch rigid updates.

    Use cKDTree when SciPy is available, otherwise Open3D's KD-tree only for
    neighbor search. The rigid transformation is estimated here, never via
    Open3D ICP. Gate at 1.5v; stop below 10 correspondences, after 60 iterations,
    or when the change in post-update mean correspondence error is below 1e-6 m.
    Final metrics use Open3D's evaluate_registration for baseline comparability.
    """
    threshold = 1.5 * _positive(voxel_size, "voxel_size")
    transform = _transform(trans_init)
    source = np.asarray(source_down.points, dtype=np.float64)
    target = np.asarray(target_down.points, dtype=np.float64)
    if not len(source) or not len(target):
        return _empty_registration(transform)
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(target)
        def neighbors(points):
            return tree.query(points, k=1)
    except ImportError:
        tree = o3d.geometry.KDTreeFlann(target_down)
        def neighbors(points):
            distances = np.full(len(points), np.inf)
            indices = np.zeros(len(points), dtype=np.int64)
            for i, point in enumerate(points):
                count, index, squared = tree.search_knn_vector_3d(point, 1)
                if count:
                    indices[i] = index[0]
                    distances[i] = np.sqrt(squared[0])
            return distances, indices
    previous_error = np.inf
    for _ in range(60):
        transformed = source @ transform[:3, :3].T + transform[:3, 3]
        distances, indices = neighbors(transformed)
        keep = np.isfinite(distances) & (distances < threshold)
        if np.count_nonzero(keep) < 10:
            break
        matched_source = transformed[keep]
        matched_target = target[indices[keep]]
        source_center = matched_source.mean(axis=0)
        target_center = matched_target.mean(axis=0)
        covariance = (matched_source - source_center).T @ (matched_target - target_center)
        u, singular, vt = np.linalg.svd(covariance)
        if singular[0] == 0 or np.count_nonzero(singular > singular[0] * 1e-12) < 2:
            break  # Coincident or collinear correspondences cannot constrain rotation.
        correction = np.eye(3)
        correction[2, 2] = np.linalg.det(vt.T @ u.T)
        rotation = vt.T @ correction @ u.T
        translation = target_center - rotation @ source_center
        delta = np.eye(4)
        delta[:3, :3], delta[:3, 3] = rotation, translation
        transform = delta @ transform
        residual = matched_source @ rotation.T + translation - matched_target
        error = np.linalg.norm(residual, axis=1).mean()
        if abs(previous_error - error) < 1e-6:
            break
        previous_error = error
    return o3d.pipelines.registration.evaluate_registration(
        source_down, target_down, threshold, transform)



def my_local_icp_algorithm(source_down, target_down, trans_init, voxel_size):
    """Bonus v2: own point-to-plane least squares with SE(3) updates.

    The standard preprocessing supplies target normals. Point-to-point v1 is
    retained as a fallback for callers that provide clouds without normals.
    Required native point-to-plane ICP remains in local_icp_algorithm.
    """
    if not target_down.has_normals():
        return my_local_icp_algorithm_v1(source_down, target_down, trans_init, voxel_size)
    from icp_refinements import custom_icp
    result, _ = custom_icp(source_down, target_down, trans_init,
                          1.5 * _positive(voxel_size, "voxel_size"),
                          formulation="point_to_plane", max_iterations=100)
    return result


def remove_ceiling_points(point_cloud, margin=1.0):
    """Remove the map's minimum-Y ceiling band; registration is unaffected."""
    margin = float(margin)
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("ceiling margin must be finite and nonnegative")
    points = np.asarray(point_cloud.points)
    if not len(points) or margin == 0:
        return point_cloud
    keep = points[:, 1] > points[:, 1].min() + margin
    return point_cloud.select_by_index(np.flatnonzero(keep))


def _common_frame_paths(data_root):
    """Return identifier -> RGB/depth paths, ignoring unrelated filenames."""
    def images(directory):
        result = {}
        if not os.path.isdir(directory):
            return result
        for name in os.listdir(directory):
            stem, extension = os.path.splitext(name)
            if extension.lower() != ".png" or not stem.isdigit():
                continue
            number = int(stem)
            if number in result:
                raise ValueError(f"Duplicate numeric image stem {number} under {directory}")
            result[number] = os.path.join(directory, name)
        return result
    rgb, depth = images(os.path.join(data_root, "rgb")), images(os.path.join(data_root, "depth"))
    return {stem: (rgb[stem], depth[stem]) for stem in sorted(rgb.keys() & depth.keys())}


class _CameraPositions(np.ndarray):
    """An (N,3) ndarray carrying exact stems after unreadable-frame skips."""
    def __new__(cls, values, frame_stems):
        result = np.asarray(values, dtype=np.float64).reshape(-1, 3).view(cls)
        result.frame_stems = tuple(frame_stems)
        return result

    def __array_finalize__(self, other):
        self.frame_stems = getattr(other, "frame_stems", None)


def reconstruct(data_root, version="open3d", voxel_size=0.05, verbose=True,
                build_cloud=True, frames=None, down_voxel=None,
                registration_seed=0, pipeline_callback=None,
                diagnostics_callback=None):
    """Register each selected RGB-D frame to the preceding processed frame.

    Frame selection uses numeric common RGB/depth stems, or the explicit given
    order. Capture intrinsics and depth scale come from intrinsics.json. GT is
    never read. Returns a ceiling-cropped map and (N,3) camera centers in the
    first processed frame. Callbacks retain the official frame/pair contracts.
    ``down_voxel`` affects only map accumulation, never registration/trajectory.
    """
    voxel_size = _positive(voxel_size, "voxel_size")
    if down_voxel is not None:
        down_voxel = _positive(down_voxel, "down_voxel")
    with open(os.path.join(data_root, "intrinsics.json"), encoding="utf-8") as handle:
        intrinsics = json.load(handle)
    try:
        width, height, hfov = intrinsics["width"], intrinsics["height"], intrinsics["hfov"]
    except KeyError as exc:
        raise ValueError(f"intrinsics.json is missing required field {exc.args[0]!r}") from exc
    if int(width) != width or int(height) != height or width <= 0 or height <= 0:
        raise ValueError("Capture width and height must be positive integers")
    width, height, hfov = int(width), int(height), float(hfov)
    if not np.isfinite(hfov) or not 0 < hfov < 180:
        raise ValueError("Capture hfov must be in degrees between 0 and 180")
    depth_scale = _positive(intrinsics.get("depth_scale", DEPTH_SCALE), "depth_scale")
    paths = _common_frame_paths(data_root)
    selected = list(paths) if frames is None else [int(stem) for stem in frames]
    missing = [stem for stem in selected if stem not in paths]
    if missing:
        raise ValueError(f"Requested RGB/depth frame stems absent from capture: {missing}")
    if registration_seed is not None:
        o3d.utility.random.seed(int(registration_seed))
    registration = o3d.pipelines.registration
    T_global = np.eye(4)
    pred_cam_pos, processed_stems = [], []
    global_pcd = o3d.geometry.PointCloud()
    prev_down = prev_fpfh = None
    prev_stem = prev_pair_index = None
    icp_thr = voxel_size * 1.5
    for i, stem in enumerate(selected):
        rgb_path, depth_path = paths[stem]
        rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
        depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        if rgb is None or depth is None:
            if verbose:
                print(f"  Warning: could not load frame {i} (stem {stem}), skipping.")
            continue
        if depth.ndim != 2:
            raise ValueError(f"Depth image {depth_path} must be single-channel")
        depth_m = np.asarray(depth, dtype=np.float64) / depth_scale
        pcd = depth_image_to_point_cloud(rgb, depth_m, width, height, hfov)
        cur_down, cur_fpfh = preprocess_point_cloud(pcd, voxel_size)
        if pipeline_callback is not None:
            pipeline_callback("frame", {
                "stem": stem, "raw_point_count": len(pcd.points),
                "point_yield": len(cur_down.points)})
        if prev_down is not None:
            if min(len(cur_down.points), len(prev_down.points)) >= 3:
                coarse_result = registration.registration_ransac_based_on_feature_matching(
                    cur_down, prev_down, cur_fpfh, prev_fpfh, True, icp_thr,
                    registration.TransformationEstimationPointToPoint(False), 3,
                    [registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                     registration.CorrespondenceCheckerBasedOnDistance(icp_thr)],
                    registration.RANSACConvergenceCriteria(100000, 0.999))
            else:
                coarse_result = _empty_registration(np.eye(4))
            trans_init = _transform(coarse_result.transformation)
            if version == "open3d":
                result_icp = local_icp_algorithm(cur_down, prev_down, trans_init, icp_thr)
            else:
                result_icp = my_local_icp_algorithm(cur_down, prev_down, trans_init, voxel_size)
            T_global = T_global @ _transform(result_icp.transformation)
            metrics = {
                "prev_stem": prev_stem, "stem": stem,
                "coarse_fitness": float(coarse_result.fitness),
                "coarse_rmse": float(coarse_result.inlier_rmse),
                "coarse_correspondences": len(coarse_result.correspondence_set),
                "icp_fitness": float(result_icp.fitness),
                "icp_rmse": float(result_icp.inlier_rmse),
                "icp_correspondences": len(result_icp.correspondence_set)}
            if pipeline_callback is not None and prev_pair_index == i - 1:
                pipeline_callback("pair", metrics)
            if diagnostics_callback is not None and prev_pair_index == i - 1:
                diagnostics_callback(dict(metrics, frame_index=i,
                    raw_point_count=len(pcd.points), point_yield=len(cur_down.points),
                    trans_init=trans_init, icp_transformation=result_icp.transformation))
        pred_cam_pos.append(T_global[:3, 3].copy())
        processed_stems.append(stem)
        if build_cloud:
            map_cloud = pcd if down_voxel is None else pcd.voxel_down_sample(down_voxel)
            map_cloud.transform(T_global)
            global_pcd += map_cloud
        prev_down, prev_fpfh = cur_down, cur_fpfh
        prev_stem, prev_pair_index = stem, i
        if verbose and (i % 25 == 0 or i == len(selected) - 1):
            print(f"  frame {i:>4d}/{len(selected)-1}")
    if build_cloud and len(global_pcd.points):
        if down_voxel is not None:
            global_pcd = global_pcd.voxel_down_sample(down_voxel)
        global_pcd = remove_ceiling_points(global_pcd)
    return global_pcd, _CameraPositions(pred_cam_pos, processed_stems)


def _quaternion_matrix(quaternion):
    """Convert normalized [qw,qx,qy,qz] to a camera-to-world rotation."""
    quaternion = np.asarray(quaternion, dtype=np.float64)
    norm = np.linalg.norm(quaternion)
    if quaternion.shape != (4,) or not np.isfinite(norm) or norm <= 0:
        raise ValueError("Ground-truth reference quaternion must be finite and nonzero")
    w, x, y, z = quaternion / norm
    return np.array([[1 - 2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1 - 2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1 - 2*(x*x+y*y)]])


def _trajectory_data(predicted_cam_poses, data_root, frames=None):
    """Shared evaluation/rendering alignment, with ordinal GT row mapping."""
    if predicted_cam_poses is None:
        return np.empty((0, 3)), None, np.empty(0, dtype=int)
    metadata = getattr(predicted_cam_poses, "frame_stems", None)
    prediction = np.asarray(predicted_cam_poses, dtype=np.float64)
    if prediction.size == 0:
        return np.empty((0, 3)), None, np.empty(0, dtype=int)
    if prediction.ndim != 2 or prediction.shape[1] != 3:
        raise ValueError("predicted_cam_poses must have shape (N,3)")
    displayed = prediction @ CAM_TO_GT_AXES
    gt_path = os.path.join(data_root, "GT_pose.npy") if data_root is not None else ""
    if not os.path.isfile(gt_path):
        return displayed, None, np.empty(0, dtype=int)
    gt = np.asarray(np.load(gt_path, allow_pickle=False), dtype=np.float64)
    if gt.size == 0:
        return displayed, None, np.empty(0, dtype=int)
    if gt.ndim != 2 or gt.shape[1] != 7:
        raise ValueError("GT_pose.npy must contain (M,7) [x,y,z,qw,qx,qy,qz] poses")
    common = list(_common_frame_paths(data_root))
    row_for_stem = {stem: row for row, stem in enumerate(common)}
    if metadata is not None and len(metadata) == len(prediction):
        selected = list(metadata)
    elif frames is not None:
        selected = [int(stem) for stem in frames]
    else:
        selected = common
    # Direct array-only scoring is also useful when the GT is supplied alone.
    if not common and frames is None and metadata is None:
        selected = list(range(len(gt)))
        row_for_stem = {i: i for i in selected}
    if len(selected) != len(prediction):
        print("[evaluate] frame/prediction counts differ; cannot establish reliable correspondence")
        return displayed, None, np.empty(0, dtype=int)
    rows = [row_for_stem.get(stem, -1) for stem in selected]
    if not rows or not 0 <= rows[0] < len(gt):
        return displayed, None, np.empty(0, dtype=int)
    reference = gt[rows[0]]
    if not np.isfinite(reference).all():
        return displayed, None, np.empty(0, dtype=int)
    rotation = _quaternion_matrix(reference[3:7])
    indices = np.array([i for i, row in enumerate(rows)
                        if 0 <= row < len(gt) and np.isfinite(gt[row, :3]).all()
                        and np.isfinite(prediction[i]).all()], dtype=int)
    if not len(indices):
        return displayed, None, indices
    positions = gt[np.asarray(rows, dtype=int)[indices], :3]
    gt_displayed = (positions - reference[:3]) @ rotation
    return displayed, gt_displayed, indices


def _scene_geometries(reconstructed_pcd, predicted_display, gt_display, indices):
    geometries = []
    if reconstructed_pcd is not None and len(reconstructed_pcd.points):
        scene = o3d.geometry.PointCloud()
        scene.points = o3d.utility.Vector3dVector(
            np.asarray(reconstructed_pcd.points).copy() @ CAM_TO_GT_AXES)
        if reconstructed_pcd.has_colors():
            scene.colors = o3d.utility.Vector3dVector(np.asarray(reconstructed_pcd.colors).copy())
        geometries.append(scene)
    for positions, color in ((predicted_display, [1.0, 0.0, 0.0]),
                             (gt_display, [0.0, 0.0, 0.0])):
        if positions is None or len(positions) < 2:
            continue
        lines = [[i, i+1] for i in range(len(positions)-1)]
        path = o3d.geometry.LineSet()
        path.points = o3d.utility.Vector3dVector(positions)
        path.lines = o3d.utility.Vector2iVector(lines)
        path.colors = o3d.utility.Vector3dVector([color] * len(lines))
        geometries.append(path)
    return geometries


def visualize_and_evaluate(reconstructed_pcd, predicted_cam_poses, data_root,
                           frames=None, title="reconstruction", show=True,
                           save_path=None):
    """Mean position L2 in the first processed camera frame; no GT fitting.

    GT rows correspond to numeric common RGB/depth stem order, not stem values.
    The first selected GT pose defines the origin/rotation. Image Y/Z are
    flipped into Habitat sensor axes. Empty/unmatched trajectories score inf.
    Estimated trajectories are red and GT trajectories black in both renderers.
    """
    predicted_display, gt_display, indices = _trajectory_data(
        predicted_cam_poses, data_root, frames)
    n = len(indices)
    mean_l2_error = (float(np.linalg.norm(predicted_display[indices] - gt_display,
                                        axis=1).mean()) if n else float("inf"))
    print(f"Mean L2 distance: {mean_l2_error:.6f} meters  (over {n} frames, "
          f"{len(predicted_display)} reconstructed)")
    if save_path is not None:
        save_reconstruction_image(reconstructed_pcd, predicted_cam_poses,
                                  data_root, save_path, frames=frames, title=title)
    if show:
        geometries = _scene_geometries(reconstructed_pcd, predicted_display, gt_display, indices)
        if geometries:
            print(f"[visualize] opening visualiser for {title} … (press Q to close)")
            o3d.visualization.draw_geometries(
                geometries, window_name=f"HW1 Reconstruction - {title}",
                zoom=0.5, front=[0, -1, 0], lookat=[0, 0, 0], up=[0, 0, 1])
    return mean_l2_error


def save_reconstruction_image(reconstructed_pcd, predicted_cam_poses, data_root,
                              save_path, frames=None, title="reconstruction"):
    """Save a deterministic colored map/trajectory rendering without a display."""
    if save_path is None:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    prediction, gt, _ = _trajectory_data(predicted_cam_poses, data_root, frames)
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection="3d")
    extent = []
    if reconstructed_pcd is not None and len(reconstructed_pcd.points):
        points = np.asarray(reconstructed_pcd.points)
        step = max(1, int(np.ceil(len(points) / 150000)))
        points = points[::step] @ CAM_TO_GT_AXES
        colors = (np.asarray(reconstructed_pcd.colors)[::step]
                  if reconstructed_pcd.has_colors() else "gray")
        ax.scatter(points[:, 0], points[:, 2], points[:, 1], s=0.35,
                   c=colors, alpha=0.65, depthshade=False, rasterized=True)
        extent.append(points[:, [0, 2, 1]])
    for trajectory, color, label in ((prediction, "red", "Estimated"),
                                      (gt, "black", "Ground truth")):
        if trajectory is not None and len(trajectory):
            ax.plot(trajectory[:, 0], trajectory[:, 2], trajectory[:, 1],
                    color=color, linewidth=2.2, label=label)
            extent.append(trajectory[:, [0, 2, 1]])
    if extent:
        combined = np.concatenate(extent)
        finite = combined[np.isfinite(combined).all(axis=1)]
        if len(finite):
            span = np.maximum(np.ptp(finite, axis=0), 0.1)
            ax.set_box_aspect(span)
    ax.set(xlabel="Camera X (m)", ylabel="Camera Z (m)", zlabel="Camera Y (m)", title=title)
    ax.view_init(elev=65, azim=-75)
    ax.set_proj_type("ortho")
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels)
    fig.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return save_path
