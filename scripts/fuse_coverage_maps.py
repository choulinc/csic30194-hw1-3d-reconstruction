#!/usr/bin/env python3
"""Fuse two independently reconstructed captures through initial RGB-D overlap.

This program never reads GT. Saved consecutive registration transforms provide
each map's internal poses. Initial-cloud FPFH/RANSAC, point-to-plane and colored
ICP estimate the inter-capture anchor. No joint trajectory score is invented.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import utils
from scripts.reconstruct_rgb_guarded import RGBRefinement


def load_chain(capture, diagnostic):
    frames = list(utils._common_frame_paths(str(capture)).items())
    record = json.loads(diagnostic.read_text())
    if (len(frames) < 2 or not record['success'] or len(record['pairs']) != len(frames)-1
            or record.get('ground_truth_used_for_registration') is not False):
        raise ValueError('Only complete measured pose chains may be fused.')
    poses = [np.eye(4)]
    for pair, (previous, current) in zip(record['pairs'], zip(frames, frames[1:])):
        if (pair['previous_frame'], pair['current_frame']) != (previous[0], current[0]):
            raise ValueError('Pose chain differs from the complete capture frame order.')
        chosen = next(c for c in pair['candidates'] if c['name'] == pair['selected'])
        if not chosen['eligible']:
            raise ValueError('An unsupported saved pose cannot enter the fused map.')
        poses.append(poses[-1] @ utils._transform(chosen['transformation']))
    calibration = json.loads((capture/'intrinsics.json').read_text())
    return frames, np.array(poses), calibration


def cloud_from_frame(paths, calibration):
    rgb = utils.cv2.imread(paths[0], utils.cv2.IMREAD_COLOR)
    depth = utils.cv2.imread(paths[1], utils.cv2.IMREAD_UNCHANGED)
    if rgb is None or depth is None:
        raise ValueError('Unreadable RGB-D input')
    return utils.depth_image_to_point_cloud(rgb, depth.astype(float)/calibration.get('depth_scale', 1000),
        calibration['width'], calibration['height'], calibration['hfov'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-capture', type=Path, required=True)
    parser.add_argument('--base-diagnostics', type=Path, required=True)
    parser.add_argument('--supplement-capture', type=Path, required=True)
    parser.add_argument('--supplement-diagnostics', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--voxel-size', type=float, default=.05)
    parser.add_argument('--map-voxel-size', type=float, default=.03)
    args = parser.parse_args()
    if args.voxel_size <= 0 or args.map_voxel_size <= 0:
        parser.error('Voxel sizes must be positive.')
    if args.out.exists():
        raise RuntimeError('Refusing to overwrite an existing fusion result.')
    start = time.perf_counter()
    base = load_chain(args.base_capture, args.base_diagnostics)
    supplement = load_chain(args.supplement_capture, args.supplement_diagnostics)
    utils.o3d.utility.random.seed(0)
    target, target_features = utils.preprocess_point_cloud(cloud_from_frame(base[0][0][1], base[2]), args.voxel_size)
    source, source_features = utils.preprocess_point_cloud(cloud_from_frame(supplement[0][0][1], supplement[2]), args.voxel_size)
    registration = utils.o3d.pipelines.registration
    threshold = 1.5*args.voxel_size
    coarse = registration.registration_ransac_based_on_feature_matching(
        source, target, source_features, target_features, True, threshold,
        registration.TransformationEstimationPointToPoint(False), 3,
        [registration.CorrespondenceCheckerBasedOnEdgeLength(.9),
         registration.CorrespondenceCheckerBasedOnDistance(threshold)],
        registration.RANSACConvergenceCriteria(100000, .999))
    # Both captures use the same seeded/configured initial navigation point.
    # Registration still measures their actual alignment from RGB-D overlap.
    treatment = RGBRefinement(utils.local_icp_algorithm, [0, 1])
    anchor_result = treatment(source, target, coarse.transformation, threshold)
    if anchor_result.fitness < .9 or len(anchor_result.correspondence_set) < 100:
        raise RuntimeError('Insufficient initial-view overlap; refusing an unsupported fusion.')
    anchor = utils._transform(anchor_result.transformation)
    args.out.mkdir(parents=True)
    all_clouds, trajectories = [], []
    for label, (frames, poses, calibration), offset in [('base', base, np.eye(4)),
                                                       ('supplement', supplement, anchor)]:
        cloud = utils.o3d.geometry.PointCloud()
        for index, ((stem, paths), pose) in enumerate(zip(frames, poses)):
            frame = cloud_from_frame(paths, calibration).voxel_down_sample(args.map_voxel_size)
            frame.transform(offset @ pose)
            cloud += frame
            if index % 16 == 15:
                cloud = cloud.voxel_down_sample(args.map_voxel_size)
            if index % 50 == 0:
                print(f'Accumulating {label} {index}/{len(frames)}', flush=True)
        cloud = cloud.voxel_down_sample(args.map_voxel_size)
        all_clouds.append(cloud)
        trajectories.append(np.array([(offset @ p)[:3, 3] for p in poses]))
    fused = (all_clouds[0] + all_clouds[1]).voxel_down_sample(args.map_voxel_size)
    fused = utils.remove_ceiling_points(fused)
    utils.o3d.io.write_point_cloud(str(args.out/'fused_map.ply'), fused)
    np.savez_compressed(args.out/'estimated_trajectories.npz', base=trajectories[0],
                        supplement=trajectories[1], anchor=anchor)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 9), constrained_layout=True)
    for ax, cloud, title in zip(axes, [utils.remove_ceiling_points(all_clouds[0]), fused],
                                [f'Original estimated map: {len(base[0])} frames',
                                 f'Fused estimated map: {len(base[0])+len(supplement[0])} frames']):
        points, colors = np.asarray(cloud.points), np.asarray(cloud.colors)
        order = np.argsort(-points[:, 1])
        ax.scatter(points[order, 0], -points[order, 2], c=colors[order], s=.45, linewidths=0, rasterized=True)
        ax.plot(trajectories[0][:, 0], -trajectories[0][:, 2], c='red', lw=.8, label='Base estimated path')
        if cloud is fused:
            ax.plot(trajectories[1][:, 0], -trajectories[1][:, 2], c='#962b98', lw=.8, label='Supplement estimated path')
        ax.set(title=title, xlabel='Initial image-camera X (m)', ylabel='Negative initial camera Z (m)')
        ax.set_aspect('equal'); ax.grid(alpha=.15); ax.legend(fontsize=8)
    limits = np.asarray(fused.points)
    for ax in axes:
        ax.set_xlim(limits[:, 0].min()-.2, limits[:, 0].max()+.2)
        ax.set_ylim(-limits[:, 2].max()-.2, -limits[:, 2].min()+.2)
    fig.savefig(args.out/'fused_map.png', dpi=180); plt.close(fig)
    record = {'method': 'Initial overlapping-cloud registration and accumulation of two complete estimated-pose maps.',
              'ground_truth_used': False, 'frame_counts': [len(base[0]), len(supplement[0])],
              'total_frames': len(base[0])+len(supplement[0]), 'seed': 0,
              'registration_voxel_size_m': args.voxel_size, 'map_voxel_size_m': args.map_voxel_size,
              'anchor_source_to_base': anchor.tolist(), 'anchor_fitness': anchor_result.fitness,
              'anchor_rmse_m': anchor_result.inlier_rmse,
              'anchor_correspondences': len(anchor_result.correspondence_set),
              'anchor_candidates': treatment.records, 'elapsed_s': time.perf_counter()-start,
              'joint_trajectory_mean_l2_m': None,
              'evaluation_note': 'Capture trajectories are scored independently. Floor visibility is evaluated separately from this estimated map.',
              'sources': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                  (Path(__file__), args.base_diagnostics, args.supplement_diagnostics)}}
    (args.out/'fusion.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps({k: record[k] for k in ('total_frames', 'anchor_fitness', 'anchor_rmse_m', 'elapsed_s')}, indent=2))


if __name__ == '__main__':
    main()
