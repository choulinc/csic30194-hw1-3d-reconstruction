#!/usr/bin/env python3
"""Evaluate spatial coverage from saved RGB-D frames and recorded sensor poses.

GT poses are used only by this evaluation tool. Neither reconstruction nor
registration is changed. The observed footprint is not a complete scene model
and must not be reported as a whole-scene completeness percentage.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import utils


def world_points(camera_points, pose):
    return (camera_points @ utils.CAM_TO_GT_AXES
            @ utils._quaternion_matrix(pose[3:7]).T + pose[:3])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--diagnostics', type=Path)
    parser.add_argument('--pixel-step', type=int, default=2)
    parser.add_argument('--voxel-size', type=float, default=.05)
    args = parser.parse_args()
    if args.pixel_step < 1 or args.voxel_size <= 0:
        parser.error('Pixel step and voxel size must be positive.')
    args.out.mkdir(parents=True, exist_ok=True)
    calibration = json.loads((args.capture / 'intrinsics.json').read_text())
    poses = np.load(args.capture / 'GT_pose.npy', allow_pickle=False)
    frames = list(utils._common_frame_paths(str(args.capture)).items())
    if len(frames) != len(poses):
        raise ValueError('RGB-D/GT frame counts differ; refuse to infer pose correspondence.')
    width, height = calibration['width'], calibration['height']
    focal = width / (2 * np.tan(np.deg2rad(calibration['hfov']) / 2))
    v, u = np.mgrid[0:height:args.pixel_step, 0:width:args.pixel_step]
    scale = calibration.get('depth_scale', 1000)
    low, high = float(np.median(poses[:, 1]) - 1.7), float(np.median(poses[:, 1]) - .25)
    estimated = None
    if args.diagnostics:
        diagnostics = json.loads(args.diagnostics.read_text())
        if not diagnostics['success'] or len(diagnostics['pairs']) != len(frames) - 1:
            raise ValueError('Incomplete estimated-pose diagnostic chain.')
        estimated = [np.eye(4)]
        for pair, (previous, current) in zip(diagnostics['pairs'], zip(frames, frames[1:])):
            if (pair['previous_frame'], pair['current_frame']) != (previous[0], current[0]):
                raise ValueError('Estimated pose chain does not match capture frame stems.')
            chosen = next(c for c in pair['candidates'] if c['name'] == pair['selected'])
            estimated.append(estimated[-1] @ np.asarray(chosen['transformation']))
    points, colors, est_points, est_colors = [], [], [], []
    sampled_valid = 0
    for ordinal, (stem, (rgb_path, depth_path)) in enumerate(frames):
        depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
        if depth is None or rgb is None or depth.shape != (height, width):
            raise ValueError(f'Invalid source frame {stem}')
        z = depth[::args.pixel_step, ::args.pixel_step].astype(float) / scale
        valid = np.isfinite(z) & (z > 0)
        sampled_valid += int(valid.sum())
        camera = np.column_stack((((u - width/2) * z / focal)[valid],
                                  ((v - height/2) * z / focal)[valid], z[valid]))
        color = rgb[::args.pixel_step, ::args.pixel_step, ::-1][valid]
        world = world_points(camera, poses[ordinal])
        keep = (world[:, 1] >= low) & (world[:, 1] <= high)
        points.append(world[keep].astype(np.float32)); colors.append(color[keep])
        if estimated is not None:
            scene = camera @ estimated[ordinal][:3, :3].T + estimated[ordinal][:3, 3]
            world_est = world_points(scene, poses[0])
            keep_est = (world_est[:, 1] >= low) & (world_est[:, 1] <= high)
            est_points.append(world_est[keep_est].astype(np.float32))
            est_colors.append(color[keep_est])
        if ordinal % 50 == 0:
            print(f'Auditing frame {ordinal}/{len(frames)}', flush=True)

    def reduce(point_parts, color_parts):
        cloud = utils.o3d.geometry.PointCloud()
        cloud.points = utils.o3d.utility.Vector3dVector(np.concatenate(point_parts))
        cloud.colors = utils.o3d.utility.Vector3dVector(np.concatenate(color_parts).astype(float) / 255)
        cloud = cloud.voxel_down_sample(args.voxel_size)
        return np.asarray(cloud.points), np.asarray(cloud.colors)

    xyz, rgb = reduce(points, colors)
    np.savez_compressed(args.out / 'observed_geometry.npz', points=xyz, colors=rgb)
    nplots = 2 if estimated is not None else 1
    fig, axes = plt.subplots(1, nplots, figsize=(7*nplots, 9), constrained_layout=True,
                              squeeze=False)
    titles = ['Recorded-pose RGB-D observations (coverage evaluation only)']
    clouds = [(xyz, rgb)]
    if estimated is not None:
        xyz_est, rgb_est = reduce(est_points, est_colors)
        np.savez_compressed(args.out / 'estimated_geometry.npz', points=xyz_est, colors=rgb_est)
        titles.append('Estimated-pose RGB-D observations (same frames)')
        clouds.append((xyz_est, rgb_est))
    all_points = np.concatenate([p for p, _ in clouds])
    bounds = (all_points[:, 0].min()-.3, all_points[:, 0].max()+.3,
              all_points[:, 2].min()-.3, all_points[:, 2].max()+.3)
    for ax, title, (cloud, color) in zip(axes.ravel(), titles, clouds):
        order = np.argsort(cloud[:, 1])
        ax.scatter(cloud[order, 0], cloud[order, 2], c=color[order], s=1, linewidths=0,
                   rasterized=True)
        ax.plot(poses[:, 0], poses[:, 2], color='black', lw=1, label='Recorded camera path')
        ax.scatter(poses[0, 0], poses[0, 2], c='limegreen', s=35, label='Start', zorder=4)
        ax.set(title=title, xlabel='World X (m)', ylabel='World Z (m)',
               xlim=bounds[:2], ylim=bounds[2:])
        ax.set_aspect('equal'); ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.savefig(args.out / 'coverage_topdown.png', dpi=170)
    plt.close(fig)
    result = {'capture': str(args.capture), 'frame_count': len(frames),
        'gt_used_for': 'Coverage evaluation only; not registration or frame selection.',
        'pixel_sampling_step': args.pixel_step, 'voxel_size_m': args.voxel_size,
        'world_height_slice_m': [low, high], 'sampled_positive_depth_pixels': sampled_valid,
        'observed_xyz_min': xyz.min(0).tolist(), 'observed_xyz_max': xyz.max(0).tolist(),
        'observed_point_count': len(xyz),
        'route_length_m': float(np.linalg.norm(np.diff(poses[:, :3], axis=0), axis=1).sum()),
        'camera_xyz_min': poses[:, :3].min(0).tolist(),
        'camera_xyz_max': poses[:, :3].max(0).tolist(),
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'full_scene_completeness_percentage': None,
        'limitation': 'These are observed surfaces, not independent full-scene ground truth. '
                      'Do not interpret their bounding box or sampled area as whole-scene completeness.'}
    (args.out / 'coverage_geometry.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
