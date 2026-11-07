#!/usr/bin/env python3
"""Independent navigation-floor visibility audit, never a reconstruction input.

The official Replica navmesh defines the evaluation domain. Recorded poses and
depth determine line of sight. This measures visible navigable floor locations,
not the fraction of all room surfaces reconstructed. Binary layouts follow
Habitat-Sim PathFinder and Recast/Detour sources cited in the JSON output.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import utils


def read_navmesh(path):
    data = Path(path).read_bytes()
    if len(data) < 48:
        raise ValueError('Truncated navmesh')
    magic, version, tiles = struct.unpack_from('<3i', data)
    if magic != 0x4d534554 or version != 1:
        raise ValueError('Only the official Replica MSET version-1 format is supported.')
    if tiles < 1:
        raise ValueError('Navmesh must contain a tile.')
    offset, polygons = 40, []
    for tile_index in range(tiles):
        if offset + 8 > len(data):
            raise ValueError('Truncated tile header')
        ref, size = struct.unpack_from('<II', data, offset)
        offset += 8
        if not ref or size < 100 or offset + size > len(data):
            raise ValueError('Invalid tile bounds')
        header = struct.unpack_from('<15i10f', data, offset)
        if header[0] != 0x444e4156 or header[1] != 7:
            raise ValueError('Unsupported Detour tile magic/version')
        npoly, nvert = header[6], header[7]
        if npoly < 0 or nvert < 0 or 100+nvert*12+npoly*32 > size:
            raise ValueError('Invalid polygon/vertex payload size')
        vertices = np.frombuffer(data, dtype='<f4', count=nvert*3,
                                 offset=offset+100).reshape(-1, 3).astype(float)
        for index in range(npoly):
            row = struct.unpack_from('<I6H6HHBB', data, offset+100+nvert*12+index*32)
            count, kind, flags = row[-2], row[-1] >> 6, row[-3]
            if not 0 <= count <= 6 or any(v >= nvert for v in row[1:1+count]):
                raise ValueError('Invalid polygon vertex indices')
            if count >= 3 and kind == 0 and flags & 1:
                polygons.append({'tile': tile_index, 'index': index,
                    'vertices': vertices[list(row[1:1+count])],
                    'neighbors': list(row[7:7+count])})
        offset += size
    if offset != len(data):
        raise ValueError('Unexpected trailing bytes or tile-header layout')
    return polygons


def floor_samples(polygons, height, spacing):
    if not np.isfinite([height, spacing]).all() or spacing <= 0:
        raise ValueError('Finite height and positive spacing are required.')
    selected = [p['vertices'] for p in polygons
                if np.max(np.abs(p['vertices'][:, 1]-height)) < .1]
    if not selected:
        raise ValueError('No navmesh polygons on requested floor')
    all_vertices = np.concatenate(selected)
    x = np.arange(np.floor(all_vertices[:, 0].min()/spacing)*spacing+spacing/2,
                  all_vertices[:, 0].max(), spacing)
    z = np.arange(np.floor(all_vertices[:, 2].min()/spacing)*spacing+spacing/2,
                  all_vertices[:, 2].max(), spacing)
    xx, zz = np.meshgrid(x, z)
    grid = np.column_stack((xx.ravel(), zz.ravel()))
    inside = np.zeros(len(grid), dtype=bool)
    exact_area = 0.
    for polygon in selected:
        for index in range(1, len(polygon)-1):
            tri = polygon[[0, index, index+1]][:, [0, 2]]
            ab, ac = tri[1]-tri[0], tri[2]-tri[0]
            determinant = ab[0]*ac[1]-ab[1]*ac[0]
            exact_area += abs(determinant)/2
            if abs(determinant) < 1e-12:
                continue
            ap = grid-tri[0]
            u = (ap[:, 0]*ac[1]-ap[:, 1]*ac[0])/determinant
            v = (ab[0]*ap[:, 1]-ab[1]*ap[:, 0])/determinant
            inside |= (u >= -1e-9) & (v >= -1e-9) & (u+v <= 1+1e-9)
    points = np.column_stack((grid[inside, 0], np.full(inside.sum(), height), grid[inside, 1]))
    return points, exact_area, selected


def depth_visibility(points, pose, depth, calibration, tolerances):
    camera = ((points-pose[:3]) @ utils._quaternion_matrix(pose[3:7])
              @ utils.CAM_TO_GT_AXES)
    width, height = calibration['width'], calibration['height']
    focal = width / (2*np.tan(np.deg2rad(calibration['hfov'])/2))
    forward = camera[:, 2] > 1e-5
    safe_z = np.where(forward, camera[:, 2], 1.)
    u = np.rint(focal*camera[:, 0]/safe_z+width/2).astype(int)
    v = np.rint(focal*camera[:, 1]/safe_z+height/2).astype(int)
    valid = forward & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    rows = np.flatnonzero(valid)
    measured = depth[v[rows], u[rows]].astype(float)/calibration.get('depth_scale', 1000)
    result = np.zeros((len(tolerances), len(points)), dtype=bool)
    for index, tolerance in enumerate(tolerances):
        result[index, rows] = np.isfinite(measured) & (measured > 0) & (measured >= camera[rows, 2]-tolerance)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--navmesh', type=Path,
        default=ROOT / 'artifacts/coverage_audit/reference_assets/mesh_semantic.navmesh')
    parser.add_argument('--spacing', type=float, default=.05)
    args = parser.parse_args()
    if args.spacing <= 0:
        parser.error('Grid spacing must be positive')
    args.out.mkdir(parents=True, exist_ok=True)
    poses = np.load(args.capture/'GT_pose.npy', allow_pickle=False)
    calibration = json.loads((args.capture/'intrinsics.json').read_text())
    frames = list(utils._common_frame_paths(str(args.capture)).items())
    if len(frames) != len(poses):
        raise ValueError('Frame/pose count mismatch')
    floor_height = float(np.median(poses[:, 1])-1.5)
    polygons = read_navmesh(args.navmesh)
    points, exact_area, selected = floor_samples(polygons, floor_height, args.spacing)
    tolerances = (0., .05, .1, .2)
    counts = np.zeros((len(tolerances), len(points)), dtype=np.uint16)
    for ordinal, (stem, (_, path)) in enumerate(frames):
        depth = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise ValueError(f'Unreadable depth frame {stem}')
        counts += depth_visibility(points, poses[ordinal], depth, calibration, tolerances)
    fractions = {str(t): float((c > 0).mean()) for t, c in zip(tolerances, counts)}
    np.savez_compressed(args.out/'navigation_visibility.npz', points=points, counts=counts,
                        tolerances=tolerances, spacing=args.spacing)
    fig, ax = plt.subplots(figsize=(8, 9), constrained_layout=True)
    ax.add_collection(PolyCollection([p[:, [0, 2]] for p in selected],
        facecolors='#e5e7eb', edgecolors='#b9bec5', linewidths=.25))
    visible = counts[2] > 0
    ax.scatter(points[~visible, 0], points[~visible, 2], s=5, c='#dc5a50', linewidths=0,
               label='No recorded depth line of sight')
    ax.scatter(points[visible, 0], points[visible, 2], s=5, c='#388b87', linewidths=0,
               label='At least one recorded depth line of sight')
    ax.plot(poses[:, 0], poses[:, 2], c='black', lw=.8, label='Camera route')
    ax.autoscale();ax.set_aspect('equal');ax.grid(alpha=.2)
    ax.set(xlabel='World X (m)', ylabel='World Z (m)',
           title=f'Independent navmesh floor audit: {visible.mean()*100:.1f}% line-of-sight exposure\n'
                 f'{len(frames)} frames; {args.spacing:g} m grid; 0.10 m depth tolerance')
    ax.legend(fontsize=8)
    fig.savefig(args.out/'navigation_visibility.png', dpi=170);plt.close(fig)
    result = {'capture': str(args.capture), 'frame_count': len(frames),
        'reference_navmesh': str(args.navmesh),
        'reference_sha256': hashlib.sha256(args.navmesh.read_bytes()).hexdigest(),
        'floor_height_m': floor_height, 'sampled_floor_locations': len(points),
        'analytic_navmesh_floor_area_m2': exact_area,
        'sampled_area_m2': len(points)*args.spacing**2,
        'spacing_m': args.spacing, 'depth_tolerance_sensitivity_m': fractions,
        'navigation_floor_line_of_sight_fraction': fractions['0.1'],
        'metric_scope': 'Fraction of independent navmesh floor sample locations within an '
            'actual camera frustum without a nearer recorded depth occluder. This is not '
            'whole-scene surface reconstruction completeness or a grading threshold.',
        'gt_usage': 'Coverage evaluation only; no registration/frame selection changes.',
        'format_sources': [
          'https://raw.githubusercontent.com/facebookresearch/habitat-sim/v0.3.3/src/esp/nav/PathFinder.cpp',
          'https://raw.githubusercontent.com/recastnavigation/recastnavigation/57610fa6ef31b39020231906f8c5d40eaa8294ae/Detour/Include/DetourNavMesh.h']}
    (args.out/'navigation_visibility.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
