#!/usr/bin/env python3
"""Compare independent navigation-floor visibility before and after recapture."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def regions(points):
    x, z = points[:, 0], points[:, 2]
    labels = np.full(len(points), 'Hall / connectors', dtype=object)
    labels[(x < .2) & (z >= 2)] = 'West bedroom'
    labels[(z < 2) & (x < 2.2)] = 'South bedroom'
    labels[(z >= 5.9) & (x >= 0)] = 'North bedroom'
    labels[(x >= 2.2) & (z < 3.3)] = 'Bathroom side'
    labels[(x >= 2.2) & (z >= 3.3) & (z < 5.9)] = 'Landing / east connector'
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--supplement', type=Path, required=True)
    parser.add_argument('--first-floor', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    before = np.load(args.before/'navigation_visibility.npz')
    supplement = np.load(args.supplement/'navigation_visibility.npz')
    np.testing.assert_allclose(before['points'], supplement['points'], atol=1e-6)
    np.testing.assert_allclose(before['tolerances'], supplement['tolerances'])
    points = before['points']
    union = (before['counts'] > 0) | (supplement['counts'] > 0)
    visible_before, visible_after = before['counts'][2] > 0, union[2]
    labels = regions(points)
    spacing = float(before['spacing'])
    rows = []
    for region in sorted(set(labels)):
        mask = labels == region
        rows.append({'region': region, 'grid_cells': int(mask.sum()),
            'sampled_area_m2': float(mask.sum()*spacing**2),
            'before_visible_cells': int(visible_before[mask].sum()),
            'after_visible_cells': int(visible_after[mask].sum()),
            'before_fraction': float(visible_before[mask].mean()),
            'after_fraction': float(visible_after[mask].mean())})
    first = json.loads((args.first_floor/'navigation_visibility.json').read_text())
    before_json = json.loads((args.before/'navigation_visibility.json').read_text())
    supplement_json = json.loads((args.supplement/'navigation_visibility.json').read_text())
    record = {'metric_scope': before_json['metric_scope'], 'gt_usage': before_json['gt_usage'],
        'reference_navmesh_sha256': before_json['reference_sha256'],
        'sampling_spacing_m': spacing, 'reported_depth_tolerance_m': .1,
        'region_definition': 'Approximate X/Z audit zones from reference layout and RGB inspection, not official semantic room segmentation.',
        'first_floor_fraction': first['navigation_floor_line_of_sight_fraction'],
        'before_fraction': float(visible_before.mean()), 'after_fraction': float(visible_after.mean()),
        'sampled_floor_locations': len(points), 'before_unseen_locations': int((~visible_before).sum()),
        'after_unseen_locations': int((~visible_after).sum()),
        'frame_counts': [before_json['frame_count'], supplement_json['frame_count']],
        'after_tolerance_sensitivity': {str(float(t)): float(row.mean()) for t, row in zip(before['tolerances'], union)},
        'regions': rows,
        'limitations': ['Line of sight to navigable floor locations is a coverage proxy, not a percentage of reconstructed 3D surfaces.',
            'Nonwalkable furniture, wall backs, ceilings and areas outside the selected floor are outside this denominator.',
            'The supplied first-floor capture is retained unchanged; residual local floor-visibility gaps remain.']}
    (args.out/'coverage_comparison.json').write_text(json.dumps(record, indent=2)+'\n')
    np.savez_compressed(args.out/'combined_visibility.npz', points=points, visible=union,
                        tolerances=before['tolerances'], spacing=spacing)
    fig, axes = plt.subplots(1, 2, figsize=(12, 9), constrained_layout=True)
    annotations = [('North bedroom', 2., 8.), ('West bedroom', -1.1, 3.),
                   ('South bedroom', .6, -.3), ('Hall', 1.15, 5.3), ('Bathroom side', 3.5, 2.2)]
    for ax, mask, title in zip(axes, [visible_before, visible_after], ['Before targeted capture', 'After targeted capture (union)']):
        ax.scatter(points[mask, 0], points[mask, 2], s=6, c='#388b87', linewidths=0,
                   label='Recorded depth line of sight')
        ax.scatter(points[~mask, 0], points[~mask, 2], s=9, c='#dc5a50', linewidths=0,
                   label='No recorded depth line of sight')
        for label, x, z in annotations:
            ax.text(x, z, label, ha='center', fontsize=9,
                    bbox=dict(facecolor='white', alpha=.85, edgecolor='none', pad=2))
        ax.set(title=f'{title}\n{mask.mean()*100:.2f}% of independent floor locations',
               xlabel='World X (m)', ylabel='World Z (m)')
        ax.set_aspect('equal');ax.grid(alpha=.2);ax.legend(fontsize=7, loc='upper left')
    fig.savefig(args.out/'coverage_before_after.png', dpi=180);plt.close(fig)
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
