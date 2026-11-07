#!/usr/bin/env python3
"""Additional RGB refinement after the required native point-to-plane stage.

This separate, declared treatment uses the complete small-motion second-floor
capture. It never reads ground truth. RANSAC and native point-to-plane ICP are
retained; colored ICP supplies texture constraints for tangent-plane sliding.
Per-pair motion guards come from the acquisition configuration, not GT poses.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import yaml
import api
import reconstruct as base_cli
import utils
from scripts.reconstruct_planar import require_full_consecutive_frames, validate_acquisition


def motion_size(transform):
    matrix = utils._transform(transform)
    angle = math.degrees(math.acos(float(np.clip((np.trace(matrix[:3, :3]) - 1) / 2, -1, 1))))
    return float(np.linalg.norm(matrix[:3, 3])), angle


class RGBRefinement:
    def __init__(self, native_icp, stems, max_translation=0.35, max_angle=20.0):
        self.native_icp = native_icp
        self.stems = require_full_consecutive_frames(stems)
        self.max_translation = max_translation
        self.max_angle = max_angle
        self.records = []

    def __call__(self, source, target, initial, threshold):
        registration = utils.o3d.pipelines.registration
        native = self.native_icp(source, target, initial, threshold)
        candidates = [('point_to_plane', native)]
        failures = []
        for name, start in (('rgb_from_point_to_plane', native.transformation),
                            ('rgb_from_identity', np.eye(4))):
            try:
                result = registration.registration_colored_icp(
                    source, target, threshold, start,
                    registration.TransformationEstimationForColoredICP(lambda_geometric=0.968),
                    registration.ICPConvergenceCriteria(relative_fitness=1e-6,
                                                       relative_rmse=1e-6, max_iteration=100))
                candidates.append((name, result))
            except RuntimeError as exc:
                failures.append({'name': name, 'error': str(exc)})
        index = len(self.records)
        record = {'previous_frame': self.stems[index], 'current_frame': self.stems[index + 1],
                  'candidates': [], 'errors': failures, 'selected': None}
        eligible = []
        for name, result in candidates:
            translation, angle = motion_size(result.transformation)
            fitness, rmse = float(result.fitness), float(result.inlier_rmse)
            supported = len(result.correspondence_set) >= 10 and fitness > 0
            plausible = (supported and np.isfinite([fitness, rmse, translation, angle]).all()
                         and translation <= self.max_translation and angle <= self.max_angle)
            record['candidates'].append({'name': name, 'fitness': fitness, 'rmse': rmse,
                'correspondences': len(result.correspondence_set), 'translation_m': translation,
                'rotation_degrees': angle, 'eligible': bool(plausible),
                'transformation': np.asarray(result.transformation).tolist()})
            if plausible:
                eligible.append((name, result))
        # Prefer a supported, physically plausible RGB refinement. Native ICP
        # is only the fallback if both color attempts fail these checks.
        colored = [(name, result) for name, result in eligible if name.startswith('rgb_')]
        pool = colored or eligible
        if not pool:
            self.records.append(record)
            raise RuntimeError(f'No supported pose satisfies acquisition motion bounds at '
                               f'{self.stems[index]} -> {self.stems[index + 1]}; no pose is fabricated.')
        name, chosen = max(pool, key=lambda item: (float(item[1].fitness),
                           -float(item[1].inlier_rmse), item[0] == 'rgb_from_point_to_plane'))
        record['selected'] = name
        self.records.append(record)
        return chosen


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--acquisition-config', type=Path,
                        default=ROOT / 'configs/second_floor_wide.yaml')
    prior, forwarded = parser.parse_known_args(argv)
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument('--experiment', required=True)
    probe.add_argument('--selection-query')
    probe.add_argument('-v', '--version')
    args, _ = probe.parse_known_args(forwarded)
    path = api.resolve_experiment_path(args.experiment)
    assessed = api.is_assessed(path)
    experiment = api.read_experiment(path) if assessed else api.read_declaration(path)
    if api._floor_from_batch_name(experiment['batch_name']) != 2:
        parser.error('This treatment is declared for the collected second-floor small-motion capture.')
    backend = experiment['settings' if assessed else 'required'].get('icpBackend', 'open3d')
    if str(backend) != 'open3d' or args.version not in (None, 'open3d'):
        parser.error('Required native Open3D point-to-plane refinement must be retained.')
    capture = Path(experiment['batch_path'])
    config_path = prior.acquisition_config.resolve()
    config = yaml.safe_load(config_path.read_text())
    assumptions = validate_acquisition(config, json.loads((capture / 'intrinsics.json').read_text()))
    frames = api._pair_frames(str(capture))
    stems = require_full_consecutive_frames([int(stem) for stem, _, _ in frames])
    if args.selection_query:
        if not assessed:
            parser.error('The measuring baseline must use the entire capture.')
        query = Path(args.selection_query)
        if not query.is_file():
            query = Path(api._workspace_for_experiment_file(path)) / 'queries' / query
        require_full_consecutive_frames(stems, api.frames_from_sparql_query(experiment, str(query)))
    for stem, rgb, depth in frames:
        if utils.cv2.imread(rgb) is None or utils.cv2.imread(depth, -1) is None:
            parser.error(f'Unreadable frame {stem}; silently creating a gap is forbidden.')
    workspace = Path(api._workspace_for_experiment_file(path))
    old_results = set(workspace.glob('results_*.json'))
    native = utils.local_icp_algorithm
    refinement = RGBRefinement(native, stems)
    original_argv = sys.argv
    sources = (Path(__file__), ROOT / 'utils.py', ROOT / 'scripts/reconstruct_planar.py', config_path)
    hashes = {str(p.resolve().relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sources}
    diagnostic = workspace / f'rgb_diagnostics_{time.time_ns()}.json'
    success = False
    try:
        utils.local_icp_algorithm = refinement
        sys.argv = [str(ROOT / 'reconstruct.py')] + forwarded
        base_cli.main()
        success = True
    finally:
        utils.local_icp_algorithm = native
        sys.argv = original_argv
        diagnostic.write_text(json.dumps({'success': success,
            'ground_truth_used_for_registration': False, 'acquisition_assumptions': assumptions,
            'max_translation_m': .35, 'max_rotation_degrees': 20.0,
            'lambda_geometric': .968, 'colored_max_iterations': 100,
            'additional_source_sha256': hashes, 'pairs': refinement.records}, indent=2) + '\n')
    if len(refinement.records) != len(stems) - 1:
        raise RuntimeError('Expected one refinement record for each consecutive frame pair.')
    new_results = set(workspace.glob('results_*.json')) - old_results
    if len(new_results) != 1:
        raise RuntimeError('Expected exactly one new measured run summary.')
    for result in new_results:
        summary = json.loads(result.read_text())
        summary.update(experimental_treatment='colored_refinement_motion_guard',
            additional_source_sha256=hashes,
            rgb_refinement={'required_point_to_plane_retained': True, 'lambda_geometric': .968,
                'max_iterations': 100, 'max_translation_m': .35, 'max_rotation_degrees': 20,
                'full_capture_required': True, 'diagnostics_file': str(diagnostic),
                'candidate_choice': 'eligible colored candidates first, then native fallback; fitness then RMSE',
                'ground_truth_used_for_registration': False})
        temporary = result.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(summary, indent=2) + '\n')
        os.replace(temporary, result)


if __name__ == '__main__':
    main()
