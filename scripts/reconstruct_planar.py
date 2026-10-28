#!/usr/bin/env python3
"""Experimental flat-floor/small-motion treatment around the required pipeline.

This is a separate treatment, not the base six-DoF implementation. It retains
the base FPFH/RANSAC stage and native Open3D point-to-plane ICP. The known
collector uses a flat upper navmesh, level camera, 0.2 m moves and 6-degree
turns, capturing each move and every second turn. No ground-truth pose is read
by this wrapper or used for candidate selection.

Use a NEW floor-2 experiment whose pre-seal label/PREDICTION explicitly states
the planar prior and the 0.35 m / 20 degree bounds. Only the full consecutive
capture, or a query selecting that entire capture, is accepted. Other regular
reconstruct.py arguments are forwarded unchanged.
"""
import argparse
from dataclasses import dataclass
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


def project_to_planar(transform):
    """Closest yaw-only rotation in Frobenius norm, with zero Y translation.

    Image-camera axes are +X right, +Y down, +Z forward. Hence planar yaw is a
    rotation about Y, not Z. atan2(R02-R20, R00+R22) maximizes trace(Ryaw.T R).
    Horizontal translation is preserved; no magnitude or yaw clipping is used.
    """
    value = utils._transform(transform)
    rotation = value[:3, :3]
    yaw = math.atan2(float(rotation[0, 2] - rotation[2, 0]),
                     float(rotation[0, 0] + rotation[2, 2]))
    cosine, sine = math.cos(yaw), math.sin(yaw)
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = [[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]]
    result[0, 3], result[2, 3] = value[0, 3], value[2, 3]
    return result


def planar_motion(transform):
    value = utils._transform(transform)
    return (float(np.linalg.norm(value[:3, 3])),
            math.degrees(math.atan2(float(value[0, 2]), float(value[0, 0]))))


@dataclass
class Candidate:
    name: str
    result: object
    native_transformation: np.ndarray
    native_fitness: float
    native_rmse: float


def choose_candidate(candidates, max_translation=0.35, max_yaw_degrees=20.0):
    """Choose by actual projected fitness, then RMSE; exact ties prefer coarse.

    An implausible candidate is never accepted merely because it fits a wall.
    If both refined candidates violate the acquisition prior, fail explicitly
    rather than inserting or clipping a motion that was not estimated.
    """
    eligible = []
    for candidate in candidates:
        translation, yaw = planar_motion(candidate.result.transformation)
        fitness = float(candidate.result.fitness)
        rmse = float(candidate.result.inlier_rmse)
        if not np.isfinite([translation, yaw, fitness, rmse]).all():
            continue
        if translation <= max_translation + 1e-9 and abs(yaw) <= max_yaw_degrees + 1e-9:
            eligible.append(candidate)
    if not eligible:
        raise RuntimeError('Neither native ICP candidate satisfies the declared planar motion bounds.')
    return max(eligible, key=lambda candidate: (float(candidate.result.fitness),
               -float(candidate.result.inlier_rmse), candidate.name == 'coarse'))


def require_full_consecutive_frames(stems, selected=None):
    stems = [int(stem) for stem in stems]
    if len(stems) < 2 or any(right != left + 1 for left, right in zip(stems, stems[1:])):
        raise ValueError('Planar small-motion treatment requires a complete consecutive capture with at least two frames.')
    if selected is not None and list(selected) != stems:
        raise ValueError('Gapped/subset selection is forbidden: the declared motion bounds apply only to consecutive captured frames.')
    return stems


def validate_acquisition(config, intrinsics, max_translation=0.35, max_yaw_degrees=20.0):
    """Check the declared prior against calibration and action settings, not GT."""
    camera, agent = config['camera'], config['agent']
    orientation = np.asarray(camera['orientation'], dtype=float)
    position = np.asarray(camera['position'], dtype=float)
    if orientation.shape != (3,) or not np.isfinite(orientation).all() or not np.allclose(orientation, 0, atol=1e-12, rtol=0):
        raise ValueError('The planar image-axis prior requires a level camera with zero configured orientation.')
    if position.shape != (3,) or not np.isfinite(position).all() or not np.allclose(position[[0, 2]], 0, atol=1e-12, rtol=0):
        raise ValueError('The small-motion bounds require zero configured camera X/Z offset.')
    for key in ('width', 'height', 'hfov'):
        if not np.isclose(float(camera[key]), float(intrinsics[key]), atol=1e-9, rtol=0):
            raise ValueError(f'Acquisition camera {key} disagrees with capture intrinsics.')
    moves = [float(agent[key]) for key in ('move_forward', 'move_backward')]
    turns = [float(agent[key]) for key in ('turn_left', 'turn_right')]
    if not np.isfinite(moves + turns).all() or min(moves + turns) < 0:
        raise ValueError('Configured action magnitudes must be finite and nonnegative.')
    if max(moves) > max_translation:
        raise ValueError('Configured move exceeds the declared per-capture translation bound.')
    if 2 * max(turns) > max_yaw_degrees:
        raise ValueError('Two configured turns exceed the declared per-capture yaw bound.')
    return {'assumed_flat_upper_navmesh': True,
            'camera_orientation_radians': orientation.tolist(),
            'camera_offset_m': position.tolist(),
            'camera_intrinsics': {key: camera[key] for key in ('width', 'height', 'hfov')},
            'move_forward_m': moves[0], 'move_backward_m': moves[1],
            'turn_left_degrees': turns[0], 'turn_right_degrees': turns[1],
            'capture_policy': 'Every move and every second turn; full consecutive capture only'}


class PlanarRefinement:
    def __init__(self, native_icp, stems, max_translation=0.35,
                 max_yaw_degrees=20.0, project_initial=True):
        self.native_icp = native_icp
        self.stems = require_full_consecutive_frames(stems)
        self.max_translation = max_translation
        self.max_yaw_degrees = max_yaw_degrees
        self.project_initial = project_initial
        self.records = []
        self.counts = {'coarse': 0, 'identity_fallback': 0, 'neither_plausible': 0}

    def candidate(self, name, source, target, initial, threshold):
        native = self.native_icp(source, target, initial, threshold)
        projected = project_to_planar(native.transformation)
        # Recompute all final metrics at the transform actually returned to the
        # pipeline. Native ICP's pre-projection metrics must not be reused.
        evaluated = utils.o3d.pipelines.registration.evaluate_registration(
            source, target, threshold, projected)
        return Candidate(name, evaluated, np.asarray(native.transformation).copy(),
                         float(native.fitness), float(native.inlier_rmse))

    def __call__(self, source, target, ransac_initial, threshold):
        index = len(self.records)
        initial = (project_to_planar(ransac_initial) if self.project_initial
                   else utils._transform(ransac_initial))
        candidates = [self.candidate('coarse', source, target, initial, threshold),
                      self.candidate('identity_fallback', source, target, np.eye(4), threshold)]
        record = {'previous_frame': self.stems[index], 'current_frame': self.stems[index + 1],
                  'candidates': []}
        for candidate in candidates:
            translation, yaw = planar_motion(candidate.result.transformation)
            record['candidates'].append({
                'name': candidate.name, 'fitness': float(candidate.result.fitness),
                'inlier_rmse': float(candidate.result.inlier_rmse),
                'correspondences': len(candidate.result.correspondence_set),
                'translation_m': translation, 'yaw_degrees': yaw,
                'physically_plausible': (translation <= self.max_translation + 1e-9
                                        and abs(yaw) <= self.max_yaw_degrees + 1e-9),
                'transformation': np.asarray(candidate.result.transformation).tolist(),
                'native_before_projection': {
                    'fitness': candidate.native_fitness, 'inlier_rmse': candidate.native_rmse,
                    'transformation': candidate.native_transformation.tolist()},
            })
        try:
            chosen = choose_candidate(candidates, self.max_translation, self.max_yaw_degrees)
        except RuntimeError:
            self.counts['neither_plausible'] += 1
            record['selected'] = None
            self.records.append(record)
            raise
        record['selected'] = chosen.name
        self.records.append(record)
        self.counts[chosen.name] += 1
        return chosen.result


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
        epilog='Example: python scripts/reconstruct_planar.py --experiment experiments/floor2_wide_planar --voxel-size 0.08 --no-vis')
    parser.add_argument('--prior-max-translation', type=float, default=0.35)
    parser.add_argument('--prior-max-yaw', type=float, default=20.0, help='Degrees per consecutive captured pair')
    parser.add_argument('--acquisition-config', type=Path, default=ROOT / 'configs/second_floor_wide.yaml',
                        help='Actual acquisition YAML; checked against camera calibration and motion bounds.')
    parser.add_argument('--no-project-init', action='store_false', dest='project_initial', default=True,
                        help='Keep the raw RANSAC initial pose; final candidate transforms remain planar.')
    prior, forwarded = parser.parse_known_args(argv)
    if not np.isfinite([prior.prior_max_translation, prior.prior_max_yaw]).all() or min(prior.prior_max_translation, prior.prior_max_yaw) <= 0:
        parser.error('Prior bounds must be finite and positive.')
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument('--experiment', required=True)
    probe.add_argument('--selection-query')
    probe.add_argument('-v', '--version')
    probe.add_argument('--run-note', default='')
    request, _ = probe.parse_known_args(forwarded)
    path = api.resolve_experiment_path(request.experiment)
    assessed = api.is_assessed(path)
    experiment = api.read_experiment(path) if assessed else api.read_declaration(path)
    if api._floor_from_batch_name(experiment['batch_name']) != 2:
        parser.error('This experimental prior is restricted to the collected flat second-floor capture.')
    backend = experiment['settings' if assessed else 'required'].get('icpBackend', 'open3d')
    if str(backend) != 'open3d' or request.version not in (None, 'open3d'):
        parser.error('This treatment retains the required native Open3D point-to-plane backend.')
    data_root = experiment['batch_path']
    acquisition_config = prior.acquisition_config.resolve()
    intrinsics_path = (Path(data_root) / 'intrinsics.json').resolve()
    config = yaml.safe_load(acquisition_config.read_text())
    assumptions = validate_acquisition(config, json.loads(intrinsics_path.read_text()),
                                      prior.prior_max_translation, prior.prior_max_yaw)
    frames = api._pair_frames(data_root)
    stems = require_full_consecutive_frames([int(stem) for stem, _, _ in frames])
    if request.selection_query:
        if not assessed:
            parser.error('The first measuring pass must consume the full capture before any query control run.')
        query = Path(request.selection_query)
        if not query.is_file():
            query = Path(api._workspace_for_experiment_file(path)) / 'queries' / query
        selected = api.frames_from_sparql_query(experiment, str(query))
        require_full_consecutive_frames(stems, selected)
    # Decode preflight prevents the base loader's unreadable-frame skip from
    # silently creating a non-consecutive pair that violates this motion model.
    for stem, rgb, depth in frames:
        if utils.cv2.imread(rgb, utils.cv2.IMREAD_COLOR) is None or utils.cv2.imread(depth, utils.cv2.IMREAD_UNCHANGED) is None:
            parser.error(f'Unreadable capture frame {stem}; the full consecutive capture is required.')
    workspace = Path(api._workspace_for_experiment_file(path))
    previous_results = set(workspace.glob('results_*.json'))
    prior_note = (f'EXPERIMENTAL planar flat-floor prior: zero Y translation and yaw-only rotation; '
                  f'per-capture-pair limits {prior.prior_max_translation:g} m / {prior.prior_max_yaw:g} degrees. '
                  'Required RANSAC retained; native point-to-plane ICP from coarse and identity; '
                  'choose plausible projected transform by actual fitness then RMSE, exact ties prefer coarse. '
                  'No GT pose used for registration or candidate selection. ' + request.run_note)
    forwarded += ['--run-note', prior_note]
    native = utils.local_icp_algorithm
    treatment = PlanarRefinement(native, stems, prior.prior_max_translation,
                                 prior.prior_max_yaw, prior.project_initial)
    sources = [ROOT / 'utils.py', ROOT / 'reconstruct.py', Path(__file__).resolve(),
               ROOT / 'scripts/collect_second_floor.py', acquisition_config, intrinsics_path]
    source_hashes = {(str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source)):
                     file_hash(source) for source in sources}
    old_argv = sys.argv
    started = time.perf_counter()
    success = False
    try:
        utils.local_icp_algorithm = treatment
        sys.argv = [str(ROOT / 'reconstruct.py')] + forwarded
        base_cli.main()
        success = True
    finally:
        utils.local_icp_algorithm = native
        sys.argv = old_argv
        record = {'experimental_treatment': 'flat-floor planar yaw with known small captured motion',
                  'ground_truth_used_for_registration': False,
                  'success': success, 'max_translation_m': prior.prior_max_translation,
                  'max_yaw_degrees': prior.prior_max_yaw, 'project_ransac_initial': prior.project_initial,
                  'acquisition_config': str(acquisition_config),
                  'capture_intrinsics': str(intrinsics_path),
                  'acquisition_assumptions': assumptions,
                  'candidate_selection_counts': treatment.counts,
                  'additional_source_sha256': source_hashes,
                  'wrapper_elapsed_s': time.perf_counter() - started,
                  'coarse_factor_note': 'Coarse factors remain the actual unmodified native RANSAC result; refined factors are re-evaluated at the chosen projected transform.',
                  'no_plausible_candidate_policy': 'error; no arbitrary motion clipping or identity hold',
                  'pairs': treatment.records}
        workspace.mkdir(parents=True, exist_ok=True)
        diagnostic_path = workspace / ('planar_diagnostics_' + str(time.time_ns()) + '.json')
        diagnostic_path.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    if len(treatment.records) != len(stems) - 1:
        raise RuntimeError('Treatment pair count differs from the full consecutive capture.')
    results = set(workspace.glob('results_*.json')) - previous_results
    if len(results) != 1:
        raise RuntimeError('Expected exactly one newly measured base-CLI result.')
    for result in results:
        summary = json.loads(result.read_text())
        summary['experimental_treatment'] = 'planar_small_motion_prior'
        summary['motion_prior'] = {key: value for key, value in record.items() if key != 'pairs'}
        summary['motion_prior']['diagnostics_file'] = str(diagnostic_path)
        temporary = result.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
        os.replace(temporary, result)
        print('[planar] annotated experimental run -> ' + str(result))


if __name__ == '__main__':
    main()
