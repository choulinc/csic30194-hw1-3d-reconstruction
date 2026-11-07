#!/usr/bin/env python3
"""Controlled full-capture ICP experiments, without changing submitted utils.

Preparation caches the exact original preprocessing and RANSAC outputs once.
Every treatment uses all 191 frames, identical local clouds and coarse poses.
GT is read only after a treatment's registration chain has finished.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import utils

CONDITIONS = [
    {'name':'custom_original_60', 'backend':'original', 'max_iterations':60,
     'reason':'Exact submitted custom function; historical reference.'},
    {'name':'open3d_p2p_60', 'backend':'native_p2p', 'max_iterations':60,
     'reason':'Same point-to-point objective and iteration budget as original.'},
    {'name':'open3d_p2p_100', 'backend':'native_p2p', 'max_iterations':100,
     'reason':'Iteration-budget control within the native point-to-point backend.'},
    {'name':'custom_p2p_metrics_60', 'backend':'custom_p2p', 'max_iterations':60,
     'reason':'Recompute nearest-neighbor fitness/RMSE and use native-style convergence; budget unchanged.'},
    {'name':'custom_p2p_metrics_100', 'backend':'custom_p2p', 'max_iterations':100,
     'reason':'Iteration-budget control within the revised custom point-to-point backend.'},
    {'name':'open3d_p2l_100', 'backend':'native_p2l', 'max_iterations':100,
     'reason':'Required native point-to-plane reference.'},
    {'name':'custom_p2l_100', 'backend':'custom_p2l', 'max_iterations':100,
     'reason':'Own linearized point-to-plane least-squares solver; matched gate and convergence.'},
    {'name':'custom_p2l_huber_100', 'backend':'custom_p2l', 'max_iterations':100, 'huber_delta_m':.04,
     'reason':'One-change robust-weighting test relative to custom_p2l_100; delta is half the fixed voxel size.'},
]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, data):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def prepare(args):
    if args.out.exists():
        raise RuntimeError('Refusing to overwrite an existing experimental block.')
    args.out.mkdir(parents=True)
    cache = args.out/'cache'
    cache.mkdir()
    frames = list(utils._common_frame_paths(str(args.capture)))
    if len(frames) != 191:
        raise ValueError('This predeclared block uses the full 191-frame provided capture.')
    plan = {'declared_utc':datetime.now(timezone.utc).isoformat(),
        'capture':str(args.capture.resolve()), 'frames':frames, 'seed':0, 'voxel_size_m':.08,
        'correspondence_gate_m':.12, 'conditions':CONDITIONS,
        'tolerance_fitness':1e-6, 'tolerance_rmse_m':1e-6,
        'registration_gt_input':False,
        'hypothesis':'Separate objective, iteration-budget and stopping-rule effects. Test a manually implemented point-to-plane solver and one robust-weighting variant. Improvement is not assumed.',
        'evaluation':'Full-capture Mean L2 after registration. No frame removal or GT-based pose choice. All outcomes retained; these are exploratory single-seed trials, not held-out tests.',
        'timing':'Cached trials time local ICP calls separately from common preprocessing/RANSAC, I/O and visualization. End-to-end confirmation is a separate uncached run.',
        'utils_sha256':digest(ROOT/'utils.py'), 'plan_script_sha256':digest(Path(__file__))}
    save_json(args.out/'plan.json', plan)
    original = utils.preprocess_point_cloud
    count = 0
    coarse = []
    metrics = []

    def capture_cloud(cloud, voxel):
        nonlocal count
        down, feature = original(cloud, voxel)
        np.savez_compressed(cache/f'cloud_{count:03d}.npz', points=np.asarray(down.points),
                            colors=np.asarray(down.colors), normals=np.asarray(down.normals))
        count += 1
        return down, feature

    def record_pair(values):
        coarse.append(np.asarray(values['trans_init'], dtype=float).copy())
        metrics.append({k:v for k,v in values.items()
                        if k not in ('trans_init','icp_transformation')})

    started = time.perf_counter()
    try:
        utils.preprocess_point_cloud = capture_cloud
        _, positions = utils.reconstruct(str(args.capture), voxel_size=.08, build_cloud=False,
            frames=frames, registration_seed=0, diagnostics_callback=record_pair, verbose=True)
    finally:
        utils.preprocess_point_cloud = original
    if count != len(frames) or len(coarse) != len(frames)-1:
        raise RuntimeError('Incomplete preprocessing/RANSAC cache.')
    coarse = np.array(coarse, dtype='<f8')
    np.save(cache/'coarse_transforms.npy', coarse)
    np.save(cache/'preparation_native_positions.npy', np.asarray(positions))
    historical_path = ROOT/'artifacts/bonus_icp_full.json'
    historical = json.loads(historical_path.read_text()) if historical_path.is_file() else None
    actual = hashlib.sha256(coarse.tobytes()).hexdigest()
    expected = historical['runs'][0]['coarse_transform_sha256'] if historical else None
    save_json(args.out/'preparation.json', {'complete':True, 'frame_count':count,
        'pair_count':len(coarse), 'elapsed_s':time.perf_counter()-started,
        'coarse_sha256':actual, 'historical_coarse_sha256':expected,
        'matches_historical_coarse_exactly':None if expected is None else actual==expected,
        'intrinsics_sha256':digest(args.capture/'intrinsics.json'),
        'source_sha256':{'utils.py':digest(ROOT/'utils.py')}, 'pairs':metrics})
    print(json.dumps({'cache_complete':True, 'matches_historical_coarse_exactly':None if expected is None else actual==expected,
                      'preparation_s':time.perf_counter()-started}), flush=True)


def load_cloud(path):
    data = np.load(path)
    cloud = utils.o3d.geometry.PointCloud()
    for name in ('points','colors','normals'):
        setattr(cloud, name, utils.o3d.utility.Vector3dVector(data[name]))
    return cloud


def run(args):
    from icp_refinements import run_icp
    plan = json.loads((args.out/'plan.json').read_text())
    preparation = json.loads((args.out/'preparation.json').read_text())
    if not preparation['complete'] or digest(ROOT/'utils.py') != plan['utils_sha256']:
        raise RuntimeError('Incomplete cache or changed baseline source.')
    coarse = np.load(args.out/'cache/coarse_transforms.npy')
    clouds = [load_cloud(args.out/'cache'/f'cloud_{i:03d}.npz') for i in range(len(plan['frames']))]
    requested = args.conditions or [c['name'] for c in plan['conditions']]
    for condition in plan['conditions']:
        name = condition['name']
        if name not in requested:
            continue
        path = args.out/(name+'.json')
        if path.exists():
            raise RuntimeError('Refusing to overwrite measured condition: '+name)
        records, positions = [], [np.zeros(3)]
        pose = np.eye(4)
        success, error = True, None
        loop_started = time.perf_counter()
        print('Starting '+name, flush=True)
        try:
            for i in range(1, len(clouds)):
                started = time.perf_counter()
                result, details = run_icp(condition, clouds[i], clouds[i-1], coarse[i-1], .12, .08)
                elapsed = time.perf_counter()-started
                if len(result.correspondence_set) < 10 or result.fitness <= 0:
                    raise RuntimeError(f'Unsupported registration at pair {i-1}->{i}')
                pose = pose @ utils._transform(result.transformation)
                positions.append(pose[:3, 3].copy())
                records.append({'previous_frame':plan['frames'][i-1], 'current_frame':plan['frames'][i],
                    'icp_time_s':elapsed, 'fitness':float(result.fitness),
                    'rmse_m':float(result.inlier_rmse), 'correspondences':len(result.correspondence_set),
                    'transformation':np.asarray(result.transformation).tolist(), **details})
                if i % 25 == 0:
                    print(f'  {name}: pair {i}/190', flush=True)
        except (RuntimeError,ValueError,np.linalg.LinAlgError) as exc:
            success, error = False, str(exc)
        registration_elapsed = time.perf_counter()-loop_started
        score, maximum, final = None, None, None
        errors = None
        if success:
            prediction, gt, indices = utils._trajectory_data(np.array(positions), plan['capture'], frames=plan['frames'])
            if gt is None or len(indices) != len(plan['frames']):
                raise RuntimeError('Cannot evaluate the complete capture.')
            errors = np.linalg.norm(prediction[indices]-gt, axis=1)
            score, maximum, final = float(errors.mean()), float(errors.max()), float(errors[-1])
        save_json(path, {'name':name, 'condition':condition, 'completed_utc':datetime.now(timezone.utc).isoformat(),
            'success':success, 'error':error, 'capture_frame_count':len(plan['frames']),
            'processed_frame_count':len(positions), 'mean_l2_m':score,
            'maximum_error_m':maximum, 'final_error_m':final,
            'icp_calls_total_s':sum(r['icp_time_s'] for r in records),
            'cached_registration_loop_s':registration_elapsed,
            'timing_scope':'Local ICP calls with identical cached inputs; excludes shared preprocessing/RANSAC and map building. Not historical full-pipeline time.',
            'coarse_sha256':preparation['coarse_sha256'],
            'source_sha256':{'utils.py':digest(ROOT/'utils.py'),
                'icp_refinements.py':digest(ROOT/'icp_refinements.py'),
                'scripts/icp_improvement_lab.py':digest(Path(__file__))},
            'ground_truth_used_for_registration':False, 'positions':np.array(positions).tolist(),
            'position_errors_m':None if errors is None else errors.tolist(), 'pairs':records})
        print(json.dumps({'condition':name, 'success':success,'mean_l2_m':score,
                          'icp_calls_total_s':sum(r['icp_time_s'] for r in records),'error':error}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation', choices=['prepare','run'])
    p.add_argument('--capture', type=Path, default=ROOT/'eval/first_floor/first_floor')
    p.add_argument('--out', type=Path, default=ROOT/'artifacts/bonus_icp_improvement_20261106')
    p.add_argument('--conditions', nargs='+')
    args = p.parse_args()
    (prepare if args.operation=='prepare' else run)(args)


if __name__ == '__main__':
    main()
