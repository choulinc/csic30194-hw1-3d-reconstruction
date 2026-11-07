#!/usr/bin/env python3
"""Uncached, full-map confirmation of the predeclared ICP experiment block.

The current utils source remains untouched. The old custom method, the native
point-to-plane control and the chosen custom method run through the original
full reconstruction path, with identical capture, seed, voxel and map settings.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import utils
from icp_refinements import run_icp


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--block', type=Path, default=ROOT/'artifacts/bonus_icp_improvement_20261106')
    parser.add_argument('--conditions', nargs='+', default=[
        'custom_original_60','open3d_p2l_100','custom_p2l_100'])
    args = parser.parse_args()
    plan = json.loads((args.block/'plan.json').read_text())
    preparation = json.loads((args.block/'preparation.json').read_text())
    conditions = {r['name']:r for r in plan['conditions']}
    if not set(args.conditions) <= set(conditions):
        parser.error('Unknown predeclared treatment.')
    if digest(ROOT/'utils.py') != plan['utils_sha256']:
        raise RuntimeError('The submitted baseline source changed.')
    output = args.block/'uncached_confirmation'
    output.mkdir(exist_ok=True)
    declaration = output/'confirmation_plan.json'
    if not declaration.exists():
        save(declaration, {'declared_utc':datetime.now(timezone.utc).isoformat(),
            'conditions':args.conditions,
            'selection_note':'The custom point-to-plane condition was selected after inspecting the exploratory cached trials. This confirms reproduction on the same capture, not held-out generalization.',
            'all_frames':plan['frames'], 'voxel_size_m':.08, 'seed':0,
            'map_voxel_size_m':.03, 'cache_used':False,
            'timing':'Wall-clock full reconstruction includes RGB-D loading, unprojection, preprocessing, RANSAC, ICP and map accumulation. Evaluation/rendering is timed separately.',
            'sources':{name:digest(ROOT/name) for name in
                       ('utils.py','icp_refinements.py','scripts/confirm_icp_improvement.py')}})
    for name in args.conditions:
        destination = output/(name+'.json')
        if destination.exists():
            raise RuntimeError('Refusing to replace an uncached result: '+name)
        condition = conditions[name]
        coarse, pairs, solver_details, factor_records = [], [], [], []
        original_custom, original_native = utils.my_local_icp_algorithm, utils.local_icp_algorithm
        legacy_custom = getattr(utils, "my_local_icp_algorithm_v1", original_custom)

        def custom(source, target, initial, voxel):
            started = time.perf_counter()
            if condition['backend']=='original':
                result = legacy_custom(source,target,initial,voxel)
                details = {'iterations':None,'stop_reason':'original_function'}
            else:
                result, details = run_icp(condition,source,target,initial,1.5*voxel,voxel)
            solver_details.append(dict(details,icp_time_s=time.perf_counter()-started))
            return result

        def native(source,target,initial,threshold):
            started = time.perf_counter()
            result = original_native(source,target,initial,threshold)
            solver_details.append({'iterations':None,'stop_reason':'native_control',
                                   'icp_time_s':time.perf_counter()-started})
            return result

        def diagnostics(values):
            coarse.append(np.asarray(values['trans_init']).copy())
            pairs.append({k:(np.asarray(v).tolist() if isinstance(v,np.ndarray) else v)
                          for k,v in values.items()})

        print('Starting uncached full-map '+name,flush=True)
        started = time.perf_counter()
        try:
            utils.my_local_icp_algorithm,utils.local_icp_algorithm = custom,native
            cloud, positions = utils.reconstruct(plan['capture'],
                version='open3d' if condition['backend']=='native_p2l' else 'my_icp',
                voxel_size=.08,frames=plan['frames'],registration_seed=0,
                build_cloud=True,down_voxel=.03,verbose=True,
                pipeline_callback=lambda kind,values:factor_records.append({'kind':kind,**values}),
                diagnostics_callback=diagnostics)
        finally:
            utils.my_local_icp_algorithm,utils.local_icp_algorithm = original_custom,original_native
        reconstruction_seconds = time.perf_counter()-started
        if len(positions)!=191 or len(pairs)!=190:
            raise RuntimeError('Incomplete uncached reconstruction.')
        actual_coarse = hashlib.sha256(np.array(coarse,dtype='<f8').tobytes()).hexdigest()
        if actual_coarse != preparation['coarse_sha256']:
            raise RuntimeError('Uncached RANSAC initializations differ from the experimental block.')
        evaluation_started = time.perf_counter()
        prediction,gt,indices = utils._trajectory_data(positions,plan['capture'],frames=plan['frames'])
        errors = np.linalg.norm(prediction[indices]-gt,axis=1)
        error = float(errors.mean())
        expected = json.loads((args.block/(name+'.json')).read_text())['mean_l2_m']
        if abs(error-expected)>1e-9:
            raise RuntimeError('Uncached trajectory differs from the cached trial.')
        image = output/(name+'.png')
        utils.save_reconstruction_image(cloud,positions,plan['capture'],str(image),
            frames=plan['frames'],title=f'Full-map confirmation: {name} | Mean L2 {error:.6f} m')
        evaluation_seconds = time.perf_counter()-evaluation_started
        np.save(output/(name+'_positions.npy'),np.asarray(positions))
        record = {'name':name,'condition':condition,'completed_utc':datetime.now(timezone.utc).isoformat(),
            'success':True,'capture_path':plan['capture'],'processed_frame_count':len(positions),
            'evaluated_frame_count':len(indices),'voxel_size_m':.08,'map_voxel_size_m':.03,'seed':0,
            'mean_l2_m':error,'maximum_error_m':float(errors.max()),'final_error_m':float(errors[-1]),
            'reconstruction_time_s':reconstruction_seconds,'evaluation_and_rendering_time_s':evaluation_seconds,
            'total_execution_time_s':time.perf_counter()-started,
            'icp_calls_total_s':sum(d['icp_time_s']for d in solver_details),
            'map_point_count':len(cloud.points),'reconstruction_image':str(image),
            'coarse_sha256':actual_coarse,'matches_shared_coarse':True,'cache_used':False,
            'matches_cached_score':True,'ground_truth_used_for_registration':False,
            'pipeline_factor_occurrence_count':sum(2 if r['kind']=='frame' else 6 for r in factor_records),
            'source_sha256':{n:digest(ROOT/n) for n in
                            ('utils.py','icp_refinements.py','scripts/confirm_icp_improvement.py')},
            'solver_details':solver_details,'pairs':pairs,'pipeline_records':factor_records}
        save(destination,record)
        print(json.dumps({k:record[k]for k in ('name','mean_l2_m','reconstruction_time_s',
                                              'total_execution_time_s','matches_cached_score')}),flush=True)


if __name__=='__main__':
    main()
