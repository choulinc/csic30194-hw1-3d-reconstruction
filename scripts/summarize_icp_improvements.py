#!/usr/bin/env python3
"""Summarize the fixed ICP experiment block and uncached confirmations."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
 'custom_original_60':'Original custom P2P / 60',
 'open3d_p2p_60':'Open3D P2P / 60',
 'open3d_p2p_100':'Open3D P2P / 100',
 'custom_p2p_metrics_60':'Revised custom P2P / 60',
 'custom_p2p_metrics_100':'Revised custom P2P / 100',
 'open3d_p2l_100':'Open3D point-to-plane / 100',
 'custom_p2l_100':'Custom point-to-plane / 100',
 'custom_p2l_huber_100':'Custom point-to-plane + Huber / 100',
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--block',type=Path,default=ROOT/'artifacts/bonus_icp_improvement_20261106')
    parser.add_argument('--bundle',type=Path,default=ROOT.parent/'bonus_icp_improvement_20261106.zip')
    args = parser.parse_args()
    block = args.block
    plan = json.loads((block/'plan.json').read_text())
    prep = json.loads((block/'preparation.json').read_text())
    measured = {c['name']:json.loads((block/(c['name']+'.json')).read_text()) for c in plan['conditions']}
    confirmations = {name:json.loads((block/'uncached_confirmation'/(name+'.json')).read_text())
                     for name in ('custom_original_60','open3d_p2l_100','custom_p2l_100')}
    for record in list(measured.values())+list(confirmations.values()):
        assert record['success'] and record['processed_frame_count']==191
        assert record['coarse_sha256']==prep['coarse_sha256']
        for name,sha in record['source_sha256'].items():
            assert digest(ROOT/name)==sha, 'Measured solver source changed: '+name
    rows = []
    for config in plan['conditions']:
        name = config['name'];r = measured[name]
        iterations = [p['iterations']for p in r['pairs'] if p.get('iterations') is not None]
        full = confirmations.get(name,{})
        rows.append({'condition':name,'label':NAMES[name], 'frames':r['processed_frame_count'],
            'mean_l2_m':r['mean_l2_m'],'maximum_error_m':r['maximum_error_m'],
            'final_error_m':r['final_error_m'],'cached_icp_calls_s':r['icp_calls_total_s'],
            'mean_iterations':None if not iterations else float(np.mean(iterations)),
            'maximum_actual_iterations':None if not iterations else max(iterations),
            'iteration_cap_reached_pairs':None if not iterations else sum(i==config['max_iterations']for i in iterations),
            'uncached_reconstruction_s':full.get('reconstruction_time_s'),
            'uncached_total_including_evaluation_rendering_s':full.get('total_execution_time_s')})
    revised = measured['custom_p2p_metrics_60'];native = measured['open3d_p2p_60']
    revised_transforms=np.array([p['transformation']for p in revised['pairs']])
    native_transforms=np.array([p['transformation']for p in native['pairs']])
    maximum_p2p_difference=float(np.max(np.abs(revised_transforms-native_transforms)))
    assert maximum_p2p_difference<1e-10
    old=measured['custom_original_60']['mean_l2_m'];best=measured['custom_p2l_100']['mean_l2_m']
    reference=measured['open3d_p2l_100']['mean_l2_m']
    report={'generated_utc':datetime.now(timezone.utc).isoformat(),
        'capture_frames':191,'voxel_size_m':.08,'seed':0,
        'all_190_coarse_transforms_match_historical':prep['matches_historical_coarse_exactly'],
        'coarse_sha256':prep['coarse_sha256'],'results':rows,
        'matched_p2p_maximum_pair_transform_difference':maximum_p2p_difference,
        'custom_error_reduction_percent':100*(old-best)/old,
        'custom_vs_native_point_to_plane_error_reduction_percent':100*(reference-best)/reference,
        'selected_custom_method':'custom_p2l_100','selection_scope':'Exploratory selection on the same first-floor capture; uncached runs confirm reproduction, not held-out generalization.',
        'observed_findings':[
          'The revised custom point-to-point implementation reproduces native point-to-point transformations to numerical precision.',
          'Both revised point-to-point budgets converge in at most 45 iterations; increasing the cap from 60 to 100 changes no final pose.',
          'Replacing the old stopping rule causes only a small error change; the point-to-plane treatment provides the main improvement.',
          'The Huber variant performs worse than unweighted custom point-to-plane on this capture.',
          'Uncached full reconstruction with map accumulation reproduces each corresponding cached score and all RANSAC initializations.'],
        'limits':[
          'Single seed, one capture, no held-out evaluation or multi-run runtime confidence interval.',
          'The custom point-to-plane solver uses least squares and a full SE(3) exponential update; its difference from native point-to-plane has not been decomposed into individual effects.',
          'Cached timing includes local registration and diagnostic bookkeeping, not full pipeline processing.',
          'Full-run timing is measured separately on the current machine; sequential execution can still be affected by cache and host load.'],
        'sources':{name:digest(ROOT/name)for name in ('utils.py','icp_refinements.py',
            'scripts/icp_improvement_lab.py','scripts/confirm_icp_improvement.py',
            'scripts/summarize_icp_improvements.py','tests/test_icp_refinements.py')}}
    (block/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    with (block/'results.csv').open('w',encoding='utf-8-sig',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

    fig,ax=plt.subplots(figsize=(11,5.5),constrained_layout=True)
    x=np.array(plan['frames'])
    for name,color,style in [('custom_original_60','#b54354','-'),
          ('custom_p2p_metrics_100','#b77b2f','--'),
          ('open3d_p2l_100','#2f668c','-'),('custom_p2l_100','#16857c','-'),
          ('custom_p2l_huber_100','#7763a5',':')]:
        ax.plot(x,measured[name]['position_errors_m'],c=color,ls=style,lw=1.8,
                label=f'{NAMES[name]}: {measured[name]["mean_l2_m"]:.4f} m')
    ax.axvspan(103.5,105.5,color='#edce8b',alpha=.25)
    ax.set(xlabel='Frame stem',ylabel='Position error (m)',
           title='Controlled bonus ICP experiments: all 191 frames, v=0.08 m, seed 0')
    ax.grid(alpha=.2);ax.legend(loc='upper left',fontsize=8.5)
    fig.savefig(block/'error_curves.png',dpi=170);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12,5.5),constrained_layout=True)
    labels=[NAMES[r['condition']]for r in rows]
    colors=['#a4afba' if r['condition']!='custom_p2l_100' else '#16857c'for r in rows]
    axes[0].barh(labels,[r['mean_l2_m']for r in rows],color=colors)
    axes[1].barh(labels,[r['cached_icp_calls_s']for r in rows],color=colors)
    axes[0].set_xlabel('Full-trajectory Mean L2 (m)')
    axes[1].set_xlabel('Cached local ICP calls only (s)')
    for ax in axes:ax.invert_yaxis();ax.grid(axis='x',alpha=.2);ax.tick_params(labelsize=8)
    fig.suptitle('Eight predeclared conditions; cached time excludes common preprocessing and RANSAC')
    fig.savefig(block/'condition_comparison.png',dpi=170);plt.close(fig)

    from matplotlib.image import imread
    fig,axes=plt.subplots(1,3,figsize=(15,6),constrained_layout=True)
    for ax,name in zip(axes,('custom_original_60','open3d_p2l_100','custom_p2l_100')):
        r=confirmations[name]
        ax.imshow(imread(r['reconstruction_image']));ax.axis('off')
        ax.set_title(f'{NAMES[name]}\nMean L2 {r["mean_l2_m"]:.4f} m',fontsize=10)
    fig.suptitle('Uncached full-map confirmation; red estimated / black GT; same capture and settings')
    fig.savefig(block/'uncached_maps.png',dpi=160);plt.close(fig)

    # A separate research bundle is not the student-ID submission ZIP.
    candidates=['utils.py','icp_refinements.py','requirements-reconstruction.txt',
                'scripts/icp_improvement_lab.py','scripts/confirm_icp_improvement.py',
                'scripts/summarize_icp_improvements.py','tests/test_icp_refinements.py',
                'artifacts/bonus_icp_full.json']
    candidates += [str(p.relative_to(ROOT)) for p in block.rglob('*')
                   if p.is_file() and 'cache' not in p.relative_to(block).parts
                   and p.suffix in ('.json','.csv','.png')]
    with zipfile.ZipFile(args.bundle,'w',compression=zipfile.ZIP_DEFLATED)as archive:
        for name in sorted(set(candidates)):archive.write(ROOT/name,name)
        archive.writestr('EXPERIMENT_ONLY.txt',
            'This is an ICP experiment bundle, not the assignment submission archive.\n'
            'The improved manual solver is icp_refinements.custom_icp(formulation="point_to_plane").\n'
            'The original utils.py and student-ID submission ZIP were preserved.\n'
            'See artifacts/bonus_icp_improvement_20261106/summary.json and results.csv.\n'
            'Raw RGB-D captures and cached point clouds are excluded.\n')
    with zipfile.ZipFile(args.bundle)as archive:assert archive.testzip()is None
    print(json.dumps({'bundle':str(args.bundle),'bundle_sha256':digest(args.bundle),
        'best_mean_l2_m':best,'custom_error_reduction_percent':report['custom_error_reduction_percent'],
        'matched_p2p_maximum_pair_transform_difference':maximum_p2p_difference},indent=2))


if __name__=='__main__':
    main()
