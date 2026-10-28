#!/usr/bin/env python3
"""Export static plots and CSV from unchanged sealed reconstruction evidence."""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api
import numpy as np


FACTORS = (
    'RawPointCount', 'VoxelizedPointYield',
    'CoarseRANSACFitness', 'CoarseRANSACRMSE', 'CoarseRANSACCorrespondences',
    'ICPInlierFitness', 'ICPInlierRMSE', 'ICPInlierCorrespondences',
)


def export(experiment, output=None):
    experiment = api.resolve_experiment_path(str(experiment))
    assessed = api.read_experiment(experiment)
    if not assessed['complete']:
        raise ValueError('Sealed experiment lacks complete pipeline measurements: ' +
                         '; '.join(assessed['completion']['errors']))
    graph, subject = assessed['graph'], assessed['exp_iri']
    output = (Path(output) if output is not None else
              Path(api._workspace_for_experiment_file(experiment)) / 'plots')
    output.mkdir(parents=True, exist_ok=True)
    indices = {}
    for frame in graph.objects(assessed['batch_iri'], api.HW1.hasFrame):
        index = int(graph.value(frame, api.HW1.frameIndex))
        for image_predicate in (api.HW1.hasDepthImage, api.HW1.hasRGBImage):
            image = graph.value(frame, image_predicate)
            if image is not None:
                indices[image] = index
    rows = []
    for occurrence in graph.subjects(api.HW1.inExperiment, subject):
        definition = graph.value(occurrence, api.HW1.hasDefinition)
        factor = str(definition).removeprefix(api.NS)
        if factor not in FACTORS:
            continue
        current = graph.value(occurrence, api.HW1.hasCurrentFrame)
        previous = graph.value(occurrence, api.HW1.hasPrevious)
        value = float(graph.value(occurrence, api.HW1.value))
        rows.append({'factor': factor, 'current_frame': indices[current],
                     'previous_frame': None if previous is None else indices[previous],
                     'value': value, 'occurrence': str(occurrence)})
    rows.sort(key=lambda row: (FACTORS.index(row['factor']), row['current_frame']))
    csv_path = output / 'pipeline_factors.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=('factor', 'current_frame', 'previous_frame', 'value', 'occurrence'))
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    timeline, timeline_axes = plt.subplots(4, 2, figsize=(13, 12), constrained_layout=True)
    histograms, histogram_axes = plt.subplots(4, 2, figsize=(13, 12), constrained_layout=True)
    statistics = {}
    for factor, time_ax, hist_ax in zip(FACTORS, timeline_axes.flat, histogram_axes.flat):
        samples = [row for row in rows if row['factor'] == factor]
        x = np.array([row['current_frame'] for row in samples])
        y = np.array([row['value'] for row in samples], dtype=float)
        valid = np.isfinite(y)
        time_ax.plot(x[valid], y[valid], color='#176b91', linewidth=1, marker='.', markersize=3)
        time_ax.set(title=factor, xlabel='Current frame identifier', ylabel='Count' if 'Count' in factor or 'Yield' in factor or 'Correspondences' in factor else ('RMSE (m)' if 'RMSE' in factor else 'Fitness'))
        time_ax.grid(alpha=0.2)
        if valid.any():
            hist_ax.hist(y[valid], bins=min(30, max(1, int(np.sqrt(valid.sum())))), color='#176b91', edgecolor='white')
            statistics[factor] = {'count': len(y), 'finite_count': int(valid.sum()),
                'minimum': float(y[valid].min()), 'median': float(np.median(y[valid])),
                'maximum': float(y[valid].max())}
        else:
            statistics[factor] = {'count': len(y), 'finite_count': 0}
        hist_ax.set(title=factor, xlabel='Recorded value', ylabel='Occurrences')
        hist_ax.grid(alpha=0.2)
    timeline.suptitle(assessed['exp_name'] + ': unchanged baseline pipeline measurements', fontsize=14)
    histograms.suptitle(assessed['exp_name'] + ': baseline factor distributions', fontsize=14)
    timeline_path, histogram_path = output / 'factor_timelines.png', output / 'factor_distributions.png'
    timeline.savefig(timeline_path, dpi=160)
    histograms.savefig(histogram_path, dpi=160)
    plt.close(timeline)
    plt.close(histograms)
    (output / 'factor_summary.json').write_text(json.dumps(statistics, indent=2, allow_nan=False) + '\n')
    result = {'experiment': experiment, 'occurrences': len(rows), 'csv': str(csv_path),
              'timelines': str(timeline_path), 'distributions': str(histogram_path)}
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', help='Sealed experiment directory or Turtle file')
    parser.add_argument('--output', type=Path)
    arguments = parser.parse_args()
    export(arguments.experiment, arguments.output)
