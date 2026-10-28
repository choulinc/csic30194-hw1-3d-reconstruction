"""Actual RDFLib integration on temporary synthetic fixtures, not scene results."""
import argparse
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
try:
    import rdflib
    import api
except ImportError:
    rdflib = None


@unittest.skipIf(rdflib is None, 'Native RDFLib dependency unavailable')
class ActualRDFWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix='hw1_synthetic_rdf_')
        self.addCleanup(self.directory.cleanup)
        base = Path(self.directory.name)
        self.capture = base / 'synthetic_capture'
        for name in ('rgb', 'depth'):
            (self.capture / name).mkdir(parents=True)
        self.stems = [2, 7, 11]
        for stem in self.stems:
            Image.fromarray(np.full((2, 2, 3), stem, np.uint8)).save(self.capture / 'rgb' / f'{stem}.png')
            Image.fromarray(np.full((2, 2), 1000, np.uint16)).save(self.capture / 'depth' / f'{stem}.png')
        (self.capture / 'intrinsics.json').write_text(json.dumps({'width': 2, 'height': 2, 'hfov': 90, 'depth_scale': 1000}))
        self.path = base / 'synthetic_semantics.ttl'
        args = argparse.Namespace(name='synthetic_semantics', data_dir=str(self.capture),
                                  floor=1, batch_file=None, out=str(self.path))
        with contextlib.redirect_stdout(io.StringIO()):
            api.cmd_declare(args)
        text = self.path.read_text().replace('TODO: one line naming the condition this experiment tests',
                                             'Synthetic semantic integration fixture only')
        self.path.write_text(text)
        self.declaration = api.read_declaration(str(self.path))
        self.frames = api._pair_frames(str(self.capture))
        callback, self.frame_records, self.pair_records = api.make_pipeline_measurement_callback(api.load_quality_factors())
        for stem in self.stems:
            callback('frame', {'stem': stem, 'raw_point_count': 4, 'point_yield': 3})
        for previous, current in zip(self.stems, self.stems[1:]):
            callback('pair', {'prev_stem': previous, 'stem': current,
                             'coarse_fitness': 0.8, 'coarse_rmse': 0.01, 'coarse_correspondences': 3,
                             'icp_fitness': 0.9, 'icp_rmse': 0.005, 'icp_correspondences': 3})

    def seal(self):
        with contextlib.redirect_stdout(io.StringIO()):
            api.seal_experiment(str(self.path), self.declaration, self.frames,
                                pipeline_frame_records=self.frame_records,
                                pipeline_pair_records=self.pair_records)
        return api.read_experiment(str(self.path))

    def test_roundtrip_complete_factor_occurrences_and_real_sparql(self):
        experiment = self.seal()
        self.assertTrue(experiment['complete'])
        self.assertEqual(experiment['frame_indices'], self.stems)
        self.assertEqual(sum(experiment['factor_counts'].values()), 18)
        self.assertEqual(experiment['factor_counts']['RawPointCount'], 3)
        self.assertEqual(experiment['factor_counts']['ICPInlierFitness'], 2)
        query = Path(self.directory.name) / 'selection.rq'
        query.write_text('PREFIX hw1: <http://taica.course/hw1/ontology#>\n'
                         'SELECT ?frameIndex WHERE {?f hw1:frameIndex ?frameIndex . '
                         'FILTER(?frameIndex != 7)} ORDER BY ?frameIndex')
        self.assertEqual(api.frames_from_sparql_query(experiment, str(query)), [2, 11])

    def test_baseline_selected_write_preserves_seal_and_factor_evidence(self):
        experiment = self.seal()
        factor_nodes = set(experiment['graph'].subjects(api.HW1.inExperiment, experiment['exp_iri']))
        evidence_before = {triple for triple in experiment['graph'] if triple[0] in factor_nodes}
        student_before = api._split_sections(self.path.read_text())[0]
        api.write_run(str(self.path), 'baseline', {'mapMeanL2': 0.2}, frame_count=3)
        api.write_run(str(self.path), 'selected', {'mapMeanL2': 0.1}, used_frames=[2, 11],
                      frame_count=2, metadata={'spliceCount': 1, 'maxGapLength': 8})
        after = api.read_experiment(str(self.path))
        self.assertTrue(after['complete'])
        self.assertEqual(student_before, api._split_sections(self.path.read_text())[0])
        self.assertEqual(evidence_before, {triple for triple in after['graph'] if triple[0] in factor_nodes})
        runs = list(after['graph'].objects(after['exp_iri'], api.HW1.hasRun))
        self.assertEqual(len(runs), 2)
        selected = api.data_run_iri(after['exp_name'], 'selected')
        self.assertEqual(int(after['graph'].value(selected, api.HW1.runFrameCount)), 2)
        self.assertEqual(len(list(after['graph'].objects(selected, api.HW1.usedFrame))), 2)

    def test_missing_measurement_cannot_be_sealed(self):
        self.pair_records.pop(('ICPInlierFitness', 2, 7))
        with self.assertRaisesRegex(ValueError, 'missing pipeline pair measurement'):
            self.seal()
        self.assertFalse(api.is_assessed(str(self.path)))

    def test_editing_sealed_declaration_is_rejected(self):
        self.seal()
        self.path.write_text(self.path.read_text().replace('Synthetic semantic integration fixture only', 'Edited after sealing'))
        with self.assertRaisesRegex(ValueError, 'DECLARATION WAS EDITED'):
            api.read_experiment(str(self.path))

    def test_unknown_selection_and_resealing_are_rejected(self):
        experiment = self.seal()
        query = Path(self.directory.name) / 'foreign.rq'
        query.write_text('SELECT ?frameIndex WHERE {VALUES ?frameIndex {999}}')
        with self.assertRaisesRegex(ValueError, 'not present'):
            api.frames_from_sparql_query(experiment, str(query))
        with self.assertRaisesRegex(ValueError, 'already sealed'):
            self.seal()

    def test_static_plot_export_uses_real_evidence_and_preserves_turtle(self):
        self.seal()
        from scripts.export_verification_plots import export
        before = self.path.read_bytes()
        with contextlib.redirect_stdout(io.StringIO()):
            result = export(str(self.path), Path(self.directory.name) / 'synthetic_plots')
        self.assertEqual(result['occurrences'], 18)
        with open(result['csv'], newline='', encoding='utf-8') as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 18)
        self.assertEqual({row['factor'] for row in rows}, set(api._ALWAYS_MEASURED_FACTORS))
        for name in ('timelines', 'distributions'):
            with Image.open(result[name]) as image:
                self.assertEqual(image.format, 'PNG')
                self.assertGreater(image.width, 1000)
                self.assertGreater(image.height, 1000)
        self.assertEqual(self.path.read_bytes(), before)

    def test_static_plot_export_rejects_missing_machine_evidence(self):
        experiment = self.seal()
        from scripts.export_verification_plots import export
        student, machine = api._split_sections(self.path.read_text())
        graph = api._parse_machine_graph(machine, student)
        occurrence = next(graph.subjects(api.HW1.inExperiment, experiment['exp_iri']))
        graph.remove((occurrence, None, None))
        api._write_machine_section(str(self.path), student, graph)
        self.assertFalse(api.read_experiment(str(self.path))['complete'])
        with self.assertRaisesRegex(ValueError, 'lacks complete pipeline measurements'):
            export(str(self.path), Path(self.directory.name) / 'incomplete_plots')


if __name__ == '__main__':
    unittest.main()
