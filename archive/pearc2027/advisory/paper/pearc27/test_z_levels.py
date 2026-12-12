import json
import hashlib
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from . import z_levels as z


class FrozenPolicies(unittest.TestCase):
    def test_live_distance_ignores_archived_gate_only_operand(self):
        spec = dict(names=['x'], gate=dict(columns=['x', 'historical', 'constant'],
                    median=[1, 2, 0], mean=[0, 1, 0], sd=[2, 1, 0]))
        frame = pd.DataFrame(dict(x=[None, -6], historical=[120, 200], constant=[12, 80]))
        np.testing.assert_equal(z.live_z(spec, frame), [1, 3])

    def test_ties_step_lookup_cap_and_sparse_fallback(self):
        distances = np.array([.5] * 50 + [2.] * 49 + [3.])
        predictions = np.full(100, 61.)
        reference = np.full(100, 600.)
        y = predictions.copy()
        y[0], y[1], y[50] = 1, 150, 300
        table = z.fit_table(distances, predictions, y, reference)
        self.assertEqual(table['breakpoints'], [.5, 2.])
        self.assertEqual(table['absolute_errors_seconds'], [89, 239])
        self.assertEqual(table['multipliers'], [2, None, None])
        additive, multiplier = z.allowances(table, np.array([.4, .5, 1., 2., 3., 3.1]),
                                           np.full(6, 61.), np.array([600., 600., 60., 600., 600., 600.]))
        np.testing.assert_equal(additive, [600, 180, 60, 300, 300, 600])
        np.testing.assert_equal(multiplier, [180, 180, 60, 600, 600, 600])

    def test_frozen_bytes_and_three_families(self):
        body = z.FROZEN.read_bytes()
        self.assertEqual(hashlib.sha256(body).hexdigest(),
                         'fd022d95c603e1aa536b60de5057a9b463f1ce431387c1ee1a2efea90f630efc')
        fitted = json.loads(body)['artifacts']
        self.assertEqual(sorted(x['family'] for x in fitted.values()), sorted(z.FAMILIES))


    def test_reader_pairs_the_same_rows_and_accounts_for_an_unknown_hash(self):
        from .test_readout_advisory import artifact, with_artifacts, scored, record, outcome, written
        from .readout_advisory import readout

        spec = artifact()
        directory, (digest,) = with_artifacts(spec)
        table = dict(family='2DSA', multipliers=[2, 5, 8], breakpoints=[0.], absolute_errors_seconds=[30.])
        freeze = directory.parent / (directory.name + '-freeze.json')
        freeze.write_text(json.dumps(dict(version=1, upper_edges=z.EDGES, artifacts={digest: table})))
        rows = []
        for i, (value, sha) in enumerate([(2., digest), (6., digest), (2., 'unarchived')], start=1):
            s = scored(spec, {'a': value, 'c': 1.})
            rows.append(record(i, sha=sha, prediction=s['prediction'], allowance=s['allowance'],
                               gate_accepted=s['gate_accepted'], multiplier=s['multiplier'], features=s['features']))
        files = written(rows, [outcome(i) for i in (1, 2, 3)])
        amendment = files / 'amendment.json'
        amendment.write_text(json.dumps(dict(version=2, upper_edges=z.EDGES, artifacts={
            digest: dict(family='2DSA', bands=[dict(effective_k=None)] * 3)})))
        with patch.object(z, 'FROZEN', freeze), patch.object(z, 'AMENDMENT', amendment):
            result = readout(files / 'records.tsv', files / 'outcomes.tsv', files / 'out',
                             artifacts_path=directory, z_levels=True)['z_levels']
        self.assertEqual(result['input_rows'], 3)
        self.assertEqual(result['excluded']['unknown_artifact'], 1)
        cells = result['families']['2DSA']
        self.assertEqual(cells['all']['jobs'], 2)
        self.assertEqual(cells['z_le_1']['jobs'], 1)
        self.assertEqual(cells['z_gt_3']['arms']['band_multiplier'], cells['z_gt_3']['arms']['reference'])

        self.assertEqual(cells['all']['arms']['qualified_multiplier'], cells['all']['arms']['reference'])
        self.assertEqual(cells['all']['by_actual_duration']['1_to_10_min']['jobs'], 2)


class MultiplierQualification(unittest.TestCase):
    def test_influence_support_and_monotonicity(self):
        from . import z_qualification as q
        y = np.repeat([80., 700., 3700., 19000.], 201)
        ref = y * 10
        pred = .6 * y
        self.assertEqual(q.qualify_band(pred, y, ref, 12)['local_k'], 2)
        influential = pred.copy()
        influential[-3:] = .3 * y[-3:]
        self.assertEqual(q.qualify_band(influential, y, ref, 12)['reason'], 'single_job_changes_k')
        # Hundreds of accurate long predictions cannot supply missing margin-binding examples.
        accurate = pred.copy()
        accurate[-201:] = y[-201:]
        self.assertEqual(q.qualify_band(accurate, y, ref, 12)['reason'], 'insufficient_duration_support')
        distances = np.repeat([1., 2., 3.], len(y))
        entries = q.fit_bands(distances, np.r_[.3*y, pred, pred], np.tile(y, 3),
                              np.tile(ref, 3), z.EDGES, [2, 2, 2])
        self.assertEqual([b['effective_k'] for b in entries], [5, 5, 5])
        sparse = q.fit_bands(distances, np.r_[pred, accurate, pred], np.tile(y, 3),
                             np.tile(ref, 3), z.EDGES, [2, 2, 2])
        self.assertEqual([b['effective_k'] for b in sparse], [2, None, None])
        issued = q.apply_bands(np.array([1., 2., 3., 4.]), np.full(4, 100.), np.full(4, 201.),
                               z.EDGES, sparse)
        np.testing.assert_equal(issued, [201., 201., 201., 201.])

    def test_amendment_digest(self):
        self.assertEqual(hashlib.sha256(z.AMENDMENT.read_bytes()).hexdigest(),
                         'c80cfb4616970308801a029ec510c67ed793824a99807cfd4d85b34ed9649830')
