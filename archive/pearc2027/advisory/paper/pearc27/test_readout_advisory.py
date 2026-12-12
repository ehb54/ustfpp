"""The readout, on records it constructs itself.

WHY THESE ARE SYNTHETIC. The readout's job is accounting: every record lands in
exactly one population, and the policy arms are compared over the population
that carries both a prediction and an outcome. Real records cannot test that,
because with real data there is no way to state what the right answer is. These
build a record set whose every population is known by construction and check
that the report says so.

The one thing not tested here is the arithmetic of the arms, which is
pearc27.policy's and is tested with it. What is tested is that a row the
readout cannot use is counted rather than dropped, since a readout that quietly
drops rows reports a flattering number over a population nobody chose.
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from . import readout_pilot as pilot
from .readout_advisory import (MIN_DAYS, check_provenance, read_records, readout, reconcile,
                               paired_arm, historical_criteria, day_block_interval)
from .readout_calibration import family_thresholds, gate_of, history_of


def record(request_id, family='2DSA', status='ok', day=1, prediction=600.0,
           reference=86400, allowance=12000, sha='a' * 64, **extra):
    """One row in the pilot table's shape."""
    row = dict(
        record_schema='1', artifact_sha256=sha, adapter_version='runtime_features/1',
        us3_db='uslims3_pilot', request_id=request_id, gfac_id=None,
        decided_at=f'2026-07-{day:02d} 12:00:00', family=family,
        destination='demeler9.uleth.ca', features='{}',
        prediction_seconds=prediction if status == 'ok' else None,
        multiplier=20.0 if status == 'ok' else None,
        allowance_seconds=allowance if status == 'ok' else None,
        formula_reference_seconds=reference, formula_version='resolveWalltime/1',
        emitted_directive='24:00:00', requested_ranks=16,
        gate_accepted=1 if status == 'ok' else None,
        status=status, reason=None if status == 'ok' else 'a stated reason',
        evaluate_us=30,
    )
    row.update(extra)
    return row


def outcome(request_id, cpu_time=500.0, cores=16):
    return dict(us3_db='uslims3_pilot', request_id=request_id,
                cpu_time=cpu_time, CPUCount=cores, result_completed=1)


#: The columns an outcomes file carries, so an empty one still has a header.
OUTCOME_COLUMNS = ['us3_db', 'request_id', 'cpu_time', 'CPUCount', 'result_completed']


def written(records, outcomes):
    """Both files on disk, which is how the readout is given its input."""
    directory = Path(tempfile.mkdtemp())
    pd.DataFrame(records).to_csv(directory / 'records.tsv', sep='\t', index=False)
    pd.DataFrame(outcomes, columns=OUTCOME_COLUMNS).to_csv(
        directory / 'outcomes.tsv', sep='\t', index=False)

    return directory


def spread(n, family='2DSA', first=1, **extra):
    """n records over n distinct days, so a day-block interval has blocks."""
    return [record(first + i, family=family, day=1 + (i % 28), **extra) for i in range(n)]


class Accounting(unittest.TestCase):
    def test_every_record_falls_into_exactly_one_population(self):
        records = (spread(20)
                   + [record(101, status='unsupported'), record(102, status='input_error')]
                   + [record(103), record(104)])
        # 20 comparable, 2 with no prediction, 1 awaiting, 1 unusable.
        outcomes = [outcome(1 + i) for i in range(20)] + [outcome(104, cpu_time=0.0)]

        joined, produced, has_outcome, coverage = reconcile(
            read_records(written(records, outcomes) / 'records.tsv'),
            pd.DataFrame(outcomes),
        )

        self.assertEqual(coverage['records'], 24)
        self.assertEqual(coverage['comparable'], 20)
        self.assertEqual(coverage['records_without_a_prediction'], 2)
        self.assertEqual(coverage['records_awaiting_an_outcome'], 1)
        self.assertEqual(coverage['records_with_an_unusable_outcome'], 1)
        self.assertEqual(
            coverage['comparable'] + coverage['records_without_a_prediction']
            + coverage['records_awaiting_an_outcome']
            + coverage['records_with_an_unusable_outcome'],
            coverage['records'],
            'every record must be in exactly one population',
        )

    def test_an_outcome_with_no_record_is_counted_not_ignored(self):
        records = spread(5)
        outcomes = [outcome(1 + i) for i in range(5)] + [outcome(9999)]

        _, _, _, coverage = reconcile(read_records(written(records, outcomes) / 'records.tsv'),
                                      pd.DataFrame(outcomes))

        self.assertEqual(coverage['outcomes_without_record'], 1)

    def test_coverage_against_attempts_is_unknown_rather_than_assumed(self):
        records = spread(5)
        outcomes = [outcome(1 + i) for i in range(5)]
        path = written(records, outcomes)

        _, _, _, without = reconcile(read_records(path / 'records.tsv'), pd.DataFrame(outcomes))
        _, _, _, with_count = reconcile(read_records(path / 'records.tsv'),
                                        pd.DataFrame(outcomes), attempts=8)

        self.assertIsNone(without['records_per_attempt'])
        self.assertIsNone(without['attempts_without_record'])
        self.assertEqual(with_count['attempts_without_record'], 3)


class Provenance(unittest.TestCase):
    def test_three_families_with_three_artifacts_is_not_a_changed_model(self):
        records = read_records(written(
            spread(5, family='2DSA', first=1, sha='a' * 64)
            + spread(5, family='GA', first=100, sha='b' * 64)
            + spread(5, family='PCSA', first=200, sha='c' * 64), []) / 'records.tsv')

        got = check_provenance(records)

        self.assertTrue(got['one_artifact_per_family'])
        self.assertEqual(got['families_with_more_than_one_artifact'], [])
        self.assertEqual(sorted(got['artifacts_by_family']), ['2DSA', 'GA', 'PCSA'])

    def test_two_artifacts_within_one_family_is_reported(self):
        records = read_records(written(
            spread(5, family='GA', first=1, sha='a' * 64)
            + spread(5, family='GA', first=100, sha='b' * 64), []) / 'records.tsv')

        got = check_provenance(records)

        self.assertFalse(got['one_artifact_per_family'])
        self.assertEqual(got['families_with_more_than_one_artifact'], ['GA'])


class Report(unittest.TestCase):
    def report(self, records, outcomes, attempts=None):
        directory = written(records, outcomes)

        return readout(directory / 'records.tsv', directory / 'outcomes.tsv',
                       directory / 'out', attempts)

    def test_a_three_family_window_reports_each_family_separately(self):
        records = (spread(40, family='2DSA', first=1)
                   + spread(40, family='GA', first=1000)
                   + spread(40, family='PCSA', first=2000))
        outcomes = [outcome(r['request_id']) for r in records]

        got = self.report(records, outcomes)

        self.assertEqual(sorted(got['policy_by_family']), ['2DSA', 'GA', 'PCSA'])
        self.assertEqual(got['policy']['comparable'], 120, 'the pooled figure is still reported')

        for family, block in got['policy_by_family'].items():
            self.assertEqual(block['comparable'], 40, family)
            self.assertIn('paired_vs_reference', block, family)

        self.assertEqual(got['problems'], [])

    def test_a_family_with_too_few_days_withholds_its_interval_but_not_its_check(self):
        records = ([record(1 + i, family='2DSA', day=1 + (i % 28)) for i in range(40)]
                   + [record(1000 + i, family='PCSA', day=1 + i) for i in range(MIN_DAYS - 1)])
        outcomes = [outcome(r['request_id']) for r in records]

        got = self.report(records, outcomes)['policy_by_family']

        self.assertIn('paired_vs_reference', got['2DSA'])
        self.assertNotIn('paired_vs_reference', got['PCSA'])
        self.assertIn('note', got['PCSA'])
        # The arithmetic check does not depend on the day count.
        self.assertTrue(got['PCSA']['recorded_allowance_agrees']['all_agree'])
        self.assertIn('measures', got['PCSA'])

    def test_a_recorded_allowance_that_disagrees_is_reported_not_overwritten(self):
        records = spread(30)
        records[0]['allowance_seconds'] = 999

        got = self.report(records, [outcome(r['request_id']) for r in records])

        agreement = got['policy']['recorded_allowance_agrees']
        self.assertFalse(agreement['all_agree'])
        self.assertEqual(agreement['rows'] - agreement['agreeing'], 1)

    def test_identical_arms_show_no_paired_difference(self):
        # A reference below k x prediction makes min(k x prediction, reference)
        # the reference, so all three arms are the same policy. A whole number
        # of minutes, because the rule rounds up and would otherwise put the
        # candidate above the cap it was clamped to.
        records = spread(30, reference=120, allowance=120)
        outcomes = [outcome(r['request_id'], cpu_time=50.0) for r in records]

        paired = self.report(records, outcomes)['policy']['paired_vs_reference']

        for arm in ('candidate', 'gated'):
            self.assertEqual(paired[arm]['allowance_ratio']['point'], 1.0, arm)
            self.assertEqual(paired[arm]['shortfall_rate_difference']['point'], 0.0, arm)

    def test_a_window_with_no_comparable_record_says_so_instead_of_reporting_nothing(self):
        records = [record(1, status='unsupported'), record(2, status='artifact_error')]

        got = self.report(records, [])

        self.assertEqual(got['policy']['comparable'], 0)
        self.assertIn('note', got['policy'])
        self.assertEqual(got['unavailable']['by_status'],
                         {'unsupported': 1, 'artifact_error': 1})
        self.assertEqual(got['unavailable']['share_of_records'], 1.0)

    def test_an_unusable_outcome_is_a_problem_and_a_coverage_gap_is_not(self):
        records = spread(30)
        outcomes = [outcome(r['request_id']) for r in records[:28]]

        # Two records awaiting an outcome: expected mid-window, not a problem.
        self.assertEqual(self.report(records, outcomes)['problems'], [])

        outcomes.append(outcome(records[28]['request_id'], cpu_time=0.0))

        self.assertEqual(len(self.report(records, outcomes)['problems']), 1)

    def test_an_unreadable_schema_is_a_problem(self):
        records = spread(30)

        for row in records:
            row['record_schema'] = '2'

        got = self.report(records, [outcome(r['request_id']) for r in records])

        self.assertFalse(got['provenance']['schema_understood'])
        self.assertTrue(any('schema' in p for p in got['problems']))

    def test_the_report_is_written_where_it_was_asked_for(self):
        records = spread(30)
        directory = written(records, [outcome(r['request_id']) for r in records])

        got = readout(directory / 'records.tsv', directory / 'outcomes.tsv', directory / 'out')
        on_disk = json.loads((directory / 'out' / 'readout.json').read_text())

        self.assertEqual(on_disk['coverage'], got['coverage'])


class Overhead(unittest.TestCase):
    def test_the_advisorys_own_cost_is_reported_over_every_record(self):
        records = spread(30)

        for i, row in enumerate(records):
            row['evaluate_us'] = 10 + i

        directory = written(records, [outcome(r['request_id']) for r in records])
        got = readout(directory / 'records.tsv', directory / 'outcomes.tsv', directory / 'out')

        # Including the records that produced no recommendation: the cost was
        # paid whatever the outcome.
        self.assertEqual(got['overhead']['measured'], 30)
        self.assertEqual(got['overhead']['median_us'], np.median(np.arange(10, 40)))
        self.assertEqual(got['overhead']['max_us'], 39.0)


EPOCH_JULY_1 = 1782864000.0  # 2026-07-01 00:00:00 UTC


def run(records, outcomes, requests=None, thresholds=None, window=None, inputs=None, attempts=None, as_of=None):
    """The whole readout, with each optional input written to disk."""
    directory = written(records, outcomes)
    paths = {}

    if requests is not None:
        paths['requests_path'] = directory / 'requests.tsv'
        pd.DataFrame(requests).to_csv(paths['requests_path'], sep='\t', index=False)

    for name, value in (('thresholds_path', thresholds), ('window_path', window), ('inputs_path', inputs)):
        if value is not None:
            paths[name] = directory / f'{name}.json'
            paths[name].write_text(json.dumps(value))

    return readout(directory / 'records.tsv', directory / 'outcomes.tsv', directory / 'out',
                   attempts, as_of=as_of, **paths)


def request(request_id, method='2DSA', user='u1', submit=None, end=None, cpu=None, day=1,
            status='completed', cluster='demeler9.uleth.ca', db='uslims3_pilot'):
    """One row of the requests file; submit defaults to noon on the day, when the record is decided."""
    return dict(us3_db=db, request_id=request_id, method=method, submitterGUID=user,
                submit_time=EPOCH_JULY_1 + (day - 1) * 86400 + 43200 if submit is None else submit,
                end_time=end, cpu_time=cpu, queue_status=status, clusterName=cluster)


class Duplicates(unittest.TestCase):
    def test_a_duplicate_key_is_reported_and_excluded_from_every_count(self):
        records = [record(1), record(2), record(2, prediction=9e9), record(3)]
        outcomes = [outcome(1), outcome(2), outcome(3)]
        records_frame = read_records(written(records, outcomes) / 'records.tsv')

        joined, _, _, coverage = reconcile(records_frame, pd.DataFrame(outcomes), attempts=5)

        self.assertEqual(sorted(joined.request_id), [1, 3])
        self.assertEqual(coverage['records_read'], 4)
        self.assertEqual(coverage['records'], 2)
        self.assertEqual(coverage['duplicate_keys'], 1)
        self.assertEqual(coverage['duplicate_rows_excluded'], 2)
        self.assertEqual(coverage['comparable'], 2)
        # Three distinct requests were recorded out of five attempts.
        self.assertEqual(coverage['distinct_attempts_recorded'], 3)
        self.assertEqual(coverage['attempts_without_record'], 2)
        self.assertEqual(coverage['outcomes_without_record'], 0)

    def test_a_duplicate_cannot_move_the_numbers(self):
        clean = spread(20)
        polluted = clean + [record(100, prediction=9e9, reference=9000000),
                            record(100, prediction=1.0, reference=1)]
        outcomes = [outcome(r['request_id']) for r in clean] + [outcome(100, cpu_time=9e9)]

        without = run(clean, outcomes[:-1])
        withdup = run(polluted, outcomes)

        self.assertEqual(without['policy']['measures'], withdup['policy']['measures'])
        self.assertEqual(without['problems'], [])
        self.assertEqual(len(withdup['problems']), 1)
        self.assertIn('1 (us3_db, request_id) keys have more than one record', withdup['problems'][0])

    def test_a_duplicate_outcome_does_not_crash_and_its_record_leaves_the_results(self):
        records = spread(3)
        outcomes = [outcome(1), outcome(2), outcome(2, cpu_time=99.0), outcome(3)]

        got = run(records, outcomes)

        self.assertEqual(got['coverage']['duplicate_outcome_keys'], 1)
        self.assertEqual(got['coverage']['records_excluded_for_a_duplicate_outcome'], 1)
        self.assertEqual(got['coverage']['records_awaiting_an_outcome'], 0)
        self.assertEqual(got['policy']['comparable'], 2)
        self.assertTrue(any('more than one outcome' in p for p in got['problems']))

    def test_a_record_with_no_usable_key_is_a_problem(self):
        got = run([record(1), record('not-a-number')], [outcome(1)])

        self.assertEqual(got['coverage']['records_without_a_key'], 1)
        self.assertEqual(got['policy']['comparable'], 1)
        self.assertTrue(any('no usable (us3_db, request_id)' in p for p in got['problems']))


class References(unittest.TestCase):
    def test_maxwall_is_the_denominator_and_an_enormous_live_cap_does_not_dominate(self):
        # k x prediction = 12 x 100 = 1200 on both rows; references 3600 + 1800 = 5400.
        records = [record(1, multiplier=12.0, prediction=100.0, allowance=1200, reference=59999940,
                          maxwall_reference_seconds=3600),
                   record(2, multiplier=12.0, prediction=100.0, allowance=1200, reference=7200,
                          maxwall_reference_seconds=1800, day=2)]

        got = run(records, [outcome(1, cpu_time=100.0), outcome(2, cpu_time=100.0)])
        measures = got['policy']['measures']

        self.assertAlmostEqual(measures['candidate']['allowance_ratio_total'], 2400 / 5400)
        self.assertEqual(got['references']['rows_with_unbounded_formula'], 1)
        self.assertEqual(got['references']['unbounded_formula_rows_kept_on_maxwall'], 1)
        self.assertEqual(got['references']['rows_compared_against_maxwall'], 2)
        self.assertEqual(got['references']['rows_excluded_unbounded_without_maxwall'], 0)
        self.assertAlmostEqual(got['references']['largest_single_reference_share'], 3600 / 5400)
        self.assertTrue(got['policy']['recorded_allowance_agrees']['all_agree'])

    def test_a_rejected_job_falls_back_to_maxwall_rather_than_the_enormous_cap(self):
        records = [record(1, multiplier=12.0, prediction=100.0, allowance=1200, reference=59999940,
                          maxwall_reference_seconds=3600, gate_accepted=0)]

        got = run(records, [outcome(1, cpu_time=100.0)])

        self.assertEqual(got['policy']['measures']['gated']['allowance_ratio_total'], 1.0)

    def test_an_enormous_cap_with_no_maxwall_leaves_the_comparison_and_is_counted(self):
        records = [record(1, multiplier=12.0, prediction=100.0, allowance=1200, reference=59999940),
                   record(2, multiplier=12.0, prediction=100.0, allowance=1200, reference=7200, day=2)]

        got = run(records, [outcome(1, cpu_time=100.0), outcome(2, cpu_time=100.0)])

        self.assertEqual(got['coverage']['comparable'], 2)
        self.assertEqual(got['policy']['comparable'], 1)
        self.assertEqual(got['references']['rows_excluded_unbounded_without_maxwall'], 1)
        self.assertAlmostEqual(got['policy']['measures']['candidate']['allowance_ratio_total'], 1200 / 7200)
        self.assertTrue(any('effectively unbounded' in p for p in got['problems']))

    def test_the_threshold_is_inclusive_at_the_lims_no_limit_value_only(self):
        frame = pd.DataFrame(dict(formula_reference_seconds=[59999940.0, 59999939.0]))

        kept, summary = pilot.resolve_references(frame)

        self.assertEqual(summary['rows_with_unbounded_formula'], 1)
        self.assertEqual(kept.formula_reference_seconds.tolist(), [59999939.0])

    def test_a_missing_maxwall_column_falls_back_to_the_live_formula_and_says_so(self):
        got = run(spread(3), [outcome(i) for i in (1, 2, 3)])

        self.assertEqual(got['references']['rows_compared_against_live_formula'], 3)
        self.assertEqual(got['live_cap_versus_maxwall']['rows'], 0)
        self.assertTrue(any('no row records maxwall_reference_seconds' in x for x in got['limits']))

    def test_a_null_maxwall_in_some_rows_is_a_stated_mix_of_references(self):
        records = [record(1, maxwall_reference_seconds=3600), record(2, maxwall_reference_seconds=None, day=2)]

        got = run(records, [outcome(1), outcome(2)])

        self.assertEqual(got['references']['rows_compared_against_maxwall'], 1)
        self.assertEqual(got['references']['rows_compared_against_live_formula'], 1)
        self.assertTrue(any('ratios mix two references' in x for x in got['limits']))

    def test_the_candidate_is_capped_at_maxwall_and_stays_within_its_reference(self):
        # 12 x 1000 = 12000: over the 3600 maxwall, under the enormous live cap.
        records = [record(1, multiplier=12.0, prediction=1000.0, allowance=12000, reference=59999940,
                          maxwall_reference_seconds=3600),
                   record(2, multiplier=12.0, prediction=100.0, allowance=1200, reference=7200,
                          maxwall_reference_seconds=1800, day=2),
                   record(3, multiplier=12.0, prediction=100.0, allowance=1200, reference=7200, day=3)]

        got = run(records, [outcome(1, cpu_time=100.0), outcome(2, cpu_time=100.0), outcome(3, cpu_time=100.0)])
        block = got['live_cap_versus_maxwall']

        # Allowances 3600 + 1200 + 1200 over references 3600 + 1800 + 7200.
        self.assertAlmostEqual(got['policy']['measures']['candidate']['allowance_ratio_total'], 6000 / 12600)
        self.assertEqual((block['rows'], block['rows_where_the_live_cap_changes_the_allowance']), (2, 1))
        self.assertTrue(got['policy']['recorded_allowance_agrees']['all_agree'])


class Last2(unittest.TestCase):
    def history(self, rows):
        frame = pd.DataFrame(rows, columns=['us3_db', 'request_id', 'submitter', 'family', 'end_epoch',
                                            'cpu_time', 'completed'])
        frame['request_id'] = frame.request_id.astype(float)
        return frame

    def target(self, submit, request_id=99.0, user='u', family='GA', db='d'):
        return pd.DataFrame(dict(us3_db=[db], submitter=[user], family=[family],
                                 submit_epoch=[float(submit)], request_id=[request_id]))

    def predict(self, rows, submit, **kwargs):
        return pilot.last2_predictions(self.target(submit, **kwargs), self.history(rows))[0]

    ROWS = [('d', 1, 'u', 'GA', 100.0, 100.0, True),
            ('d', 2, 'u', 'GA', 200.0, 300.0, True),
            ('d', 3, 'u', 'GA', 300.0, 500.0, True)]

    def test_it_is_the_mean_of_the_two_latest_finished_before_submission(self):
        # Job 3 ended at 300, after this submission at 250, so it was still running.
        self.assertEqual(self.predict(self.ROWS, 250), (100 + 300) / 2)
        self.assertEqual(self.predict(self.ROWS, 301), (300 + 500) / 2)

    def test_a_job_ending_exactly_at_submission_was_not_yet_known(self):
        self.assertEqual(self.predict(self.ROWS, 300), (100 + 300) / 2)

    def test_fewer_than_two_earlier_jobs_has_no_prediction(self):
        self.assertTrue(np.isnan(self.predict(self.ROWS, 150)))
        self.assertTrue(np.isnan(self.predict([], 150)))

    def test_other_users_families_instances_and_unfinished_jobs_do_not_count(self):
        rows = self.ROWS[:1] + [('d', 4, 'other', 'GA', 110.0, 7.0, True),
                                ('d', 5, 'u', 'PCSA', 120.0, 7.0, True),
                                ('e', 6, 'u', 'GA', 130.0, 7.0, True),
                                ('d', 7, 'u', 'GA', 140.0, 7.0, False),
                                ('d', 8, 'u', 'GA', 150.0, 0.0, True),
                                ('d', 9, 'u', 'GA', np.nan, 7.0, True)]

        self.assertTrue(np.isnan(self.predict(rows, 1000)))

    def test_the_job_itself_never_counts_even_with_a_clock_skewed_end(self):
        rows = self.ROWS[:2] + [('d', 99, 'u', 'GA', 240.0, 9000.0, True)]

        self.assertEqual(self.predict(rows, 250), (100 + 300) / 2)

    def test_a_job_with_no_user_has_no_prediction(self):
        self.assertTrue(np.isnan(self.predict(self.ROWS, 400, user=None)))

    def test_the_allowance_follows_the_learned_rule_and_falls_back_to_the_formula(self):
        got = pilot.last2_allowances([200.0, 200.0, np.nan, 200.0], [2.0, 100.0, 2.0, np.nan],
                                     [86400.0, 7200.0, 86400.0, 86400.0])

        # 400 rounds up to 420; 20000 hits the 7200 cap; no prediction or k gives the formula.
        self.assertEqual(got.tolist(), [420.0, 7200.0, 86400.0, 86400.0])

    def test_the_calibration_rule_picks_the_smallest_multiplier_within_one_percent(self):
        y = np.full(100, 100.0)
        p = np.full(100, 100.0)
        reference = np.full(100, 86400.0)
        y[:1] = 150.0  # k=1 allows 120, so 1 of 100 overruns: allowed.
        self.assertEqual(pilot.calibrate_last2(y, p, reference), 1)

        y[:2] = 150.0  # 2 of 100 at k=1; k=2 allows 240: none.
        self.assertEqual(pilot.calibrate_last2(y, p, reference), 2)

    def test_calibration_ignores_jobs_with_no_prediction_and_refuses_too_few(self):
        y = np.full(60, 100.0)
        p = np.full(60, 100.0)
        p[:11] = np.nan
        self.assertIsNone(pilot.calibrate_last2(y, p, np.full(60, 86400.0)), '49 jobs is under the rule\'s 50')
        p[10] = 100.0
        self.assertEqual(pilot.calibrate_last2(y, p, np.full(60, 86400.0)), 1)

    def test_the_gate_restricted_reading_is_available(self):
        y = np.full(100, 100.0)
        y[:2] = 150.0
        accepted = np.ones(100, bool)
        accepted[:2] = False
        got = pilot.calibrate_last2(y, np.full(100, 100.0), np.full(100, 86400.0), accepted)

        self.assertEqual(got, 1)

    def last2_fixture(self):
        # Two earlier jobs of 100 s and 300 s give job 10 a prediction of 200 s; job 11 has no history.
        start = EPOCH_JULY_1
        records = [record(10, day=1, prediction=100.0, allowance=1200, multiplier=12.0, reference=86400,
                          destination='a'),
                   record(11, day=1, prediction=100.0, allowance=1200, multiplier=12.0, reference=86400,
                          destination='a')]
        requests = [request(1, user='u1', submit=start - 900, end=start - 800, cpu=100.0),
                    request(2, user='u1', submit=start - 700, end=start - 600, cpu=300.0),
                    request(10, user='u1', submit=start + 43200),
                    request(11, user='u2', submit=start + 43200)]

        return records, requests, None

    def test_the_readout_separates_fallback_jobs_from_jobs_it_could_predict(self):
        # Two earlier jobs of 100 s and 300 s give 200 s; k=2 gives 420 s after rounding.
        start = EPOCH_JULY_1
        records = [record(10, day=1, prediction=100.0, allowance=1200, multiplier=12.0, reference=86400,
                          destination='a'),
                   record(11, day=1, prediction=100.0, allowance=1200, multiplier=12.0, reference=86400,
                          destination='a')]
        requests = [request(1, user='u1', submit=start - 900, end=start - 800, cpu=100.0),
                    request(2, user='u1', submit=start - 700, end=start - 600, cpu=300.0),
                    request(10, user='u1', submit=start + 43200),
                    request(11, user='u2', submit=start + 43200)]
        thresholds = dict(fixed_at='2026-06-01', families={'2DSA': dict(
            exceedance_rate=0.01, median_absolute_log_error_p95=1.0, last2=dict(k=2))})

        got = run(records, [outcome(10, cpu_time=500.0), outcome(11, cpu_time=100.0)], requests, thresholds)
        block = got['last2']['2DSA']

        self.assertEqual((block['jobs'], block['with_two_earlier_jobs'], block['fallback_to_formula']), (2, 1, 1))
        self.assertEqual(block['fallback_share'], 0.5)
        # Job 11 has no history, so it gets the 86400 formula: (420 + 86400) / 172800.
        self.assertAlmostEqual(got['policy']['measures']['last2']['allowance_ratio_total'], 86820 / 172800)
        # Job 10 ran 500 s against 420 s; job 11 fell back and is safe.
        self.assertEqual(got['policy']['measures']['last2']['shortfalls'], 1)
        self.assertEqual(block['covered_jobs']['prediction_error']['median_ratio'], 200 / 500)
        self.assertEqual(block['covered_jobs']['measures']['last2']['jobs'], 1)

    def test_a_missing_multiplier_means_the_formula_rather_than_a_borrowed_one(self):
        requests = [request(10, submit=EPOCH_JULY_1 + 43200)]
        thresholds = dict(fixed_at='2026-06-01', families={'2DSA': dict(
            exceedance_rate=0.01, median_absolute_log_error_p95=1.0, last2=dict(k=None))})

        got = run([record(10)], [outcome(10)], requests, thresholds)

        self.assertEqual(got['policy']['measures']['last2']['allowance_ratio_total'], 1.0)
        self.assertIn('no multiplier', got['last2']['2DSA']['note'])

    def test_fixed_multiplier_is_reported_apart_when_calibration_finds_none(self):
        records, requests, _ = self.last2_fixture()
        thresholds = dict(fixed_at='2026-06-01', families={'2DSA': dict(
            exceedance_rate=0.01, median_absolute_log_error_p95=1.0, last2=dict(k=None), last2_fixed=dict(k=3))})

        got = run(records, [outcome(10, cpu_time=500.0), outcome(11, cpu_time=100.0)], requests, thresholds)
        measures = got['policy']['measures']

        # The rule's arm stays the formula for every job.
        self.assertEqual(measures['last2']['allowance_ratio_total'], 1.0)
        self.assertIn('no multiplier', got['last2']['2DSA']['note'])
        # Job 10: 3 x 200 = 600 s covers its 500 s. Job 11 has no history, so the 86400 formula.
        self.assertAlmostEqual(measures['last2_fixed']['allowance_ratio_total'], 87000 / 172800)
        self.assertEqual(measures['last2_fixed']['shortfalls'], 0)
        self.assertEqual(got['last2']['2DSA']['secondary_fixed_multiplier']['k'], 3)

    def test_no_fixed_multiplier_means_no_secondary_arm(self):
        records, requests, _ = self.last2_fixture()
        thresholds = dict(fixed_at='2026-06-01', families={'2DSA': dict(
            exceedance_rate=0.01, median_absolute_log_error_p95=1.0, last2=dict(k=2))})

        got = run(records, [outcome(10, cpu_time=500.0), outcome(11, cpu_time=100.0)], requests, thresholds)

        self.assertNotIn('last2_fixed', got['policy']['measures'])
        self.assertNotIn('secondary_fixed_multiplier', got['last2']['2DSA'])

    def test_no_requests_or_thresholds_says_last2_was_not_computed(self):
        got = run([record(1)], [outcome(1)])

        self.assertNotIn('last2', got)
        self.assertNotIn('last2', got['policy']['measures'])
        self.assertTrue(any('Last-2 needs both' in x for x in got['limits']))


class Drift(unittest.TestCase):
    def test_the_bound_is_the_binomial_quantile_for_the_windows_job_count(self):
        # At n=100, p=0.01: P(X<=2)=0.9206 and P(X<=3)=0.9816, so the 95% bound is 3 jobs.
        self.assertEqual(pilot.exceedance_bound(0.01, 100), 0.03)
        # At n=10, p=0.01: P(X<=0)=0.9044 and P(X<=1)=0.9957, so the bound is 1 job.
        self.assertEqual(pilot.exceedance_bound(0.01, 10), 0.1)
        self.assertEqual(pilot.exceedance_bound(0.0, 100), 0.0)

    def test_rolling_windows_are_complete_and_stepped_daily(self):
        epochs = np.array([0, 29, 30, 31]) * 86400.0

        windows = pilot.rolling_windows(epochs, first_day=0, last_day=30)

        self.assertEqual([end for end, _ in windows], [29, 30])
        self.assertEqual(windows[0][1].tolist(), [True, True, False, False])
        self.assertEqual(windows[1][1].tolist(), [False, True, True, False])
        self.assertEqual(pilot.rolling_windows(epochs, first_day=0, last_day=28), [])

    def test_thresholds_come_from_the_calibration_rate_and_rolling_values(self):
        # Days 0-29 err by 1 decade, day 30 by 3: windows end day 29 (median 1) and day 30 (median 1).
        days = np.arange(31) * 86400.0
        y = np.full(31, 1000.0)
        prediction = np.full(31, 100.0)
        prediction[30] = 1.0
        reference = np.full(31, 86400.0)

        got = pilot.drift_thresholds(days, y, prediction, 12.0, reference, 0, 30)

        # Allowances 1200 and, on the last day, 60: one exceedance in 31.
        self.assertEqual(got['calibration_exceedances'], 1)
        self.assertAlmostEqual(got['exceedance_rate'], 1 / 31)
        self.assertEqual(got['rolling_windows'], 2)
        self.assertAlmostEqual(got['median_absolute_log_error_p95'], 1.0)

    def frame(self, exceed, jobs=100):
        # Every job is on day 0-29; prediction 100, k 2, so 300 s exceeds and 100 s does not.
        return pd.DataFrame(dict(
            family='2DSA', destination='a',
            event_epoch=[d * 86400.0 for d in np.arange(jobs) % 30],
            cpu_time=[300.0 if i < exceed else 100.0 for i in range(jobs)],
            prediction_seconds=100.0, multiplier=2.0, comparison_reference=86400.0))

    THRESHOLDS = dict(families={'2DSA': dict(exceedance_rate=0.01, median_absolute_log_error_p95=1.0)})

    def test_three_of_a_hundred_is_not_flagged_and_four_is(self):
        at = pilot.drift_report(self.frame(3), self.THRESHOLDS)['2DSA']['windows'][0]
        over = pilot.drift_report(self.frame(4), self.THRESHOLDS)['2DSA']

        self.assertEqual((at['jobs'], at['exceedances'], at['exceedance_flag']), (100, 3, False))
        self.assertEqual(at['exceedance_bound'], 0.03)
        self.assertTrue(over['windows'][0]['exceedance_flag'])
        self.assertEqual(over['flagged_windows'], 1)
        self.assertEqual(over['windows'][0]['by_cluster']['a']['exceedances'], 4)

    def test_the_error_threshold_flags_on_median_absolute_log_error(self):
        # 1000 s against a 100 s prediction is one decade; the threshold is 0.5.
        frame = self.frame(0)
        frame['cpu_time'] = 1000.0
        limits = dict(families={'2DSA': dict(exceedance_rate=1.0, median_absolute_log_error_p95=0.5)})

        window = pilot.drift_report(frame, limits)['2DSA']['windows'][0]

        self.assertAlmostEqual(window['median_absolute_log_error'], 1.0)
        self.assertTrue(window['error_flag'])

    def test_a_window_counts_its_unresolved_jobs_and_a_short_run_has_no_window(self):
        waiting = pd.DataFrame(dict(family=['2DSA', '2DSA', 'GA'], event_epoch=[0.0, 31 * 86400.0, 0.0]))

        window = pilot.drift_report(self.frame(0), self.THRESHOLDS, waiting)['2DSA']['windows'][0]
        self.assertEqual(window['unresolved_jobs'], 1)

        short = self.frame(0)[lambda f: f.event_epoch < 86400.0 * 10]
        self.assertEqual(pilot.drift_report(short, self.THRESHOLDS)['2DSA']['windows'], [])

    def test_thresholds_fixed_after_the_window_opened_are_a_problem(self):
        requests = [request(1)]
        late = dict(fixed_at='2026-08-01', families={})
        undated = dict(families={})

        self.assertTrue(any('not before the window opened' in p for p in
                            run([record(1)], [outcome(1)], requests, late)['problems']))
        self.assertTrue(any('does not say when' in p for p in
                            run([record(1)], [outcome(1)], requests, undated)['problems']))

    def test_thresholds_from_another_model_are_a_problem(self):
        limits = dict(fixed_at='2026-01-01', families={'2DSA': dict(artifact_sha256='b' * 64, exceedance_rate=0.01)})

        got = run([record(1)], [outcome(1)], [request(1)], limits)

        self.assertTrue(any('different artifact' in p for p in got['problems']))


class Breakdown(unittest.TestCase):
    def test_results_split_by_family_cluster_and_period(self):
        records = ([record(i, destination='a') for i in range(1, 6)]
                   + [record(i, destination='b', decided_at='2026-08-02 12:00:00') for i in range(6, 9)]
                   + [record(9, family='GA', destination='a')])
        got = run(records, [outcome(r['request_id']) for r in records])

        self.assertEqual(got['policy_by_family_and_cluster']['2DSA']['a']['comparable'], 5)
        self.assertEqual(got['policy_by_family_and_cluster']['2DSA']['b']['comparable'], 3)
        self.assertEqual(got['policy_by_family_and_cluster']['GA']['a']['comparable'], 1)
        self.assertEqual(got['policy_by_family_and_period']['2DSA']['2026-07']['comparable'], 5)
        self.assertEqual(got['policy_by_family_and_period']['2DSA']['2026-08']['comparable'], 3)

    def test_coverage_is_counted_by_family_and_destination(self):
        records = [record(1, destination='a'), record(2, destination='a'),
                   record(3, destination='a', status='input_error'),
                   record(4, destination='b', family='GA', status='unsupported')]

        rows = run(records, [outcome(1)])['coverage_by_family_and_destination']
        a = next(r for r in rows if r['destination'] == 'a')
        b = next(r for r in rows if r['destination'] == 'b')

        self.assertEqual((a['records'], a['with_a_prediction'], a['without_a_prediction'], a['comparable'],
                          a['awaiting_an_outcome']), (3, 2, 1, 1, 1))
        self.assertAlmostEqual(a['prediction_share'], 2 / 3)
        self.assertEqual(a['by_status'], {'ok': 2, 'input_error': 1})
        self.assertEqual((b['family'], b['records'], b['with_a_prediction']), ('GA', 1, 0))

    def test_unresolved_jobs_are_counted_by_family_and_age(self):
        # Decided at noon on July 1, 2 and 3; ages are measured at noon on July 3.
        records = [record(1, day=1), record(2, day=2), record(3, day=3), record(4, family='GA', day=1),
                   record(5, day=1)]

        got = run(records, [outcome(5)], as_of='2026-07-03 12:00:00')['unresolved']

        self.assertEqual(got['as_of_source'], 'given')
        self.assertEqual(got['by_family']['2DSA']['jobs'], 3)
        self.assertEqual(got['by_family']['2DSA']['by_age'],
                         {'under_1_day': 1, '1_to_7_days': 2, '7_to_14_days': 0,
                          '14_to_30_days': 0, '30_days_or_more': 0})
        self.assertEqual(got['by_family']['2DSA']['oldest_age_days'], 2.0)
        self.assertEqual(got['by_family']['2DSA']['median_age_days'], 1.0)
        self.assertEqual(got['by_family']['GA']['jobs'], 1)
        self.assertIn('long tail', got['note'])

    def test_a_record_with_no_outcome_never_enters_the_results(self):
        got = run([record(1), record(2)], [outcome(1)])

        self.assertEqual(got['policy']['comparable'], 1)
        self.assertEqual(got['unresolved']['by_family']['2DSA']['jobs'], 1)

    def test_a_running_or_failed_job_is_not_compared(self):
        outcomes = [dict(outcome(1), queue_status='running', result_completed=None),
                    dict(outcome(2), queue_status='failed', result_completed=0),
                    dict(outcome(3), queue_status='completed', result_completed=1)]
        directory = written([record(1), record(2), record(3)], [outcome(9)])
        pd.DataFrame(outcomes).to_csv(directory / 'outcomes.tsv', sep='\t', index=False)

        got = readout(directory / 'records.tsv', directory / 'outcomes.tsv', directory / 'out')

        self.assertEqual(got['coverage']['comparable'], 1)
        self.assertEqual(got['coverage']['records_awaiting_an_outcome'], 1)
        self.assertEqual(got['coverage']['records_of_a_job_that_did_not_complete'], 1)
        self.assertEqual(got['problems'], [])

    def test_submissions_with_no_record_are_counted_by_family_and_requested_cluster(self):
        requests = [request(1), request(2, method='GA', cluster='x'), request(3, method='2DSA_CG', cluster='y'),
                    request(4, method='DMGA', cluster='z')]

        got = run([record(1)], [outcome(1)], requests)['submissions_without_a_record']

        self.assertEqual(got['eligible_requests'], 3)
        self.assertEqual(got['without_a_record'], 2)
        self.assertEqual(got['by_family_and_requested_cluster'], {'2DSA / y': 1, 'GA / x': 1})


class Populations(unittest.TestCase):
    def test_custom_grid_is_reported_apart_under_either_spelling(self):
        records = [record(1), record(2, day=2), record(3, day=3), record(4, day=4)]
        requests = [request(1), request(2, day=2), request(3, method='2DSA_CG', day=3),
                    request(4, method='2DSA-CG', day=4)]

        got = run(records, [outcome(i) for i in (1, 2, 3, 4)], requests)

        self.assertEqual(got['policy']['comparable'], 2)
        self.assertEqual(got['policy_custom_grid_2dsa']['comparable'], 2)
        self.assertEqual(got['population_counts'], {'standard': 2, 'custom_grid': 2})
        self.assertEqual(got['policy_by_family']['2DSA']['comparable'], 2)

    def test_method_groups(self):
        groups = {m: pilot.method_group(m) for m in ('2DSA', '2DSA-IT', '2DSA_CG', 'GA', 'PCSA', 'DMGA',
                                                     'GA_MW', '2DSA_MW', None, '')}

        self.assertEqual(groups, {'2DSA': 'standard', '2DSA-IT': 'standard', '2DSA_CG': 'custom_grid',
                                  'GA': 'standard', 'PCSA': 'standard', 'DMGA': 'unserved',
                                  'GA_MW': 'other_variant', '2DSA_MW': 'other_variant', None: 'unknown',
                                  '': 'unknown'})

    def test_a_record_whose_method_is_unknown_enters_no_result_and_is_a_problem(self):
        got = run([record(1), record(2, day=2)], [outcome(1), outcome(2)], [request(1)])

        self.assertEqual(got['policy']['comparable'], 1)
        self.assertEqual(got['population_counts']['unknown'], 1)
        self.assertTrue(any('no method' in p for p in got['problems']))

    def test_a_recorded_family_that_contradicts_the_method_is_a_problem(self):
        got = run([record(1, family='GA')], [outcome(1)], [request(1, method='2DSA')])

        self.assertTrue(any('does not belong' in p for p in got['problems']))

    def reasons(self, rows, window=None):
        return pilot.exclusion_reasons(pd.DataFrame(rows), window).tolist()

    def test_test_records_and_validation_hardware_are_excluded_by_stated_rules(self):
        base = dict(us3_db='uslims3_real', destination='hpc', decided_at='2026-07-01 12:00:00',
                    prediction_cluster_source='fallback_name', status='ok', reason=None)
        rows = [base,
                dict(base, us3_db='uslims3_CCH_test'),
                dict(base, us3_db='uslims3_dev'),
                dict(base, prediction_cluster_source=None),
                dict(base, prediction_cluster_source='configured'),
                dict(base, prediction_cluster_source='configured', destination='mapped'),
                dict(base, prediction_cluster_source='fallback_alias'),
                dict(base, destination='vm1')]
        window = dict(production_mapped_destinations=['mapped'], validation_destinations=['vm1'])

        self.assertEqual(self.reasons(rows, window),
                         [None, 'test_database', 'test_database', 'no_cluster_source',
                          'configured_mapping_not_declared', None, None, 'validation_destination'])

    def test_the_window_definition_limits_hosts_dates_and_methods(self):
        base = dict(us3_db='uslims3_a', destination='hpc', decided_at='2027-01-15 12:00:00',
                    event_epoch=pd.Timestamp('2027-01-15', tz='UTC').timestamp(),
                    method='2DSA', status='ok', reason=None)
        rows = [base,
                dict(base, us3_db='uslims3_b'),
                dict(base, destination='other'),
                dict(base, event_epoch=pd.Timestamp('2026-12-31', tz='UTC').timestamp()),
                dict(base, event_epoch=pd.Timestamp('2027-04-01', tz='UTC').timestamp()),
                dict(base, method='DMGA'),
                dict(base, method='PCSA')]
        window = dict(participating_us3_db=['uslims3_a'], participating_destinations=['hpc'],
                      start='2027-01-01', end='2027-04-01', eligible_methods=['2DSA', '2DSA_CG'])

        self.assertEqual(self.reasons(rows, window),
                         [None, 'database_not_participating', 'destination_not_participating',
                          'outside_window', 'outside_window', 'unserved_method', 'ineligible_method'])

    def test_a_dmga_record_is_excluded_from_its_reason_when_no_method_is_joined(self):
        records = [record(1), record(2, family='', status='unsupported',
                                     reason="method 'DMGA' belongs to no family the advisory serves")]

        got = run(records, [outcome(1)])

        self.assertEqual(got['exclusions']['by_reason'], {'unserved_method': 1})
        self.assertEqual(got['coverage']['records'], 1)

    def test_excluded_rows_leave_coverage_results_and_last2_history_and_are_counted(self):
        real = dict(prediction_cluster_source='fallback_name')
        vm = dict(prediction_cluster_source='configured', destination='vm1')
        start = EPOCH_JULY_1
        # Validation jobs 1 and 2 would otherwise be the user's two earlier jobs.
        records = [record(1, **vm), record(2, **vm), record(3, **real)]
        requests = [request(1, submit=start - 900, end=start - 800, cpu=100.0),
                    request(2, submit=start - 700, end=start - 600, cpu=300.0),
                    request(3)]
        thresholds = dict(fixed_at='2026-01-01', families={'2DSA': dict(exceedance_rate=0.01, last2=dict(k=2))})

        got = run(records, [outcome(1), outcome(2), outcome(3)], requests, thresholds)

        self.assertEqual(got['exclusions']['rows_excluded'], 2)
        self.assertEqual(got['exclusions']['by_reason'], {'configured_mapping_not_declared': 2})
        self.assertEqual(got['exclusions']['by_family_and_destination'], {'2DSA / vm1': 2})
        self.assertEqual(got['coverage']['records'], 1)
        self.assertEqual(got['policy']['comparable'], 1)
        self.assertEqual(got['last2']['2DSA']['with_two_earlier_jobs'], 0)

    def test_a_window_of_only_excluded_rows_reports_that_instead_of_failing(self):
        got = run([record(1, prediction_cluster_source='configured')], [outcome(1)])

        self.assertEqual(got['exclusions']['rows_excluded'], 1)
        self.assertEqual(got['policy']['comparable'], 0)

    def test_missing_inputs_are_limits_not_silent(self):
        limits = ' '.join(run([record(1)], [outcome(1)])['limits'])

        for phrase in ('no requests file', 'no window definition', 'no prediction_cluster_source column',
                       'no thresholds file', 'no historical inputs file'):
            self.assertIn(phrase, limits)


class LateRows(unittest.TestCase):
    NOON = EPOCH_JULY_1 + 43200

    def test_a_row_is_late_only_beyond_the_threshold(self):
        # Decided at noon; lags of exactly 3600 s and of 3601 s.
        records = [record(1), record(2, day=1)]
        requests = [request(1, submit=self.NOON - 3600), request(2, submit=self.NOON - 3601)]

        got = run(records, [outcome(1), outcome(2)], requests)

        self.assertEqual(got['late_rows']['threshold_seconds'], 3600)
        self.assertEqual(got['late_rows']['late'], 1)
        self.assertEqual(got['sensitivity']['excluding_late_rows']['rows_removed'], 1)
        self.assertEqual(got['sensitivity']['excluding_late_rows']['policy']['comparable'], 1)
        self.assertEqual(got['policy']['comparable'], 2, 'the main result keeps them')

    def test_the_sensitivity_result_really_removes_the_late_rows(self):
        # On-time job: allowance 600. Late job: allowance 1200. Reference 3600 each.
        records = [record(1, multiplier=2.0, prediction=300.0, allowance=600, reference=3600),
                   record(2, multiplier=2.0, prediction=600.0, allowance=1200, reference=3600)]
        requests = [request(1, submit=self.NOON - 10), request(2, submit=self.NOON - 7200)]

        got = run(records, [outcome(1), outcome(2)], requests)

        self.assertAlmostEqual(got['policy']['measures']['candidate']['allowance_ratio_total'], 1800 / 7200)
        self.assertAlmostEqual(
            got['sensitivity']['excluding_late_rows']['policy']['measures']['candidate']['allowance_ratio_total'],
            600 / 3600)

    def test_a_record_dated_by_submission_moves_to_the_submission_month(self):
        # Decided July 1, submitted June 30: the row belongs to June.
        records = [record(1)]
        got = run(records, [outcome(1)], [request(1, submit=EPOCH_JULY_1 - 3600)])

        self.assertEqual(list(got['policy_by_family_and_period']['2DSA']), ['2026-06'])

    def test_the_day_block_follows_submission_rather_than_the_decision(self):
        # Both decided July 1; submitted on two different days.
        got = run([record(1), record(2)], [outcome(1), outcome(2)],
                  [request(1), request(2, submit=EPOCH_JULY_1 - 3600)])

        self.assertEqual(got['policy_by_family']['2DSA']['days'], 2)

    def test_a_row_with_no_submit_time_is_counted_and_not_called_late(self):
        got = run([record(1), record(2, day=2)], [outcome(1), outcome(2)],
                  [request(1), dict(request(2), submit_time='0000-00-00 00:00:00')])

        self.assertEqual(got['late_rows']['rows_without_a_submit_time'], 1)
        self.assertEqual(got['late_rows']['late'], 0)

    def test_a_whole_hour_offset_in_a_database_is_a_problem(self):
        # Every record lags by five hours, as an unconverted Eastern submitTime would.
        records = [record(i, day=i) for i in range(1, 6)]
        requests = [request(i, day=i, submit=EPOCH_JULY_1 + (i - 1) * 86400 + 43200 - 18000) for i in range(1, 6)]

        got = run(records, [outcome(i) for i in range(1, 6)], requests)

        self.assertEqual(got['late_rows']['databases_with_a_whole_hour_offset'], {'uslims3_pilot': 18000.0})
        self.assertTrue(any('time zone' in p for p in got['problems']))

    def test_decisions_before_submission_or_after_the_end_are_counted(self):
        records = [record(1), record(2)]
        requests = [request(1, submit=self.NOON + 60), request(2, submit=self.NOON - 7200, end=self.NOON - 60, cpu=500.0)]

        got = run(records, [outcome(1), outcome(2)], requests)['late_rows']

        self.assertEqual(got['decided_before_submission'], 1)
        self.assertEqual(got['decided_after_the_job_ended'], 1)


class StoredInputs(unittest.TestCase):
    HISTORY = {'2DSA': dict(jobs=100, inputs={
        'a': dict(missing_share=0.5, categorical=False, min=0.0, p01=1.0, median=5.0, p99=9.0, max=10.0),
        'cluster': dict(missing_share=0.0, categorical=True, codes=[1.0, 2.0]),
        'rare': dict(missing_share=1.0, categorical=False),
        'gone': dict(missing_share=0.0, categorical=False, min=0.0, p01=0.0, median=0.0, p99=0.0, max=0.0)})}

    def test_stored_vectors_are_compared_per_input_by_hand(self):
        vectors = [dict(a=0.5, cluster=1.0, rare=None, extra=1.0),
                   dict(a=5.0, cluster=3.0, rare=2.0, extra=1.0),
                   dict(a=20.0, cluster=3.0, rare=None, extra=1.0),
                   dict(a=None, cluster=2.0, rare=None, extra=1.0)]
        records = pd.DataFrame(dict(family='2DSA', features=[json.dumps(v) for v in vectors] + ['not json']))

        got = pilot.compare_inputs(records, self.HISTORY)['2DSA']

        self.assertEqual(got['stored_jobs'], 5)
        self.assertEqual(got['stored_vectors_unreadable'], 1)
        self.assertEqual(got['inputs_never_stored'], ['gone'])
        self.assertEqual(got['inputs_not_in_history'], ['extra'])
        a = got['inputs']['a']
        self.assertEqual((a['stored_missing_share'], a['stored_median'], a['historical_median']), (0.25, 5.0, 5.0))
        # 20 is outside [0, 10]; 0.5 and 20 are outside [1, 9].
        self.assertEqual((a['outside_historical_range'], a['outside_p01_to_p99']), (1, 2))
        self.assertEqual(got['inputs']['cluster']['unseen_codes'], [3.0])
        self.assertEqual(got['inputs']['cluster']['jobs_with_unseen_codes'], 2)
        self.assertEqual(got['inputs']['rare']['outside_historical_range'], 1)

    def test_a_family_with_no_history_says_so(self):
        records = pd.DataFrame(dict(family=['GA'], features=['{}']))

        self.assertIn('note', pilot.compare_inputs(records, self.HISTORY)['GA'])

    def test_the_summary_matches_a_hand_count(self):
        frame = pd.DataFrame({'a': [1.0, 2.0, 3.0, None], 'cluster': [1, 1, 2, 2]})

        got = pilot.summarize_inputs(frame, ['cluster'])

        self.assertEqual(got['jobs'], 4)
        self.assertEqual((got['inputs']['a']['missing_share'], got['inputs']['a']['min'],
                          got['inputs']['a']['median'], got['inputs']['a']['max']), (0.25, 1.0, 2.0, 3.0))
        self.assertEqual(got['inputs']['cluster']['codes'], [1.0, 2.0])

    def test_the_readout_reports_the_comparison_on_ok_records_only(self):
        records = [record(1, features=json.dumps(dict(a=20.0))), record(2, status='input_error', features=None)]

        got = run(records, [outcome(1)], inputs=self.HISTORY)

        self.assertEqual(got['stored_inputs_vs_historical']['2DSA']['stored_jobs'], 1)
        self.assertEqual(got['stored_inputs_vs_historical']['2DSA']['inputs']['a']['outside_historical_range'], 1)


class Intervals(unittest.TestCase):
    def test_paired_waste_and_core_weighted_intervals_by_hand(self):
        # k x prediction = 600. Runtime 1000 needs one doubling, so 16 x 600 core-seconds burned per job.
        rows = spread(30, multiplier=2.0, prediction=300.0, allowance=600, reference=86400)
        got = run(rows, [outcome(r['request_id'], cpu_time=1000.0) for r in rows])
        paired = got['policy']['paired_vs_reference']['candidate']

        self.assertAlmostEqual(paired['waste_difference_core_seconds']['point'], 30 * 9600)
        self.assertAlmostEqual(paired['waste_difference_per_core_second']['point'], 9600 / 16000)
        self.assertAlmostEqual(paired['waste_difference_per_core_second']['lo'], 0.6)
        self.assertAlmostEqual(paired['allowance_ratio_core_weighted']['point'], 600 / 86400)
        self.assertEqual(paired['waste_difference_per_core_second']['reading'], 'higher')
        self.assertEqual(paired['allowance_ratio']['reading'], 'lower')
        self.assertEqual(paired['joint_reading'], 'trade-off')
        self.assertEqual(got['policy']['measures']['candidate']['gross_rerun_waste_core_seconds'], 30 * 9600)

    def test_the_waste_interval_is_a_difference_from_the_references_own_waste(self):
        # Runtime 1000 overruns both: 16 x 600 burned by the candidate, 16 x 800 by the reference.
        rows = spread(30, multiplier=2.0, prediction=300.0, allowance=600, reference=800)
        got = run(rows, [outcome(r['request_id'], cpu_time=1000.0) for r in rows])
        paired = got['policy']['paired_vs_reference']['candidate']

        self.assertAlmostEqual(paired['waste_difference_core_seconds']['point'], 30 * (9600 - 12800))
        self.assertAlmostEqual(paired['waste_difference_per_core_second']['point'], -3200 / 16000)
        self.assertEqual(paired['waste_difference_per_core_second']['reading'], 'lower')

    def test_no_core_counts_means_no_weighted_interval_rather_than_a_zero(self):
        rows = spread(30)
        got = run(rows, [outcome(r['request_id'], cores=None) for r in rows])
        paired = got['policy']['paired_vs_reference']['candidate']

        self.assertIsNone(paired['waste_difference_per_core_second'])
        self.assertIsNone(paired['allowance_ratio_core_weighted'])
        self.assertEqual(paired['joint_reading'], 'unresolved')

    def test_the_exact_interval_on_a_rate(self):
        # 0 of 10: the upper limit solves (1-p)^10 = 0.025.
        got = pilot.exact_interval(0, 10)
        self.assertEqual(got['lo'], 0.0)
        self.assertAlmostEqual(got['hi'], 1 - 0.025 ** 0.1)
        # 10 of 10 mirrors it.
        got = pilot.exact_interval(10, 10)
        self.assertAlmostEqual(got['lo'], 0.025 ** 0.1)
        self.assertEqual(got['hi'], 1.0)
        self.assertIsNone(pilot.exact_interval(0, 0))

    def test_joint_readings(self):
        below, above, across = dict(lo=-2.0, hi=-1.0), dict(lo=1.0, hi=2.0), dict(lo=-1.0, hi=1.0)
        cheaper, dearer, unsure = dict(lo=.5, hi=.8), dict(lo=1.2, hi=1.5), dict(lo=.8, hi=1.2)
        zero = dict(lo=0.0, hi=0.0)
        read = pilot.joint_reading

        self.assertEqual(read(cheaper, zero, zero), 'favors this arm')
        self.assertEqual(read(dict(lo=.9, hi=1.0), below, zero), 'favors this arm')
        self.assertEqual(read(cheaper, above, zero), 'trade-off')
        self.assertEqual(read(cheaper, zero, above), 'trade-off')
        self.assertEqual(read(dearer, below, zero), 'trade-off')
        self.assertEqual(read(dearer, zero, zero), 'favors the comparison arm')
        # A nonsignificant difference does not establish equivalence.
        self.assertEqual(read(cheaper, across, zero), 'unresolved')
        self.assertEqual(read(unsure, across, across), 'unresolved')
        self.assertEqual(read(cheaper, None, zero), 'unresolved')

    def test_two_arms_compared_with_themselves_are_unresolved_not_a_win(self):
        rows = pd.DataFrame(dict(cpu_time=[100.0] * 30, CPUCount=[16.0] * 30,
                                 day=pd.date_range('2026-07-01', periods=30, tz='UTC')))
        same = np.full(30, 600.0)

        got = paired_arm(rows, same, same)

        self.assertEqual(got['allowance_ratio']['reading'], 'unresolved')
        self.assertEqual(got['joint_reading'], 'unresolved')

    def test_a_day_block_point_leaves_out_a_row_with_no_day(self):
        frame = pd.DataFrame(dict(day=list(pd.date_range('2026-07-01', periods=3, tz='UTC')) + [pd.NaT]))
        top, bottom = np.array([1.0, 1.0, 1.0, 1000.0]), np.array([2.0, 2.0, 2.0, 2.0])

        got = day_block_interval(frame, (top, bottom),
                                 lambda v, rows: float(v[0][rows].sum() / v[1][rows].sum()))

        # Three dated rows give 3 / 6; the undated row must not reach the point estimate.
        self.assertEqual(got['point'], 0.5)
        self.assertEqual((got['lo'], got['hi']), (0.5, 0.5))

    def test_a_comparable_row_with_no_date_leaves_the_results_and_is_a_problem(self):
        records = [record(1), record(2, decided_at='not-a-date')]

        got = run(records, [outcome(1), outcome(2)])

        self.assertEqual(got['policy']['comparable'], 1)
        self.assertTrue(any('no usable date' in p for p in got['problems']))


def criteria_frame(jobs, family='2DSA', allowance=900.0, reference=3600.0):
    """Jobs of 100 s over 28 days, with the prediction set so the candidate is the allowance."""
    rows = spread(jobs, family=family, multiplier=1.0, prediction=allowance, allowance=allowance, reference=reference)

    return pd.DataFrame(rows).assign(
        cpu_time=100.0, CPUCount=16.0, gate_accepted=1.0, prediction_seconds=allowance,
        multiplier=1.0, formula_reference_seconds=reference,
        day=lambda f: pd.to_datetime(f.decided_at, utc=True).dt.floor('D'))


class HistoricalCriteria(unittest.TestCase):
    def test_each_family_gets_its_own_verdict_and_there_is_no_pooled_one(self):
        # Pooled 2DSA 0.25 and GA 0.75 would be 0.5, which does not fail; GA alone does.
        frame = pd.concat([criteria_frame(30), criteria_frame(30, family='GA', allowance=2700.0)], ignore_index=True)

        got = historical_criteria(frame)

        self.assertNotIn('candidate', got)
        self.assertEqual(got['by_family']['2DSA']['candidate']['criteria'], 'INCONCLUSIVE')
        self.assertAlmostEqual(got['by_family']['GA']['candidate']['allowance_ratio'], 0.75)
        self.assertEqual(got['by_family']['GA']['candidate']['criteria'], 'FAIL')
        self.assertIn('not authorization', got['note'])

    def test_only_2dsa_is_labelled_as_the_population_the_criteria_were_registered_for(self):
        frame = pd.concat([criteria_frame(30), criteria_frame(30, family='GA')], ignore_index=True)

        got = historical_criteria(frame)['by_family']

        self.assertTrue(got['2DSA']['registered_population'])
        self.assertFalse(got['GA']['registered_population'])

    def test_the_exact_bound_decides_the_verdict_at_its_hand_derived_job_count(self):
        # With no shortfall the upper bound is 1 - 0.05^(1/n), which reaches 2% at n = 149.
        passes = historical_criteria(criteria_frame(149))['by_family']['2DSA']['candidate']
        short = historical_criteria(criteria_frame(148))['by_family']['2DSA']['candidate']

        self.assertAlmostEqual(passes['exceedance_upper_95'], 1 - 0.05 ** (1 / 149))
        self.assertEqual(passes['criteria'], 'PASS')
        self.assertEqual(short['criteria'], 'INCONCLUSIVE')

    def test_the_exceedance_bound_is_the_larger_of_the_exact_and_the_bootstrap_bound(self):
        # All shortfalls on 1 day of 28: the top 5% of resamples hold far more than the exact bound allows.
        frame = criteria_frame(280)
        frame.loc[frame.day.eq(frame.day.min()), 'cpu_time'] = 5000.0
        over = int(frame.cpu_time.gt(900.0).sum())

        got = historical_criteria(frame)['by_family']['2DSA']['candidate']

        self.assertEqual(over, 10)
        # Drawing that day 3 times of 28 is about the 95th percentile, so 3/28; the exact bound is near 6%.
        self.assertGreaterEqual(got['exceedance_upper_95'], 3 / 28)


class ReviewFixes(unittest.TestCase):
    def test_candidate_and_last2_are_paired_on_one_cap(self):
        # Prediction 1000 and k=12 both give 12000; maxwall caps both at 10000, and 11000 s overruns both.
        start = EPOCH_JULY_1
        records = [record(10, multiplier=12.0, prediction=1000.0, allowance=12000, reference=30000,
                          maxwall_reference_seconds=10000)]
        requests = [request(1, submit=start - 9000, end=start - 8000, cpu=1000.0),
                    request(2, submit=start - 7000, end=start - 6000, cpu=1000.0),
                    request(10)]
        thresholds = dict(fixed_at='2026-06-01', families={'2DSA': dict(
            exceedance_rate=0.01, last2=dict(k=12), last2_fixed=dict(k=12))})

        got = run(records, [outcome(10, cpu_time=11000.0)], requests, thresholds)
        measures = got['policy']['measures']

        # 10000 rounds up to 10020 for the arms that round; the formula itself does not round.
        for arm in ('candidate', 'last2', 'last2_fixed'):
            self.assertEqual(measures[arm]['shortfalls'], 1, arm)
            self.assertAlmostEqual(measures[arm]['allowance_ratio_total'], 10020 / 10000, msg=arm)

        self.assertEqual(measures['reference']['shortfalls'], 1)

        # The host's 12000 is still checked against the live cap.
        self.assertTrue(got['policy']['recorded_allowance_agrees']['all_agree'])
        self.assertEqual(got['live_cap_versus_maxwall']['rows_where_the_live_cap_changes_the_allowance'], 1)

    def test_with_no_maxwall_every_arm_shares_the_live_cap(self):
        start = EPOCH_JULY_1
        records = [record(10, multiplier=12.0, prediction=1000.0, allowance=7200, reference=7200)]
        requests = [request(1, submit=start - 9000, end=start - 8000, cpu=1000.0),
                    request(2, submit=start - 7000, end=start - 6000, cpu=1000.0),
                    request(10)]
        thresholds = dict(fixed_at='2026-06-01', families={'2DSA': dict(exceedance_rate=0.01, last2=dict(k=12))})

        measures = run(records, [outcome(10, cpu_time=8000.0)], requests, thresholds)['policy']['measures']

        self.assertEqual(measures['candidate']['allowance_ratio_total'], 1.0)
        self.assertEqual(measures['last2']['allowance_ratio_total'], 1.0)

    def test_a_failed_or_aborted_status_is_not_completed_without_result_completed(self):
        outcomes = [dict(us3_db='uslims3_pilot', request_id=1, cpu_time=500.0, CPUCount=16, queue_status='failed'),
                    dict(us3_db='uslims3_pilot', request_id=2, cpu_time=500.0, CPUCount=16, queue_status='ABORTED'),
                    dict(us3_db='uslims3_pilot', request_id=3, cpu_time=500.0, CPUCount=16, queue_status='completed')]
        directory = written([record(1), record(2), record(3)], [])
        pd.DataFrame(outcomes).to_csv(directory / 'outcomes.tsv', sep='\t', index=False)

        got = readout(directory / 'records.tsv', directory / 'outcomes.tsv', directory / 'out')

        self.assertEqual(got['coverage']['comparable'], 1)
        self.assertEqual(got['coverage']['records_of_a_job_that_did_not_complete'], 2)
        self.assertEqual(got['coverage']['records_with_an_unusable_outcome'], 0)
        self.assertEqual(got['policy']['comparable'], 1)
        self.assertEqual(got['problems'], [])

    def test_exclusions_other_than_test_and_validation_keep_their_jobs_in_history(self):
        start = EPOCH_JULY_1
        requests = [request(1, submit=start - 9000, end=start - 8000, cpu=100.0),
                    request(2, submit=start - 7000, end=start - 6000, cpu=300.0),
                    request(10)]
        thresholds = dict(fixed_at='2026-01-01', families={'2DSA': dict(exceedance_rate=0.01, last2=dict(k=2))})
        target = dict(prediction_cluster_source='fallback_name', destination='hpc')
        cases = {
            'no_cluster_source': (dict(prediction_cluster_source=None, destination='hpc'), None),
            'destination_not_participating': (dict(prediction_cluster_source='fallback_name', destination='other'),
                                              dict(participating_destinations=['hpc'])),
            'outside_window': (dict(prediction_cluster_source='fallback_name', destination='hpc'),
                               dict(start='2026-07-01')),
        }

        for reason, (earlier, window) in cases.items():
            with self.subTest(reason):
                records = [record(1, **earlier), record(2, **earlier), record(10, **target)]
                got = run(records, [outcome(10)], requests, thresholds, window)

                self.assertEqual(got['exclusions']['by_reason'], {reason: 2})
                self.assertEqual(got['last2']['2DSA']['with_two_earlier_jobs'], 1)

    def test_end_times_behind_their_submit_times_are_flagged_per_database(self):
        # Each job ends 5 h before it could have: submit + runtime - 18000.
        rows = pd.DataFrame(dict(us3_db='a', submit_epoch=[1e6 + i for i in range(5)],
                                 end_epoch=[1e6 + i + 100 - 18000 for i in range(5)],
                                 cpu_time=100.0, completed=True))

        got = pilot.end_time_check(rows)

        self.assertEqual(got['a']['rows'], 5)
        self.assertEqual(got['a']['rows_behind'], 5)
        self.assertEqual(got['a']['median_gap_seconds'], -18000.0)

    def test_end_times_ahead_by_whole_hours_are_flagged_and_clean_times_are_not(self):
        ahead = pd.DataFrame(dict(us3_db='a', submit_epoch=[1e6 + i for i in range(5)],
                                  end_epoch=[1e6 + i + 100 + 18000 for i in range(5)],
                                  cpu_time=100.0, completed=True))
        clean = ahead.assign(end_epoch=ahead.submit_epoch + 100 + 60)

        self.assertEqual(pilot.end_time_check(ahead)['a']['low_gap_seconds'], 18000.0)
        self.assertEqual(pilot.end_time_check(clean), {})

    def test_end_time_skew_under_the_limit_or_on_few_rows_is_not_flagged(self):
        # 29 minutes is ordinary clock drift; 1 row of 100 is 1%, under the 5% share.
        small = pd.DataFrame(dict(us3_db='a', submit_epoch=[1e6] * 5, end_epoch=[1e6 + 100 - 1740] * 5,
                                  cpu_time=100.0, completed=True))
        rare = pd.DataFrame(dict(us3_db='a', submit_epoch=[1e6] * 100, end_epoch=[1e6 + 160] * 100,
                                 cpu_time=100.0, completed=True))
        rare.loc[0, 'end_epoch'] = 1e6 + 100 - 18000

        self.assertEqual(pilot.end_time_check(small), {})
        self.assertEqual(pilot.end_time_check(rare), {})

    def test_the_readout_raises_a_problem_for_end_times_that_would_leak_a_running_job(self):
        noon = EPOCH_JULY_1 + 43200
        # Each job reads as ending about 5 h before it was submitted.
        requests = [request(i, submit=noon - 3600 * 2, end=noon - 3600 * 7 + 100 * i, cpu=100.0) for i in range(1, 6)]

        got = run([record(1)], [outcome(1)], requests)

        self.assertIn('uslims3_pilot', got['end_times_suspect'])
        self.assertTrue(any('end times' in p and 'uslims3_pilot' in p for p in got['problems']))

    def test_an_outcome_of_an_excluded_record_is_not_a_missed_hook(self):
        records = [record(1, prediction_cluster_source='fallback_name'),
                   record(2, prediction_cluster_source='configured')]

        got = run(records, [outcome(1), outcome(2), outcome(3)])

        self.assertEqual(got['coverage']['outcomes_without_record'], 1)
        self.assertEqual(got['coverage']['outcomes_of_excluded_records'], 1)

    def test_submissions_without_a_record_follow_eligible_methods_and_destinations(self):
        requests = [request(1, cluster='hpc'), request(2, cluster='hpc'),
                    request(3, method='GA', cluster='hpc'), request(4, cluster='other'),
                    request(5, cluster='vm1')]
        window = dict(eligible_methods=['2DSA'], participating_destinations=['hpc'], validation_destinations=['vm1'])

        got = run([record(1, destination='hpc')], [outcome(1)], requests, window=window)['submissions_without_a_record']

        self.assertEqual(got['eligible_requests'], 2)
        self.assertEqual(got['without_a_record'], 1)
        self.assertEqual(got['by_family_and_requested_cluster'], {'2DSA / hpc': 1})

    def test_stored_inputs_compare_standard_rows_only(self):
        history = {'2DSA': dict(jobs=10, inputs={'a': dict(missing_share=0.0, categorical=False, min=0.0, p01=0.0,
                                                           median=1.0, p99=2.0, max=2.0)})}
        records = [record(1, features=json.dumps(dict(a=1.0))),
                   record(2, features=json.dumps(dict(a=99.0)))]
        requests = [request(1), request(2, method='2DSA_CG')]

        got = run(records, [outcome(1), outcome(2)], requests, inputs=history)

        self.assertEqual(got['stored_inputs_vs_historical']['2DSA']['stored_jobs'], 1)
        self.assertEqual(got['stored_inputs_vs_historical']['2DSA']['inputs']['a']['outside_historical_range'], 0)
        self.assertEqual(got['stored_inputs_rows_left_out'], 1)

    def test_the_overhead_note_names_the_one_part_it_leaves_out(self):
        got = run([record(1)], [outcome(1)])['overhead']

        self.assertIn('from the call site', got['scope'])
        self.assertIn('leaves out only the record write', got['scope'])
        self.assertIn('measured before its record is written', got['note'])

    def test_the_readout_reports_the_rule_multiplier_and_the_all_jobs_one(self):
        # Two earlier jobs of 100 and 300 give 200; k=8 gives 1600, rounded up to 1620.
        start = EPOCH_JULY_1
        requests = [request(1, submit=start - 900, end=start - 800, cpu=100.0),
                    request(2, submit=start - 700, end=start - 600, cpu=300.0),
                    request(10)]
        thresholds = dict(fixed_at='2026-06-01', families={'2DSA': dict(
            exceedance_rate=0.01, last2=dict(k=8, k_all_jobs=20))})

        got = run([record(10)], [outcome(10)], requests, thresholds)

        self.assertEqual(got['last2']['2DSA']['multiplier'], 8)
        self.assertEqual(got['last2']['2DSA']['multiplier_on_all_jobs'], 20)
        self.assertAlmostEqual(got['policy']['measures']['last2']['allowance_ratio_total'], 1620 / 86400)


class Calibration(unittest.TestCase):
    DAY = 86400.0
    START = 20000 * 86400.0
    ORIGIN = START + 100 * 86400.0

    # Coefficients of zero make every prediction 10^2 = 100 s; the gate is |x| <= 3 on one column.
    SPEC = dict(family='2DSA', origin=ORIGIN, train_end=START, k=1.0, names=['x'], cats=[],
                encoding=dict(vocabulary={}), imputer_statistics=[0.0, 0.0], scaler_mean=[0.0, 0.0],
                scaler_scale=[1.0, 1.0], coef=[0.0, 0.0], intercept=2.0,
                gate=dict(columns=['x'], mean=[0.0], sd=[1.0], median=[0.0]))

    def row(self, request_id, user, submit, cpu, x=0.0, family='2DSA', formula=86400.0, end=None):
        return dict(dbname='d', request_id=str(request_id), submitter_hash=user, family=family,
                    submit_time=submit, endTime=submit + cpu if end is None else end,
                    cpu_time=cpu, formula_seconds=formula, x=x)

    def table(self):
        rows = []
        # Two jobs before calibration, so every calibration job has a Last-2 prediction.
        for offset, user in ((1, 'a'), (3, 'b')):
            rows.append(self.row(1000 + offset, user, self.START - 10 * self.DAY - offset, 100.0))
            rows.append(self.row(1010 + offset, user, self.START - 5 * self.DAY - offset, 100.0))
        # User a: 60 accepted jobs of 100 s, one per day.
        rows += [self.row(i, 'a', self.START + i * self.DAY, 100.0) for i in range(60)]
        # User b: 2 gate-rejected jobs of 150 s.
        rows += [self.row(100 + i, 'b', self.START + i * self.DAY + 3600, 150.0, x=10.0) for i in range(2)]
        # None of these is a calibration job: ended after the origin, no formula, submitted after the origin.
        rows.append(self.row(200, 'c', self.ORIGIN - 3600, 100.0, end=self.ORIGIN + 1))
        rows.append(self.row(201, 'c', self.START + 3600, 100.0, formula=0.0))
        rows.append(self.row(202, 'c', self.ORIGIN + 3600, 100.0))
        return pd.DataFrame(rows)

    def thresholds(self):
        table = self.table()
        return family_thresholds(self.SPEC, table, history_of(table), 'f' * 64)

    def test_the_calibration_population_and_learned_exceedances_by_hand(self):
        got = self.thresholds()

        # Learned k=1 allows 120 s: the 100 s jobs fit and both 150 s jobs overrun.
        self.assertEqual(got['calibration_jobs'], 62)
        self.assertEqual(got['calibration_exceedances'], 2)
        self.assertAlmostEqual(got['exceedance_rate'], 2 / 62)
        self.assertEqual((got['artifact_sha256'], got['learned_k']), ('f' * 64, 1.0))

    def test_rolling_error_thresholds_by_hand(self):
        got = self.thresholds()

        # Jobs run on days 0 to 59, so windows holding a job end on days 29 to 88; nearly all errors are zero.
        self.assertEqual(got['rolling_windows'], 60)
        self.assertEqual(got['median_absolute_log_error_p95'], 0.0)

    def test_the_last2_multiplier_is_the_gate_accepted_one_and_the_other_is_kept(self):
        got = self.thresholds()['last2']

        # Accepted jobs: 60 at 100 s, Last-2 100 s, k=1 allows 120 s, no overrun.
        self.assertEqual(got['k'], 1)
        # All jobs: b's first job has Last-2 100 s, allows 120 s, runs 150 s: 1 of 62 is over 1%; k=2 allows 240 s.
        self.assertEqual(got['k_all_jobs'], 2)
        self.assertEqual(got['calibration_jobs'], 62)
        self.assertEqual(got['jobs_with_two_earlier_jobs'], 62)
        self.assertEqual(got['gate_accepted_jobs'], 60)

    def test_too_few_accepted_jobs_gives_no_multiplier_even_when_all_jobs_would(self):
        table = self.table()
        # Reject 11 more of user a's calibration jobs, leaving 49 accepted.
        table.loc[table.request_id.isin([str(i) for i in range(11)]), 'x'] = 10.0

        got = family_thresholds(self.SPEC, table, history_of(table), 'f' * 64)['last2']

        self.assertIsNone(got['k'])
        self.assertEqual(got['k_all_jobs'], 2)

    def test_the_fixed_multiplier_uses_the_learned_k_and_counts_its_exceedances(self):
        got = self.thresholds()['last2_fixed']

        # k=1: b's first job allows 120 s against 150 s; b's second has Last-2 125 s, allows 180 s.
        self.assertEqual(got['k'], 1.0)
        self.assertAlmostEqual(got['calibration_exceedance_rate'], 1 / 62)

    def test_history_of_maps_custom_grid_to_2dsa_and_keeps_every_job(self):
        table = pd.DataFrame([self.row('7', 'a', 10.0, 5.0, family='2DSA-CG'), self.row('bad', 'a', 20.0, 5.0, family='GA')])

        got = history_of(table)

        self.assertEqual(got.family.tolist(), ['2DSA', 'GA'])
        self.assertEqual(got.request_id[0], 7.0)
        self.assertTrue(np.isnan(got.request_id[1]))
        self.assertEqual(got.end_epoch.tolist(), [15.0, 25.0])
        self.assertTrue(got.completed.all())

    def test_a_custom_grid_job_counts_as_history_but_not_as_a_calibration_job(self):
        table = self.table()
        table.loc[table.request_id.eq('1001'), 'family'] = '2DSA-CG'
        rows = table[table.family.eq('2DSA')].reset_index(drop=True)

        got = family_thresholds(self.SPEC, rows, history_of(table), 'f' * 64)

        self.assertEqual(got['last2']['jobs_with_two_earlier_jobs'], 62)

    def test_gate_of_by_hand(self):
        spec = dict(gate=dict(columns=['x', 'still'], mean=[0.0, 5.0], sd=[1.0, 0.0], median=[1.0, 5.0]))
        frame = pd.DataFrame(dict(x=[3.0, 3.1, -3.1, None, 'text'], still=[99.0, 5.0, 5.0, 5.0, 5.0]))

        # z of 3 passes, 3.1 fails either way, a missing or unreadable value takes the median, and sd 0 is ignored.
        self.assertEqual(gate_of(spec, frame).tolist(), [True, False, False, True, True])


if __name__ == '__main__':
    unittest.main()


def artifact(k=12.0, family='2DSA'):
    """A two-input artifact in the exported shape: one numeric, one categorical."""
    return dict(
        family=family, k=k, names=['a', 'c'], cats=['c'],
        encoding=dict(vocabulary=dict(c=[0.0, 1.0])),
        imputer_statistics=[0.5, 0.0, 0.0, 0.0, 0.0],
        scaler_mean=[0.0, 0.0, 0.0, 0.0, 0.0], scaler_scale=[1.0, 1.0, 1.0, 1.0, 1.0],
        coef=[1.0, 0.0, 0.1, 0.2, 0.0], intercept=0.5,
        gate=dict(columns=['a'], median=[1.0], mean=[1.0], sd=[1.0]),
    )


def scored(spec, features, reference=86400, **extra):
    """A record whose stored numbers are what the artifact gives for its features."""
    a, c = features.get('a'), features.get('c')
    x = [np.log1p(a) if a is not None else spec['imputer_statistics'][0], float(a is None),
         float(c == 0.0), float(c == 1.0), float(c is None)]
    prediction = 10 ** (np.dot(x, spec['coef']) + spec['intercept'])
    allowance = max(60, int(np.ceil(min(spec['k'] * prediction, reference) / 60) * 60))
    gate = a is None or abs(a - 1.0) <= 3.0
    row = dict(features=json.dumps(features), prediction=prediction, allowance=allowance,
               reference=reference, multiplier=spec['k'], gate_accepted=int(gate))
    row.update(extra)
    return row


def with_artifacts(*specs):
    """The artifacts directory a readout is given, and each spec's sha256."""
    directory = Path(tempfile.mkdtemp())
    shas = []
    for i, spec in enumerate(specs):
        body = json.dumps(spec).encode()
        (directory / f'artifact_{i}.json').write_bytes(body)
        shas.append(__import__('hashlib').sha256(body).hexdigest())
    return directory, shas


class Reproduction(unittest.TestCase):
    def rows(self, sha, spec, cases):
        out = []
        for i, (features, extra) in enumerate(cases, start=1):
            s = scored(spec, features)
            s.update(extra)
            out.append(record(i, sha=sha, prediction=s['prediction'], allowance=s['allowance'],
                              reference=s['reference'], multiplier=s['multiplier'],
                              gate_accepted=s['gate_accepted'], features=s['features']))
        return out

    def readout_with(self, records, artifacts):
        directory = written(records, [outcome(r['request_id']) for r in records])
        return readout(directory / 'records.tsv', directory / 'outcomes.tsv', directory / 'out',
                       artifacts_path=artifacts)

    def test_stored_records_reproduce_their_prediction_gate_and_allowance(self):
        spec = artifact()
        directory, (sha,) = with_artifacts(spec)
        cases = [({'a': 2.0, 'c': 1.0}, {}), ({'a': None, 'c': 0.0}, {}), ({'a': 9.0, 'c': None}, {})]

        got = self.readout_with(self.rows(sha, spec, cases), directory)['reproduction']

        self.assertEqual(got['rows'], 3)
        self.assertEqual(got['prediction_agrees'], 3)
        self.assertEqual(got['gate_agrees'], 3)
        self.assertEqual(got['allowance_agrees'], 3)
        self.assertEqual(got['multiplier_agrees'], 3)

    def test_a_prediction_the_artifact_does_not_give_is_a_problem(self):
        spec = artifact()
        directory, (sha,) = with_artifacts(spec)
        records = self.rows(sha, spec, [({'a': 2.0, 'c': 1.0}, {}), ({'a': 3.0, 'c': 0.0}, {})])
        records[1]['prediction_seconds'] *= 1.01

        got = self.readout_with(records, directory)

        self.assertEqual(got['reproduction']['prediction_disagrees'], 1)
        self.assertTrue(any('reproduce' in p for p in got['problems']))

    def test_a_gate_verdict_the_artifact_does_not_give_is_counted(self):
        spec = artifact()
        directory, (sha,) = with_artifacts(spec)
        records = self.rows(sha, spec, [({'a': 9.0, 'c': 1.0}, {})])
        records[0]['gate_accepted'] = 1

        got = self.readout_with(records, directory)['reproduction']

        self.assertEqual(got['gate_disagrees'], 1)

    def test_a_record_whose_artifact_is_not_archived_is_counted_not_skipped(self):
        spec = artifact()
        directory, (sha,) = with_artifacts(spec)
        records = self.rows('b' * 64, spec, [({'a': 2.0, 'c': 1.0}, {})])

        got = self.readout_with(records, directory)

        self.assertEqual(got['reproduction']['without_artifact'], 1)
        self.assertEqual(got['reproduction']['rows'], 0)
        self.assertTrue(any('artifact' in p for p in got['problems']))

    def test_without_an_artifacts_directory_reproduction_is_a_stated_limit(self):
        got = run([record(1)], [outcome(1)])

        self.assertNotIn('reproduction', got)
        self.assertTrue(any('reproduc' in l for l in got['limits']))
